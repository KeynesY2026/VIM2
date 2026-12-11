from __future__ import annotations

import gc
import logging
import os
import threading
from pathlib import Path
from typing import Any

from vim2.audio import AudioArtifact
from vim2.attention import (
    AUDIO_SDPA_IMPLEMENTATION,
    TEXT_SDPA_IMPLEMENTATION,
    WINDOWED_AUDIO_THRESHOLD_SECONDS,
    audio_sdpa_attention_forward,
    text_sdpa_attention_forward,
)
from vim2.hotwords import HotwordRepository, HotwordSnapshot
from vim2.models import MODEL_SPECS, ModelBackend, ModelId, ModelSpec
from vim2.paths import AppPaths


logger = logging.getLogger(__name__)


class _GpuHotwordEchoError(RuntimeError):
    pass


class ModelSwitchError(RuntimeError):
    pass


class TranscriptionCancelled(RuntimeError):
    pass


class _CancellationStoppingCriteria:
    def __init__(self, cancel_event: threading.Event) -> None:
        self._cancel_event = cancel_event

    def __call__(self, input_ids, scores, **kwargs):
        del scores, kwargs
        cancelled = self._cancel_event.is_set()
        if input_ids is None:
            return cancelled
        return input_ids.new_full(
            (input_ids.shape[0],), cancelled
        ).bool()


def enforce_offline_environment() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"


class QwenRecognizer:
    def __init__(
        self,
        paths: AppPaths,
        *,
        torch_module: Any | None = None,
        model_class: Any | None = None,
        bits_config_class: Any | None = None,
        sherpa_module: Any | None = None,
        attention_interface: Any | None = None,
    ) -> None:
        enforce_offline_environment()
        self._paths = paths
        self._torch = torch_module
        self._model_class = model_class
        self._bits_config_class = bits_config_class
        self._sherpa = sherpa_module
        self._attention_interface = attention_interface
        self._model: Any | None = None
        self._loaded_model: ModelId | None = None
        self._lock = threading.RLock()
        self._hotword_repository = HotwordRepository(paths.hotwords_file)
        self._hotwords = HotwordSnapshot(())
        self._draft_tokens: tuple[int, ...] = ()

    @property
    def supports_live_draft(self) -> bool:
        return self._loaded_model is ModelId.FAST

    def reset_live_draft(self) -> None:
        with self._lock:
            self._draft_tokens = ()

    def debug_context(self) -> dict[str, object]:
        with self._lock:
            return {
                "hotwords": list(self._hotwords.entries),
                "draft_tokens": list(self._draft_tokens),
            }

    def transcribe_preview(
        self, audio: AudioArtifact, model_id: ModelId,
        *, cancel_event: threading.Event | None = None,
    ) -> str:
        with self._lock:
            text, tokens = self._transcribe_draft(
                audio, model_id, cancel_event=cancel_event
            )
            self._draft_tokens = tokens
            return text

    def transcribe_final(self, audio: AudioArtifact, model_id: ModelId) -> str:
        from vim2.draft import GpuGenerationLimitError

        with self._lock:
            try:
                text, _ = self._transcribe_draft(audio, model_id)
                return text
            except GpuGenerationLimitError:
                if not self._draft_tokens:
                    raise
                logger.warning(
                    "Final GPU decoding reached generation limit; retrying once "
                    "without draft"
                )
                self.reset_live_draft()
            text, _ = self._transcribe_draft(audio, model_id)
            return text

    def _transcribe_draft(
        self, audio: AudioArtifact, model_id: ModelId,
        *, cancel_event: threading.Event | None = None,
    ) -> tuple[str, tuple[int, ...]]:
        if not self.supports_live_draft or model_id is not self._loaded_model:
            raise RuntimeError("Live draft decoding is not enabled for this model")
        from vim2.draft import GpuDraftDecoder

        generation_model = self._model.model
        original_generate = generation_model.generate
        decoder: GpuDraftDecoder | None = None

        def generate(*args, **kwargs):
            nonlocal decoder
            # Recovery starts a fresh decoder, never the contaminated draft/KV.
            decoder = GpuDraftDecoder(
                generation_model, self._torch, self._draft_tokens,
                cancel_event=cancel_event, cancellation_error=TranscriptionCancelled,
            )
            return decoder.generate(*args, **kwargs)

        generation_model.generate = generate
        try:
            # The decoder checks cancellation on each verification batch, while
            # _transcribe_internal checks cancel_event before and between hotword retries.
            text = self._transcribe_internal(
                audio,
                model_id,
                cancel_event=cancel_event,
                wrap_generate_for_cancel=False,
            )
            if cancel_event is not None and cancel_event.is_set():
                raise TranscriptionCancelled()
            if decoder is None:
                raise RuntimeError("Qwen3-ASR did not invoke the GPU decoder")
            logger.info(
                "Draft decoding: tokens=%d verified=%d forwards=%d",
                len(decoder.tokens), decoder.verified_tokens, decoder.forward_calls,
            )
            return text, decoder.tokens
        finally:
            generation_model.generate = original_generate

    @property
    def loaded_model(self) -> ModelId | None:
        return self._loaded_model

    @property
    def hotwords(self) -> HotwordSnapshot:
        return self._hotwords

    def load(self, model_id: ModelId) -> None:
        with self._lock:
            if self._loaded_model is model_id:
                return
            if self._model is not None:
                raise RuntimeError(
                    "Unload the resident model before loading another model"
                )
            hotwords = self._hotword_repository.load()
            self._load_model(model_id, hotwords)

    def _load_model(
        self, model_id: ModelId, hotwords: HotwordSnapshot
    ) -> None:
        spec = MODEL_SPECS[model_id]
        logger.info("Loading model %s via %s", model_id, spec.backend)
        self.initialize_runtime(model_id)
        if spec.backend is ModelBackend.SHERPA_ONNX_CPU:
            self._load_sherpa_model(spec, hotwords)
        else:
            self._load_qwen_model(spec)
        self._hotwords = hotwords
        self._loaded_model = model_id
        logger.info("Model loaded: %s", model_id)

    def _load_qwen_model(self, spec: ModelSpec) -> None:
        if not self._torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable; install a compatible NVIDIA driver "
                "and confirm that the GPU is enabled."
            )
        kwargs: dict[str, object] = {
            "device_map": "cuda:0",
            "dtype": self._torch.float16,
            "attn_implementation": "sdpa",
            "max_inference_batch_size": 1,
            "max_new_tokens": 512,
        }
        if spec.load_in_8bit:
            kwargs["quantization_config"] = self._bits_config_class(
                load_in_8bit=True
            )
        model_path = self._paths.models_dir / spec.directory_name
        self._model = self._model_class.from_pretrained(
            str(model_path), **kwargs
        )

    def _load_sherpa_model(
        self, spec: ModelSpec, hotwords: HotwordSnapshot
    ) -> None:
        self._model = self._create_sherpa_model(spec, hotwords)

    def _create_sherpa_model(
        self, spec: ModelSpec, hotwords: HotwordSnapshot
    ) -> Any:
        model_path = self._paths.models_dir / spec.directory_name
        processor_count = os.cpu_count()
        if processor_count is None:
            logger.warning("Cannot determine processor count; keeping two CPU inference threads")
            num_threads = 2
        else:
            num_threads = min(4, processor_count)
        logger.info("CPU inference configuration: threads=%d max_total_len=4096", num_threads)
        return self._sherpa.OfflineRecognizer.from_qwen3_asr(
            conv_frontend=str(model_path / "conv_frontend.onnx"),
            encoder=str(model_path / "encoder.int8.onnx"),
            decoder=str(model_path / "decoder.int8.onnx"),
            tokenizer=str(model_path / "tokenizer"),
            num_threads=num_threads,
            provider="cpu",
            max_total_len=4096,
            max_new_tokens=512,
            hotwords=hotwords.cpu_hotwords,
        )

    def reload_hotwords(self) -> HotwordSnapshot:
        with self._lock:
            self.reset_live_draft()
            hotwords = self._hotword_repository.load()
            if (
                self._loaded_model is not None
                and MODEL_SPECS[self._loaded_model].backend
                is ModelBackend.SHERPA_ONNX_CPU
            ):
                self._model = self._create_sherpa_model(
                    MODEL_SPECS[self._loaded_model], hotwords
                )
            self._hotwords = hotwords
            return hotwords

    def initialize_runtime(self, model_id: ModelId = ModelId.FAST) -> None:
        if MODEL_SPECS[model_id].backend is ModelBackend.SHERPA_ONNX_CPU:
            if self._sherpa is None:
                import sherpa_onnx

                self._sherpa = sherpa_onnx
            return
        if self._torch is None:
            import torch

            self._torch = torch
        if self._model_class is None:
            from qwen_asr import Qwen3ASRModel

            self._model_class = Qwen3ASRModel
        if self._bits_config_class is None:
            from transformers import BitsAndBytesConfig

            self._bits_config_class = BitsAndBytesConfig
        if self._attention_interface is None:
            from transformers import AttentionInterface

            self._attention_interface = AttentionInterface
        self._attention_interface.register(
            AUDIO_SDPA_IMPLEMENTATION, audio_sdpa_attention_forward
        )
        self._attention_interface.register(
            TEXT_SDPA_IMPLEMENTATION, text_sdpa_attention_forward
        )
        from transformers.masking_utils import AttentionMaskInterface, sdpa_mask

        AttentionMaskInterface.register(TEXT_SDPA_IMPLEMENTATION, sdpa_mask)

    def unload(self) -> None:
        with self._lock:
            self.reset_live_draft()
            if self._model is None:
                return
            loaded_model = self._loaded_model
            logger.info("Unloading model %s", loaded_model)
            self._model = None
            self._loaded_model = None
            gc.collect()
            if (
                loaded_model is not None
                and MODEL_SPECS[loaded_model].backend
                is ModelBackend.QWEN_CUDA
            ):
                self._torch.cuda.empty_cache()
                self._torch.cuda.ipc_collect()

    def switch(self, model_id: ModelId) -> None:
        with self._lock:
            previous = self._loaded_model
            if previous is model_id:
                return
            try:
                hotwords = self._hotword_repository.load()
            except (
                OSError,
                RuntimeError,
                ValueError,
                MemoryError,
            ) as switch_error:
                raise ModelSwitchError(
                    f"Failed to load {MODEL_SPECS[model_id].display_name}: "
                    f"{switch_error}"
                ) from switch_error
            previous_hotwords = self._hotwords
            self.unload()
            try:
                self._load_model(model_id, hotwords)
            except (OSError, RuntimeError, ValueError, MemoryError) as switch_error:
                if previous is None:
                    raise ModelSwitchError(
                        f"Failed to load {MODEL_SPECS[model_id].display_name}: "
                        f"{switch_error}"
                    ) from switch_error
                try:
                    self._load_model(previous, previous_hotwords)
                except (
                    OSError,
                    RuntimeError,
                    ValueError,
                    MemoryError,
                ) as restore_error:
                    raise ModelSwitchError(
                        f"Failed to load {MODEL_SPECS[model_id].display_name}; "
                        f"restoring {MODEL_SPECS[previous].display_name} also "
                        f"failed: {restore_error}"
                    ) from switch_error
                raise ModelSwitchError(
                    f"Failed to load {MODEL_SPECS[model_id].display_name}; "
                    f"{MODEL_SPECS[previous].display_name} was restored."
                ) from switch_error

    def transcribe(
        self,
        audio: AudioArtifact | Path,
        model_id: ModelId,
        *,
        cancel_event: threading.Event | None = None,
    ) -> str:
        return self._transcribe_internal(
            audio,
            model_id,
            cancel_event=cancel_event,
            wrap_generate_for_cancel=True,
        )

    def _transcribe_internal(
        self,
        audio: AudioArtifact | Path,
        model_id: ModelId,
        *,
        cancel_event: threading.Event | None = None,
        wrap_generate_for_cancel: bool = True,
    ) -> str:
        with self._lock:
            logger.info("Transcription started with model %s", model_id)
            if cancel_event is not None and cancel_event.is_set():
                raise TranscriptionCancelled()
            if self._model is None or self._loaded_model is not model_id:
                raise RuntimeError(
                    f"{MODEL_SPECS[model_id].display_name} is not loaded"
                )
            if (
                MODEL_SPECS[model_id].backend
                is ModelBackend.SHERPA_ONNX_CPU
            ):
                text = self._transcribe_sherpa(audio, cancel_event)
                logger.info("Transcription completed with model %s", model_id)
                return text
            model_audio: tuple[Any, int] | str
            if isinstance(audio, AudioArtifact):
                model_audio = (audio.samples, audio.sample_rate)
                duration_seconds = audio.duration_seconds
            else:
                import soundfile

                model_audio = str(audio)
                duration_seconds = soundfile.info(audio).duration
            generation_model = getattr(self._model, "model", None)
            audio_tower = generation_model.thinker.audio_tower
            audio_config = audio_tower.config
            original_audio_attention = audio_config._attn_implementation
            original_convolution_batch = audio_tower.conv_chunksize
            text_config = generation_model.thinker.model.config
            original_text_attention = text_config._attn_implementation
            original_generate = None
            if (
                wrap_generate_for_cancel
                and cancel_event is not None
                and generation_model is not None
            ):
                original_generate = generation_model.generate
                stopping_criterion = _CancellationStoppingCriteria(
                    cancel_event
                )

                def cancellable_generate(*args, **kwargs):
                    stopping_criteria = list(
                        kwargs.pop("stopping_criteria", None) or ()
                    )
                    stopping_criteria.append(stopping_criterion)
                    return original_generate(
                        *args,
                        stopping_criteria=stopping_criteria,
                        **kwargs,
                    )

                generation_model.generate = cancellable_generate
            try:
                if duration_seconds > WINDOWED_AUDIO_THRESHOLD_SECONDS:
                    audio_config._attn_implementation = AUDIO_SDPA_IMPLEMENTATION
                    if self.supports_live_draft:
                        audio_tower.conv_chunksize = min(original_convolution_batch, 16)
                        text_config._attn_implementation = TEXT_SDPA_IMPLEMENTATION
                logger.info(
                    "Audio attention: model=%s duration=%.3fs implementation=%s conv_chunks=%d",
                    model_id, duration_seconds, audio_config._attn_implementation,
                    audio_tower.conv_chunksize,
                )
                from vim2.draft import GpuGenerationLimitError

                context = self._hotwords.gpu_context
                for attempt in range(2):
                    try:
                        results = self._model.transcribe(
                            audio=model_audio,
                            language=None,
                            context=context,
                        )
                        if cancel_event is not None and cancel_event.is_set():
                            raise TranscriptionCancelled()
                        if not results:
                            raise RuntimeError("Qwen3-ASR returned no recognition result")
                        text = results[0].text
                        if not isinstance(text, str):
                            raise RuntimeError("Qwen3-ASR returned an invalid text result")
                        if context and self._hotwords.echoes_gpu_context(text):
                            raise _GpuHotwordEchoError(
                                "GPU decoding copied the complete hotword list"
                            )
                        break
                    except (GpuGenerationLimitError, _GpuHotwordEchoError) as error:
                        if not context or attempt:
                            raise
                        if cancel_event is not None and cancel_event.is_set():
                            raise TranscriptionCancelled() from error
                        logger.warning(
                            "GPU decoding rejected; retrying once without hotword "
                            "context or draft: %s", error,
                        )
                        self.reset_live_draft()
                        context = ""
            finally:
                audio_config._attn_implementation = original_audio_attention
                audio_tower.conv_chunksize = original_convolution_batch
                text_config._attn_implementation = original_text_attention
                if original_generate is not None:
                    generation_model.generate = original_generate
            logger.info("Transcription completed with model %s", model_id)
            return text

    def _transcribe_sherpa(
        self,
        audio: AudioArtifact | Path,
        cancel_event: threading.Event | None,
    ) -> str:
        if isinstance(audio, AudioArtifact):
            samples = audio.samples
            sample_rate = audio.sample_rate
        else:
            import soundfile

            samples, sample_rate = soundfile.read(
                str(audio), dtype="float32", always_2d=True
            )
            samples = samples[:, 0]
        stream = self._model.create_stream()
        stream.accept_waveform(sample_rate, samples)
        if cancel_event is not None and cancel_event.is_set():
            raise TranscriptionCancelled()
        self._model.decode_stream(stream)
        if cancel_event is not None and cancel_event.is_set():
            raise TranscriptionCancelled()
        text = stream.result.text
        if not isinstance(text, str):
            raise RuntimeError("sherpa-onnx returned an invalid text result")
        return text
