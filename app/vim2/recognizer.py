from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import gc
import logging
import os
import threading
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from vim2.audio import AudioArtifact
from vim2.cpu_engine import SherpaCpuQwenEngine
from vim2.funasr_engine import FunAsrGpuEngine
from vim2.hotwords import HotwordRepository, HotwordSnapshot
from vim2.models import MODEL_SPECS, ModelBackend, ModelId, ModelSpec
from vim2.paths import AppPaths
from vim2.streaming_preview import StreamingPreviewEngine


logger = logging.getLogger(__name__)


class ModelSwitchError(RuntimeError):
    pass


class TranscriptionCancelled(RuntimeError):
    pass


class SegmentRefinementEngine(Protocol):
    @property
    def is_loaded(self) -> bool: ...

    def load(self) -> None: ...

    def unload(self) -> None: ...

    def update_hotwords(self, hotwords: HotwordSnapshot) -> None: ...

    def transcribe_segment(
        self,
        samples: np.ndarray,
        sample_rate: int = 16_000,
        *,
        hotword_context: str = "",
        cancel_event: threading.Event | None = None,
        cancellation_error: type[RuntimeError] = RuntimeError,
    ) -> str: ...


def enforce_offline_environment() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"


class QwenRecognizer:
    """Unified two-pass recognizer for both CPU (Qwen3-ASR) and GPU (Fun-ASR-Nano)."""

    def __init__(
        self,
        paths: AppPaths,
        *,
        torch_module: Any | None = None,
        processor_class: Any | None = None,
        model_class: Any | None = None,
        sherpa_module: Any | None = None,
        preview_engine: StreamingPreviewEngine | None = None,
        gpu_engine: SegmentRefinementEngine | None = None,
        cpu_engine: SegmentRefinementEngine | None = None,
    ) -> None:
        enforce_offline_environment()
        self._paths = paths
        self._torch = torch_module
        self._processor_class = processor_class
        self._model_class = model_class
        self._sherpa = sherpa_module
        self._injected_preview_engine = preview_engine
        self._injected_gpu_engine = gpu_engine
        self._injected_cpu_engine = cpu_engine
        self._preview_engine: StreamingPreviewEngine | None = None
        self._refinement_engine: SegmentRefinementEngine | None = None
        self._loaded_model: ModelId | None = None
        self._lock = threading.RLock()
        self._hotword_repository = HotwordRepository(paths.hotwords_file)
        self._hotwords = HotwordSnapshot(())

    @property
    def supports_live_draft(self) -> bool:
        return False

    @property
    def supports_two_pass(self) -> bool:
        return self._loaded_model is not None

    @property
    def preview_engine(self) -> StreamingPreviewEngine | None:
        return self._preview_engine

    def reset_live_draft(self) -> None:
        return

    def debug_context(self) -> dict[str, object]:
        with self._lock:
            return {
                "hotwords": list(self._hotwords.entries),
                "two_pass": self.supports_two_pass,
                "model": self._loaded_model.value if self._loaded_model else None,
            }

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
            if self._loaded_model is not None:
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
        refinement_engine = self._create_refinement_engine(model_id, spec, hotwords)
        preview_threads = 1 if spec.backend is ModelBackend.SHERPA_ONNX_CPU else 2
        preview_engine = self._injected_preview_engine or StreamingPreviewEngine(
            preview_model_dir=self._paths.models_dir / "streaming-preview-zh-en",
            vad_model_path=self._paths.models_dir / "silero_vad.onnx",
            num_threads=preview_threads,
            sherpa_module=self._sherpa,
        )
        with ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="VIM2-Load"
        ) as pool:
            refinement_future = pool.submit(refinement_engine.load)
            preview_future = pool.submit(preview_engine.load)
            refinement_error: BaseException | None = None
            preview_error: BaseException | None = None
            try:
                refinement_future.result()
            except BaseException as exc:
                refinement_error = exc
            try:
                preview_future.result()
            except BaseException as exc:
                preview_error = exc

        if refinement_error is not None or preview_error is not None:
            if refinement_error is None:
                refinement_engine.unload()
            if preview_error is None:
                preview_engine.unload()
            raise (refinement_error or preview_error)

        self._refinement_engine = refinement_engine
        self._preview_engine = preview_engine
        self._hotwords = hotwords
        self._loaded_model = model_id
        logger.info("Model loaded: %s", model_id)

    def _create_refinement_engine(
        self,
        model_id: ModelId,
        spec: ModelSpec,
        hotwords: HotwordSnapshot,
    ) -> SegmentRefinementEngine:
        if spec.backend is ModelBackend.SHERPA_ONNX_CPU:
            if self._injected_cpu_engine is not None:
                return self._injected_cpu_engine
            return SherpaCpuQwenEngine(
                self._paths.models_dir / spec.directory_name,
                hotwords=hotwords,
                sherpa_module=self._sherpa,
            )
        if self._injected_gpu_engine is not None:
            return self._injected_gpu_engine
        return FunAsrGpuEngine(
            self._paths.models_dir / spec.directory_name,
            torch_module=self._torch,
            processor_class=self._processor_class,
            model_class=self._model_class,
        )

    def reload_hotwords(self) -> HotwordSnapshot:
        with self._lock:
            hotwords = self._hotword_repository.load()
            if self._refinement_engine is not None:
                self._refinement_engine.update_hotwords(hotwords)
            self._hotwords = hotwords
            return hotwords

    def initialize_runtime(self, model_id: ModelId = ModelId.GPU) -> None:
        if self._sherpa is None:
            import sherpa_onnx

            self._sherpa = sherpa_onnx
        if MODEL_SPECS[model_id].backend is ModelBackend.SHERPA_ONNX_CPU:
            return
        if self._torch is None:
            import torch

            self._torch = torch

    def unload(self) -> None:
        with self._lock:
            if self._loaded_model is None:
                return
            loaded_model = self._loaded_model
            logger.info("Unloading model %s", loaded_model)
            if self._preview_engine is not None:
                self._preview_engine.unload()
                self._preview_engine = None
            if self._refinement_engine is not None:
                self._refinement_engine.unload()
                self._refinement_engine = None
            self._loaded_model = None
            gc.collect()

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

    def transcribe_segment(
        self,
        audio: AudioArtifact,
        model_id: ModelId,
        *,
        cancel_event: threading.Event | None = None,
    ) -> str:
        """Refine one bounded segment without holding the recognizer lifecycle lock."""
        engine = self._refinement_engine
        if self._loaded_model is not model_id or engine is None:
            raise RuntimeError(
                f"{MODEL_SPECS[model_id].display_name} is not loaded"
            )
        return engine.transcribe_segment(
            audio.samples,
            audio.sample_rate,
            hotword_context=", ".join(self._hotwords.entries),
            cancel_event=cancel_event,
            cancellation_error=TranscriptionCancelled,
        )

    def transcribe_preview(
        self,
        audio: AudioArtifact,
        model_id: ModelId,
        *,
        cancel_event: threading.Event | None = None,
    ) -> str:
        return self.transcribe(audio, model_id, cancel_event=cancel_event)

    def transcribe_final(
        self,
        audio: AudioArtifact,
        model_id: ModelId,
        *,
        cancel_event: threading.Event | None = None,
    ) -> str:
        return self.transcribe(audio, model_id, cancel_event=cancel_event)

    def transcribe(
        self,
        audio: AudioArtifact | Path,
        model_id: ModelId,
        *,
        cancel_event: threading.Event | None = None,
    ) -> str:
        if cancel_event is not None and cancel_event.is_set():
            raise TranscriptionCancelled()
        engine = self._refinement_engine
        if self._loaded_model is not model_id or engine is None:
            raise RuntimeError(
                f"{MODEL_SPECS[model_id].display_name} is not loaded"
            )
        if isinstance(audio, AudioArtifact):
            samples = audio.samples
            sample_rate = audio.sample_rate
        else:
            import soundfile

            samples, sample_rate = soundfile.read(
                str(audio), dtype="float32", always_2d=True
            )
            samples = samples[:, 0]
        return engine.transcribe_segment(
            samples,
            sample_rate,
            hotword_context=", ".join(self._hotwords.entries),
            cancel_event=cancel_event,
            cancellation_error=TranscriptionCancelled,
        )
