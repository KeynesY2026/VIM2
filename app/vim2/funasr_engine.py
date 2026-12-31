from __future__ import annotations

import gc
import logging
import os
import re
import threading
import traceback
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)
_FUNASR_SILENCE_TOKEN_RE = re.compile(
    r"(?i)(?:<\|\s*sil\s*\|>|/\s*(?:sil|noise)\b)"
)


def _clean_funasr_text(text: str) -> str:
    return _FUNASR_SILENCE_TOKEN_RE.sub("", text).strip()


def _compute_max_new_tokens(
    duration_seconds: float, max_new_tokens: int
) -> int:
    budget = max(64, int(max(0.0, duration_seconds) * 12) + 32)
    return min(max_new_tokens, budget)


class FunAsrGpuEngine:
    """Decoupled GPU Pass-2 refinement engine using Fun-ASR-Nano-2512 BF16."""

    def __init__(
        self,
        model_dir: Path,
        *,
        torch_module: Any | None = None,
        processor_class: Any | None = None,
        model_class: Any | None = None,
        max_new_tokens: int = 512,
    ) -> None:
        self._model_dir = model_dir
        self._torch = torch_module
        self._processor_class = processor_class
        self._model_class = model_class
        self._max_new_tokens = max_new_tokens
        self._processor: Any | None = None
        self._model: Any | None = None
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        with self._lock:
            if self._model is not None:
                return
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
            os.environ["TQDM_DISABLE"] = "1"
            if self._torch is None:
                import torch

                self._torch = torch
            if not self._torch.cuda.is_available():
                raise RuntimeError(
                    "CUDA is unavailable; install a compatible NVIDIA driver "
                    "and confirm that the GPU is enabled."
                )
            if self._processor_class is None or self._model_class is None:
                from transformers import (
                    AutoProcessor,
                    FunAsrNanoForConditionalGeneration,
                )
                from transformers.utils.logging import disable_progress_bar

                disable_progress_bar()

                if self._processor_class is None:
                    self._processor_class = AutoProcessor
                if self._model_class is None:
                    self._model_class = FunAsrNanoForConditionalGeneration

            logger.info("Loading Fun-ASR-Nano-2512 GPU BF16 from %s", self._model_dir)
            self._processor = self._processor_class.from_pretrained(
                str(self._model_dir), local_files_only=True
            )
            self._model = self._model_class.from_pretrained(
                str(self._model_dir),
                dtype=self._torch.bfloat16,
                device_map="cuda:0",
                use_kernels=False,
                local_files_only=True,
            )
            self._model.eval()
            logger.info("Fun-ASR-Nano-2512 GPU BF16 loaded")

    def unload(self) -> None:
        with self._lock:
            if self._model is None and self._processor is None:
                return
            self._model = None
            self._processor = None
            gc.collect()
            if self._torch is not None and self._torch.cuda.is_available():
                self._torch.cuda.empty_cache()
                self._torch.cuda.ipc_collect()

    def update_hotwords(self, hotwords: Any) -> None:
        del hotwords

    def transcribe_segment(
        self,
        samples: np.ndarray,
        sample_rate: int = 16_000,
        *,
        hotword_context: str = "",
        cancel_event: threading.Event | None = None,
        cancellation_error: type[RuntimeError] = RuntimeError,
    ) -> str:
        with self._lock:
            if cancel_event is not None and cancel_event.is_set():
                raise cancellation_error("Transcription cancelled")
            if self._model is None or self._processor is None or self._torch is None:
                raise RuntimeError("Fun-ASR-Nano-2512 GPU model is not loaded")

            pcm = np.asarray(samples, dtype=np.float32).reshape(-1)
            if pcm.size == 0:
                return ""
            raw_duration = pcm.size / sample_rate
            segment_max_new_tokens = _compute_max_new_tokens(
                raw_duration, self._max_new_tokens
            )
            # Pad brief leading/trailing silence so the decoder does not clip the final syllable.
            lead_pad = np.zeros(int(sample_rate * 0.10), dtype=np.float32)
            tail_pad = np.zeros(int(sample_rate * 0.35), dtype=np.float32)
            pcm = np.concatenate((lead_pad, pcm, tail_pad))

            torch = self._torch
            if hotword_context:
                instruction = (
                    "请结合上下文信息，更加准确地完成语音转写任务。"
                    "如果没有相关信息，我们会留空。\n\n\n"
                    f"**上下文信息：**{hotword_context}\n"
                    "语音转写："
                )
            else:
                instruction = "语音转写："
            prompt = self._processor.apply_chat_template(
                [
                    {"role": "system", "content": "You are a helpful assistant."},
                    {
                        "role": "user",
                        "content": [
                            {"type": "audio", "audio": "input.wav"},
                            {"type": "text", "text": instruction},
                        ],
                    },
                ],
                add_generation_prompt=True,
                tokenize=False,
            )

            try:
                with torch.inference_mode():
                    inputs = self._processor(
                        text=prompt,
                        audio=pcm,
                        sampling_rate=sample_rate,
                        return_tensors="pt",
                    )
                    inputs = {
                        k: (v.to("cuda:0") if hasattr(v, "to") else v)
                        for k, v in inputs.items()
                    }
                    if "input_features" in inputs:
                        inputs["input_features"] = inputs["input_features"].to(
                            torch.bfloat16
                        )
                    prompt_len = inputs["input_ids"].shape[1]
                    stopping_criteria: list[Any] = [
                        _RepetitionLoopCriteria(prompt_len)
                    ]
                    if cancel_event is not None:
                        stopping_criteria.append(_CancelCriteria(cancel_event))
                    gen_kwargs: dict[str, Any] = {
                        "max_new_tokens": segment_max_new_tokens,
                        "do_sample": False,
                        "stopping_criteria": stopping_criteria,
                    }
                    gen_ids = self._model.generate(**inputs, **gen_kwargs)
                    if cancel_event is not None and cancel_event.is_set():
                        raise cancellation_error("Transcription cancelled")
                    decoded = self._processor.batch_decode(
                        gen_ids[:, prompt_len:], skip_special_tokens=True
                    )
                    return _clean_funasr_text(decoded[0]) if decoded else ""
            except (RuntimeError, ValueError, MemoryError) as exc:
                traceback.clear_frames(exc.__traceback__)
                raise


class _RepetitionLoopCriteria:
    """Stop autoregressive decoding early when a consecutive token n-gram loops."""

    def __init__(
        self,
        prompt_len: int,
        *,
        min_repeats: int = 6,
        max_unit_len: int = 24,
        min_repeated_tokens: int = 12,
    ) -> None:
        self._prompt_len = max(0, prompt_len)
        self._min_repeats = max(2, min_repeats)
        self._max_unit_len = max(1, max_unit_len)
        self._min_repeated_tokens = max(2, min_repeated_tokens)
        self.triggered = False
        self.unit_len = 0
        self.repeat_count = 0
        self.generated_tokens = 0

    def __call__(self, input_ids, scores, **kwargs):
        del scores, kwargs
        if input_ids is None:
            return False
        row = input_ids[0] if getattr(input_ids, "ndim", 2) >= 2 else input_ids
        gen_slice = row[self._prompt_len :]
        generated = (
            gen_slice.tolist()
            if hasattr(gen_slice, "tolist")
            else list(gen_slice)
        )
        gen_len = len(generated)
        triggered = False
        if gen_len >= self._min_repeated_tokens:
            max_unit = min(self._max_unit_len, gen_len // self._min_repeats)
            for unit_len in range(1, max_unit + 1):
                required_repeats = max(
                    self._min_repeats,
                    (self._min_repeated_tokens + unit_len - 1) // unit_len,
                )
                if gen_len < unit_len * required_repeats:
                    continue
                unit = generated[-unit_len:]
                repeats = 1
                pos = gen_len - unit_len
                while (
                    pos >= unit_len
                    and generated[pos - unit_len : pos] == unit
                ):
                    repeats += 1
                    pos -= unit_len
                if repeats >= required_repeats:
                    triggered = True
                    if not self.triggered:
                        self.triggered = True
                        self.unit_len = unit_len
                        self.repeat_count = repeats
                        self.generated_tokens = gen_len
                        logger.warning(
                            "Fun-ASR repetition loop detected; stopping early "
                            "(unit_len=%d, repeats=%d, generated_tokens=%d)",
                            unit_len,
                            repeats,
                            gen_len,
                        )
                    break
        return input_ids.new_full((input_ids.shape[0],), triggered).bool()


class _CancelCriteria:
    def __init__(self, cancel_event: threading.Event) -> None:
        self._cancel_event = cancel_event

    def __call__(self, input_ids, scores, **kwargs):
        del scores, kwargs
        cancelled = self._cancel_event.is_set()
        if input_ids is None:
            return cancelled
        return input_ids.new_full((input_ids.shape[0],), cancelled).bool()
