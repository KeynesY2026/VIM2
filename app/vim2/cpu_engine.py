from __future__ import annotations

import gc
import logging
import os
import threading
from pathlib import Path
from typing import Any

import numpy as np

from vim2.hotwords import HotwordSnapshot

logger = logging.getLogger(__name__)


class SherpaCpuQwenEngine:
    """Decoupled CPU Pass-2 refinement engine using sherpa-onnx Qwen3-ASR 0.6B INT8."""

    def __init__(
        self,
        model_dir: Path,
        *,
        hotwords: HotwordSnapshot = HotwordSnapshot(()),
        num_threads: int | None = None,
        sherpa_module: Any | None = None,
    ) -> None:
        self._model_dir = model_dir
        self._hotwords = hotwords
        self._num_threads = num_threads
        self._sherpa = sherpa_module
        self._recognizer: Any | None = None
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._recognizer is not None

    def load(self) -> None:
        with self._lock:
            if self._recognizer is not None:
                return
            if self._sherpa is None:
                import sherpa_onnx

                self._sherpa = sherpa_onnx
            self._recognizer = self._create_recognizer(self._hotwords)
            logger.info("Qwen3-ASR 0.6B INT8 CPU Pass-2 engine loaded from %s", self._model_dir)

    def unload(self) -> None:
        with self._lock:
            if self._recognizer is None:
                return
            self._recognizer = None
            gc.collect()

    def update_hotwords(self, hotwords: HotwordSnapshot) -> None:
        with self._lock:
            self._hotwords = hotwords
            if self._recognizer is not None:
                self._recognizer = self._create_recognizer(hotwords)

    def transcribe_segment(
        self,
        samples: np.ndarray,
        sample_rate: int = 16_000,
        *,
        hotword_context: str = "",
        cancel_event: threading.Event | None = None,
        cancellation_error: type[RuntimeError] = RuntimeError,
    ) -> str:
        del hotword_context
        with self._lock:
            if cancel_event is not None and cancel_event.is_set():
                raise cancellation_error("Transcription cancelled")
            if self._recognizer is None:
                raise RuntimeError("Qwen3-ASR 0.6B INT8 CPU engine is not loaded")
            pcm = np.asarray(samples, dtype=np.float32).reshape(-1)
            if pcm.size == 0:
                return ""
            lead_pad = np.zeros(int(sample_rate * 0.10), dtype=np.float32)
            tail_pad = np.zeros(int(sample_rate * 0.35), dtype=np.float32)
            pcm = np.concatenate((lead_pad, pcm, tail_pad))
            stream = self._recognizer.create_stream()
            stream.accept_waveform(sample_rate, pcm)
            if cancel_event is not None and cancel_event.is_set():
                raise cancellation_error("Transcription cancelled")
            self._recognizer.decode_stream(stream)
            if cancel_event is not None and cancel_event.is_set():
                raise cancellation_error("Transcription cancelled")
            text = stream.result.text
            if not isinstance(text, str):
                raise RuntimeError("sherpa-onnx returned an invalid text result")
            return text.strip()

    def _resolve_threads(self) -> int:
        if self._num_threads is not None:
            return max(1, self._num_threads)
        processor_count = os.cpu_count()
        if processor_count is None:
            logger.warning("Cannot determine processor count; keeping two CPU inference threads")
            return 2
        # Reserve one core for Pass-1 streaming preview and audio capture on 4-core CPUs.
        return max(1, min(4, processor_count - 1 if processor_count >= 4 else processor_count))

    def _create_recognizer(self, hotwords: HotwordSnapshot) -> Any:
        threads = self._resolve_threads()
        logger.info("CPU Pass-2 configuration: threads=%d max_total_len=4096", threads)
        return self._sherpa.OfflineRecognizer.from_qwen3_asr(
            conv_frontend=str(self._model_dir / "conv_frontend.onnx"),
            encoder=str(self._model_dir / "encoder.int8.onnx"),
            decoder=str(self._model_dir / "decoder.int8.onnx"),
            tokenizer=str(self._model_dir / "tokenizer"),
            num_threads=threads,
            provider="cpu",
            max_total_len=4096,
            max_new_tokens=512,
            hotwords=hotwords.cpu_hotwords,
        )
