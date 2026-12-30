from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

NORMAL_VAD_THRESHOLD = 0.25
PUBLIC_PLACE_VAD_THRESHOLD = 0.15


@dataclass(frozen=True, slots=True)
class PreviewStep:
    text: str
    is_endpoint: bool
    is_speech: bool


class StreamingPreviewEngine:
    """Decoupled CPU Pass-1 engine: sherpa-onnx OnlineRecognizer + Silero VAD."""

    def __init__(
        self,
        *,
        preview_model_dir: Path | None,
        vad_model_path: Path | None,
        sample_rate: int = 16_000,
        num_threads: int = 2,
        sherpa_module: Any | None = None,
    ) -> None:
        self._preview_model_dir = preview_model_dir
        self._vad_model_path = vad_model_path
        self._sample_rate = sample_rate
        self._num_threads = max(1, num_threads)
        self._sherpa = sherpa_module
        self._recognizer: Any | None = None
        self._stream: Any | None = None
        self._vad: Any | None = None
        self._vad_window_size = 512
        self._vad_threshold = NORMAL_VAD_THRESHOLD
        self._vad_pending = np.empty(0, dtype=np.float32)

    @property
    def is_loaded(self) -> bool:
        return self._recognizer is not None or self._vad is not None

    @property
    def vad_threshold(self) -> float:
        return self._vad_threshold

    def set_public_place_mode(self, enabled: bool) -> None:
        target = PUBLIC_PLACE_VAD_THRESHOLD if enabled else NORMAL_VAD_THRESHOLD
        if target == self._vad_threshold:
            return
        self._vad_threshold = target
        if (
            self._sherpa is not None
            and self._vad_model_path is not None
            and self._vad_model_path.is_file()
        ):
            self._vad = self._create_vad(target)
            self._vad_pending = np.empty(0, dtype=np.float32)
            logger.info(
                "Pass-1 Silero VAD threshold updated: threshold=%.2f public_place=%s",
                target,
                enabled,
            )

    def load(self) -> None:
        if self._sherpa is None:
            import sherpa_onnx

            self._sherpa = sherpa_onnx
        sherpa = self._sherpa

        if self._preview_model_dir is not None and self._preview_model_dir.is_dir():
            encoder = self._find_file(self._preview_model_dir, ("encoder.int8.onnx", "encoder.onnx"))
            decoder = self._find_file(self._preview_model_dir, ("decoder.int8.onnx", "decoder.onnx"))
            joiner = self._find_file(self._preview_model_dir, ("joiner.int8.onnx", "joiner.onnx"))
            tokens = self._preview_model_dir / "tokens.txt"
            if encoder and decoder and joiner and tokens.is_file():
                self._recognizer = sherpa.OnlineRecognizer.from_transducer(
                    tokens=str(tokens),
                    encoder=str(encoder),
                    decoder=str(decoder),
                    joiner=str(joiner),
                    num_threads=self._num_threads,
                    sample_rate=self._sample_rate,
                    feature_dim=80,
                    enable_endpoint_detection=True,
                    rule1_min_trailing_silence=1.2,
                    rule2_min_trailing_silence=0.6,
                    rule3_min_utterance_length=15.0,
                    provider="cpu",
                )
                self._stream = self._recognizer.create_stream()
                logger.info("Pass-1 streaming preview loaded: %s", self._preview_model_dir)
            else:
                logger.warning(
                    "Pass-1 streaming model incomplete at %s; preview text disabled",
                    self._preview_model_dir,
                )

        if self._vad_model_path is not None and self._vad_model_path.is_file():
            self._vad = self._create_vad(self._vad_threshold)
            logger.info("Pass-1 Silero VAD loaded: %s", self._vad_model_path)

    def _create_vad(self, threshold: float) -> Any:
        assert self._sherpa is not None and self._vad_model_path is not None
        vad_config = self._sherpa.VadModelConfig()
        vad_config.silero_vad.model = str(self._vad_model_path)
        vad_config.silero_vad.threshold = threshold
        # Keep Silero internal silence hysteresis minimal so UtteranceSegmenter
        # is the single source of truth for pause duration (no double-counting).
        vad_config.silero_vad.min_silence_duration = 0.10
        vad_config.silero_vad.min_speech_duration = 0.08
        vad_config.silero_vad.window_size = self._vad_window_size
        vad_config.silero_vad.max_speech_duration = 18.0
        vad_config.sample_rate = self._sample_rate
        vad_config.num_threads = 1
        vad_config.provider = "cpu"
        return self._sherpa.VoiceActivityDetector(
            vad_config, buffer_size_in_seconds=60
        )

    def reset_utterance(self) -> None:
        if self._recognizer is not None and self._stream is not None:
            self._recognizer.reset(self._stream)

    def reset_session(self) -> None:
        if self._recognizer is not None:
            self._stream = self._recognizer.create_stream()
        if self._vad is not None:
            self._vad.reset()
        self._vad_pending = np.empty(0, dtype=np.float32)

    def accept_chunk(self, samples: np.ndarray) -> PreviewStep:
        pcm = np.asarray(samples, dtype=np.float32).reshape(-1)
        if pcm.size == 0:
            return PreviewStep(text="", is_endpoint=False, is_speech=False)

        is_speech = self._detect_speech(pcm)
        text = ""
        is_endpoint = False
        if self._recognizer is not None and self._stream is not None:
            self._stream.accept_waveform(self._sample_rate, pcm)
            while self._recognizer.is_ready(self._stream):
                self._recognizer.decode_stream(self._stream)
            text = str(self._recognizer.get_result(self._stream)).strip()
            is_endpoint = bool(self._recognizer.is_endpoint(self._stream))
        return PreviewStep(text=text, is_endpoint=is_endpoint, is_speech=is_speech)

    def accept_recognizer_only(self, samples: np.ndarray) -> str:
        """Feed audio to the streaming recognizer without advancing stateful VAD."""
        pcm = np.asarray(samples, dtype=np.float32).reshape(-1)
        if pcm.size == 0 or self._recognizer is None or self._stream is None:
            return ""
        self._stream.accept_waveform(self._sample_rate, pcm)
        while self._recognizer.is_ready(self._stream):
            self._recognizer.decode_stream(self._stream)
        return str(self._recognizer.get_result(self._stream)).strip()

    def flush(self) -> str:
        if self._vad is not None:
            self._vad.flush()
            while not self._vad.empty():
                self._vad.pop()
        self._vad_pending = np.empty(0, dtype=np.float32)
        if self._recognizer is None or self._stream is None:
            return ""
        # Pad 0.5s of trailing zeros so streaming Zipformer flushes its right-context lookahead.
        tail_pad = np.zeros(int(self._sample_rate * 0.5), dtype=np.float32)
        self._stream.accept_waveform(self._sample_rate, tail_pad)
        self._stream.input_finished()
        while self._recognizer.is_ready(self._stream):
            self._recognizer.decode_stream(self._stream)
        return str(self._recognizer.get_result(self._stream)).strip()

    def unload(self) -> None:
        self._stream = None
        self._recognizer = None
        self._vad = None
        self._vad_pending = np.empty(0, dtype=np.float32)

    def _detect_speech(self, pcm: np.ndarray) -> bool:
        if self._vad is None:
            rms = float(np.sqrt(np.mean(pcm.astype(np.float64) ** 2)))
            return rms >= 0.002
        if self._vad_pending.size:
            data = np.concatenate((self._vad_pending, pcm))
        else:
            data = pcm
        detected = False
        offset = 0
        win = self._vad_window_size
        while offset + win <= data.size:
            self._vad.accept_waveform(data[offset : offset + win])
            # Drain completed VAD segments without marking the closing silence as speech.
            while not self._vad.empty():
                self._vad.pop()
            if self._vad.is_speech_detected():
                detected = True
            offset += win
        self._vad_pending = data[offset:].copy()
        if offset == 0:
            return bool(self._vad.is_speech_detected())
        return detected

    @staticmethod
    def _find_file(directory: Path, names: tuple[str, ...]) -> Path | None:
        for name in names:
            candidate = directory / name
            if candidate.is_file():
                return candidate
        return None
