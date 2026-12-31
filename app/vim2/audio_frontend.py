from __future__ import annotations

import logging
import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from vim2.audio import AudioArtifact

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class PublicPlaceConfig:
    highpass_hz: float = 100.0
    frame_ms: float = 20.0
    loud_gate_enabled: bool = False
    loud_rms_threshold: float = 0.045
    loud_attenuation_gain: float = 0.001
    loud_attack_ms: float = 5.0
    loud_hold_ms: float = 350.0
    loud_release_ms: float = 80.0
    pre_denoise_gain: float = 1.0
    denoise_wet_mix: float = 1.0
    agc_enabled: bool = True
    agc_noise_floor_rms: float = 0.0003
    agc_activate_below_rms: float = 0.015
    agc_target_rms: float = 0.035
    agc_max_gain: float = 15.0
    agc_attack_ms: float = 250.0
    agc_release_ms: float = 30.0
    limiter_ceiling: float = 0.95


@dataclass(frozen=True, slots=True)
class PublicPlaceStats:
    backend: str
    total_frames: int
    loud_gated_frames: int
    loud_gated_ratio: float
    raw_rms_p50: float
    out_rms_p50: float


class _BiquadHighPass:
    """Stateful 2nd-order Butterworth high-pass filter (Direct Form II Transposed)."""

    def __init__(self, cutoff_hz: float, sample_rate: int) -> None:
        w0 = 2.0 * math.pi * cutoff_hz / sample_rate
        cos_w0 = math.cos(w0)
        alpha = math.sin(w0) / math.sqrt(2.0)
        a0 = 1.0 + alpha
        self._b0 = ((1.0 + cos_w0) * 0.5) / a0
        self._b1 = (-(1.0 + cos_w0)) / a0
        self._b2 = ((1.0 + cos_w0) * 0.5) / a0
        self._a1 = (-2.0 * cos_w0) / a0
        self._a2 = (1.0 - alpha) / a0
        self._z1 = 0.0
        self._z2 = 0.0

    def reset(self) -> None:
        self._z1 = 0.0
        self._z2 = 0.0

    def process(self, samples: np.ndarray) -> np.ndarray:
        if samples.size == 0:
            return samples.astype(np.float32, copy=True)
        x = samples.astype(np.float64, copy=False)
        out = np.empty(x.size, dtype=np.float64)
        b0, b1, b2 = self._b0, self._b1, self._b2
        a1, a2 = self._a1, self._a2
        z1, z2 = self._z1, self._z2
        for i in range(x.size):
            xi = float(x[i])
            yi = b0 * xi + z1
            z1 = b1 * xi - a1 * yi + z2
            z2 = b2 * xi - a2 * yi
            out[i] = yi
        self._z1 = z1
        self._z2 = z2
        return out.astype(np.float32)


class PublicPlaceAudioProcessor:
    """Stateful 16kHz streaming audio frontend for Public-Place (Whisper) mode.

    Pipeline order:
      1. 100Hz high-pass filter (removes DC offset & close-mic plosive/rumble)
      2. Loud-voice ceiling gate (measured BEFORE gain/denoising so loud
         interferers are reliably attenuated while soft whispers pass)
      3. Gentle pre-gain + optional sherpa-onnx GTCRN OnlineSpeechDenoiser
         (falls back transparently to pure DSP if model is absent or fails)
      4. Whisper-priority AGC + smooth soft limiter to [-0.95, 0.95]
    """

    def __init__(
        self,
        *,
        sample_rate: int = 16_000,
        config: PublicPlaceConfig | None = None,
        denoiser_model_path: Path | None = None,
        sherpa_module: Any | None = None,
        lazy: bool = False,
    ) -> None:
        self._sample_rate = sample_rate
        self._config = config or PublicPlaceConfig()
        self._denoiser_model_path = denoiser_model_path
        self._sherpa = sherpa_module
        self._hpf = _BiquadHighPass(self._config.highpass_hz, sample_rate)
        self._frame_size = max(1, int(sample_rate * self._config.frame_ms / 1000.0))

        self._denoiser: Any | None = None
        self._backend = "dsp_fallback"
        self._denoiser_pending = np.empty(0, dtype=np.float32)
        self._denoiser_started = False
        if not lazy:
            self._load_denoiser()

        self._gate_gain = 1.0
        self._gate_hold_remaining = 0
        self._agc_gain = 1.0
        self._speech_env_rms = 0.0
        self._adaptive_noise_floor = self._config.agc_noise_floor_rms
        self._adaptive_activate_below = self._config.agc_activate_below_rms
        self._calibrated_externally = False
        self._min_frame_rms: float | None = None
        self._total_frames = 0
        self._loud_gated_frames = 0
        self._raw_rms_samples: list[float] = []
        self._out_rms_samples: list[float] = []

    @property
    def backend_name(self) -> str:
        return self._backend

    @property
    def effective_noise_floor_rms(self) -> float:
        return self._adaptive_noise_floor

    @property
    def effective_activate_below_rms(self) -> float:
        return self._adaptive_activate_below

    def calibrate_microphone(
        self,
        *,
        noise_rms: float,
        speech_rms: float | None = None,
    ) -> None:
        """Adapt AGC thresholds to the measured microphone noise floor & speech level."""
        self._adaptive_noise_floor = max(
            self._config.agc_noise_floor_rms,
            min(0.01, float(noise_rms) * 2.5),
        )
        if speech_rms is not None and speech_rms > 0.0:
            self._adaptive_activate_below = max(
                0.006,
                min(0.025, float(speech_rms) * 0.45),
            )
        self._calibrated_externally = True
        logger.info(
            "Public-place frontend calibrated: noise_floor=%.5f activate_below=%.5f",
            self._adaptive_noise_floor,
            self._adaptive_activate_below,
        )

    def reset_calibration(self) -> None:
        self._adaptive_noise_floor = self._config.agc_noise_floor_rms
        self._adaptive_activate_below = self._config.agc_activate_below_rms
        self._calibrated_externally = False
        self._min_frame_rms = None

    def _load_denoiser(self) -> None:
        path = self._denoiser_model_path
        if path is None or not path.is_file():
            if path is not None:
                logger.info(
                    "GTCRN denoiser model not found at %s; using DSP fallback",
                    path,
                )
            self._denoiser = None
            self._backend = "dsp_fallback"
            return
        try:
            sherpa = self._sherpa
            if sherpa is None:
                import sherpa_onnx

                sherpa = sherpa_onnx
                self._sherpa = sherpa
            cfg = sherpa.OnlineSpeechDenoiserConfig()
            cfg.model.gtcrn.model = str(path)
            cfg.model.num_threads = 1
            cfg.model.provider = "cpu"
            self._denoiser = sherpa.OnlineSpeechDenoiser(cfg)
            self._backend = "gtcrn"
            logger.info("GTCRN online speech denoiser loaded from %s", path)
        except Exception as exc:
            logger.warning(
                "Failed to load GTCRN denoiser at %s; falling back to DSP: %s",
                path,
                exc,
            )
            self._denoiser = None
            self._backend = "dsp_fallback"

    def ensure_loaded(self) -> None:
        if self._denoiser is None and self._denoiser_model_path is not None:
            self._load_denoiser()

    def unload(self) -> None:
        self._denoiser = None
        self._backend = "dsp_fallback"
        self._denoiser_pending = np.empty(0, dtype=np.float32)
        self._denoiser_started = False

    def reset(self) -> None:
        self._hpf.reset()
        self._gate_gain = 1.0
        self._gate_hold_remaining = 0
        self._agc_gain = 1.0
        self._speech_env_rms = 0.0
        if not self._calibrated_externally:
            self._adaptive_noise_floor = self._config.agc_noise_floor_rms
            self._min_frame_rms = None
        self._denoiser_pending = np.empty(0, dtype=np.float32)
        self._denoiser_started = False
        self._total_frames = 0
        self._loud_gated_frames = 0
        self._raw_rms_samples.clear()
        self._out_rms_samples.clear()
        if self._denoiser is not None:
            try:
                self._denoiser.reset()
            except Exception:
                logger.warning("Failed to reset GTCRN denoiser", exc_info=True)

    def process(self, samples: np.ndarray) -> np.ndarray:
        pcm = np.asarray(samples, dtype=np.float32).reshape(-1)
        if pcm.size == 0:
            return np.empty(0, dtype=np.float32)
        pcm = np.nan_to_num(pcm, nan=0.0, posinf=0.0, neginf=0.0).astype(
            np.float32, copy=False
        )

        # Stage 1: DC removal & 100Hz high-pass filter
        hpf = self._hpf.process(pcm)

        # Stage 2: Loud-voice ceiling gate (measured on raw HPF signal BEFORE gain)
        gated, loud_mask = self._apply_loud_voice_gate(hpf)

        # Stage 3: Gentle pre-gain + optional GTCRN online speech denoiser
        denoised = self._apply_denoiser(gated)

        # Stage 4: Whisper-priority AGC + smooth soft limiter
        out = self._apply_whisper_agc(denoised, loud_mask)
        out = self._soft_limit(out)

        self._record_stats(hpf, out)
        return out

    def _apply_loud_voice_gate(
        self, samples: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        n = samples.size
        cfg = self._config
        if not cfg.loud_gate_enabled:
            return samples, np.zeros(n, dtype=bool)

        out = np.empty(n, dtype=np.float32)
        loud_mask = np.zeros(n, dtype=bool)
        frame_size = self._frame_size
        hold_frames = max(0, int(round(cfg.loud_hold_ms / cfg.frame_ms)))
        attack_alpha = self._smoothing_alpha(cfg.loud_attack_ms, cfg.frame_ms)
        release_alpha = self._smoothing_alpha(cfg.loud_release_ms, cfg.frame_ms)

        gain = self._gate_gain
        hold = self._gate_hold_remaining

        for start in range(0, n, frame_size):
            end = min(n, start + frame_size)
            seg = samples[start:end]
            rms = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2)))
            self._total_frames += 1

            if rms > cfg.loud_rms_threshold:
                hold = hold_frames
                is_loud = True
            elif hold > 0:
                hold -= 1
                is_loud = True
            else:
                is_loud = False

            if is_loud:
                self._loud_gated_frames += 1
                loud_mask[start:end] = True
                target_gain = cfg.loud_attenuation_gain
                alpha = attack_alpha
            else:
                target_gain = 1.0
                alpha = release_alpha

            next_gain = gain + alpha * (target_gain - gain)
            # Linearly interpolate gain across the frame to avoid step clicks.
            ramp = np.linspace(gain, next_gain, end - start, dtype=np.float32)
            out[start:end] = seg * ramp
            gain = next_gain

        self._gate_gain = gain
        self._gate_hold_remaining = hold
        return out, loud_mask

    def _apply_denoiser(self, samples: np.ndarray) -> np.ndarray:
        if self._denoiser is None:
            return samples
        cfg = self._config
        n = samples.size
        pre = (
            samples
            if abs(cfg.pre_denoise_gain - 1.0) < 1e-6
            else np.clip(samples * cfg.pre_denoise_gain, -0.95, 0.95).astype(
                np.float32
            )
        )
        try:
            res = self._denoiser.run(pre, self._sample_rate)
            wet_chunk = np.asarray(res.samples, dtype=np.float32).reshape(-1)
        except Exception as exc:
            logger.warning(
                "GTCRN denoiser failed at runtime; switching to DSP fallback: %s",
                exc,
            )
            self._denoiser = None
            self._backend = "dsp_fallback"
            self._denoiser_pending = np.empty(0, dtype=np.float32)
            self._denoiser_started = False
            return samples

        # OnlineSpeechDenoiser buffers an initial STFT lookahead (e.g. 256 samples)
        # on the first chunk; left-pad startup latency with zeros instead of mixing
        # delayed wet output with undelayed dry input (which causes comb-filter echo).
        if not self._denoiser_started:
            self._denoiser_started = True
            if wet_chunk.size < n:
                wet_chunk = np.concatenate(
                    (np.zeros(n - wet_chunk.size, dtype=np.float32), wet_chunk)
                )

        if self._denoiser_pending.size:
            combined = np.concatenate((self._denoiser_pending, wet_chunk))
        else:
            combined = wet_chunk

        if combined.size >= n:
            wet = combined[:n]
            self._denoiser_pending = combined[n:].copy()
        else:
            wet = np.concatenate(
                (combined, np.zeros(n - combined.size, dtype=np.float32))
            )
            self._denoiser_pending = np.empty(0, dtype=np.float32)

        wet = np.nan_to_num(wet, nan=0.0, posinf=0.0, neginf=0.0).astype(
            np.float32, copy=False
        )
        inv_pre = 1.0 / max(cfg.pre_denoise_gain, 1e-6)
        if cfg.denoise_wet_mix >= 0.999:
            return (wet * inv_pre).astype(np.float32)
        mixed = (
            cfg.denoise_wet_mix * wet + (1.0 - cfg.denoise_wet_mix) * pre
        ) * inv_pre
        return mixed.astype(np.float32)

    def _apply_whisper_agc(
        self, samples: np.ndarray, loud_mask: np.ndarray
    ) -> np.ndarray:
        cfg = self._config
        if not cfg.agc_enabled:
            return samples

        n = samples.size
        out = np.empty(n, dtype=np.float32)
        frame_size = self._frame_size
        attack_alpha = self._smoothing_alpha(cfg.agc_attack_ms, cfg.frame_ms)
        release_alpha = self._smoothing_alpha(cfg.agc_release_ms, cfg.frame_ms)
        env_attack = self._smoothing_alpha(80.0, cfg.frame_ms)
        env_release = self._smoothing_alpha(800.0, cfg.frame_ms)
        gain = self._agc_gain
        env = self._speech_env_rms

        for start in range(0, n, frame_size):
            end = min(n, start + frame_size)
            seg = samples[start:end]
            rms = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2)))
            is_loud = bool(np.any(loud_mask[start:end]))

            if not is_loud:
                env_alpha = env_attack if rms > env else env_release
                env = env + env_alpha * (rms - env)
                if not self._calibrated_externally and 1e-6 < rms < 0.003:
                    if self._min_frame_rms is None or rms < self._min_frame_rms:
                        self._min_frame_rms = rms
                    else:
                        self._min_frame_rms = 0.995 * self._min_frame_rms + 0.005 * rms
                    self._adaptive_noise_floor = max(
                        cfg.agc_noise_floor_rms,
                        min(0.002, self._min_frame_rms * 2.0),
                    )

            # Only lift genuinely quiet whisper utterances; keep normal/close-mic
            # speech flat at 1.0x to avoid pumping syllable valleys.
            # Use max(env, rms) for the upper-bound check so sudden normal speech
            # after a quiet pause is not boosted by a stale low envelope.
            effective_level = max(env, rms)
            if (
                is_loud
                or env < self._adaptive_noise_floor
                or effective_level >= self._adaptive_activate_below
            ):
                target_gain = 1.0
            else:
                desired = cfg.agc_target_rms / max(effective_level, 1e-6)
                target_gain = min(cfg.agc_max_gain, max(1.0, desired))

            alpha = attack_alpha if target_gain > gain else release_alpha
            next_gain = gain + alpha * (target_gain - gain)
            # Instantaneous overshoot guard prevents residual high AGC gain
            # from clipping normal speech bursts into the soft limiter.
            start_gain = gain
            if rms > 1e-6 and (next_gain > 1.0 or start_gain > 1.0):
                max_safe_gain = max(1.0, (cfg.agc_target_rms * 1.6) / rms)
                if next_gain > max_safe_gain:
                    next_gain = max_safe_gain
                if start_gain > max_safe_gain:
                    start_gain = max_safe_gain
            ramp = np.linspace(start_gain, next_gain, end - start, dtype=np.float32)
            out[start:end] = seg * ramp
            gain = next_gain

        self._agc_gain = gain
        self._speech_env_rms = env
        return out

    def _soft_limit(self, samples: np.ndarray) -> np.ndarray:
        ceiling = self._config.limiter_ceiling
        cleaned = np.nan_to_num(
            samples, nan=0.0, posinf=ceiling, neginf=-ceiling
        ).astype(np.float32, copy=False)
        limited = ceiling * np.tanh(cleaned / ceiling)
        return np.clip(limited, -ceiling, ceiling).astype(np.float32)

    def _record_stats(self, raw: np.ndarray, out: np.ndarray) -> None:
        frame_size = self._frame_size
        for start in range(0, raw.size, frame_size):
            end = min(raw.size, start + frame_size)
            r_seg = raw[start:end]
            o_seg = out[start:end]
            self._raw_rms_samples.append(
                float(np.sqrt(np.mean(r_seg.astype(np.float64) ** 2)))
            )
            self._out_rms_samples.append(
                float(np.sqrt(np.mean(o_seg.astype(np.float64) ** 2)))
            )

    def summary(self) -> PublicPlaceStats:
        ratio = (
            self._loud_gated_frames / self._total_frames
            if self._total_frames > 0
            else 0.0
        )
        raw_p50 = (
            float(np.median(self._raw_rms_samples))
            if self._raw_rms_samples
            else 0.0
        )
        out_p50 = (
            float(np.median(self._out_rms_samples))
            if self._out_rms_samples
            else 0.0
        )
        return PublicPlaceStats(
            backend=self._backend,
            total_frames=self._total_frames,
            loud_gated_frames=self._loud_gated_frames,
            loud_gated_ratio=ratio,
            raw_rms_p50=raw_p50,
            out_rms_p50=out_p50,
        )

    @staticmethod
    def _smoothing_alpha(time_ms: float, frame_ms: float) -> float:
        if time_ms <= 0.0:
            return 1.0
        return 1.0 - math.exp(-frame_ms / time_ms)


class ProcessedAudioBuffer:
    """Thread-safe 1:1 frame-aligned chunked buffer for processed PCM."""

    def __init__(self, *, sample_rate: int = 16_000) -> None:
        self._sample_rate = sample_rate
        self._lock = threading.Lock()
        self._chunks: list[np.ndarray] = []
        self._base_frame = 0
        self._captured_frames = 0

    @property
    def base_frame(self) -> int:
        with self._lock:
            return self._base_frame

    @property
    def captured_frames(self) -> int:
        with self._lock:
            return self._captured_frames

    def reset(self) -> None:
        with self._lock:
            self._chunks.clear()
            self._base_frame = 0
            self._captured_frames = 0

    def append(self, samples: np.ndarray) -> int:
        chunk = np.asarray(samples, dtype=np.float32).reshape(-1).copy()
        if chunk.size == 0:
            with self._lock:
                return self._captured_frames
        with self._lock:
            self._chunks.append(chunk)
            self._captured_frames += chunk.size
            return self._captured_frames

    def release_before(self, frame_index: int) -> int:
        if frame_index < 0:
            raise ValueError("frame_index must be non-negative")
        with self._lock:
            if frame_index <= self._base_frame:
                return self._base_frame
            dropped = 0
            cursor = self._base_frame
            for chunk in self._chunks:
                chunk_end = cursor + chunk.size
                if chunk_end <= frame_index:
                    dropped += 1
                    cursor = chunk_end
                else:
                    break
            if dropped:
                del self._chunks[:dropped]
                self._base_frame = cursor
            return self._base_frame

    def read_range(self, start_frame: int, end_frame: int) -> AudioArtifact:
        if start_frame < 0 or end_frame < start_frame:
            raise ValueError("Invalid frame range")
        with self._lock:
            if start_frame < self._base_frame:
                raise ValueError(
                    f"Requested frame {start_frame} was already released "
                    f"(base_frame={self._base_frame})"
                )
            if end_frame > self._captured_frames:
                raise ValueError(
                    f"Requested end_frame {end_frame} exceeds captured_frames "
                    f"({self._captured_frames})"
                )
            if start_frame == end_frame:
                return AudioArtifact(
                    np.empty(0, dtype=np.float32),
                    self._sample_rate,
                    start_frame=start_frame,
                )
            selected: list[np.ndarray] = []
            cursor = self._base_frame
            first_offset = 0
            for chunk in self._chunks:
                chunk_end = cursor + chunk.size
                if chunk_end <= start_frame:
                    cursor = chunk_end
                    continue
                if cursor >= end_frame:
                    break
                if not selected:
                    first_offset = start_frame - cursor
                selected.append(chunk)
                cursor = chunk_end
        joined = np.concatenate(selected, axis=0) if selected else np.empty(0, dtype=np.float32)
        needed = end_frame - start_frame
        sliced = joined[first_offset : first_offset + needed]
        return AudioArtifact(
            sliced,
            self._sample_rate,
            start_frame=start_frame,
        )

    def snapshot_all(self) -> AudioArtifact:
        with self._lock:
            base = self._base_frame
            chunks = list(self._chunks)
        joined = np.concatenate(chunks, axis=0) if chunks else np.empty(0, dtype=np.float32)
        return AudioArtifact(joined, self._sample_rate, start_frame=base)
