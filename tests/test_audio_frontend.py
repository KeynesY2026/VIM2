from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from vim2.audio_frontend import (
    ProcessedAudioBuffer,
    PublicPlaceAudioProcessor,
    PublicPlaceConfig,
)


def _sine(
    freq_hz: float, amp: float, duration_s: float, sr: int = 16_000
) -> np.ndarray:
    t = np.arange(int(sr * duration_s), dtype=np.float32) / sr
    return (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x.astype(np.float64) ** 2))) if x.size else 0.0


def test_processor_preserves_exact_frame_count_and_finite_bounds() -> None:
    proc = PublicPlaceAudioProcessor(denoiser_model_path=None)
    raw = np.array([0.0, np.nan, np.inf, -np.inf, 0.01, -0.01], dtype=np.float32)
    out = proc.process(raw)
    assert out.shape == raw.shape
    assert out.dtype == np.float32
    assert np.all(np.isfinite(out))
    assert float(np.max(np.abs(out))) <= 0.95


def test_highpass_removes_dc_and_low_frequency_rumble() -> None:
    proc = PublicPlaceAudioProcessor(
        denoiser_model_path=None,
        config=PublicPlaceConfig(agc_enabled=False, loud_gate_enabled=False),
    )
    rumble = _sine(30.0, 0.02, 0.5) + 0.05
    out = proc.process(rumble)
    assert _rms(out[1600:]) < _rms(rumble[1600:]) * 0.2


def test_loud_voice_gate_suppresses_loud_burst_but_keeps_whisper() -> None:
    proc = PublicPlaceAudioProcessor(
        denoiser_model_path=None,
        config=PublicPlaceConfig(
            loud_gate_enabled=True, loud_rms_threshold=0.045
        ),
    )
    whisper = _sine(400.0, 0.012, 0.5)  # RMS ~0.0085 (whisper band)
    loud = _sine(400.0, 0.25, 0.5)  # RMS ~0.177 (loud interferer)
    out_whisper = proc.process(whisper)
    out_loud = proc.process(loud)

    assert _rms(out_whisper[1600:]) > 0.02
    assert _rms(out_loud[1600:]) < 0.01
    stats = proc.summary()
    assert stats.loud_gated_frames > 0
    assert stats.backend == "dsp_fallback"


def test_high_gain_close_mic_speech_is_not_muted_or_pumped() -> None:
    proc = PublicPlaceAudioProcessor(denoiser_model_path=None)
    close_mic = _sine(400.0, 0.12, 0.5)  # RMS ~0.085 (e.g. Wireless Mic Rx)
    out = proc.process(close_mic)
    # Normal/close-mic speech must remain near 1.0x gain without self-muting
    assert _rms(out[1600:]) > _rms(close_mic[1600:]) * 0.8
    assert proc.summary().loud_gated_frames == 0


def test_gtcrn_startup_delay_left_pads_zeros_without_comb_echo(
    tmp_path: Path,
) -> None:
    model_file = tmp_path / "gtcrn_simple.onnx"
    model_file.write_bytes(b"fake-onnx")

    class _FakeConfig:
        def __init__(self) -> None:
            self.model = SimpleNamespace(
                gtcrn=SimpleNamespace(model=""),
                num_threads=1,
                provider="cpu",
            )

    class _DelayedDenoiser:
        frame_shift_in_samples = 256
        sample_rate = 16_000

        def __init__(self) -> None:
            self._first = True

        def run(self, samples, sr):
            arr = np.asarray(samples, dtype=np.float32)
            if self._first:
                self._first = False
                # Simulate 256-sample STFT startup lookahead
                return SimpleNamespace(samples=arr[:-256] * 0.5, sample_rate=sr)
            return SimpleNamespace(samples=arr * 0.5, sample_rate=sr)

        def reset(self) -> None:
            self._first = True

    fake_sherpa = SimpleNamespace(
        OnlineSpeechDenoiserConfig=_FakeConfig,
        OnlineSpeechDenoiser=lambda cfg: _DelayedDenoiser(),
    )
    proc = PublicPlaceAudioProcessor(
        denoiser_model_path=model_file,
        sherpa_module=fake_sherpa,
        config=PublicPlaceConfig(agc_enabled=False),
    )
    chunk0 = proc.process(np.ones(1024, dtype=np.float32) * 0.1)
    assert chunk0.shape == (1024,)
    # Leading 256 samples must be zero-padded startup latency, not dry tail mix
    assert float(np.max(np.abs(chunk0[:256]))) == 0.0


def test_whisper_agc_boosts_soft_speech_without_boosting_silence() -> None:
    proc = PublicPlaceAudioProcessor(denoiser_model_path=None)
    silence = np.full(8_000, 0.0001, dtype=np.float32) * np.cos(
        np.arange(8_000, dtype=np.float32)
    )
    whisper = _sine(500.0, 0.008, 0.5)  # RMS ~0.0056

    out_silence = proc.process(silence)
    proc.reset()
    out_whisper = proc.process(whisper)

    assert _rms(out_silence) < 0.002
    assert _rms(out_whisper[1600:]) > _rms(whisper[1600:]) * 3.0


def test_streaming_chunks_stay_continuous_and_match_frame_count() -> None:
    proc = PublicPlaceAudioProcessor(denoiser_model_path=None)
    signal = _sine(440.0, 0.015, 0.4)
    chunks = [signal[i : i + 1024] for i in range(0, len(signal), 1024)]
    out = np.concatenate([proc.process(c) for c in chunks])
    assert out.shape == signal.shape
    assert np.all(np.isfinite(out))


def test_gtcrn_denoiser_loads_when_model_exists_and_falls_back_on_error(
    tmp_path: Path,
) -> None:
    model_file = tmp_path / "gtcrn_simple.onnx"
    model_file.write_bytes(b"fake-onnx")

    calls: list[int] = []

    class _FakeConfig:
        def __init__(self) -> None:
            self.model = SimpleNamespace(
                gtcrn=SimpleNamespace(model=""),
                num_threads=1,
                provider="cpu",
            )

    class _FakeDenoiser:
        frame_shift_in_samples = 256
        sample_rate = 16_000

        def run(self, samples, sr):
            calls.append(len(samples))
            arr = np.asarray(samples, dtype=np.float32) * 0.5
            return SimpleNamespace(samples=arr, sample_rate=sr)

        def flush(self):
            return SimpleNamespace(
                samples=np.empty(0, dtype=np.float32), sample_rate=16_000
            )

        def reset(self):
            pass

    fake_sherpa = SimpleNamespace(
        OnlineSpeechDenoiserConfig=_FakeConfig,
        OnlineSpeechDenoiser=lambda cfg: _FakeDenoiser(),
    )

    proc = PublicPlaceAudioProcessor(
        denoiser_model_path=model_file,
        sherpa_module=fake_sherpa,
    )
    assert proc.backend_name == "gtcrn"
    out = proc.process(_sine(400.0, 0.012, 0.1))
    assert len(out) == 1600
    assert calls

    class _BrokenDenoiser(_FakeDenoiser):
        def run(self, samples, sr):
            raise RuntimeError("ort crash")

    broken_sherpa = SimpleNamespace(
        OnlineSpeechDenoiserConfig=_FakeConfig,
        OnlineSpeechDenoiser=lambda cfg: _BrokenDenoiser(),
    )
    proc_broken = PublicPlaceAudioProcessor(
        denoiser_model_path=model_file,
        sherpa_module=broken_sherpa,
    )
    out2 = proc_broken.process(_sine(400.0, 0.012, 0.1))
    assert len(out2) == 1600
    assert proc_broken.backend_name == "dsp_fallback"


def test_processed_audio_buffer_append_read_range_and_release_before() -> None:
    buf = ProcessedAudioBuffer(sample_rate=16_000)
    a = np.arange(100, dtype=np.float32)
    b = np.arange(100, 250, dtype=np.float32)
    buf.append(a)
    buf.append(b)
    assert buf.captured_frames == 250
    assert buf.base_frame == 0

    art = buf.read_range(50, 180)
    assert art.start_frame == 50
    assert art.frame_count == 130
    assert np.array_equal(art.samples, np.arange(50, 180, dtype=np.float32))

    new_base = buf.release_before(120)
    assert new_base == 100
    with pytest.raises(ValueError):
        buf.read_range(50, 120)
    art2 = buf.read_range(100, 250)
    assert np.array_equal(art2.samples, b)

    buf.reset()
    assert buf.captured_frames == 0
    assert buf.base_frame == 0


def test_processor_calibrate_microphone_adapts_noise_floor_and_activate_threshold() -> None:
    proc = PublicPlaceAudioProcessor(denoiser_model_path=None)
    proc.calibrate_microphone(noise_rms=0.002, speech_rms=0.08)
    assert proc.effective_noise_floor_rms == pytest.approx(0.005)
    assert proc.effective_activate_below_rms == pytest.approx(0.025)

    proc.reset_calibration()
    assert proc.effective_noise_floor_rms == pytest.approx(0.0003)
    assert proc.effective_activate_below_rms == pytest.approx(0.015)


def test_whisper_agc_does_not_overshoot_normal_speech_after_quiet_pause() -> None:
    proc = PublicPlaceAudioProcessor(denoiser_model_path=None)
    quiet_lead = _sine(400.0, 0.004, 0.6)  # RMS ~0.0028 -> ramps AGC gain up
    normal_speech = _sine(400.0, 0.10, 0.6)  # RMS ~0.0707 -> normal speech burst
    signal = np.concatenate([quiet_lead, normal_speech])

    out = proc.process(signal)
    burst_out = out[quiet_lead.size :]
    # Must drop gain rapidly without clipping normal speech near the 0.95 limiter
    assert float(np.max(np.abs(burst_out))) < 0.25
    assert _rms(burst_out[1600:]) < _rms(normal_speech[1600:]) * 1.25


