# VIM2 公共场所模式（Whisper Mode）Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a zero-config, tray-toggleable "公共场所模式（轻声优先）" (Public-Place Whisper Mode) audio frontend that suppresses background noise and loud interfering voices while boosting whispered/soft speech across both CPU (Qwen3-ASR) and GPU (Fun-ASR-Nano) two-pass pipelines.

**Architecture:** Keep `AudioRecorder` PortAudio callbacks lock-minimal and copy-only. Insert a stateful 4-stage `PublicPlaceAudioProcessor` (100Hz HPF → Loud-Voice Ceiling Gate → Pre-gain + optional `sherpa-onnx` GTCRN `OnlineSpeechDenoiser` with DSP fallback → Whisper AGC + soft limiter) at `VoiceSession`'s Pass-1 ingestion boundary, feeding a 1:1 frame-aligned thread-safe `ProcessedAudioBuffer` shared by Pass-1 (Silero VAD at threshold 0.15 + Zipformer) and Pass-2 (CPU/GPU workers + retries). When disabled, audio bypasses the frontend completely with zero regression.

**Tech Stack:** Python 3.10–3.13, NumPy, `sherpa-onnx==1.13.8` (`OnlineSpeechDenoiser`, Silero VAD), PySide6, pytest.

**Spec:** `docs/superpowers/specs/2026-12-30-public-place-whisper-mode-design.md`

## Global Constraints

- Works identically in both CPU (`ModelId.CPU`) and GPU (`ModelId.GPU`) two-pass modes.
- Zero new Python package dependencies (reuse `numpy` and `sherpa-onnx==1.13.8`).
- Optional model file `.models/gtcrn_simple.onnx` (~523 KB) must NEVER block startup or recording when absent; must fall back cleanly to DSP-only processing.
- Normal mode (`public_place_mode=False`) must bypass the preprocessor completely (zero regression in quiet environments).
- Strict 1:1 frame alignment (`len(output) == len(input)`) between raw capture and processed audio so `SegmentSpan` frame coordinates, `read_range`, and `release_before` remain consistent.
- Never run ONNX inference inside PortAudio's `_on_audio` callback.
- Tray UI labels: menu action `公共场所模式（轻声优先）`, overlay recording status `轻声录音` (normal mode remains `正在录音`), tray tooltip suffix `（公共场所模式）`.

---

### Task 1: Settings Persistence & Optional Denoiser Model Path

**Files:**
- Modify: `app/vim2/config.py:39-225`
- Modify: `app/vim2/paths.py:15-40`
- Modify: `INSTALLATION.md`
- Test: `tests/test_config.py`, `tests/test_paths.py`

**Interfaces:**
- Consumes: existing `Settings`, `SettingsRepository._update_settings`, `AppPaths`
- Produces:
  - `Settings.public_place_mode: bool = False`
  - `SettingsRepository.save_public_place_mode(self, enabled: bool) -> None`
  - `AppPaths.denoiser_model_path -> Path` (`.models/gtcrn_simple.onnx`)

- [ ] **Step 1: Write failing tests in `tests/test_config.py` and `tests/test_paths.py`**

Append to `tests/test_config.py`:
```python
def test_public_place_mode_defaults_false_and_persists(tmp_path: Path) -> None:
    repo = SettingsRepository(tmp_path)
    assert repo.load().public_place_mode is False

    repo.save_public_place_mode(True)
    assert repo.load().public_place_mode is True

    repo.save_public_place_mode(False)
    assert repo.load().public_place_mode is False


def test_public_place_mode_rejects_non_bool(tmp_path: Path) -> None:
    (tmp_path / "settings.json").write_text(
        '{"public_place_mode": "yes"}\n', encoding="utf-8"
    )
    repo = SettingsRepository(tmp_path)
    with pytest.raises(ValueError, match="public_place_mode"):
        repo.load()
```

Append to `tests/test_paths.py`:
```python
def test_denoiser_model_path_points_to_gtcrn_in_models_dir(tmp_path: Path) -> None:
    paths = AppPaths.from_root(tmp_path)
    assert paths.denoiser_model_path == tmp_path.resolve() / ".models" / "gtcrn_simple.onnx"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_config.py tests/test_paths.py -k "public_place_mode or denoiser_model_path" -v`
Expected: FAIL (`AttributeError: 'Settings' object has no attribute 'public_place_mode'`, `AttributeError: 'AppPaths' object has no attribute 'denoiser_model_path'`).

- [ ] **Step 3: Implement config and path additions**

In `app/vim2/config.py`:
1. Add `public_place_mode: bool = False` to `Settings`.
2. In `SettingsRepository.load()`, parse and validate:
```python
        public_place_mode = values.get("public_place_mode", False)
        if not isinstance(public_place_mode, bool):
            raise ValueError("public_place_mode must be a boolean")
```
and pass `public_place_mode=public_place_mode` to `Settings(...)`.
3. Add method to `SettingsRepository`:
```python
    def save_public_place_mode(self, enabled: bool) -> None:
        self._update_settings({"public_place_mode": bool(enabled)})
```

In `app/vim2/paths.py`, add property to `AppPaths`:
```python
    @property
    def denoiser_model_path(self) -> Path:
        return self.models_dir / "gtcrn_simple.onnx"
```

In `INSTALLATION.md`, add a brief note under the models section documenting `.models/gtcrn_simple.onnx` as an optional ~523 KB `sherpa-onnx` GTCRN denoiser model used by Public-Place Mode (with automatic DSP fallback when absent).

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_config.py tests/test_paths.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add app/vim2/config.py app/vim2/paths.py INSTALLATION.md tests/test_config.py tests/test_paths.py
git commit -m "feat(config,paths): add public_place_mode setting and denoiser model path

Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>"
```

---

### Task 2: Core Audio Frontend (`app/vim2/audio_frontend.py`)

**Files:**
- Create: `app/vim2/audio_frontend.py`
- Test: `tests/test_audio_frontend.py`

**Interfaces:**
- Consumes: `numpy`, optional `sherpa_onnx` (`OnlineSpeechDenoiser`, `OnlineSpeechDenoiserConfig`, `OfflineSpeechDenoiserModelConfig`, `OfflineSpeechDenoiserGtcrnModelConfig`), `vim2.audio.AudioArtifact`
- Produces:
  - `PublicPlaceConfig` (frozen dataclass with all 4-stage defaults)
  - `PublicPlaceStats` (frozen dataclass: `backend`, `total_frames`, `loud_gated_frames`, `loud_gated_ratio`, `raw_rms_p50`, `out_rms_p50`)
  - `PublicPlaceAudioProcessor(sample_rate=16_000, config=None, denoiser_model_path=None, sherpa_module=None)`
    - `.backend_name -> str` (`"gtcrn"` or `"dsp_fallback"`)
    - `.process(samples: np.ndarray) -> np.ndarray` (strict 1:1 length, float32, finite, clamped to `[-0.95, 0.95]`)
    - `.reset() -> None`
    - `.summary() -> PublicPlaceStats`
  - `ProcessedAudioBuffer(sample_rate=16_000)`
    - `.base_frame -> int`, `.captured_frames -> int`
    - `.append(samples: np.ndarray) -> int`
    - `.read_range(start_frame: int, end_frame: int) -> AudioArtifact`
    - `.release_before(frame_index: int) -> int`
    - `.reset() -> None`

- [ ] **Step 1: Write failing unit tests in `tests/test_audio_frontend.py`**

Create `tests/test_audio_frontend.py`:
```python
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


def _sine(freq_hz: float, amp: float, duration_s: float, sr: int = 16_000) -> np.ndarray:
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
    # Ignore initial transient (first 100ms)
    assert _rms(out[1600:]) < _rms(rumble[1600:]) * 0.2


def test_loud_voice_gate_suppresses_loud_burst_but_keeps_whisper() -> None:
    proc = PublicPlaceAudioProcessor(
        denoiser_model_path=None,
        config=PublicPlaceConfig(loud_rms_threshold=0.045),
    )
    whisper = _sine(400.0, 0.012, 0.5)   # RMS ~0.0085 (whisper band)
    loud = _sine(400.0, 0.25, 0.5)       # RMS ~0.177 (loud interferer)
    out_whisper = proc.process(whisper)
    out_loud = proc.process(loud)

    assert _rms(out_whisper[1600:]) > 0.03
    assert _rms(out_loud[1600:]) < 0.01
    stats = proc.summary()
    assert stats.loud_gated_frames > 0
    assert stats.backend == "dsp_fallback"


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

    class _FakeDenoiser:
        frame_shift_in_samples = 256
        sample_rate = 16_000

        def run(self, samples, sr):
            calls.append(len(samples))
            arr = np.asarray(samples, dtype=np.float32) * 0.5
            return SimpleNamespace(samples=arr, sample_rate=sr)

        def flush(self):
            return SimpleNamespace(samples=np.empty(0, dtype=np.float32), sample_rate=16_000)

        def reset(self):
            pass

    fake_sherpa = SimpleNamespace(
        OfflineSpeechDenoiserGtcrnModelConfig=lambda model: SimpleNamespace(model=model),
        OfflineSpeechDenoiserModelConfig=lambda gtcrn, num_threads, provider: SimpleNamespace(
            gtcrn=gtcrn, num_threads=num_threads, provider=provider
        ),
        OnlineSpeechDenoiserConfig=lambda model: SimpleNamespace(model=model),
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

    # Fallback when denoiser raises during runtime
    class _BrokenDenoiser(_FakeDenoiser):
        def run(self, samples, sr):
            raise RuntimeError("ort crash")

    broken_sherpa = SimpleNamespace(
        OfflineSpeechDenoiserGtcrnModelConfig=fake_sherpa.OfflineSpeechDenoiserGtcrnModelConfig,
        OfflineSpeechDenoiserModelConfig=fake_sherpa.OfflineSpeechDenoiserModelConfig,
        OnlineSpeechDenoiserConfig=fake_sherpa.OnlineSpeechDenoiserConfig,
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_audio_frontend.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'vim2.audio_frontend'`).

- [ ] **Step 3: Implement `app/vim2/audio_frontend.py`**

Create `app/vim2/audio_frontend.py` implementing:
- `PublicPlaceConfig` (frozen dataclass):
  - `highpass_hz: float = 100.0`
  - `frame_ms: float = 20.0`
  - `loud_gate_enabled: bool = True`
  - `loud_rms_threshold: float = 0.045`
  - `loud_attenuation_gain: float = 0.015`
  - `loud_attack_ms: float = 5.0`
  - `loud_hold_ms: float = 120.0`
  - `loud_release_ms: float = 80.0`
  - `pre_denoise_gain: float = 2.5`
  - `denoise_wet_mix: float = 0.85`
  - `agc_enabled: bool = True`
  - `agc_noise_floor_rms: float = 0.0012`
  - `agc_target_rms: float = 0.06`
  - `agc_max_gain: float = 8.0`
  - `agc_attack_ms: float = 30.0`
  - `agc_release_ms: float = 200.0`
  - `limiter_ceiling: float = 0.95`
- `PublicPlaceStats` (frozen dataclass): `backend`, `total_frames`, `loud_gated_frames`, `loud_gated_ratio`, `raw_rms_p50`, `out_rms_p50`.
- `_BiquadHighPass` (2nd-order Butterworth HPF, Direct Form II Transposed, `process(x)` + `reset()`).
- `PublicPlaceAudioProcessor`:
  - Loads `OnlineSpeechDenoiser` from `denoiser_model_path` when file exists; sets `_backend = "gtcrn"` or `"dsp_fallback"`.
  - Runs stages 1 → 2 → 3 → 4 cleanly on arbitrary-length chunks while preserving exact 1:1 sample length (`len(out) == len(in)`).
  - For Stage 3 (`OnlineSpeechDenoiser`), handles any sample-count difference returned by `run()` by maintaining a tiny residual queue/padding so output length always matches input length 1:1, and catches runtime exceptions to permanently fall back to `"dsp_fallback"` with a warning.
  - Tracks per-frame RMS lists (capped/sampled or lightweight list per 20ms frame) for `summary()`.
  - `reset()` resets HPF state, gate envelope/hold counter, AGC gain state, GTCRN `reset()` (if loaded), and stats.
- `ProcessedAudioBuffer`: thread-safe (`threading.Lock`) chunked buffer mirroring `AudioRecorder.read_range` / `release_before` / `base_frame` / `captured_frames`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_audio_frontend.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add app/vim2/audio_frontend.py tests/test_audio_frontend.py
git commit -m "feat(audio): add PublicPlaceAudioProcessor and ProcessedAudioBuffer

Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>"
```

---

### Task 3: Pass-1 VAD Threshold Switching (`app/vim2/streaming_preview.py`)

**Files:**
- Modify: `app/vim2/streaming_preview.py:19-125`
- Test: `tests/test_two_pass.py`

**Interfaces:**
- Consumes: existing `StreamingPreviewEngine`
- Produces:
  - `NORMAL_VAD_THRESHOLD = 0.25`
  - `PUBLIC_PLACE_VAD_THRESHOLD = 0.15`
  - `StreamingPreviewEngine.set_public_place_mode(self, enabled: bool) -> None`
  - `StreamingPreviewEngine.vad_threshold -> float`

- [ ] **Step 1: Write failing test in `tests/test_two_pass.py`**

Append to `tests/test_two_pass.py`:
```python
def test_streaming_preview_engine_switches_vad_threshold_for_public_place_mode(
    tmp_path: Path,
) -> None:
    from types import SimpleNamespace
    from vim2.streaming_preview import (
        NORMAL_VAD_THRESHOLD,
        PUBLIC_PLACE_VAD_THRESHOLD,
        StreamingPreviewEngine,
    )

    vad_file = tmp_path / "silero_vad.onnx"
    vad_file.write_bytes(b"fake")
    created_thresholds: list[float] = []

    class _FakeVadConfig:
        def __init__(self) -> None:
            self.silero_vad = SimpleNamespace(
                model="",
                threshold=0.0,
                min_silence_duration=0.0,
                min_speech_duration=0.0,
                window_size=0,
                max_speech_duration=0.0,
            )
            self.sample_rate = 16_000
            self.num_threads = 1
            self.provider = "cpu"

    class _FakeVad:
        def reset(self) -> None:
            pass

    def _create_vad(cfg, buffer_size_in_seconds=60):
        created_thresholds.append(cfg.silero_vad.threshold)
        return _FakeVad()

    fake_sherpa = SimpleNamespace(
        VadModelConfig=_FakeVadConfig,
        VoiceActivityDetector=_create_vad,
    )
    engine = StreamingPreviewEngine(
        preview_model_dir=None,
        vad_model_path=vad_file,
        sherpa_module=fake_sherpa,
    )
    engine.load()
    assert engine.vad_threshold == NORMAL_VAD_THRESHOLD
    assert created_thresholds == [NORMAL_VAD_THRESHOLD]

    engine.set_public_place_mode(True)
    assert engine.vad_threshold == PUBLIC_PLACE_VAD_THRESHOLD
    assert created_thresholds == [NORMAL_VAD_THRESHOLD, PUBLIC_PLACE_VAD_THRESHOLD]

    # Idempotent call should not rebuild VAD
    engine.set_public_place_mode(True)
    assert len(created_thresholds) == 2

    engine.set_public_place_mode(False)
    assert engine.vad_threshold == NORMAL_VAD_THRESHOLD
    assert created_thresholds[-1] == NORMAL_VAD_THRESHOLD
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_two_pass.py -k "switches_vad_threshold" -v`
Expected: FAIL (`ImportError` / `AttributeError`).

- [ ] **Step 3: Implement `set_public_place_mode` in `app/vim2/streaming_preview.py`**

In `app/vim2/streaming_preview.py`:
- Define module constants `NORMAL_VAD_THRESHOLD = 0.25` and `PUBLIC_PLACE_VAD_THRESHOLD = 0.15`.
- Track `self._vad_threshold = NORMAL_VAD_THRESHOLD`.
- Extract `_create_vad(self, threshold: float) -> Any | None` used by both `load()` and `set_public_place_mode(enabled: bool)`.
- Implement `vad_threshold` property and `set_public_place_mode(self, enabled: bool) -> None` (rebuilds `self._vad` only when threshold changes and `self._sherpa` + `self._vad_model_path` are loaded).

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_two_pass.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add app/vim2/streaming_preview.py tests/test_two_pass.py
git commit -m "feat(vad): adapt Silero VAD threshold for public-place mode

Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>"
```

---

### Task 4: Wire Audio Frontend into `VoiceSession` (`app/vim2/session.py`)

**Files:**
- Modify: `app/vim2/session.py:85-160`, `app/vim2/session.py:670-1080`
- Test: `tests/test_session.py`

**Interfaces:**
- Consumes: `PublicPlaceAudioProcessor`, `ProcessedAudioBuffer`, `StreamingPreviewEngine.set_public_place_mode`
- Produces:
  - `VoiceSession(..., public_place_mode: bool = False, audio_processor: PublicPlaceAudioProcessor | None = None)`
  - `VoiceSession.public_place_mode -> bool`
  - `VoiceSession.set_public_place_mode(self, enabled: bool) -> None`

- [ ] **Step 1: Write failing tests in `tests/test_session.py`**

Append to `tests/test_session.py`:
```python
def test_voice_session_public_place_mode_processes_audio_for_pass1_and_pass2() -> None:
    import numpy as np
    from vim2.audio import AudioArtifact
    from vim2.audio_frontend import PublicPlaceAudioProcessor
    from vim2.models import ModelId
    from vim2.session import VoiceSession
    from vim2.state import StateMachine

    class _RecordingSpyProcessor(PublicPlaceAudioProcessor):
        def __init__(self) -> None:
            super().__init__(denoiser_model_path=None)
            self.processed_frames = 0
            self.reset_count = 0

        def reset(self) -> None:
            self.reset_count += 1
            super().reset()

        def process(self, samples: np.ndarray) -> np.ndarray:
            self.processed_frames += len(samples)
            # Mark processed audio with a deterministic constant amplitude
            return np.full(len(samples), 0.123, dtype=np.float32)

    class _FakeTwoPassRecorder:
        def __init__(self) -> None:
            self._samples = np.full(16_000, 0.01, dtype=np.float32)
            self.captured_frames = 0
            self.base_frame = 0

        def start(self) -> None:
            self.captured_frames = len(self._samples)

        def seal(self) -> None:
            pass

        def read_range(self, start_frame: int, end_frame: int) -> AudioArtifact:
            return AudioArtifact(
                self._samples[start_frame:end_frame].copy(),
                16_000,
                start_frame=start_frame,
            )

        def release_before(self, frame_index: int) -> int:
            return 0

        def stop(self) -> AudioArtifact:
            return AudioArtifact(self._samples.copy(), 16_000, start_frame=0)

        def cancel(self) -> None:
            pass

        def discard(self, artifact: AudioArtifact) -> None:
            del artifact

    seen_pass2_means: list[float] = []

    class _FakeTwoPassRecognizer:
        supports_live_draft = False
        supports_two_pass = True
        preview_engine = None

        def debug_context(self) -> dict[str, object]:
            return {}

        def transcribe_segment(self, artifact: AudioArtifact, model_id: ModelId, cancel_event=None) -> str:
            del model_id, cancel_event
            seen_pass2_means.append(float(np.mean(artifact.samples)))
            return "轻声测试"

        def transcribe(self, artifact: AudioArtifact, model_id: ModelId, cancel_event=None) -> str:
            return self.transcribe_segment(artifact, model_id, cancel_event=cancel_event)

    pasted: list[str] = []

    class _FakePaster:
        def paste(self, text: str, target_window: int) -> None:
            del target_window
            pasted.append(text)

    processor = _RecordingSpyProcessor()
    session = VoiceSession(
        StateMachine(),
        _FakeTwoPassRecorder(),
        _FakeTwoPassRecognizer(),
        _FakePaster(),
        public_place_mode=True,
        audio_processor=processor,
    )
    session.start(target_window=1, model_id=ModelId.CPU)
    session.preview()
    result = session.stop()

    assert result == "轻声测试"
    assert pasted == ["轻声测试"]
    assert processor.reset_count >= 1
    assert processor.processed_frames == 16_000
    assert seen_pass2_means and abs(seen_pass2_means[0] - 0.123) < 1e-4


def test_voice_session_normal_mode_bypasses_processor() -> None:
    import numpy as np
    from vim2.audio import AudioArtifact
    from vim2.audio_frontend import PublicPlaceAudioProcessor
    from vim2.models import ModelId
    from vim2.session import VoiceSession
    from vim2.state import StateMachine

    class _FailIfCalledProcessor(PublicPlaceAudioProcessor):
        def process(self, samples: np.ndarray) -> np.ndarray:
            raise AssertionError("Normal mode must not invoke public-place processor")

    class _FakeTwoPassRecorder:
        def __init__(self) -> None:
            self._samples = np.full(16_000, 0.05, dtype=np.float32)
            self.captured_frames = 16_000
            self.base_frame = 0

        def start(self) -> None:
            pass

        def seal(self) -> None:
            pass

        def read_range(self, start_frame: int, end_frame: int) -> AudioArtifact:
            return AudioArtifact(self._samples[start_frame:end_frame].copy(), 16_000, start_frame=start_frame)

        def release_before(self, frame_index: int) -> int:
            return 0

        def stop(self) -> AudioArtifact:
            return AudioArtifact(self._samples.copy(), 16_000, start_frame=0)

        def cancel(self) -> None:
            pass

        def discard(self, artifact: AudioArtifact) -> None:
            del artifact

    class _FakeTwoPassRecognizer:
        supports_live_draft = False
        supports_two_pass = True
        preview_engine = None

        def debug_context(self) -> dict[str, object]:
            return {}

        def transcribe_segment(self, artifact: AudioArtifact, model_id: ModelId, cancel_event=None) -> str:
            return "正常语音"

        def transcribe(self, artifact: AudioArtifact, model_id: ModelId, cancel_event=None) -> str:
            return "正常语音"

    class _FakePaster:
        def paste(self, text: str, target_window: int) -> None:
            pass

    session = VoiceSession(
        StateMachine(),
        _FakeTwoPassRecorder(),
        _FakeTwoPassRecognizer(),
        _FakePaster(),
        public_place_mode=False,
        audio_processor=_FailIfCalledProcessor(denoiser_model_path=None),
    )
    session.start(target_window=1, model_id=ModelId.CPU)
    session.preview()
    assert session.stop() == "正常语音"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_session.py -k "public_place_mode or normal_mode_bypasses" -v`
Expected: FAIL (`TypeError: VoiceSession.__init__() got an unexpected keyword argument 'public_place_mode'`).

- [ ] **Step 3: Implement `VoiceSession` integration in `app/vim2/session.py`**

In `app/vim2/session.py`:
1. Accept `public_place_mode: bool = False` and `audio_processor: PublicPlaceAudioProcessor | None = None` in `VoiceSession.__init__`.
2. Store `self._public_place_mode = public_place_mode`, `self._audio_processor = audio_processor`, and `self._processed_buffer = ProcessedAudioBuffer()`.
3. Add `public_place_mode` property and `set_public_place_mode(self, enabled: bool) -> None` (updates flag and calls `preview_engine.set_public_place_mode(enabled)` if present).
4. In `_start_two_pass_pipeline()`:
   - Call `preview_engine.set_public_place_mode(self._public_place_mode)` if available;
   - Reset `self._processed_buffer.reset()` and `self._audio_processor.reset()` (if active).
5. Add helper `_ingest_two_pass_delta(self, delta: AudioArtifact) -> AudioArtifact`:
   - If `self._public_place_mode and self._audio_processor is not None`:
     - `processed = self._audio_processor.process(delta.samples)`
     - `self._processed_buffer.append(processed)`
     - Return `AudioArtifact(processed, delta.sample_rate, delta.warnings, start_frame=delta.start_frame)`
   - Otherwise return `delta` untouched.
6. Add helper `_read_two_pass_range(self, start_frame: int, end_frame: int) -> AudioArtifact`:
   - If `self._public_place_mode and self._audio_processor is not None`: read from `self._processed_buffer.read_range(start_frame, end_frame)` (with base/captured bounds from `self._processed_buffer`).
   - Otherwise read from `self._recorder.read_range(start_frame, end_frame)`.
7. Use `_ingest_two_pass_delta` in `_step_two_pass_preview` and `_stop_two_pass`, use `_read_two_pass_range` in `_run_two_pass_worker`, `_retry_segment_with_expanded_context`, `_retry_segment_with_silence_padding`, and fallback probe in `_stop_two_pass`.
8. In `_release_safe_pcm()`, also call `self._processed_buffer.release_before(safe_frame)` when `self._public_place_mode` is active.
9. In `_stop_two_pass()`:
   - When `self._public_place_mode and self._audio_processor is not None`, log `Public-place frontend summary: backend=%s total_frames=%d loud_gated_ratio=%.3f raw_rms_p50=%.5f out_rms_p50=%.5f`.
   - When retry is pending (`failed or has_incomplete`), store the processed artifact (if available) or keep `_processed_buffer` intact for `_retry_two_pass`, and reset `_processed_buffer` on completion or cancel.
10. In non-two-pass fallback `_recognize_final`, if `self._public_place_mode and self._audio_processor is not None`, reset and process `artifact.samples` before transcribing.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_session.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add app/vim2/session.py tests/test_session.py
git commit -m "feat(session): integrate public-place audio frontend into two-pass pipeline

Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>"
```

---

### Task 5: Tray Menu, Overlay Indicator, Controller & Runtime Wiring + Real-Audio Verification

**Files:**
- Modify: `app/vim2/ui.py`
- Modify: `app/vim2/controller.py`
- Modify: `app/vim2/qt_runtime.py`
- Test: `tests/test_ui.py`, `tests/test_controller.py`

**Interfaces:**
- Consumes: `Settings.public_place_mode`, `SettingsRepository.save_public_place_mode`, `AppPaths.denoiser_model_path`, `PublicPlaceAudioProcessor`, `VoiceSession.set_public_place_mode`
- Produces:
  - `DesktopView.public_place_mode_action` (`QAction("公共场所模式（轻声优先）")`, checkable)
  - `DesktopView.render_public_place_mode(self, enabled: bool) -> None`
  - `DesktopView.show_public_place_mode_feedback(self, enabled: bool) -> None`
  - `VoiceOverlay.set_public_place_mode(self, enabled: bool) -> None` (`"轻声录音"` vs `"正在录音"`)
  - `AppController.public_place_mode -> bool`
  - `AppController.set_public_place_mode(self, enabled: bool) -> None`

- [ ] **Step 1: Write failing tests in `tests/test_ui.py` and `tests/test_controller.py`**

Append to `tests/test_ui.py`:
```python
def test_desktop_view_public_place_mode_action_overlay_and_tooltip(qtbot) -> None:
    from vim2.models import ModelId
    from vim2.state import AppState
    from vim2.ui import DesktopView

    view = DesktopView()
    assert view.public_place_mode_action.text() == "公共场所模式（轻声优先）"
    assert view.public_place_mode_action.isCheckable()
    assert not view.public_place_mode_action.isChecked()

    view.render_state(AppState.READY, ModelId.CPU)
    assert view.public_place_mode_action.isEnabled()

    view.render_public_place_mode(True)
    assert view.public_place_mode_action.isChecked()
    assert "公共场所模式" in view.tray.toolTip()

    view.overlay.set_recording(preview="测试")
    assert view.overlay.status_text == "轻声录音"

    view.render_state(AppState.RECORDING, ModelId.CPU)
    assert not view.public_place_mode_action.isEnabled()

    view.render_public_place_mode(False)
    view.overlay.set_recording(preview="测试")
    assert view.overlay.status_text == "正在录音"
    assert "公共场所模式" not in view.tray.toolTip()
```

Append to `tests/test_controller.py`:
```python
def test_controller_toggles_public_place_mode_only_when_ready() -> None:
    # Build controller with fake repository/session/view in READY state,
    # toggle True -> persists, updates session, updates view;
    # transition to RECORDING -> toggle False is ignored.
```
(Write using the exact factory helper already present in `tests/test_controller.py`.)

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_ui.py tests/test_controller.py -k "public_place_mode" -v`
Expected: FAIL (`AttributeError`).

- [ ] **Step 3: Implement UI, Controller, and Runtime wiring**

1. In `app/vim2/ui.py`:
   - `VoiceOverlay`: add `self._public_place_mode = False`, `set_public_place_mode(self, enabled: bool) -> None`, and helper `_recording_status_text()` returning `"轻声录音" if self._public_place_mode else "正在录音"` used in both `set_recording` and `set_two_pass_preview`.
   - `DesktopView`:
     - Add `self._rendered_public_place_mode = False` and `self.public_place_mode_action = QAction("公共场所模式（轻声优先）")` with `setCheckable(True)`.
     - Insert `self.public_place_mode_action` in `self.menu` right after `self.polish_menu` (before separator + `open_hotwords_action`).
     - In `bind()`: connect `self.public_place_mode_action.triggered.connect(controller.set_public_place_mode)`.
     - Add `render_public_place_mode(self, enabled: bool) -> None`: updates `self._rendered_public_place_mode`, checks action, updates `self.overlay.set_public_place_mode(enabled)`, refreshes tray tooltip (`f"{STATUS_TOOLTIPS[state]}（公共场所模式）"` when enabled).
     - Add `show_public_place_mode_feedback(self, enabled: bool) -> None`: shows 1-second green overlay feedback (`"已开启公共场所模式"`, `"轻声优先 · 屏蔽响亮声"` or `"已关闭公共场所模式"`, `""`).
     - In `render_state()`: enable `self.public_place_mode_action` iff `capabilities.can_switch_model`, and compute tooltip with `（公共场所模式）` suffix when `self._rendered_public_place_mode` is True.

2. In `app/vim2/controller.py`:
   - Add `public_place_mode` property returning `self._settings.public_place_mode`.
   - Add `set_public_place_mode(self, enabled: bool) -> None`:
     - Guard: if `self._shutting_down or self._operation_busy or self.state is not AppState.READY`: re-render current state on view and return.
     - Persist via `save_public_place_mode = getattr(self._settings_repository, "save_public_place_mode", None)`.
     - Update `self._settings = replace(self._settings, public_place_mode=enabled)`.
     - Call `self._session.set_public_place_mode(enabled)` if present.
     - Call `view.render_public_place_mode(enabled)` and `view.show_public_place_mode_feedback(enabled)` if present.
   - In `_render()`: also sync `render_public_place_mode(self.public_place_mode)` on initial render.

3. In `app/vim2/qt_runtime.py`:
   - Instantiate `audio_processor = PublicPlaceAudioProcessor(denoiser_model_path=paths.denoiser_model_path)`.
   - Pass `public_place_mode=settings.public_place_mode, audio_processor=audio_processor` into `VoiceSession(...)`.
   - Call `view.render_public_place_mode(settings.public_place_mode)` before `controller.start()`.

- [ ] **Step 4: Run targeted tests and full pytest suite**

Run: `pytest tests/test_ui.py tests/test_controller.py tests/test_audio_frontend.py tests/test_session.py tests/test_config.py tests/test_paths.py tests/test_two_pass.py -v`
Then run full suite: `pytest -q`
Expected: All tests PASS.

- [ ] **Step 5: Offline real-audio calibration & verification**

Verify the processor on synthetic whisper + loud interferer mixtures and (if ffmpeg/decoder is available) on `local-test-data/audio/测试轻声说话.m4a` and `local-test-data/audio/测试轻声说话（带杂音）.m4a` to confirm whisper preservation, loud-voice suppression, and zero regressions. Adjust default constants in `PublicPlaceConfig` if empirical metrics show a better threshold, and re-run `pytest -q`.

- [ ] **Step 6: Commit**

```bash
git add app/vim2/ui.py app/vim2/controller.py app/vim2/qt_runtime.py tests/test_ui.py tests/test_controller.py
git commit -m "feat(ui,controller): add tray toggle and indicators for public-place mode

Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>"
```
