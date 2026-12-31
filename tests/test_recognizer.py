from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from vim2.audio import AudioArtifact
from vim2.models import ModelId
from vim2.paths import AppPaths
from vim2.recognizer import ModelSwitchError, QwenRecognizer, TranscriptionCancelled


class _FakeSherpaStream:
    def __init__(self, text: str) -> None:
        self.result = SimpleNamespace(text=text)
        self.accepted = []

    def accept_waveform(self, sample_rate: int, samples: np.ndarray) -> None:
        self.accepted.append((sample_rate, len(samples)))


class _FakeSherpaOffline:
    def __init__(self, text: str = "cpu text") -> None:
        self.text = text
        self.created_configs = []

    def from_qwen3_asr(self, **kwargs):
        self.created_configs.append(kwargs)
        return self

    def create_stream(self):
        return _FakeSherpaStream(self.text)

    def decode_stream(self, stream):
        del stream


class _FakeGpuEngine:
    def __init__(self, text: str = "gpu text", fail_load: bool = False) -> None:
        self.text = text
        self.fail_load = fail_load
        self.loaded = False
        self.unloaded = False
        self.calls = []

    def load(self) -> None:
        if self.fail_load:
            raise RuntimeError("GPU load failed")
        self.loaded = True

    def unload(self) -> None:
        self.loaded = False
        self.unloaded = True

    def update_hotwords(self, hotwords) -> None:
        del hotwords

    def transcribe_segment(
        self,
        samples,
        sample_rate=16_000,
        *,
        hotword_context="",
        cancel_event=None,
        cancellation_error=RuntimeError,
    ):
        if cancel_event is not None and cancel_event.is_set():
            raise cancellation_error("cancelled")
        self.calls.append((len(samples), sample_rate, hotword_context))
        return self.text


class _FakePreviewEngine:
    def __init__(self) -> None:
        self.loaded = False
        self.unloaded = False

    def load(self) -> None:
        self.loaded = True

    def unload(self) -> None:
        self.loaded = False
        self.unloaded = True


def test_load_and_transcribe_cpu_two_pass_model(tmp_path: Path) -> None:
    paths = AppPaths.from_root(tmp_path)
    paths.config_dir.mkdir(parents=True)
    paths.hotwords_file.write_text("VIM2\n", encoding="utf-8")
    offline = _FakeSherpaOffline("cpu ok")
    sherpa = SimpleNamespace(OfflineRecognizer=offline)
    preview_engine = _FakePreviewEngine()
    rec = QwenRecognizer(
        paths, sherpa_module=sherpa, preview_engine=preview_engine
    )

    rec.load(ModelId.CPU)
    assert rec.loaded_model is ModelId.CPU
    assert rec.supports_two_pass is True
    assert preview_engine.loaded is True
    out = rec.transcribe_segment(
        AudioArtifact(np.zeros(1600, dtype=np.float32), 16_000), ModelId.CPU
    )
    assert out == "cpu ok"
    assert offline.created_configs[0]["max_total_len"] == 4096

    paths.hotwords_file.write_text("VIM2\nPySide6\n", encoding="utf-8")
    rec.reload_hotwords()
    assert len(offline.created_configs) == 2
    assert "PySide6" in offline.created_configs[1]["hotwords"]

    rec.unload()
    assert preview_engine.unloaded is True
    assert rec.loaded_model is None


def test_load_gpu_two_pass_decoupled_engines_and_hotwords(tmp_path: Path) -> None:
    paths = AppPaths.from_root(tmp_path)
    paths.config_dir.mkdir(parents=True)
    paths.hotwords_file.write_text("PySide6\nFunASR\n", encoding="utf-8")
    gpu_engine = _FakeGpuEngine("gpu refined")
    preview_engine = _FakePreviewEngine()
    sherpa = SimpleNamespace(OfflineRecognizer=_FakeSherpaOffline())
    fake_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True))
    rec = QwenRecognizer(
        paths,
        torch_module=fake_torch,
        sherpa_module=sherpa,
        gpu_engine=gpu_engine,
        preview_engine=preview_engine,
    )

    rec.load(ModelId.GPU)
    assert rec.loaded_model is ModelId.GPU
    assert rec.supports_two_pass is True
    assert gpu_engine.loaded and preview_engine.loaded
    assert rec.preview_engine is preview_engine

    text = rec.transcribe_segment(
        AudioArtifact(np.ones(1600, dtype=np.float32), 16_000),
        ModelId.GPU,
    )
    assert text == "gpu refined"
    assert "PySide6" in gpu_engine.calls[0][2]

    cancel = threading.Event()
    cancel.set()
    with pytest.raises(TranscriptionCancelled):
        rec.transcribe_segment(
            AudioArtifact(np.ones(1600, dtype=np.float32), 16_000),
            ModelId.GPU,
            cancel_event=cancel,
        )

    rec.unload()
    assert gpu_engine.unloaded and preview_engine.unloaded
    assert rec.loaded_model is None


def test_switch_failure_restores_previous_model(tmp_path: Path) -> None:
    paths = AppPaths.from_root(tmp_path)
    paths.config_dir.mkdir(parents=True)
    offline = _FakeSherpaOffline("cpu ok")
    sherpa = SimpleNamespace(OfflineRecognizer=offline)
    fake_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True))
    rec = QwenRecognizer(
        paths,
        torch_module=fake_torch,
        sherpa_module=sherpa,
        gpu_engine=_FakeGpuEngine(fail_load=True),
        preview_engine=_FakePreviewEngine(),
    )

    rec.load(ModelId.CPU)
    with pytest.raises(ModelSwitchError, match="was restored"):
        rec.switch(ModelId.GPU)
    assert rec.loaded_model is ModelId.CPU


def test_load_runs_refinement_and_preview_engines_in_parallel(tmp_path: Path) -> None:
    paths = AppPaths.from_root(tmp_path)
    paths.config_dir.mkdir(parents=True)
    barrier = threading.Barrier(2)

    class _BarrierGpuEngine(_FakeGpuEngine):
        def load(self) -> None:
            barrier.wait(timeout=2.0)
            super().load()

    class _BarrierPreviewEngine(_FakePreviewEngine):
        def load(self) -> None:
            barrier.wait(timeout=2.0)
            super().load()

    gpu_engine = _BarrierGpuEngine()
    preview_engine = _BarrierPreviewEngine()
    sherpa = SimpleNamespace(OfflineRecognizer=_FakeSherpaOffline())
    fake_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True))
    rec = QwenRecognizer(
        paths,
        torch_module=fake_torch,
        sherpa_module=sherpa,
        gpu_engine=gpu_engine,
        preview_engine=preview_engine,
    )

    rec.load(ModelId.GPU)
    assert gpu_engine.loaded is True
    assert preview_engine.loaded is True


def test_parallel_load_unloads_succeeded_engine_when_peer_fails(tmp_path: Path) -> None:
    paths = AppPaths.from_root(tmp_path)
    paths.config_dir.mkdir(parents=True)

    gpu_engine = _FakeGpuEngine(fail_load=True)
    preview_engine = _FakePreviewEngine()
    sherpa = SimpleNamespace(OfflineRecognizer=_FakeSherpaOffline())
    fake_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True))
    rec = QwenRecognizer(
        paths,
        torch_module=fake_torch,
        sherpa_module=sherpa,
        gpu_engine=gpu_engine,
        preview_engine=preview_engine,
    )

    with pytest.raises(RuntimeError, match="GPU load failed"):
        rec.load(ModelId.GPU)
    assert preview_engine.unloaded is True
    assert rec.loaded_model is None


class _FakeTokenTensor:
    def __init__(self, rows: list[list[int]]) -> None:
        self._rows = rows
        self.ndim = 2
        self.shape = (len(rows), len(rows[0]) if rows else 0)

    def __getitem__(self, key):
        if isinstance(key, int):
            return _FakeTokenRow(self._rows[key])
        row_idx, col_slice = key
        if isinstance(row_idx, slice):
            return [row[col_slice] for row in self._rows[row_idx]]
        return self._rows[row_idx][col_slice]

    def new_full(self, shape: tuple[int, ...], fill_value: bool):
        return _FakeBoolTensor([bool(fill_value)] * shape[0])

    def to(self, _device):
        return self


class _FakeTokenRow:
    def __init__(self, values: list[int]) -> None:
        self._values = values

    def __getitem__(self, key):
        return _FakeTokenRow(self._values[key])

    def tolist(self) -> list[int]:
        return list(self._values)


class _FakeBoolTensor:
    def __init__(self, values: list[bool]) -> None:
        self._values = values

    def bool(self) -> list[bool]:
        return list(self._values)


def test_repetition_loop_criteria_triggers_on_loops_and_allows_normal_speech(
    caplog,
) -> None:
    import logging

    from vim2.funasr_engine import _RepetitionLoopCriteria

    prompt = [999] * 16  # Repeated prompt tokens must be ignored

    # Normal speech with varied tokens and short legitimate repetition (3x) -> no trigger
    criteria = _RepetitionLoopCriteria(prompt_len=len(prompt))
    normal_tokens = prompt + [10, 11, 12, 13, 14, 15, 20, 21, 20, 21, 20, 21, 30, 31]
    assert criteria(_FakeTokenTensor([normal_tokens]), None) == [False]
    assert criteria.triggered is False

    # 1-token loop < 12 tokens -> no trigger yet
    assert criteria(_FakeTokenTensor([prompt + [42] * 11]), None) == [False]
    # 1-token loop == 12 tokens -> triggers
    with caplog.at_level(logging.WARNING, logger="vim2.funasr_engine"):
        assert criteria(_FakeTokenTensor([prompt + [42] * 12]), None) == [True]
    assert criteria.triggered is True
    assert criteria.unit_len == 1
    assert criteria.repeat_count == 12
    assert criteria.generated_tokens == 12
    assert "unit_len=1, repeats=12, generated_tokens=12" in caplog.text

    # 4-token loop repeated 6 times -> triggers
    criteria_multi = _RepetitionLoopCriteria(prompt_len=len(prompt))
    loop_tokens = prompt + [1, 2] + [101, 102, 103, 104] * 5
    assert criteria_multi(_FakeTokenTensor([loop_tokens]), None) == [False]
    loop_tokens_6 = prompt + [1, 2] + [101, 102, 103, 104] * 6
    assert criteria_multi(_FakeTokenTensor([loop_tokens_6]), None) == [True]
    assert criteria_multi.unit_len == 4
    assert criteria_multi.repeat_count == 6


def test_compute_max_new_tokens_scales_with_audio_duration() -> None:
    from vim2.funasr_engine import _compute_max_new_tokens

    assert _compute_max_new_tokens(0.0, 512) == 64
    assert _compute_max_new_tokens(1.5, 512) == 64
    assert _compute_max_new_tokens(6.12, 512) == 105
    assert _compute_max_new_tokens(15.0, 512) == 212
    assert _compute_max_new_tokens(45.0, 512) == 512
    assert _compute_max_new_tokens(1.0, 32) == 32


def test_funasr_gpu_engine_passes_scaled_budget_and_stopping_criteria(
    tmp_path: Path,
) -> None:
    import contextlib
    import threading
    import numpy as np

    from vim2.funasr_engine import (
        FunAsrGpuEngine,
        _CancelCriteria,
        _RepetitionLoopCriteria,
    )

    captured_kwargs: dict[str, object] = {}

    class _FakeProcessor:
        def apply_chat_template(self, messages, **kwargs):
            del messages, kwargs
            return "prompt"

        def __call__(self, **kwargs):
            del kwargs
            return {"input_ids": _FakeTokenTensor([[1, 2, 3, 4]])}

        def batch_decode(self, ids, **kwargs):
            del ids, kwargs
            return ["ok"]

    class _FakeModel:
        def generate(self, **kwargs):
            captured_kwargs.update(kwargs)
            return _FakeTokenTensor([[1, 2, 3, 4, 5, 6]])

    fake_torch = SimpleNamespace(
        bfloat16="bf16",
        inference_mode=lambda: contextlib.nullcontext(),
    )
    engine = FunAsrGpuEngine(
        tmp_path,
        torch_module=fake_torch,
        max_new_tokens=512,
    )
    engine._processor = _FakeProcessor()
    engine._model = _FakeModel()

    cancel_ev = threading.Event()
    # 6.0 seconds at 16kHz -> int(6.0 * 12) + 32 = 104 tokens
    samples = np.zeros(16_000 * 6, dtype=np.float32)
    result = engine.transcribe_segment(samples, 16_000, cancel_event=cancel_ev)

    assert result == "ok"
    assert captured_kwargs["max_new_tokens"] == 104
    criteria = captured_kwargs["stopping_criteria"]
    assert isinstance(criteria, list)
    assert any(isinstance(c, _RepetitionLoopCriteria) for c in criteria)
    assert any(isinstance(c, _CancelCriteria) for c in criteria)


def test_compact_segment_silence_trims_edges_and_compresses_long_internal_pauses() -> None:
    import numpy as np

    from vim2.funasr_engine import _compact_segment_silence

    sr = 16_000
    t_one = np.arange(sr, dtype=np.float32) / sr
    tone_loud = (0.10 * np.sin(2.0 * np.pi * 440.0 * t_one)).astype(np.float32)
    tone_quiet = (0.015 * np.sin(2.0 * np.pi * 440.0 * t_one)).astype(np.float32)
    # 1.0s lead silence + 1.0s loud + 0.8s internal silence + 1.0s quiet + 1.0s trail silence = 4.8s
    pcm = np.concatenate(
        [
            np.zeros(sr, dtype=np.float32),
            tone_loud,
            np.zeros(int(sr * 0.8), dtype=np.float32),
            tone_quiet,
            np.zeros(sr, dtype=np.float32),
        ]
    )

    compacted = _compact_segment_silence(pcm, sr)
    # Expected: 0.15s lead + 1.0s loud + 0.30s pause + 1.0s quiet + 0.15s trail = 2.60s
    assert 2.55 <= compacted.size / sr <= 2.65
    # Both loud opening burst and quiet trailing burst must remain intact.
    assert float(np.max(np.abs(compacted[: int(sr * 1.2)]))) >= 0.09
    assert float(np.max(np.abs(compacted[-int(sr * 1.2) :]))) >= 0.014


def test_compact_segment_silence_preserves_short_pauses_pure_silence_and_whispers() -> None:
    import numpy as np

    from vim2.funasr_engine import _compact_segment_silence

    sr = 16_000
    # 1. Pure silence is returned unchanged.
    zeros = np.zeros(sr * 2, dtype=np.float32)
    assert _compact_segment_silence(zeros, sr).size == zeros.size

    # 2. Short internal pause (0.24s < 0.40s) is not compressed.
    t_half = np.arange(sr // 2, dtype=np.float32) / sr
    burst = (0.05 * np.sin(2.0 * np.pi * 300.0 * t_half)).astype(np.float32)
    short_gap_pcm = np.concatenate(
        [burst, np.zeros(int(sr * 0.24), dtype=np.float32), burst]
    )
    assert _compact_segment_silence(short_gap_pcm, sr).size == short_gap_pcm.size

    # 3. A loud plosive (0.5) must not mask a quiet trailing whisper (0.01).
    plosive = (0.50 * np.sin(2.0 * np.pi * 300.0 * t_half)).astype(np.float32)
    whisper = (0.01 * np.sin(2.0 * np.pi * 300.0 * t_half)).astype(np.float32)
    mixed = np.concatenate(
        [
            np.zeros(int(sr * 0.8), dtype=np.float32),
            plosive,
            np.zeros(int(sr * 0.7), dtype=np.float32),
            whisper,
            np.zeros(int(sr * 0.8), dtype=np.float32),
        ]
    )
    out = _compact_segment_silence(mixed, sr)
    assert 1.55 <= out.size / sr <= 1.65
    assert float(np.max(np.abs(out[-int(sr * 0.7) :]))) >= 0.009


def test_funasr_gpu_engine_compacts_silence_before_processor(
    tmp_path: Path,
) -> None:
    import contextlib
    import numpy as np

    from vim2.funasr_engine import FunAsrGpuEngine

    captured_audio_len: list[int] = []

    class _FakeProcessor:
        def apply_chat_template(self, messages, **kwargs):
            del messages, kwargs
            return "prompt"

        def __call__(self, **kwargs):
            captured_audio_len.append(len(kwargs["audio"]))
            return {"input_ids": _FakeTokenTensor([[1, 2, 3, 4]])}

        def batch_decode(self, ids, **kwargs):
            del ids, kwargs
            return ["ok"]

    class _FakeModel:
        def generate(self, **kwargs):
            del kwargs
            return _FakeTokenTensor([[1, 2, 3, 4, 5]])

    fake_torch = SimpleNamespace(
        bfloat16="bf16",
        inference_mode=lambda: contextlib.nullcontext(),
    )
    engine = FunAsrGpuEngine(tmp_path, torch_module=fake_torch)
    engine._processor = _FakeProcessor()
    engine._model = _FakeModel()

    sr = 16_000
    t_seg = np.arange(int(sr * 0.6), dtype=np.float32) / sr
    tone = (0.08 * np.sin(2.0 * np.pi * 440.0 * t_seg)).astype(np.float32)
    # 1.2s lead + 0.6s tone + 0.9s gap + 0.6s tone + 1.2s trail = 4.5s
    samples = np.concatenate(
        [
            np.zeros(int(sr * 1.2), dtype=np.float32),
            tone,
            np.zeros(int(sr * 0.9), dtype=np.float32),
            tone,
            np.zeros(int(sr * 1.2), dtype=np.float32),
        ]
    )
    assert engine.transcribe_segment(samples, sr) == "ok"
    assert len(captured_audio_len) == 1
    # Compacted audio (~1.80s) + 0.45s lead/tail pad = ~2.25s (well below 4.95s uncompacted)
    assert 2.15 <= captured_audio_len[0] / sr <= 2.35



