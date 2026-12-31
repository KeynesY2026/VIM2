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

