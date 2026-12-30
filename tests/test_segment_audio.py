from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from vim2.audio import AudioArtifact
from vim2.mossformer_engine import MossFormerGpuSeparator
from vim2.segment_audio import PublicPlaceSegmentPreparer
from vim2.speaker_guard import SpeakerGuard


def _fake_sherpa(embedding_fn):
    class _Stream:
        def __init__(self) -> None:
            self.wav = np.empty(0, dtype=np.float32)

        def accept_waveform(self, sample_rate: int, waveform: np.ndarray) -> None:
            del sample_rate
            self.wav = np.asarray(waveform, dtype=np.float32)

        def input_finished(self) -> None:
            pass

    class _Extractor:
        def __init__(self, cfg) -> None:
            del cfg

        def create_stream(self) -> _Stream:
            return _Stream()

        def is_ready(self, s: _Stream) -> bool:
            return s.wav.size >= 4000

        def compute(self, s: _Stream) -> np.ndarray:
            return np.asarray(embedding_fn(s.wav), dtype=np.float32)

    return SimpleNamespace(
        SpeakerEmbeddingExtractorConfig=lambda **kw: SimpleNamespace(**kw),
        SpeakerEmbeddingExtractor=_Extractor,
    )


def test_mossformer_padding_aligns_to_2048k_plus_8() -> None:
    for n in (1, 8, 9, 2056, 2057, 16_000, 50_000):
        padded = MossFormerGpuSeparator._pad_for_mossformer(
            np.ones(n, dtype=np.float32)
        )
        assert padded.size >= n
        assert (padded.size - 8) % 2048 == 0


def test_mossformer_refuses_cpu_only_ort_provider(tmp_path: Path) -> None:
    model_file = tmp_path / "mossformer2_ss_16k.onnx"
    model_file.write_bytes(b"fake")
    fake_ort = SimpleNamespace(
        get_available_providers=lambda: ["CPUExecutionProvider"],
    )
    sep = MossFormerGpuSeparator(model_file, ort_module=fake_ort)
    assert sep.unavailable_reason == "缺少 onnxruntime-gpu"
    assert sep.separate(np.ones(16_000, dtype=np.float32), 16_000) is None
    assert not sep.is_available

    missing_sep = MossFormerGpuSeparator(tmp_path / "missing.onnx", ort_module=fake_ort)
    assert missing_sep.unavailable_reason == "缺少模型"


def test_segment_preparer_picks_matching_separated_track_and_marks_modified(
    tmp_path: Path,
) -> None:
    model_file = tmp_path / "speaker.onnx"
    model_file.write_bytes(b"fake")
    guard = SpeakerGuard(
        model_path=model_file,
        similarity_threshold=0.30,
        sherpa_module=_fake_sherpa(
            lambda wav: [1.0, 0.0] if float(np.mean(wav)) >= 0 else [0.0, 1.0]
        ),
    )
    guard.enroll(np.full(16_000 * 2, 0.05, dtype=np.float32), 16_000)

    class _FakeSeparator:
        is_available = True

        def __init__(self) -> None:
            self.unloaded = False

        def ensure_loaded(self) -> bool:
            return True

        def unload(self) -> None:
            self.unloaded = True

        def separate(self, samples: np.ndarray, sample_rate: int = 16_000):
            del sample_rate
            bystander = np.full(samples.size, -0.04, dtype=np.float32)
            primary = np.full(samples.size, 0.04, dtype=np.float32)
            return bystander, primary

    sep = _FakeSeparator()
    preparer = PublicPlaceSegmentPreparer(guard, separator=sep)
    art = AudioArtifact(np.zeros(16_000 * 2, dtype=np.float32), 16_000)
    res = preparer.prepare(art)

    assert res.accepted is True
    assert res.modified is True
    assert res.source == "mossformer_spk1"
    assert res.similarity is not None and res.similarity > 0.99
    assert float(np.mean(res.audio.samples)) > 0.03

    preparer.unload()
    assert sep.unloaded is True


def test_segment_preparer_rejects_when_both_separated_tracks_are_bystanders(
    tmp_path: Path,
) -> None:
    model_file = tmp_path / "speaker.onnx"
    model_file.write_bytes(b"fake")
    guard = SpeakerGuard(
        model_path=model_file,
        similarity_threshold=0.30,
        sherpa_module=_fake_sherpa(
            lambda wav: [1.0, 0.0] if float(np.mean(wav)) >= 0 else [0.0, 1.0]
        ),
    )
    guard.enroll(np.full(16_000 * 2, 0.05, dtype=np.float32), 16_000)

    class _TwoBystandersSeparator:
        is_available = True

        def separate(self, samples: np.ndarray, sample_rate: int = 16_000):
            del sample_rate
            return (
                np.full(samples.size, -0.04, dtype=np.float32),
                np.full(samples.size, -0.03, dtype=np.float32),
            )

    preparer = PublicPlaceSegmentPreparer(guard, separator=_TwoBystandersSeparator())
    art = AudioArtifact(np.full(16_000 * 2, -0.04, dtype=np.float32), 16_000)
    res = preparer.prepare(art)

    assert res.accepted is False
    assert res.source == "mossformer_rejected"
    assert res.kept_ratio == 0.0
