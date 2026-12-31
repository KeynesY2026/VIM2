from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from vim2.audio import AudioArtifact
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


def test_segment_preparer_accepts_primary_and_rejects_bystander(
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

    preparer = PublicPlaceSegmentPreparer(guard)
    primary = AudioArtifact(np.full(16_000 * 2, 0.04, dtype=np.float32), 16_000)
    res_ok = preparer.prepare(primary)
    assert res_ok.accepted is True
    assert res_ok.modified is False
    assert res_ok.source == "enrolled_match"

    bystander = AudioArtifact(np.full(16_000 * 2, -0.04, dtype=np.float32), 16_000)
    res_rej = preparer.prepare(bystander)
    assert res_rej.accepted is False
    assert res_rej.source == "enrolled_rejected"
    assert res_rej.kept_ratio == 0.0

    # Raw guide audio overrides drifted processed audio features
    drifted = AudioArtifact(np.full(16_000 * 2, -0.02, dtype=np.float32), 16_000)
    res_guided = preparer.prepare(drifted, raw_audio=primary)
    assert res_guided.accepted is True
    assert np.array_equal(res_guided.audio.samples, drifted.samples)
