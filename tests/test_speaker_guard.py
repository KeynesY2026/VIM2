from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from vim2.speaker_guard import (
    SpeakerGuard,
    SpeakerProfileStore,
)


def _fake_sherpa_with_mapping(embedding_fn):
    class _FakeStream:
        def __init__(self) -> None:
            self.waveform = np.empty(0, dtype=np.float32)

        def accept_waveform(self, sample_rate: int, waveform: np.ndarray) -> None:
            del sample_rate
            self.waveform = np.asarray(waveform, dtype=np.float32)

        def input_finished(self) -> None:
            pass

    class _FakeExtractor:
        def __init__(self, cfg) -> None:
            self.cfg = cfg

        def create_stream(self) -> _FakeStream:
            return _FakeStream()

        def is_ready(self, stream: _FakeStream) -> bool:
            return stream.waveform.size >= 4000

        def compute(self, stream: _FakeStream) -> np.ndarray:
            return np.asarray(embedding_fn(stream.waveform), dtype=np.float32)

    return SimpleNamespace(
        SpeakerEmbeddingExtractorConfig=lambda **kwargs: SimpleNamespace(**kwargs),
        SpeakerEmbeddingExtractor=_FakeExtractor,
    )


def test_speaker_guard_enrolls_persists_and_filters_other_speakers(
    tmp_path: Path,
) -> None:
    model_file = tmp_path / "speaker.onnx"
    model_file.write_bytes(b"fake")
    store = SpeakerProfileStore(tmp_path / "speaker_profile.json")

    # Positive mean -> primary speaker [1, 0], negative mean -> bystander [0, 1]
    fake_sherpa = _fake_sherpa_with_mapping(
        lambda wav: [1.0, 0.0] if float(np.mean(wav)) >= 0 else [0.0, 1.0]
    )

    guard = SpeakerGuard(
        model_path=model_file,
        profile_store=store,
        similarity_threshold=0.45,
        sherpa_module=fake_sherpa,
    )
    assert guard.is_available
    assert not guard.has_enrolled_profile

    primary_audio = np.full(16_000 * 2, 0.05, dtype=np.float32)
    bystander_audio = np.full(16_000 * 2, -0.05, dtype=np.float32)

    profile = guard.enroll(primary_audio, 16_000)
    assert guard.has_enrolled_profile
    assert store.exists()
    assert profile.mic_speech_rms > 0.04

    # Reload from disk into a fresh guard instance
    guard2 = SpeakerGuard(
        model_path=model_file,
        profile_store=store,
        similarity_threshold=0.45,
        sherpa_module=fake_sherpa,
    )
    assert guard2.has_enrolled_profile

    res_primary = guard2.verify_segment(primary_audio, 16_000)
    assert res_primary.accepted is True
    assert res_primary.source == "enrolled_match"
    assert res_primary.similarity is not None and res_primary.similarity > 0.99

    res_bystander = guard2.verify_segment(bystander_audio, 16_000)
    assert res_bystander.accepted is False
    assert res_bystander.source == "enrolled_rejected"
    assert res_bystander.similarity is not None and res_bystander.similarity < 0.05

    # Short clips (< 0.55s) are never falsely rejected
    short_bystander = np.full(4_000, -0.05, dtype=np.float32)
    res_short = guard2.verify_segment(short_bystander, 16_000)
    assert res_short.accepted is True
    assert res_short.source == "too_short"

    guard2.clear_enrollment()
    assert not guard2.has_enrolled_profile
    assert not store.exists()


def test_speaker_guard_zero_config_session_anchor_filters_bystander(
    tmp_path: Path,
) -> None:
    model_file = tmp_path / "speaker.onnx"
    model_file.write_bytes(b"fake")
    fake_sherpa = _fake_sherpa_with_mapping(
        lambda wav: [1.0, 0.0] if float(np.mean(wav)) >= 0 else [0.0, 1.0]
    )
    guard = SpeakerGuard(
        model_path=model_file,
        similarity_threshold=0.45,
        sherpa_module=fake_sherpa,
    )
    guard.reset_session()

    first_seg = np.full(16_000, 0.04, dtype=np.float32)
    interjection = np.full(16_000, -0.04, dtype=np.float32)
    second_seg = np.full(16_000, 0.03, dtype=np.float32)

    r1 = guard.verify_segment(first_seg, 16_000)
    assert r1.accepted is True and r1.source == "session_anchor_set"

    r2 = guard.verify_segment(interjection, 16_000)
    assert r2.accepted is False and r2.source == "session_rejected"

    r3 = guard.verify_segment(second_seg, 16_000)
    assert r3.accepted is True and r3.source == "session_match"


def test_speaker_guard_disables_gracefully_when_model_missing(tmp_path: Path) -> None:
    guard = SpeakerGuard(model_path=tmp_path / "missing.onnx")
    assert not guard.is_available
    res = guard.verify_segment(np.ones(16_000, dtype=np.float32), 16_000)
    assert res.accepted is True
    assert res.source == "disabled"
    with pytest.raises(RuntimeError):
        guard.enroll(np.ones(16_000, dtype=np.float32), 16_000)


def test_mask_non_primary_audio_silences_bystander_prefix_in_mixed_segment(
    tmp_path: Path,
) -> None:
    model_file = tmp_path / "speaker.onnx"
    model_file.write_bytes(b"fake")
    fake_sherpa = _fake_sherpa_with_mapping(
        lambda wav: [1.0, 0.0] if float(np.mean(wav)) >= 0 else [0.0, 1.0]
    )
    guard = SpeakerGuard(
        model_path=model_file,
        similarity_threshold=0.35,
        sherpa_module=fake_sherpa,
    )
    guard.enroll(np.full(16_000 * 2, 0.05, dtype=np.float32), 16_000)

    # 3s bystander (-0.05) immediately followed by 3s primary (+0.05) with zero pause
    mixed = np.concatenate(
        [
            np.full(16_000 * 3, -0.05, dtype=np.float32),
            np.full(16_000 * 3, 0.05, dtype=np.float32),
        ]
    )
    res = guard.mask_non_primary_audio(mixed, 16_000)
    assert res.accepted is True
    assert res.source == "enrolled_masked"
    assert 0.35 <= res.kept_ratio <= 0.70
    # Compacted output drops the bystander prefix and keeps the primary audio
    assert res.samples.size < mixed.size
    assert float(np.mean(res.samples[-16_000 * 2 :])) > 0.045


def test_mask_non_primary_audio_uses_guide_samples_to_preserve_target_audio(
    tmp_path: Path,
) -> None:
    model_file = tmp_path / "speaker.onnx"
    model_file.write_bytes(b"fake")
    fake_sherpa = _fake_sherpa_with_mapping(
        lambda wav: [1.0, 0.0] if float(np.mean(wav)) >= 0 else [0.0, 1.0]
    )
    guard = SpeakerGuard(
        model_path=model_file,
        similarity_threshold=0.35,
        sherpa_module=fake_sherpa,
    )
    guard.enroll(np.full(16_000 * 2, 0.05, dtype=np.float32), 16_000)

    # Simulate denoised target whose speaker features drifted (-0.02),
    # while raw guide audio still matches the enrolled primary speaker (+0.05).
    target = np.full(16_000 * 2, -0.02, dtype=np.float32)
    guide = np.full(16_000 * 2, 0.05, dtype=np.float32)

    res = guard.mask_non_primary_audio(target, 16_000, guide_samples=guide)
    assert res.accepted is True
    assert res.kept_ratio == pytest.approx(1.0)
    assert np.array_equal(res.samples, target)


def test_mask_non_primary_audio_uses_guide_samples_for_windowed_long_segment(
    tmp_path: Path,
) -> None:
    model_file = tmp_path / "speaker.onnx"
    model_file.write_bytes(b"fake")
    fake_sherpa = _fake_sherpa_with_mapping(
        lambda wav: [1.0, 0.0] if float(np.mean(wav)) >= 0 else [0.0, 1.0]
    )
    guard = SpeakerGuard(
        model_path=model_file,
        similarity_threshold=0.35,
        sherpa_module=fake_sherpa,
    )
    guard.enroll(np.full(16_000 * 2, 0.05, dtype=np.float32), 16_000)

    # 6s mixed segment: guide has 3s bystander (-0.05) + 3s primary (+0.05),
    # while target is uniformly drifted (-0.02) so only guide can separate them.
    guide = np.concatenate(
        [
            np.full(16_000 * 3, -0.05, dtype=np.float32),
            np.full(16_000 * 3, 0.05, dtype=np.float32),
        ]
    )
    target = np.full(16_000 * 6, -0.02, dtype=np.float32)

    res = guard.mask_non_primary_audio(target, 16_000, guide_samples=guide)
    assert res.accepted is True
    assert res.source == "enrolled_masked"
    assert 0.35 <= res.kept_ratio <= 0.70
    assert res.samples.size < target.size
    # Kept audio comes from target (-0.02), not guide (+0.05)
    assert float(np.mean(res.samples[-16_000 * 2 :])) < -0.015



