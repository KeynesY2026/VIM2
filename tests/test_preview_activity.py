import numpy as np
import pytest

from vim2.audio import AudioArtifact


def test_activity_does_not_reprocess_overlapping_snapshots(monkeypatch):
    from vim2.preview import PreviewActivity

    calls = []
    monkeypatch.setattr(
        "webrtcvad.Vad.is_speech",
        lambda self, data, rate: calls.append(data) or any(data),
    )
    activity = PreviewActivity()
    speech = np.full(1_000, 0.01, dtype=np.float32)
    activity.observe(AudioArtifact(speech, 16_000))
    assert activity.last_speech_frame == 960
    assert len(calls) == 2
    activity.observe(AudioArtifact(np.concatenate((speech, np.zeros(440))), 16_000))
    assert len(calls) == 3
    assert activity.last_speech_frame == 1440
    activity.observe(AudioArtifact(np.zeros(16_000), 16_000, start_frame=1440))
    assert activity.last_speech_frame == 1440


def test_activity_preserves_quiet_samples_instead_of_energy_gating(monkeypatch):
    from vim2.preview import PreviewActivity

    frames = []
    monkeypatch.setattr(
        "webrtcvad.Vad.is_speech",
        lambda self, data, rate: frames.append(data) or True,
    )
    activity = PreviewActivity()
    activity.observe(AudioArtifact(np.full(480, 0.0001), 16_000, start_frame=32_000))
    assert any(frames[0])
    assert activity.last_speech_frame == 32_480


def test_activity_real_vad_does_not_mark_digital_silence_as_speech():
    from vim2.preview import PreviewActivity

    activity = PreviewActivity()
    activity.observe(AudioArtifact(np.zeros(16_000, dtype=np.float32), 16_000))
    assert activity.last_speech_frame == 0


def test_activity_rejects_unsupported_sample_rate():
    from vim2.preview import PreviewActivity

    with pytest.raises(ValueError, match="16000"):
        PreviewActivity().observe(AudioArtifact(np.zeros(480), 48_000))


def test_first_preview_collects_one_second_before_inference():
    from vim2.preview import DraftPreviewPolicy

    policy = DraftPreviewPolicy()
    assert not policy.should_run(AudioArtifact(np.zeros(8_000), 16_000), 0.5)
    assert policy.should_run(AudioArtifact(np.zeros(16_000), 16_000), 1.0)


def test_slow_preview_gets_rest_proportional_to_inference_cost(monkeypatch):
    from vim2.preview import DraftPreviewPolicy

    monkeypatch.setattr("webrtcvad.Vad.is_speech", lambda self, data, rate: any(data))
    policy = DraftPreviewPolicy()
    first = AudioArtifact(np.full(16_000, 0.01), 16_000)
    assert policy.should_run(first, 1.0)
    policy.completed(first, 7.0, success=True)
    recent = AudioArtifact(np.full(16_000, 0.01), 16_000, start_frame=160_000)
    assert not policy.should_run(recent, 10.99)
    assert policy.should_run(recent, 11.0)


def test_silence_audit_does_not_redecode_old_speech_still_in_window(monkeypatch):
    from vim2.preview import DraftPreviewPolicy

    monkeypatch.setattr("webrtcvad.Vad.is_speech", lambda self, data, rate: any(data))
    policy = DraftPreviewPolicy()
    samples = np.concatenate((np.full(16_000, 0.01), np.zeros(59 * 16_000)))
    first = AudioArtifact(samples[:16_000], 16_000)
    assert policy.should_run(first, 1.0)
    policy.completed(first, 1.0, success=True)
    tail = AudioArtifact(samples[:6 * 16_000], 16_000)
    assert policy.should_run(tail, 6.0)
    policy.completed(tail, 6.0, success=True)
    assert not policy.should_run(AudioArtifact(samples[:21 * 16_000], 16_000), 21.0)


def test_policy_accepts_incremental_slices_for_initial_one_second_gate():
    from vim2.preview import DraftPreviewPolicy

    policy = DraftPreviewPolicy()
    first_half = AudioArtifact(np.zeros(8_000, dtype=np.float32), 16_000, start_frame=0)
    assert not policy.should_run(first_half, 0.5)
    assert policy.next_frame == 7_680
    second_half = AudioArtifact(
        np.zeros(8_320, dtype=np.float32), 16_000, start_frame=policy.next_frame
    )
    assert policy.should_run(second_half, 1.0)


def test_energy_activity_tracks_speech_and_signal_without_webrtcvad(monkeypatch):
    import sys

    from vim2.preview import EnergyPreviewActivity

    monkeypatch.setitem(sys.modules, "webrtcvad", None)
    activity = EnergyPreviewActivity()

    silence = AudioArtifact(np.zeros(960, dtype=np.float32), 16_000, start_frame=0)
    activity.observe(silence)
    assert activity.next_frame == 960
    assert activity.last_speech_frame == 0
    assert activity.last_signal_frame == 0

    quiet = AudioArtifact(
        np.full(480, 0.0005, dtype=np.float32), 16_000, start_frame=960
    )
    activity.observe(quiet)
    assert activity.next_frame == 1_440
    assert activity.last_speech_frame == 0
    assert activity.last_signal_frame == 1_440

    speech = AudioArtifact(
        np.full(1_000, 0.02, dtype=np.float32), 16_000, start_frame=1_440
    )
    activity.observe(speech)
    assert activity.next_frame == 2_400
    assert activity.last_speech_frame == 2_400
    assert activity.last_signal_frame == 2_400


def test_energy_activity_validates_sample_rate_and_finite_samples():
    from vim2.preview import EnergyPreviewActivity

    with pytest.raises(ValueError, match="16000"):
        EnergyPreviewActivity().observe(AudioArtifact(np.zeros(480), 48_000))

    bad = np.zeros(480, dtype=np.float32)
    bad[10] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        EnergyPreviewActivity().observe(AudioArtifact(bad, 16_000))


def test_cpu_preview_policy_enforces_min_duration_rest_backoff_and_silence_gating(
    monkeypatch,
):
    import sys

    from vim2.preview import CpuPreviewPolicy

    monkeypatch.setitem(sys.modules, "webrtcvad", None)
    policy = CpuPreviewPolicy()

    # Initial minimum 1.0 s guard
    assert not policy.should_run(
        AudioArtifact(np.full(8_000, 0.02, dtype=np.float32), 16_000), 0.5
    )
    first = AudioArtifact(np.full(16_000, 0.02, dtype=np.float32), 16_000)
    assert policy.should_run(first, 1.0)
    # Slow inference: duration = 2.2s -> rest = 2.2 / 0.55 - 2.2 = 1.8s -> next_at = 5.0
    policy.completed(first, 3.2, success=True)

    speech_next = AudioArtifact(
        np.full(16_000, 0.02, dtype=np.float32), 16_000, start_frame=32_000
    )
    assert not policy.should_run(speech_next, 4.99)
    assert policy.should_run(speech_next, 5.0)
    # Completed with speech followed by > 0.8s silence so flush_pending becomes False
    trailing_silence = AudioArtifact(
        np.concatenate(
            (
                np.full(16_000, 0.02, dtype=np.float32),
                np.zeros(16_000, dtype=np.float32),
            )
        ),
        16_000,
        start_frame=32_000,
    )
    policy.completed(trailing_silence, 5.2, success=True)

    # Digital silence is skipped even after rest and audit windows
    quiet_zero = AudioArtifact(
        np.zeros(16_000, dtype=np.float32), 16_000, start_frame=64_000
    )
    assert not policy.should_run(quiet_zero, 7.0)
    assert not policy.should_run(quiet_zero, 20.0)

    # Sub-threshold non-zero signal triggers periodic audit after AUDIT_SECONDS (12s)
    quiet_signal = AudioArtifact(
        np.full(16_000, 0.0005, dtype=np.float32), 16_000, start_frame=80_000
    )
    assert not policy.should_run(quiet_signal, 17.19)
    assert policy.should_run(quiet_signal, 17.2)
