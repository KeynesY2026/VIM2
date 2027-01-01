import io
import json
from pathlib import Path
import threading
import zipfile

import numpy as np
import pytest

from vim2.audio import AudioArtifact
from vim2.models import ModelId
from vim2.session import (
    MAX_PREVIEW_SECONDS,
    FinalRecognitionError,
    VoiceSession,
)
from vim2.state import AppState, StateMachine


class FakeRecorder:
    def __init__(self, artifact: AudioArtifact) -> None:
        self.artifact = artifact
        self.started = False
        self.discarded: list[AudioArtifact] = []
        self.stop_error: Exception | None = None
        self.seal_error: Exception | None = None
        self.slice_error: Exception | None = None
        self.snapshots: list[AudioArtifact] = []
        self.snapshot_max_seconds: list[int | None] = []
        self.slices: list[tuple[AudioArtifact, int, AudioArtifact]] = []
        self.seal_calls = 0

    def start(self) -> None:
        self.started = True

    def stop(self) -> AudioArtifact:
        if self.stop_error:
            raise self.stop_error
        return self.artifact

    def seal(self) -> None:
        if self.seal_error:
            raise self.seal_error
        self.seal_calls += 1
        self.started = False

    def snapshot(
        self, max_seconds: int | None = None
    ) -> AudioArtifact:
        self.snapshot_max_seconds.append(max_seconds)
        frame_count = (
            self.snapshots[-1].frame_count + 16_000
            if self.snapshots
            else 160_000
        )
        snapshot = AudioArtifact(
            samples=np.zeros(frame_count, dtype=np.float32),
            sample_rate=self.artifact.sample_rate,
        )
        self.snapshots.append(snapshot)
        return snapshot

    def slice_from(
        self, artifact: AudioArtifact, start_frame: int
    ) -> AudioArtifact:
        if self.slice_error:
            raise self.slice_error
        tail = AudioArtifact(
            samples=artifact.samples[start_frame:],
            sample_rate=artifact.sample_rate,
            warnings=artifact.warnings,
            start_frame=artifact.start_frame + start_frame,
        )
        self.slices.append((artifact, start_frame, tail))
        return tail

    def cancel(self) -> None:
        self.started = False

    def discard(self, artifact: AudioArtifact) -> None:
        self.discarded.append(artifact)


class FakeRecognizer:
    def __init__(self, responses: list[str | Exception]) -> None:
        self.responses = responses
        self.calls: list[tuple[AudioArtifact, ModelId]] = []

    def debug_context(self) -> dict[str, object]:
        return {"hotwords": ["VIM2"], "draft_tokens": [1, 2, 151645]}

    def transcribe(
        self,
        artifact: AudioArtifact,
        model_id: ModelId,
        *,
        cancel_event: threading.Event | None = None,
    ) -> str:
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("cancelled")
        self.calls.append((artifact, model_id))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class FakePaster:
    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []

    def paste(self, text: str, target_window: int) -> None:
        self.calls.append((text, target_window))


def _ready_machine() -> StateMachine:
    machine = StateMachine()
    machine.transition_to(AppState.MODEL_LOADING)
    machine.transition_to(AppState.READY)
    return machine


def _artifact(tmp_path) -> AudioArtifact:
    del tmp_path
    return AudioArtifact(np.zeros(16_000, dtype=np.float32), 16_000)


def _long_artifact(tmp_path) -> AudioArtifact:
    del tmp_path
    return AudioArtifact(np.zeros(960_000, dtype=np.float32), 16_000)


class DraftRecognizer(FakeRecognizer):
    supports_live_draft = True

    def __init__(self, responses):
        super().__init__(responses)
        self.resets = 0
        self.preview_calls = 0
        self.final_calls = 0

    def reset_live_draft(self):
        self.resets += 1

    def transcribe_preview(self, artifact, model_id, *, cancel_event=None):
        self.preview_calls += 1
        return self.transcribe(artifact, model_id, cancel_event=cancel_event)

    def transcribe_final(self, artifact, model_id):
        self.final_calls += 1
        return self.transcribe(artifact, model_id)


def test_draft_session_uses_bounded_context_and_verifies_whole_audio_without_seams(tmp_path):
    artifact = _long_artifact(tmp_path)
    recorder = FakeRecorder(artifact)
    recognizer = DraftRecognizer(["old.", "corrected final."])
    session = VoiceSession(_ready_machine(), recorder, recognizer, FakePaster())
    session.start(target_window=42, model_id=ModelId.GPU)
    assert session.preview() == "old."
    assert recorder.snapshot_max_seconds == [60]
    assert session.stop() == "corrected final."
    assert recorder.slices == []
    assert recognizer.calls[-1][0] is artifact
    assert recognizer.preview_calls == recognizer.final_calls == 1
    assert recognizer.resets == 2


def test_draft_preview_rests_after_completion_and_stop_never_waits(tmp_path, monkeypatch):
    monkeypatch.setattr("webrtcvad.Vad.is_speech", lambda self, data, rate: any(data))
    now = [0.5]
    monkeypatch.setattr("vim2.session.monotonic", lambda: now[0], raising=False)
    recorder = FakeRecorder(_long_artifact(tmp_path))
    recorder.snapshot = lambda max_seconds=None: AudioArtifact(
        np.full(16_000, 0.1, dtype=np.float32), 16_000,
        start_frame=int(now[0] * 16_000),
    )
    recognizer = DraftRecognizer(["first", "second", "final"])
    session = VoiceSession(_ready_machine(), recorder, recognizer, FakePaster())
    session.start(target_window=42, model_id=ModelId.GPU)
    assert session.preview() == "first"
    now[0] = 5.49
    assert session.preview() is None
    now[0] = 5.5
    assert session.preview() == "second"
    assert session.stop() == "final"
    assert recognizer.preview_calls == 2
    assert recognizer.calls[-1][0] is recorder.artifact


def test_draft_preview_flushes_pause_once_then_skips_silence(tmp_path, monkeypatch):
    monkeypatch.setattr("webrtcvad.Vad.is_speech", lambda self, data, rate: any(data))
    now = [1.0]
    monkeypatch.setattr("vim2.session.monotonic", lambda: now[0], raising=False)
    recorder = FakeRecorder(_long_artifact(tmp_path))
    audio = np.concatenate((
        np.full(16_000, 0.1, dtype=np.float32),
        np.zeros(15 * 16_000, dtype=np.float32),
    ))
    recorder.snapshot = lambda max_seconds=None: AudioArtifact(
        audio[max(0, int(now[0] * 16_000) - 15 * 16_000):int(now[0] * 16_000)],
        16_000,
        start_frame=max(0, int(now[0] * 16_000) - 15 * 16_000),
    )
    recognizer = DraftRecognizer(["first", "sentence end"])
    session = VoiceSession(_ready_machine(), recorder, recognizer, FakePaster())
    session.start(target_window=42, model_id=ModelId.GPU)
    assert session.preview() == "first"
    now[0] = 6.0
    assert session.preview() == "sentence end"
    now[0] = 11.0
    assert session.preview() is None
    now[0] = 16.0
    assert session.preview() is None
    assert recognizer.preview_calls == 2
    assert session.state is AppState.RECORDING


def test_draft_preview_error_is_throttled_but_retry_keeps_full_audio(tmp_path, monkeypatch):
    now = [1.0]
    monkeypatch.setattr("vim2.session.monotonic", lambda: now[0], raising=False)
    recorder = FakeRecorder(_long_artifact(tmp_path))
    recognizer = DraftRecognizer([RuntimeError("preview failed"), "recovered"])
    session = VoiceSession(_ready_machine(), recorder, recognizer, FakePaster())
    session.start(target_window=42, model_id=ModelId.GPU)
    with pytest.raises(RuntimeError, match="preview failed"):
        session.preview()
    now[0] = 2.0
    assert session.preview() is None
    assert session.stop() == "recovered"
    assert recognizer.calls[-1][0] is recorder.artifact


def test_draft_preview_keeps_five_second_cadence_and_rest_after_completion(tmp_path, monkeypatch):
    now = [1.0]
    monkeypatch.setattr("vim2.session.monotonic", lambda: now[0], raising=False)
    monkeypatch.setattr("webrtcvad.Vad.is_speech", lambda self, data, rate: any(data))
    recorder = FakeRecorder(_long_artifact(tmp_path))
    recorder.snapshot = lambda max_seconds=None: AudioArtifact(
        np.full(16_000, 0.1, dtype=np.float32), 16_000,
        start_frame=int(now[0] * 16_000),
    )

    class SlowRecognizer(DraftRecognizer):
        def transcribe_preview(self, *args, **kwargs):
            now[0] += 2.0
            return super().transcribe_preview(*args, **kwargs)

    recognizer = SlowRecognizer(["first", "second"])
    session = VoiceSession(_ready_machine(), recorder, recognizer, FakePaster())
    session.start(target_window=42, model_id=ModelId.GPU)
    assert session.preview() == "first"
    now[0] = 5.99
    assert session.preview() is None
    now[0] = 6.0
    assert session.preview() == "second"


def test_draft_preview_resumes_after_long_pause_and_audits_missed_quiet_speech(
    tmp_path, monkeypatch
):
    now = [1.0]
    monkeypatch.setattr("vim2.session.monotonic", lambda: now[0], raising=False)
    monkeypatch.setattr("webrtcvad.Vad.is_speech", lambda self, data, rate: any(data))
    recorder = FakeRecorder(_long_artifact(tmp_path))
    recorder.snapshot = lambda max_seconds=None: AudioArtifact(
        np.full(16_000, 0.0001 if now[0] == 76.0 else 0.1, dtype=np.float32),
        16_000, start_frame=int(now[0] * 16_000),
    )
    recognizer = DraftRecognizer(["first", "resumed", "quiet audit"])
    session = VoiceSession(_ready_machine(), recorder, recognizer, FakePaster())
    session.start(target_window=42, model_id=ModelId.GPU)
    assert session.preview() == "first"
    now[0] = 61.0
    assert session.preview() == "resumed"
    monkeypatch.setattr("webrtcvad.Vad.is_speech", lambda self, data, rate: False)
    now[0] = 66.0
    assert session.preview() == "quiet audit"  # One sentence-end flush.
    recognizer.responses.append("quiet audit")
    now[0] = 76.0
    assert session.preview() is None
    now[0] = 81.0
    assert session.preview() == "quiet audit"


def test_missing_gpu_vad_does_not_leave_microphone_open(tmp_path, monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "webrtcvad", None)
    recorder = FakeRecorder(_long_artifact(tmp_path))
    session = VoiceSession(
        _ready_machine(), recorder, DraftRecognizer([]), FakePaster()
    )
    with pytest.raises(RuntimeError, match="webrtcvad-wheels"):
        session.start(target_window=42, model_id=ModelId.GPU)
    assert not recorder.started
    assert session.state is AppState.READY


def test_five_minute_pause_skips_inference_but_keeps_entire_final_audio(monkeypatch):
    now = [1.0]
    monkeypatch.setattr("vim2.session.monotonic", lambda: now[0])
    monkeypatch.setattr("webrtcvad.Vad.is_speech", lambda self, data, rate: any(data))
    source = np.concatenate((
        np.full(16_000, 0.01, dtype=np.float32),
        np.zeros(299 * 16_000, dtype=np.float32),
    ))
    full = AudioArtifact(source, 16_000)
    recorder = FakeRecorder(full)

    def snapshot(max_seconds=None):
        end = int(now[0] * 16_000)
        start = max(0, end - max_seconds * 16_000)
        return AudioArtifact(source[start:end], 16_000, start_frame=start)

    recorder.snapshot = snapshot
    recognizer = DraftRecognizer(["first", "sentence end", "final"])
    session = VoiceSession(_ready_machine(), recorder, recognizer, FakePaster())
    session.start(target_window=42, model_id=ModelId.GPU)
    assert session.preview() == "first"
    now[0] = 6.0
    assert session.preview() == "sentence end"
    for half_second in range(13, 601):
        now[0] = half_second / 2
        assert session.preview() is None
    assert recognizer.preview_calls == 2
    assert session.stop() == "final"
    assert recognizer.calls[-1][0] is full
    assert full.frame_count == 4_800_000


def test_draft_retry_clears_old_tokens_but_preserves_failed_recording(tmp_path):
    artifact = _artifact(tmp_path)
    recorder = FakeRecorder(artifact)
    recognizer = DraftRecognizer([RuntimeError("failed"), "retry"])
    session = VoiceSession(_ready_machine(), recorder, recognizer, FakePaster())
    session.start(target_window=42, model_id=ModelId.GPU)
    with pytest.raises(FinalRecognitionError):
        session.stop()
    assert recorder.discarded == []
    assert session.retry() == "retry"
    assert recognizer.resets == 3
    assert [call[0] for call in recognizer.calls] == [artifact, artifact]


def test_cancelling_draft_recording_clears_session_tokens(tmp_path):
    recognizer = DraftRecognizer([])
    session = VoiceSession(
        _ready_machine(), FakeRecorder(_artifact(tmp_path)), recognizer, FakePaster()
    )
    session.start(target_window=42, model_id=ModelId.GPU)
    session.cancel()
    assert recognizer.resets == 2


def test_final_recognition_uses_complete_recording_then_pastes_and_deletes(
    tmp_path: Path,
) -> None:
    artifact = _artifact(tmp_path)
    recorder = FakeRecorder(artifact)
    recognizer = FakeRecognizer(["最终文本"])
    paster = FakePaster()
    session = VoiceSession(_ready_machine(), recorder, recognizer, paster)

    session.start(target_window=42, model_id=ModelId.GPU)
    result = session.stop()

    assert result == "最终文本"
    assert recognizer.calls == [(artifact, ModelId.GPU)]
    assert paster.calls == [("最终文本", 42)]
    assert recorder.discarded == [artifact]
    assert session.state is AppState.READY


def test_final_output_adds_spaces_between_chinese_and_english(
    tmp_path: Path,
) -> None:
    artifact = _artifact(tmp_path)
    paster = FakePaster()
    session = VoiceSession(
        _ready_machine(),
        FakeRecorder(artifact),
        FakeRecognizer(["使用VS Code处理API请求，部署 Kubernetes服务"]),
        paster,
    )

    session.start(target_window=42, model_id=ModelId.GPU)
    result = session.stop()

    assert result == "使用 VS Code 处理 API 请求，部署 Kubernetes 服务"
    assert paster.calls == [
        ("使用 VS Code 处理 API 请求，部署 Kubernetes 服务", 42)
    ]


def test_final_output_uses_injected_text_postprocessor(
    tmp_path: Path,
) -> None:
    class PrefixPostProcessor:
        def process(self, text: str) -> str:
            return f"processed: {text}"

    artifact = _artifact(tmp_path)
    session = VoiceSession(
        _ready_machine(),
        FakeRecorder(artifact),
        FakeRecognizer(["one hundred files"]),
        FakePaster(),
        text_postprocessor=PrefixPostProcessor(),
    )

    session.start(target_window=42, model_id=ModelId.GPU)

    assert session.stop() == "processed: one hundred files"


def test_empty_result_does_not_touch_clipboard(tmp_path: Path) -> None:
    artifact = _artifact(tmp_path)
    paster = FakePaster()
    session = VoiceSession(
        _ready_machine(),
        FakeRecorder(artifact),
        FakeRecognizer(["  "]),
        paster,
    )

    session.start(target_window=42, model_id=ModelId.GPU)

    assert session.stop() == ""
    assert paster.calls == []
    assert session.state is AppState.READY


def test_failed_recognition_retains_audio_and_retry_uses_original_model(
    tmp_path: Path,
) -> None:
    artifact = _artifact(tmp_path)
    recorder = FakeRecorder(artifact)
    recognizer = FakeRecognizer([RuntimeError("CUDA OOM"), "retry result"])
    session = VoiceSession(
        _ready_machine(),
        recorder,
        recognizer,
        FakePaster(),
        tail_overlap_seconds=5,
    )
    session.start(target_window=7, model_id=ModelId.CPU)

    with pytest.raises(FinalRecognitionError, match="CUDA OOM"):
        session.stop()

    assert artifact not in recorder.discarded
    assert session.state is AppState.RETRY_PENDING

    assert session.retry() == "retry result"
    assert recognizer.calls == [
        (artifact, ModelId.CPU),
        (artifact, ModelId.CPU),
    ]
    assert artifact in recorder.discarded
    assert session.state is AppState.READY


def test_export_failed_recording_preserves_exact_audio_and_failure_context(tmp_path):
    import soundfile

    from vim2.draft import GpuGenerationLimitError

    samples = np.array([0.0, 0.12345678, -0.75, 1.125], dtype=np.float32)
    artifact = AudioArtifact(samples, 16_000, ("input overflow",))
    recorder = FakeRecorder(artifact)
    paster = FakePaster()
    session = VoiceSession(
        _ready_machine(), recorder,
        FakeRecognizer([GpuGenerationLimitError([3, 4]), "recovered"]), paster,
    )
    session.start(target_window=7, model_id=ModelId.GPU)
    with pytest.raises(FinalRecognitionError):
        session.stop()
    assert list(tmp_path.iterdir()) == []

    destination = tmp_path / "failure.zip"
    session.export_failed_recording(destination)

    with zipfile.ZipFile(destination) as archive:
        assert set(archive.namelist()) == {"audio.wav", "metadata.json"}
        wav = io.BytesIO(archive.read("audio.wav"))
        assert soundfile.info(wav).subtype == "FLOAT"
        wav.seek(0)
        restored, rate = soundfile.read(wav, dtype="float32")
        np.testing.assert_array_equal(restored, samples)
        assert rate == 16_000
        details = json.loads(archive.read("metadata.json"))
    assert details["schema_version"] == 1
    assert details["model_id"] == ModelId.GPU.value
    assert details["audio"]["frames"] == 4
    assert details["audio"]["warnings"] == ["input overflow"]
    assert details["recognizer"]["hotwords"] == ["VIM2"]
    assert details["recognizer"]["draft_tokens"] == [1, 2, 151645]
    assert details["error"]["type"] == "GpuGenerationLimitError"
    assert details["error"]["generated_tokens"] == [3, 4]
    assert "generation limit" in details["error"]["message"]
    assert "GpuGenerationLimitError" in details["error"]["traceback"]
    assert details["failed_at"]
    assert details["environment"]["python"]
    assert session.state is AppState.RETRY_PENDING
    assert recorder.discarded == []
    assert paster.calls == []
    assert session.retry() == "recovered"
    assert destination.is_file()
    with pytest.raises(RuntimeError, match="failed recording"):
        session.export_failed_recording(tmp_path / "not-failed.zip")


def test_export_write_failure_preserves_existing_file_and_pending_audio(
    tmp_path, monkeypatch,
):
    import soundfile

    artifact = _artifact(tmp_path)
    session = VoiceSession(
        _ready_machine(), FakeRecorder(artifact),
        FakeRecognizer([RuntimeError("decode failed"), "recovered"]), FakePaster(),
    )
    session.start(target_window=7, model_id=ModelId.GPU)
    with pytest.raises(FinalRecognitionError):
        session.stop()
    destination = tmp_path / "failure.zip"
    destination.write_bytes(b"existing export")

    def fail_write(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(soundfile, "write", fail_write)
    with pytest.raises(OSError, match="disk full"):
        session.export_failed_recording(destination)

    assert destination.read_bytes() == b"existing export"
    assert list(tmp_path.iterdir()) == [destination]
    assert session.state is AppState.RETRY_PENDING
    assert session.retry() == "recovered"


def test_wav_export_survives_metadata_serialization_failure(tmp_path):
    import soundfile

    artifact = AudioArtifact(
        np.array([0.12345678, -0.75, 1.125], dtype=np.float32), 16000
    )
    recognizer = FakeRecognizer([RuntimeError("failed"), "recovered"])
    recognizer.debug_context = lambda: {"unserializable": object()}
    recorder = FakeRecorder(artifact)
    session = VoiceSession(_ready_machine(), recorder, recognizer, FakePaster())
    session.start(target_window=7, model_id=ModelId.GPU)
    with pytest.raises(FinalRecognitionError):
        session.stop()
    with pytest.raises(TypeError):
        session.export_failed_recording(tmp_path / "failure.zip")
    destination = tmp_path / "audio.wav"
    session.export_failed_recording(destination, audio_only=True)
    restored, rate = soundfile.read(destination, dtype="float32")
    np.testing.assert_array_equal(restored, artifact.samples)
    assert rate == 16000
    assert soundfile.info(destination).subtype == "FLOAT"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["audio.wav"]
    assert recorder.discarded == []
    assert session.retry() == "recovered"


def test_wav_write_failure_preserves_destination_and_retry(tmp_path, monkeypatch):
    import soundfile

    recorder = FakeRecorder(_artifact(tmp_path))
    session = VoiceSession(
        _ready_machine(), recorder,
        FakeRecognizer([RuntimeError("failed"), "recovered"]), FakePaster(),
    )
    session.start(target_window=7, model_id=ModelId.GPU)
    with pytest.raises(FinalRecognitionError):
        session.stop()
    destination = tmp_path / "audio.wav"
    destination.write_bytes(b"existing")

    def fail_write(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(soundfile, "write", fail_write)
    with pytest.raises(OSError, match="disk full"):
        session.export_failed_recording(destination, audio_only=True)
    assert destination.read_bytes() == b"existing"
    assert list(tmp_path.iterdir()) == [destination]
    assert recorder.discarded == []
    assert session.retry() == "recovered"


def test_discarded_failure_cannot_be_exported(tmp_path):
    session = VoiceSession(
        _ready_machine(), FakeRecorder(_artifact(tmp_path)),
        FakeRecognizer([RuntimeError("failed")]), FakePaster(),
    )
    session.start(target_window=7, model_id=ModelId.GPU)
    with pytest.raises(FinalRecognitionError):
        session.stop()
    session.cancel()

    with pytest.raises(RuntimeError, match="failed recording"):
        session.export_failed_recording(tmp_path / "discarded.zip")
    assert list(tmp_path.iterdir()) == []


def test_cancel_during_recording_never_recognizes_or_pastes(
    tmp_path: Path,
) -> None:
    recorder = FakeRecorder(_artifact(tmp_path))
    recognizer = FakeRecognizer(["unexpected"])
    paster = FakePaster()
    session = VoiceSession(_ready_machine(), recorder, recognizer, paster)
    session.start(target_window=7, model_id=ModelId.GPU)

    session.cancel()

    assert recognizer.calls == []
    assert paster.calls == []
    assert session.state is AppState.READY


def test_live_preview_uses_selected_model_and_keeps_recording(
    tmp_path: Path,
) -> None:
    recorder = FakeRecorder(_artifact(tmp_path))
    recognizer = FakeRecognizer(["临时文本"])
    session = VoiceSession(
        _ready_machine(),
        recorder,
        recognizer,
        FakePaster(),
        tail_overlap_seconds=5,
    )
    session.start(target_window=7, model_id=ModelId.CPU)

    preview = session.preview()

    assert preview == "临时文本"
    assert recognizer.calls[0][1] is ModelId.CPU
    assert recognizer.calls[0][0] in recorder.discarded
    assert session.state is AppState.RECORDING


def test_live_preview_uses_stable_checkpoint_tail_before_window_limit(
    tmp_path: Path,
) -> None:
    recorder = FakeRecorder(_long_artifact(tmp_path))
    recorder.snapshots = [
        AudioArtifact(np.zeros(144_000, dtype=np.float32), 16_000)
    ]
    recognizer = FakeRecognizer(
        [
            "第一句。第二句。第三句还没说完",
            "第一句。第二句。第三句。第四句还没说完",
        ]
    )
    session = VoiceSession(
        _ready_machine(),
        recorder,
        recognizer,
        FakePaster(),
        preview_window_seconds=12,
    )
    session.start(target_window=7, model_id=ModelId.CPU)

    assert session.preview() == "第一句。第二句。第三句还没说完"
    assert session.preview() == "第一句。第二句。第三句。第四句还没说完"

    complete, start_frame, tail = recorder.slices[-1]
    assert complete.frame_count == 176_000
    assert start_frame == 80_000
    assert tail.frame_count == 96_000
    assert recognizer.calls[-1] == (tail, ModelId.CPU)


def test_long_live_preview_only_transcribes_bounded_recent_audio(
    tmp_path: Path,
) -> None:
    artifact = _long_artifact(tmp_path)
    recorder = FakeRecorder(artifact)
    recorder.snapshots = [
        AudioArtifact(np.zeros(640_000, dtype=np.float32), 16_000)
    ]
    recognizer = FakeRecognizer(["最近的文本", "完整文本"])
    session = VoiceSession(
        _ready_machine(),
        recorder,
        recognizer,
        FakePaster(),
        preview_window_seconds=8,
    )
    session.start(target_window=7, model_id=ModelId.CPU)

    assert session.preview() == "最近的文本"

    assert recorder.snapshot_max_seconds == [8]
    complete, start_frame, window = recorder.slices[0]
    assert complete.frame_count == 656_000
    assert start_frame == complete.frame_count - (complete.sample_rate * 8)
    assert window.duration_seconds == 8
    assert recognizer.calls == [(window, ModelId.CPU)]
    assert window in recorder.discarded
    assert complete in recorder.discarded
    assert session.stop() == "完整文本"
    assert recognizer.calls[-1] == (artifact, ModelId.CPU)


def test_stable_checkpoint_uses_bounded_snapshot_absolute_end_frame(
    tmp_path: Path,
) -> None:
    recorder = FakeRecorder(_long_artifact(tmp_path))
    snapshots = iter(
        [
            AudioArtifact(np.zeros(96_000, dtype=np.float32), 16_000),
            AudioArtifact(
                np.zeros(128_000, dtype=np.float32),
                16_000,
                start_frame=32_000,
            ),
            AudioArtifact(
                np.zeros(128_000, dtype=np.float32),
                16_000,
                start_frame=64_000,
            ),
        ]
    )
    recorder.snapshot = lambda max_seconds=None: next(snapshots)
    session = VoiceSession(
        _ready_machine(),
        recorder,
        FakeRecognizer(
            [
                "第一句。第二句。未完成",
                "第一句。第二句。第三句。",
                "第一句。第二句。第三句。第四句。",
            ]
        ),
        FakePaster(),
    )
    session.start(target_window=7, model_id=ModelId.GPU)

    session.preview()
    session.preview()
    session.preview()

    assert session._stable_prefix.checkpoint is not None
    assert session._stable_prefix.checkpoint.prefix == "第一句。第二句。第三句。"
    assert session._stable_prefix.checkpoint.frame_count == 160_000


def test_bounded_snapshot_without_anchor_does_not_advance_checkpoint(
    tmp_path: Path,
) -> None:
    recorder = FakeRecorder(_long_artifact(tmp_path))
    snapshot = AudioArtifact(
        np.zeros(128_000, dtype=np.float32),
        16_000,
        start_frame=320_000,
    )
    recorder.snapshot = lambda max_seconds=None: snapshot
    session = VoiceSession(
        _ready_machine(), recorder, FakeRecognizer(["第一句。第二句。"]), FakePaster()
    )
    session.start(target_window=7, model_id=ModelId.GPU)

    session.preview()

    assert session._stable_prefix.checkpoint is None


def test_bounded_preview_merges_an_exact_stable_sentence_anchor(
    tmp_path: Path,
) -> None:
    artifact = _long_artifact(tmp_path)
    recorder = FakeRecorder(artifact)
    recorder.snapshots = [
        AudioArtifact(np.zeros(144_000, dtype=np.float32), 16_000),
    ]
    recognizer = FakeRecognizer(
        [
            "第一句。未完成",
            "第一句。变化",
            "第一句。继续",
            "第一句。第二句。",
        ]
    )
    session = VoiceSession(
        _ready_machine(),
        recorder,
        recognizer,
        FakePaster(),
        preview_window_seconds=12,
    )
    session.start(target_window=7, model_id=ModelId.GPU)
    for _ in range(3):
        session.preview()

    assert session.preview() == "第一句。第二句。"
    complete, start_frame, tail = recorder.slices[-1]
    assert complete.duration_seconds == 13
    assert start_frame == 112_000
    assert tail.duration_seconds == 6
    assert recognizer.calls[-1][0] is tail


def test_stop_after_live_preview_transcribes_complete_recording(
    tmp_path: Path,
) -> None:
    artifact = _artifact(tmp_path)
    recognizer = FakeRecognizer(["前半句", "前半句和最后一段"])
    paster = FakePaster()
    session = VoiceSession(
        _ready_machine(), FakeRecorder(artifact), recognizer, paster
    )
    session.start(target_window=7, model_id=ModelId.GPU)
    assert session.preview() == "前半句"

    result = session.stop()

    assert result == "前半句和最后一段"
    assert recognizer.calls[-1] == (artifact, ModelId.GPU)
    assert len(recognizer.calls) == 2
    assert paster.calls == [("前半句和最后一段", 7)]


def test_stable_prefix_uses_overlapped_tail_for_final_result(
    tmp_path: Path, monkeypatch,
) -> None:
    monkeypatch.setattr("vim2.session.MAX_PREVIEW_SECONDS", 90)
    artifact = _long_artifact(tmp_path)
    recorder = FakeRecorder(artifact)
    recorder.snapshots = [
        AudioArtifact(np.zeros(640_000, dtype=np.float32), 16_000)
    ]
    recognizer = FakeRecognizer(
        ["第一句。未完成", "第一句。变化", "第一句。继续", "第一句。最后一段。"]
    )
    paster = FakePaster()
    session = VoiceSession(_ready_machine(), recorder, recognizer, paster)
    session.start(target_window=7, model_id=ModelId.GPU)

    assert session.preview() == "第一句。未完成"
    assert session.preview() == "第一句。变化"
    assert session.preview() == "第一句。继续"
    result = session.stop()

    assert result == "第一句。最后一段。"
    complete, start_frame, tail = recorder.slices[-1]
    assert complete == artifact
    assert start_frame == 608_000
    assert recognizer.calls[-1] == (tail, ModelId.GPU)
    assert paster.calls == [("第一句。最后一段。", 7)]
    assert tail in recorder.discarded
    assert artifact in recorder.discarded


@pytest.mark.parametrize(
    "tail_response",
    ["没有锚点。", "第一句。中间。第一句。结尾。", "   "],
)
def test_unusable_tail_falls_back_to_complete_recording(
    tmp_path: Path, tail_response: str, monkeypatch
) -> None:
    monkeypatch.setattr("vim2.session.MAX_PREVIEW_SECONDS", 90)
    artifact = _long_artifact(tmp_path)
    recorder = FakeRecorder(artifact)
    recorder.snapshots = [
        AudioArtifact(np.zeros(640_000, dtype=np.float32), 16_000)
    ]
    recognizer = FakeRecognizer(
        [
            "第一句。未完成",
            "第一句。变化",
            "第一句。继续",
            tail_response,
            "第一句。完整尾段。",
        ]
    )
    paster = FakePaster()
    session = VoiceSession(_ready_machine(), recorder, recognizer, paster)
    session.start(target_window=7, model_id=ModelId.GPU)
    for _ in range(3):
        session.preview()

    result = session.stop()

    tail = recorder.slices[-1][2]
    assert result == "第一句。完整尾段。"
    assert recognizer.calls[-2:] == [
        (tail, ModelId.GPU),
        (artifact, ModelId.GPU),
    ]
    assert paster.calls == [("第一句。完整尾段。", 7)]
    assert tail in recorder.discarded
    assert artifact in recorder.discarded


def test_tail_recognition_error_falls_back_to_complete_recording(
    tmp_path: Path, monkeypatch,
) -> None:
    monkeypatch.setattr("vim2.session.MAX_PREVIEW_SECONDS", 90)
    artifact = _long_artifact(tmp_path)
    recorder = FakeRecorder(artifact)
    recorder.snapshots = [
        AudioArtifact(np.zeros(640_000, dtype=np.float32), 16_000)
    ]
    recognizer = FakeRecognizer(
        [
            "第一句。未完成",
            "第一句。变化",
            "第一句。继续",
            RuntimeError("tail failed"),
            "第一句。完整尾段。",
        ]
    )
    paster = FakePaster()
    session = VoiceSession(_ready_machine(), recorder, recognizer, paster)
    session.start(target_window=7, model_id=ModelId.GPU)
    session.preview()
    session.preview()
    session.preview()

    result = session.stop()

    tail = recorder.slices[-1][2]
    assert result == "第一句。完整尾段。"
    assert recognizer.calls[-2:] == [
        (tail, ModelId.GPU),
        (artifact, ModelId.GPU),
    ]
    assert paster.calls == [("第一句。完整尾段。", 7)]
    assert tail in recorder.discarded
    assert artifact in recorder.discarded


@pytest.mark.parametrize(
    "slice_error",
    [
        OSError("slice failed"),
        RuntimeError("slice failed"),
        ValueError("slice failed"),
        MemoryError("slice failed"),
    ],
)
def test_tail_slice_error_falls_back_to_complete_recording(
    tmp_path: Path, slice_error: Exception, monkeypatch
) -> None:
    monkeypatch.setattr("vim2.session.MAX_PREVIEW_SECONDS", 90)
    artifact = _long_artifact(tmp_path)
    recorder = FakeRecorder(artifact)
    recorder.snapshots = [
        AudioArtifact(np.zeros(640_000, dtype=np.float32), 16_000)
    ]
    recognizer = FakeRecognizer(
        [
            "第一句。未完成",
            "第一句。变化",
            "第一句。继续",
            "第一句。完整尾段。",
        ]
    )
    paster = FakePaster()
    session = VoiceSession(_ready_machine(), recorder, recognizer, paster)
    session.start(target_window=7, model_id=ModelId.GPU)
    for _ in range(3):
        session.preview()
    recorder.slice_error = slice_error

    result = session.stop()

    assert result == "第一句。完整尾段。"
    assert recognizer.calls[-1] == (artifact, ModelId.GPU)
    assert paster.calls == [("第一句。完整尾段。", 7)]
    assert artifact in recorder.discarded
    assert session.state is AppState.READY


def test_failed_tail_and_full_recognition_retries_complete_recording(
    tmp_path: Path, monkeypatch,
) -> None:
    monkeypatch.setattr("vim2.session.MAX_PREVIEW_SECONDS", 90)
    artifact = _long_artifact(tmp_path)
    recorder = FakeRecorder(artifact)
    recorder.snapshots = [
        AudioArtifact(np.zeros(640_000, dtype=np.float32), 16_000)
    ]
    recognizer = FakeRecognizer(
        [
            "第一句。未完成",
            "第一句。变化",
            "第一句。继续",
            RuntimeError("tail failed"),
            RuntimeError("full failed"),
            "第一句。重试成功。",
        ]
    )
    paster = FakePaster()
    session = VoiceSession(_ready_machine(), recorder, recognizer, paster)
    session.start(target_window=7, model_id=ModelId.GPU)
    for _ in range(3):
        session.preview()

    with pytest.raises(FinalRecognitionError, match="full failed"):
        session.stop()

    tail = recorder.slices[-1][2]
    assert tail in recorder.discarded
    assert artifact not in recorder.discarded
    assert session.state is AppState.RETRY_PENDING

    assert session.retry() == "第一句。重试成功。"
    assert recognizer.calls[-1] == (artifact, ModelId.GPU)
    assert paster.calls == [("第一句。重试成功。", 7)]
    assert artifact in recorder.discarded
    assert session.state is AppState.READY


def test_cancel_after_optimized_finalization_failure_cleans_audio(
    tmp_path: Path, monkeypatch,
) -> None:
    monkeypatch.setattr("vim2.session.MAX_PREVIEW_SECONDS", 90)
    artifact = _long_artifact(tmp_path)
    recorder = FakeRecorder(artifact)
    recorder.snapshots = [
        AudioArtifact(np.zeros(640_000, dtype=np.float32), 16_000)
    ]
    recognizer = FakeRecognizer(
        [
            "第一句。未完成",
            "第一句。变化",
            "第一句。继续",
            RuntimeError("tail failed"),
            RuntimeError("full failed"),
        ]
    )
    session = VoiceSession(
        _ready_machine(), recorder, recognizer, FakePaster()
    )
    session.start(target_window=7, model_id=ModelId.GPU)
    for _ in range(3):
        session.preview()
    with pytest.raises(FinalRecognitionError, match="full failed"):
        session.stop()

    tail = recorder.slices[-1][2]
    session.cancel()

    assert tail in recorder.discarded
    assert artifact in recorder.discarded
    assert session.state is AppState.READY


def test_shutdown_after_optimized_finalization_failure_cleans_audio(
    tmp_path: Path, monkeypatch,
) -> None:
    monkeypatch.setattr("vim2.session.MAX_PREVIEW_SECONDS", 90)
    artifact = _long_artifact(tmp_path)
    recorder = FakeRecorder(artifact)
    recorder.snapshots = [
        AudioArtifact(np.zeros(640_000, dtype=np.float32), 16_000)
    ]
    recognizer = FakeRecognizer(
        [
            "第一句。未完成",
            "第一句。变化",
            "第一句。继续",
            RuntimeError("tail failed"),
            RuntimeError("full failed"),
        ]
    )
    session = VoiceSession(
        _ready_machine(), recorder, recognizer, FakePaster()
    )
    session.start(target_window=7, model_id=ModelId.GPU)
    for _ in range(3):
        session.preview()
    with pytest.raises(FinalRecognitionError, match="full failed"):
        session.stop()

    tail = recorder.slices[-1][2]
    session.shutdown()

    assert tail in recorder.discarded
    assert artifact in recorder.discarded


def test_tail_over_ratio_limit_uses_complete_recording(
    tmp_path: Path, monkeypatch,
) -> None:
    monkeypatch.setattr("vim2.session.MAX_PREVIEW_SECONDS", 90)
    artifact = AudioArtifact(np.zeros(320_000, dtype=np.float32), 16_000)
    recorder = FakeRecorder(artifact)
    recorder.snapshots = [
        AudioArtifact(np.zeros(112_000, dtype=np.float32), 16_000)
    ]
    recognizer = FakeRecognizer(
        ["第一句。未完成", "第一句。变化", "第一句。继续", "完整结果。"]
    )
    session = VoiceSession(
        _ready_machine(), recorder, recognizer, FakePaster()
    )
    session.start(target_window=7, model_id=ModelId.GPU)
    for _ in range(3):
        session.preview()

    assert session.stop() == "完整结果。"
    assert all(source is not artifact for source, _, _ in recorder.slices)
    assert recognizer.calls[-1] == (artifact, ModelId.GPU)


def test_stop_falls_back_to_full_audio_when_live_result_is_empty(
    tmp_path: Path,
) -> None:
    artifact = _artifact(tmp_path)
    recognizer = FakeRecognizer(["   ", "最终结果"])
    paster = FakePaster()
    session = VoiceSession(
        _ready_machine(), FakeRecorder(artifact), recognizer, paster
    )
    session.start(target_window=7, model_id=ModelId.GPU)
    assert session.preview() == ""

    result = session.stop()

    assert result == "最终结果"
    assert len(recognizer.calls) == 2
    assert paster.calls == [("最终结果", 7)]


def test_live_preview_failure_does_not_stop_recording(tmp_path: Path) -> None:
    recorder = FakeRecorder(_artifact(tmp_path))
    session = VoiceSession(
        _ready_machine(),
        recorder,
        FakeRecognizer([RuntimeError("temporary failure")]),
        FakePaster(),
    )
    session.start(target_window=7, model_id=ModelId.GPU)

    with pytest.raises(RuntimeError, match="temporary failure"):
        session.preview()

    assert session.state is AppState.RECORDING


def test_voice_session_public_place_mode_processes_audio_for_pass1_and_pass2() -> None:
    from vim2.audio_frontend import PublicPlaceAudioProcessor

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
            del frame_index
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

        def transcribe_segment(
            self, artifact: AudioArtifact, model_id: ModelId, cancel_event=None
        ) -> str:
            del model_id, cancel_event
            seen_pass2_means.append(float(np.mean(artifact.samples)))
            return "轻声测试"

        def transcribe(
            self, artifact: AudioArtifact, model_id: ModelId, cancel_event=None
        ) -> str:
            return self.transcribe_segment(
                artifact, model_id, cancel_event=cancel_event
            )

    paster = FakePaster()
    processor = _RecordingSpyProcessor()
    session = VoiceSession(
        _ready_machine(),
        _FakeTwoPassRecorder(),
        _FakeTwoPassRecognizer(),
        paster,
        public_place_mode=True,
        audio_processor=processor,
    )
    session.start(target_window=1, model_id=ModelId.CPU)
    session.preview()
    result = session.stop()

    assert result == "轻声测试"
    assert paster.calls == [("轻声测试", 1)]
    assert processor.reset_count >= 1
    assert processor.processed_frames == 16_000
    assert seen_pass2_means and abs(seen_pass2_means[0] - 0.123) < 1e-4


def test_voice_session_normal_mode_bypasses_processor() -> None:
    from vim2.audio_frontend import PublicPlaceAudioProcessor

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
            return AudioArtifact(
                self._samples[start_frame:end_frame].copy(),
                16_000,
                start_frame=start_frame,
            )

        def release_before(self, frame_index: int) -> int:
            del frame_index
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

        def transcribe_segment(
            self, artifact: AudioArtifact, model_id: ModelId, cancel_event=None
        ) -> str:
            del artifact, model_id, cancel_event
            return "正常语音"

        def transcribe(
            self, artifact: AudioArtifact, model_id: ModelId, cancel_event=None
        ) -> str:
            return self.transcribe_segment(
                artifact, model_id, cancel_event=cancel_event
            )

    session = VoiceSession(
        _ready_machine(),
        _FakeTwoPassRecorder(),
        _FakeTwoPassRecognizer(),
        FakePaster(),
        public_place_mode=False,
        audio_processor=_FailIfCalledProcessor(denoiser_model_path=None),
    )
    session.start(target_window=1, model_id=ModelId.CPU)
    session.preview()
    assert session.stop() == "正常语音"


def test_voice_session_public_place_mode_drops_bystander_segment_via_speaker_guard() -> None:
    from vim2.speaker_guard import SpeakerCheckResult

    class _FakeGuard:
        def __init__(self) -> None:
            self.resets = 0

        def reset_session(self) -> None:
            self.resets += 1

        def verify_segment(self, samples: np.ndarray, sample_rate: int = 16_000):
            del sample_rate
            # Reject negative-sign bystander audio, accept positive primary audio
            accepted = float(np.mean(samples)) >= 0.0
            return SpeakerCheckResult(
                accepted=accepted,
                similarity=0.85 if accepted else 0.12,
                source="enrolled_match" if accepted else "enrolled_rejected",
            )

    class _FakeTwoPassRecorder:
        def __init__(self) -> None:
            self._samples = np.full(16_000, -0.05, dtype=np.float32)
            self.captured_frames = len(self._samples)
            self.base_frame = 0

        def start(self) -> None:
            pass

        def seal(self) -> None:
            pass

        def read_range(self, start_frame: int, end_frame: int) -> AudioArtifact:
            return AudioArtifact(
                self._samples[start_frame:end_frame].copy(),
                16_000,
                start_frame=start_frame,
            )

        def release_before(self, frame_index: int) -> int:
            del frame_index
            return 0

        def stop(self) -> AudioArtifact:
            return AudioArtifact(self._samples.copy(), 16_000, start_frame=0)

        def cancel(self) -> None:
            pass

        def discard(self, artifact: AudioArtifact) -> None:
            del artifact

    asr_calls: list[int] = []

    class _FakeTwoPassRecognizer:
        supports_live_draft = False
        supports_two_pass = True
        preview_engine = None

        def debug_context(self) -> dict[str, object]:
            return {}

        def transcribe_segment(
            self, artifact: AudioArtifact, model_id: ModelId, cancel_event=None
        ) -> str:
            del model_id, cancel_event
            asr_calls.append(artifact.frame_count)
            return "旁人插话"

        def transcribe(
            self, artifact: AudioArtifact, model_id: ModelId, cancel_event=None
        ) -> str:
            return self.transcribe_segment(artifact, model_id, cancel_event=cancel_event)

    guard = _FakeGuard()
    paster = FakePaster()
    session = VoiceSession(
        _ready_machine(),
        _FakeTwoPassRecorder(),
        _FakeTwoPassRecognizer(),
        paster,
        public_place_mode=True,
        speaker_guard=guard,
    )
    session.start(target_window=1, model_id=ModelId.CPU)
    session.preview()
    result = session.stop()

    assert guard.resets == 1
    assert asr_calls == []
    assert result == ""
    assert paster.calls == []


def test_voice_session_pass1_preview_suppresses_bystander_text_in_public_place_mode() -> None:
    from vim2.speaker_guard import SpeakerCheckResult
    from vim2.streaming_preview import PreviewStep

    class _RejectingGuard:
        is_available = True
        has_enrolled_profile = True

        def reset_session(self) -> None:
            pass

        def verify_segment(self, samples: np.ndarray, sample_rate: int = 16_000):
            del samples, sample_rate
            return SpeakerCheckResult(
                accepted=False, similarity=0.08, source="enrolled_rejected"
            )

    class _BystanderPreview:
        def reset_session(self) -> None:
            pass

        def reset_utterance(self) -> None:
            pass

        def flush(self) -> str:
            return ""

        def accept_chunk(self, samples: np.ndarray) -> PreviewStep:
            del samples
            return PreviewStep(text="旁人正在聊天", is_endpoint=False, is_speech=True)

    class _FakeTwoPassRecorder:
        def __init__(self) -> None:
            self._samples = np.full(16_000, -0.05, dtype=np.float32)
            self.captured_frames = len(self._samples)
            self.base_frame = 0

        def start(self) -> None:
            pass

        def seal(self) -> None:
            pass

        def read_range(self, start_frame: int, end_frame: int) -> AudioArtifact:
            return AudioArtifact(
                self._samples[start_frame:end_frame].copy(),
                16_000,
                start_frame=start_frame,
            )

        def release_before(self, frame_index: int) -> int:
            del frame_index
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
        preview_engine = _BystanderPreview()

        def debug_context(self) -> dict[str, object]:
            return {}

        def transcribe_segment(
            self, artifact: AudioArtifact, model_id: ModelId, cancel_event=None
        ) -> str:
            del artifact, model_id, cancel_event
            return "旁人正在聊天"

        def transcribe(
            self, artifact: AudioArtifact, model_id: ModelId, cancel_event=None
        ) -> str:
            return self.transcribe_segment(artifact, model_id, cancel_event=cancel_event)

    session = VoiceSession(
        _ready_machine(),
        _FakeTwoPassRecorder(),
        _FakeTwoPassRecognizer(),
        FakePaster(),
        public_place_mode=True,
        speaker_guard=_RejectingGuard(),
    )
    session.start(target_window=1, model_id=ModelId.CPU)
    preview_text = session.preview()
    assert preview_text == ""
    assert session.stop() == ""





def test_microphone_stop_failure_returns_session_to_ready(
    tmp_path: Path,
) -> None:
    recorder = FakeRecorder(_artifact(tmp_path))
    recorder.stop_error = RuntimeError("input overflow")
    session = VoiceSession(
        _ready_machine(), recorder, FakeRecognizer([]), FakePaster()
    )
    session.start(target_window=7, model_id=ModelId.GPU)

    with pytest.raises(RuntimeError, match="input overflow"):
        session.stop()

    assert session.state is AppState.READY


def test_microphone_seal_failure_during_preview_returns_session_to_ready(
    tmp_path: Path,
) -> None:
    recorder = FakeRecorder(_artifact(tmp_path))
    recorder.seal_error = RuntimeError("cannot stop input")
    session = VoiceSession(
        _ready_machine(), recorder, FakeRecognizer([]), FakePaster()
    )
    session.start(target_window=7, model_id=ModelId.GPU)
    session._machine.transition_to(AppState.LIVE_TRANSCRIBING)

    with pytest.raises(RuntimeError, match="cannot stop input"):
        session.seal()

    assert session.state is AppState.READY


def test_shutdown_during_live_preview_stops_capture_without_state_race(
    tmp_path: Path,
) -> None:
    recorder = FakeRecorder(_artifact(tmp_path))
    session = VoiceSession(
        _ready_machine(), recorder, FakeRecognizer([]), FakePaster()
    )
    session.start(target_window=7, model_id=ModelId.GPU)
    session._machine.transition_to(AppState.LIVE_TRANSCRIBING)

    session.shutdown()

    assert not recorder.started
    assert session.state is AppState.LIVE_TRANSCRIBING


def test_preview_after_recorder_sealed_raises_transcription_cancelled() -> None:
    from test_audio import FakeSoundDevice
    from vim2.audio import AudioRecorder
    from vim2.recognizer import TranscriptionCancelled

    backend = FakeSoundDevice()
    recorder = AudioRecorder(sounddevice=backend)
    session = VoiceSession(
        _ready_machine(), recorder, FakeRecognizer(["preview"]), FakePaster()
    )
    session.start(target_window=7, model_id=ModelId.GPU)
    recorder.seal()

    with pytest.raises(TranscriptionCancelled):
        session.preview(manage_state=False)

    recorder.cancel()


def test_begin_shutdown_prevents_pasting_after_final_recognition(
    tmp_path: Path,
) -> None:
    recorder = FakeRecorder(_artifact(tmp_path))
    paster = FakePaster()

    class ShutdownTriggeringRecognizer(FakeRecognizer):
        def transcribe(self, artifact, model_id, *, cancel_event=None):
            session.begin_shutdown()
            return super().transcribe(artifact, model_id, cancel_event=cancel_event)

    machine = _ready_machine()
    session = VoiceSession(
        machine,
        recorder,
        ShutdownTriggeringRecognizer(["should not paste"]),
        paster,
    )
    session.start(target_window=7, model_id=ModelId.GPU)
    machine.transition_to(AppState.FINALIZING)

    result = session.stop(manage_state=False)

    assert result == ""
    assert paster.calls == []
    assert len(recorder.discarded) == 1
    assert machine.current is AppState.FINALIZING


def test_cpu_session_gates_preview_by_duration_activity_and_rest_without_webrtcvad(
    monkeypatch,
) -> None:
    import sys

    from test_audio import FakeSoundDevice
    from vim2.audio import AudioRecorder

    monkeypatch.setitem(sys.modules, "webrtcvad", None)
    now = [0.5]
    monkeypatch.setattr("vim2.session.monotonic", lambda: now[0])

    backend = FakeSoundDevice()
    recorder = AudioRecorder(sounddevice=backend)

    class SlowCpuRecognizer(FakeRecognizer):
        def transcribe(self, artifact, model_id, *, cancel_event=None):
            if len(self.calls) == 0:
                now[0] += 2.2  # rest = 2.2 / 0.55 - 2.2 = 1.8s -> next_at = 5.0
            return super().transcribe(artifact, model_id, cancel_event=cancel_event)

    recognizer = SlowCpuRecognizer(["first", "second", "final"])
    session = VoiceSession(
        _ready_machine(), recorder, recognizer, FakePaster()
    )
    session.start(target_window=7, model_id=ModelId.CPU)
    callback = backend.stream.kwargs["callback"]

    # < 1.0 s -> skipped before snapshot
    callback(np.full((8_000, 1), 0.05, dtype=np.float32), 8_000, None, None)
    assert not session.should_run_preview()
    assert session.preview() is None
    assert recognizer.calls == []

    # >= 1.0 s -> first preview runs
    now[0] = 1.0
    callback(np.full((8_000, 1), 0.05, dtype=np.float32), 8_000, None, None)
    assert session.should_run_preview()
    assert session.preview() == "first"

    # During adaptive rest window (until 5.0) -> skipped even with speech
    now[0] = 4.5
    callback(np.full((16_000, 1), 0.05, dtype=np.float32), 16_000, None, None)
    assert not session.should_run_preview()
    assert session.preview() is None

    # After rest window -> second preview runs
    now[0] = 5.0
    assert session.should_run_preview()
    assert session.preview() == "second"

    # Long silence after pause (> 0.8s silence appended before completing next)
    callback(np.zeros((32_000, 1), dtype=np.float32), 32_000, None, None)
    now[0] = 7.0
    assert session.should_run_preview()  # one flush_pending preview
    recognizer.responses.insert(0, "flushed")
    assert session.preview() == "flushed"

    callback(np.zeros((32_000, 1), dtype=np.float32), 32_000, None, None)
    now[0] = 15.0
    assert not session.should_run_preview()
    assert session.preview() is None

    assert session.stop() == "final"


def test_recognize_tail_logs_merged_and_fallback_outcomes(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    import logging

    monkeypatch.setattr("vim2.session.MAX_PREVIEW_SECONDS", 90)
    artifact = _long_artifact(tmp_path)

    # Case 1: merged
    recorder = FakeRecorder(artifact)
    recorder.snapshots = [
        AudioArtifact(np.zeros(640_000, dtype=np.float32), 16_000)
    ]
    session = VoiceSession(
        _ready_machine(),
        recorder,
        FakeRecognizer(
            ["第一句。未完成", "第一句。变化", "第一句。继续", "第一句。尾句。"]
        ),
        FakePaster(),
    )
    session.start(target_window=7, model_id=ModelId.CPU)
    for _ in range(3):
        session.preview()
    with caplog.at_level(logging.INFO, logger="vim2.session"):
        assert session.stop() == "第一句。尾句。"
    assert "Final tail recognition:" in caplog.text
    assert "start_frame=608000" in caplog.text
    assert "tail_duration=22.000s" in caplog.text
    assert "outcome=merged" in caplog.text
    assert "elapsed=" in caplog.text

    # Case 2: fallback_full
    caplog.clear()
    recorder2 = FakeRecorder(artifact)
    recorder2.snapshots = [
        AudioArtifact(np.zeros(640_000, dtype=np.float32), 16_000)
    ]
    session2 = VoiceSession(
        _ready_machine(),
        recorder2,
        FakeRecognizer(
            [
                "第一句。未完成",
                "第一句。变化",
                "第一句。继续",
                "没有锚点。",
                "第一句。完整结果。",
            ]
        ),
        FakePaster(),
    )
    session2.start(target_window=7, model_id=ModelId.CPU)
    for _ in range(3):
        session2.preview()
    with caplog.at_level(logging.INFO, logger="vim2.session"):
        assert session2.stop() == "第一句。完整结果。"
    assert "start_frame=608000" in caplog.text
    assert "outcome=fallback_full" in caplog.text


def test_cancel_finalizing_aborts_polishing_and_prevents_paste(
    tmp_path: Path,
) -> None:
    from vim2.postprocessing import TextPostProcessingPipeline
    from vim2.recognizer import TranscriptionCancelled

    recorder = FakeRecorder(_artifact(tmp_path))
    paster = FakePaster()
    machine = _ready_machine()

    class CancellingPolisher:
        def process(self, text: str) -> str:
            return self.process_with_reference(text)

        def process_with_reference(
            self, text: str, *, reference_text: str = "", cancel_event=None
        ) -> str:
            del reference_text
            session.cancel_finalizing()
            if cancel_event is not None and cancel_event.is_set():
                raise TranscriptionCancelled("polish cancelled")
            return f"polished:{text}"

    session = VoiceSession(
        machine,
        recorder,
        FakeRecognizer(["raw text"]),
        paster,
        text_postprocessor=TextPostProcessingPipeline([CancellingPolisher()]),
    )
    session.start(target_window=7, model_id=ModelId.GPU)

    with pytest.raises(TranscriptionCancelled):
        session.stop()

    assert paster.calls == []
    assert machine.current is AppState.READY


def test_paste_error_still_saves_debug_recording_with_error_metadata(
    tmp_path: Path,
) -> None:
    from vim2.clipboard import ClipboardPasteError

    class FailingPaster:
        def paste(self, text: str, target_window: int) -> None:
            del text, target_window
            raise ClipboardPasteError(
                "Cannot restore the target window; recognized text remains in the clipboard."
            )

    debug_dir = tmp_path / "debug-recordings"
    artifact = _artifact(tmp_path)
    recorder = FakeRecorder(artifact)
    session = VoiceSession(
        _ready_machine(),
        recorder,
        FakeRecognizer(["需要保留调试录音"]),
        FailingPaster(),
        debug_mode=True,
        debug_recordings_dir=debug_dir,
    )
    session.start(target_window=42, model_id=ModelId.GPU)

    with pytest.raises(ClipboardPasteError, match="Cannot restore the target window"):
        session.stop()

    assert session.state is AppState.READY
    assert artifact in recorder.discarded
    wav_files = list(debug_dir.glob("*-raw.wav"))
    meta_files = list(debug_dir.glob("*-meta.json"))
    assert len(wav_files) == 1
    assert len(meta_files) == 1
    meta = json.loads(meta_files[0].read_text(encoding="utf-8"))
    assert meta["raw_text"] == "需要保留调试录音"
    assert meta["final_text"] == "需要保留调试录音"
    assert "ClipboardPasteError" in meta["error"]
    assert "Cannot restore the target window" in meta["error"]


def test_two_pass_paste_error_saves_debug_recording_and_cleans_up_draft(
    tmp_path: Path,
) -> None:
    from vim2.clipboard import ClipboardPasteError

    class FailingPaster:
        def paste(self, text: str, target_window: int) -> None:
            del text, target_window
            raise ClipboardPasteError(
                "Cannot restore the target window; recognized text remains in the clipboard."
            )

    class _FakeTwoPassRecorder:
        def __init__(self) -> None:
            self._samples = np.full(16_000, 0.05, dtype=np.float32)
            self.captured_frames = len(self._samples)
            self.base_frame = 0

        def start(self) -> None:
            pass

        def seal(self) -> None:
            pass

        def read_range(self, start_frame: int, end_frame: int) -> AudioArtifact:
            return AudioArtifact(
                self._samples[start_frame:end_frame].copy(),
                16_000,
                start_frame=start_frame,
            )

        def release_before(self, frame_index: int) -> int:
            del frame_index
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

        def transcribe_segment(
            self, artifact: AudioArtifact, model_id: ModelId, cancel_event=None
        ) -> str:
            del artifact, model_id, cancel_event
            return "两阶段粘贴失败测试"

        def transcribe(
            self, artifact: AudioArtifact, model_id: ModelId, cancel_event=None
        ) -> str:
            return self.transcribe_segment(artifact, model_id, cancel_event=cancel_event)

    debug_dir = tmp_path / "debug-recordings"
    session = VoiceSession(
        _ready_machine(),
        _FakeTwoPassRecorder(),
        _FakeTwoPassRecognizer(),
        FailingPaster(),
        debug_mode=True,
        debug_recordings_dir=debug_dir,
    )
    cleaned_sessions: list[int] = []
    original_cleanup = session._segment_store.cleanup_draft

    def _spy_cleanup(session_id: int) -> None:
        cleaned_sessions.append(session_id)
        original_cleanup(session_id)

    session._segment_store.cleanup_draft = _spy_cleanup  # type: ignore[method-assign]
    session.start(target_window=99, model_id=ModelId.GPU)
    session.preview()

    with pytest.raises(ClipboardPasteError, match="Cannot restore the target window"):
        session.stop()

    assert cleaned_sessions == [session._two_pass_session_id]
    assert session.state is AppState.READY
    wav_files = list(debug_dir.glob("*-raw.wav"))
    meta_files = list(debug_dir.glob("*-meta.json"))
    assert len(wav_files) == 1
    assert len(meta_files) == 1
    meta = json.loads(meta_files[0].read_text(encoding="utf-8"))
    assert meta["final_text"] == "两阶段粘贴失败测试"
    assert "ClipboardPasteError" in meta["error"]


