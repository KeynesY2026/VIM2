from pathlib import Path
import logging
import threading

import numpy as np

from vim2.audio import AudioArtifact
from vim2.config import Settings
from vim2.controller import AppController
from vim2.hotwords import HotwordSnapshot
from vim2.models import ModelId
from vim2.recognizer import TranscriptionCancelled
from vim2.session import VoiceSession
from vim2.state import AppState, StateMachine


class ImmediateRunner:
    def submit(self, work, on_success, on_error) -> None:
        try:
            result = work()
        except (OSError, RuntimeError, ValueError, MemoryError) as exc:
            on_error(exc)
        else:
            on_success(result)


class DeferredRunner:
    def __init__(self) -> None:
        self.tasks = []

    def submit(self, work, on_success, on_error) -> None:
        self.tasks.append((work, on_success, on_error))

    def complete_next(self) -> None:
        work, on_success, on_error = self.tasks.pop(0)
        try:
            result = work()
        except (OSError, RuntimeError, ValueError, MemoryError) as exc:
            on_error(exc)
        else:
            on_success(result)


class FakeLifecycleRecognizer:
    def __init__(self, responses: list[str | Exception] | None = None) -> None:
        self.responses = responses or []
        self.loaded: list[ModelId] = []
        self.switched: list[ModelId] = []
        self.loaded_model: ModelId | None = None
        self.unloaded = False
        self.transcribe_calls = 0
        self.reload_calls = 0
        self.reload_error: Exception | None = None
        self.switch_error: Exception | None = None

    def load(self, model_id: ModelId) -> None:
        self.loaded.append(model_id)
        self.loaded_model = model_id

    def debug_context(self) -> dict[str, object]:
        return {"hotwords": [], "draft_tokens": []}

    def switch(self, model_id: ModelId) -> None:
        self.switched.append(model_id)
        if self.switch_error is not None:
            self.loaded_model = None
            raise self.switch_error
        self.loaded_model = model_id

    def unload(self) -> None:
        self.unloaded = True
        self.loaded_model = None

    def reload_hotwords(self) -> HotwordSnapshot:
        self.reload_calls += 1
        if self.reload_error is not None:
            raise self.reload_error
        return HotwordSnapshot(("VIM2", "Qwen"))

    def transcribe(
        self,
        artifact: AudioArtifact,
        model_id: ModelId,
        *,
        cancel_event: threading.Event | None = None,
    ) -> str:
        del artifact, model_id
        if cancel_event is not None and cancel_event.is_set():
            raise TranscriptionCancelled()
        self.transcribe_calls += 1
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class FakeRecorder:
    def __init__(self, tmp_path: Path) -> None:
        del tmp_path
        self.started = False
        self.discarded: list[AudioArtifact] = []
        self.seal_calls = 0

    def start(self) -> None:
        self.started = True

    def stop(self) -> AudioArtifact:
        self.started = False
        return AudioArtifact(np.zeros(16_000, dtype=np.float32), 16_000)

    def seal(self) -> None:
        self.seal_calls += 1
        self.started = False

    def snapshot(
        self, max_seconds: int | None = None
    ) -> AudioArtifact:
        del max_seconds
        return AudioArtifact(np.zeros(8_000, dtype=np.float32), 16_000)

    def cancel(self) -> None:
        self.started = False

    def discard(self, artifact: AudioArtifact) -> None:
        self.discarded.append(artifact)


class FakePaster:
    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []

    def paste(self, text: str, target_window: int) -> None:
        self.calls.append((text, target_window))


class FakeSettingsRepository:
    def __init__(self) -> None:
        self.saved: list[Settings] = []
        self.saved_models: list[ModelId] = []

    def save(self, settings: Settings) -> None:
        self.saved.append(settings)

    def save_selected_model(self, model_id: ModelId) -> None:
        self.saved_models.append(model_id)


class FakeView:
    def __init__(self) -> None:
        self.states: list[AppState] = []
        self.rendered_models: list[ModelId] = []
        self.previews: list[str] = []
        self.errors: list[str] = []
        self.warnings: list[str] = []
        self.infos: list[str] = []
        self.retry_errors: list[str] = []
        self.timers_started: list[int] = []
        self.preview_intervals: list[int] = []
        self.timers_stopped = 0
        self.hide_count = 0

    def render_state(self, state: AppState, model_id: ModelId) -> None:
        self.states.append(state)
        self.rendered_models.append(model_id)

    def start_recording_timers(
        self,
        max_seconds: int,
        target_window: int,
        preview_interval_ms: int,
    ) -> None:
        self.timers_started.append(max_seconds)
        self.preview_intervals.append(preview_interval_ms)

    def stop_recording_timers(self) -> None:
        self.timers_stopped += 1

    def show_preview(self, text: str) -> None:
        self.previews.append(text)

    def show_error(self, message: str) -> None:
        self.errors.append(message)

    def show_warning(self, message: str) -> None:
        self.warnings.append(message)

    def show_info(self, message: str) -> None:
        self.infos.append(message)

    def show_retry_error(self, message: str) -> None:
        self.retry_errors.append(message)

    def hide_overlay(self) -> None:
        self.hide_count += 1


def _controller(tmp_path: Path, responses: list[str | Exception]):
    machine = StateMachine()
    recognizer = FakeLifecycleRecognizer(responses)
    recorder = FakeRecorder(tmp_path)
    paster = FakePaster()
    session = VoiceSession(machine, recorder, recognizer, paster)
    view = FakeView()
    repository = FakeSettingsRepository()
    controller = AppController(
        machine=machine,
        settings=Settings(),
        settings_repository=repository,
        recognizer=recognizer,
        session=session,
        view=view,
        task_runner=ImmediateRunner(),
        foreground_window=lambda: 321,
    )
    return controller, recognizer, recorder, paster, view, repository


def test_export_failed_recording_reports_success_and_keeps_retry_available(tmp_path):
    controller, _, _, paster, view, _ = _controller(
        tmp_path, [RuntimeError("decode failed"), "recovered"]
    )
    controller.start()
    controller.toggle_recording()
    controller.toggle_recording()

    destination = tmp_path / "failure.zip"
    assert controller.export_failed_recording(destination)
    assert destination.is_file()
    assert view.infos and str(destination) in view.infos[-1]
    assert controller.state is AppState.RETRY_PENDING
    assert paster.calls == []
    controller.retry()
    assert controller.state is AppState.READY


def test_export_failed_recording_reports_io_error_without_discarding_audio(tmp_path):
    controller, _, recorder, _, view, _ = _controller(
        tmp_path, [RuntimeError("decode failed"), "recovered"]
    )
    controller.start()
    controller.toggle_recording()
    controller.toggle_recording()

    assert not controller.export_failed_recording(tmp_path / "missing" / "case.zip")
    assert view.errors and "导出失败" in view.errors[-1]
    assert controller.state is AppState.RETRY_PENDING
    assert recorder.discarded == []
    controller.retry()
    assert controller.state is AppState.READY


def test_export_error_is_retained_and_cleared_after_success(tmp_path, caplog):
    controller, _, recorder, _, _, _ = _controller(
        tmp_path, [RuntimeError("decode failed")]
    )
    controller.start()
    controller.toggle_recording()
    controller.toggle_recording()
    destination = tmp_path / "missing" / "case.zip"
    with caplog.at_level(logging.INFO, logger="vim2.controller"):
        assert not controller.export_failed_recording(destination)
    assert str(destination) in controller.last_export_error
    assert "FileNotFoundError" in controller.last_export_error
    assert str(destination) in caplog.text
    assert recorder.discarded == []
    assert controller.export_failed_recording(tmp_path / "case.zip")
    assert controller.last_export_error is None


def test_rejected_export_logs_state_and_destination(tmp_path, caplog):
    controller, _, _, _, _, _ = _controller(tmp_path, [])
    controller.start()
    destination = tmp_path / "case.zip"
    with caplog.at_level(logging.INFO, logger="vim2.controller"):
        assert not controller.export_failed_recording(destination)
    assert controller.last_export_error
    assert str(destination) in caplog.text
    assert "ready" in caplog.text.lower()


def test_controller_exports_wav_without_discarding_failed_audio(tmp_path):
    import soundfile

    controller, _, recorder, _, _, _ = _controller(
        tmp_path, [RuntimeError("decode failed"), "recovered"]
    )
    controller.start()
    controller.toggle_recording()
    controller.toggle_recording()
    destination = tmp_path / "recording.wav"
    assert controller.export_failed_recording(destination, audio_only=True)
    assert soundfile.info(destination).frames == 16000
    assert recorder.discarded == []
    controller.retry()
    assert controller.state is AppState.READY


def test_metadata_export_error_is_reported_and_wav_remains_available(tmp_path):
    controller, recognizer, recorder, _, view, _ = _controller(
        tmp_path, [RuntimeError("decode failed")]
    )
    recognizer.debug_context = lambda: {"invalid_metadata": object()}
    controller.start()
    controller.toggle_recording()
    controller.toggle_recording()
    assert not controller.export_failed_recording(tmp_path / "case.zip")
    assert "TypeError" in controller.last_export_error
    assert view.errors
    assert recorder.discarded == []
    assert controller.export_failed_recording(tmp_path / "audio.wav", audio_only=True)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["audio.wav"]


def test_cross_backend_model_switch_restarts_without_loading_both_runtimes(
    tmp_path: Path,
) -> None:
    machine = StateMachine()
    recognizer = FakeLifecycleRecognizer()
    recorder = FakeRecorder(tmp_path)
    paster = FakePaster()
    view = FakeView()
    repository = FakeSettingsRepository()
    restart_calls: list[bool] = []
    controller = AppController(
        machine=machine,
        settings=Settings(selected_model=ModelId.CPU),
        settings_repository=repository,
        recognizer=recognizer,
        session=VoiceSession(machine, recorder, recognizer, paster),
        view=view,
        task_runner=ImmediateRunner(),
        foreground_window=lambda: 321,
        restart_application=lambda: restart_calls.append(True),
    )
    controller.start()

    controller.switch_model(ModelId.GPU)

    assert recognizer.switched == []
    assert repository.saved_models == [ModelId.GPU]
    assert repository.saved == []
    assert restart_calls == [True]


def test_startup_loads_selected_model_before_enabling_recording(
    tmp_path: Path,
) -> None:
    controller, recognizer, _, _, view, _ = _controller(tmp_path, [])

    controller.start()

    assert recognizer.loaded == [ModelId.GPU]
    assert controller.state is AppState.READY
    assert view.states[:2] == [AppState.MODEL_LOADING, AppState.READY]


def test_hotword_reload_blocks_recording_until_snapshot_is_ready(
    tmp_path: Path,
) -> None:
    controller, recognizer, recorder, paster, view, repository = _controller(
        tmp_path, []
    )
    runner = DeferredRunner()
    machine = StateMachine()
    controller = AppController(
        machine=machine,
        settings=Settings(),
        settings_repository=repository,
        recognizer=recognizer,
        session=VoiceSession(machine, recorder, recognizer, paster),
        view=view,
        task_runner=runner,
        foreground_window=lambda: 321,
    )
    controller.start()
    runner.complete_next()

    controller.reload_hotwords()
    controller.toggle_recording()

    assert not recorder.started
    runner.complete_next()
    assert recognizer.reload_calls == 1
    assert view.infos == ["已重新加载 2 个热词。"]
    controller.toggle_recording()
    assert recorder.started


def test_hotword_reload_is_ignored_during_recording(tmp_path: Path) -> None:
    controller, recognizer, _, _, _, _ = _controller(tmp_path, [])
    controller.start()
    controller.toggle_recording()

    controller.reload_hotwords()

    assert recognizer.reload_calls == 0


def test_hotword_file_change_reloads_when_recording_returns_to_ready(
    tmp_path: Path,
) -> None:
    controller, recognizer, recorder, _, view, _ = _controller(tmp_path, [])
    controller.start()
    controller.toggle_recording()

    controller.hotwords_file_changed()

    assert recognizer.reload_calls == 0

    controller.cancel()

    assert not recorder.started
    assert recognizer.reload_calls == 1
    assert view.infos == ["已自动加载 2 个热词。"]


def test_failed_hotword_reload_reports_previous_snapshot_is_retained(
    tmp_path: Path,
) -> None:
    controller, recognizer, _, _, view, _ = _controller(tmp_path, [])
    controller.start()
    recognizer.reload_error = ValueError("line 2 contains an ASCII comma")

    controller.reload_hotwords()

    assert view.errors == [
        "重新加载热词失败，继续使用上次成功的词表："
        "line 2 contains an ASCII comma"
    ]


def test_open_hotword_file_reports_platform_failure(tmp_path: Path) -> None:
    controller, recognizer, recorder, paster, view, repository = _controller(
        tmp_path, []
    )
    machine = StateMachine()
    controller = AppController(
        machine=machine,
        settings=Settings(),
        settings_repository=repository,
        recognizer=recognizer,
        session=VoiceSession(machine, recorder, recognizer, paster),
        view=view,
        task_runner=ImmediateRunner(),
        foreground_window=lambda: 321,
        open_hotwords_file=lambda: False,
    )

    controller.open_hotwords_file()

    assert view.errors == ["无法打开热词文件。"]


def test_record_preview_and_final_result_flow(tmp_path: Path) -> None:
    controller, _, recorder, paster, view, _ = _controller(
        tmp_path, ["临时文本", "最终文本"]
    )
    controller.start()

    controller.toggle_recording()
    controller.request_preview()
    controller.toggle_recording()

    assert view.timers_started == [300]
    assert view.preview_intervals == [1_000]
    assert view.previews == ["临时文本"]
    assert paster.calls == [("最终文本", 321)]
    assert len(recorder.discarded) == 2
    assert controller.state is AppState.READY


def test_recognition_failure_offers_retry_and_preserves_model(
    tmp_path: Path,
) -> None:
    controller, _, _, paster, view, _ = _controller(
        tmp_path, [RuntimeError("CUDA OOM"), "recovered"]
    )
    controller.start()
    controller.toggle_recording()

    controller.toggle_recording()

    assert controller.state is AppState.RETRY_PENDING
    assert view.retry_errors == ["CUDA OOM"]

    controller.retry()

    assert paster.calls == [("recovered", 321)]
    assert controller.state is AppState.READY


def test_model_switch_persists_and_restarts_across_backends(tmp_path: Path) -> None:
    controller, recognizer, _, _, view, repository = _controller(tmp_path, [])
    controller.start()

    controller.switch_model(ModelId.CPU)

    assert recognizer.switched == []
    assert repository.saved_models == [ModelId.CPU]
    assert controller.selected_model is ModelId.CPU
    assert controller.state is AppState.READY


def test_failed_cross_backend_preflight_keeps_current_model(
    tmp_path: Path,
) -> None:
    machine = StateMachine()
    recognizer = FakeLifecycleRecognizer([])
    recorder = FakeRecorder(tmp_path)
    paster = FakePaster()
    session = VoiceSession(machine, recorder, recognizer, paster)
    view = FakeView()
    repository = FakeSettingsRepository()
    controller = AppController(
        machine=machine,
        settings=Settings(selected_model=ModelId.GPU),
        settings_repository=repository,
        recognizer=recognizer,
        session=session,
        view=view,
        task_runner=ImmediateRunner(),
        foreground_window=lambda: 321,
        preflight_check=lambda _model: type(
            "R", (), {"ok": False, "errors": ("missing cpu model",)}
        )(),
    )
    controller.start()

    controller.switch_model(ModelId.CPU)

    assert controller.selected_model is ModelId.GPU
    assert repository.saved_models == []
    assert view.errors and "missing cpu model" in view.errors[-1]


def test_stop_requested_before_preview_worker_starts_is_serialized(
    tmp_path: Path,
) -> None:
    controller, recognizer, recorder, paster, view, repository = _controller(
        tmp_path, ["final"]
    )
    runner = DeferredRunner()
    machine = StateMachine()
    session = VoiceSession(machine, recorder, recognizer, paster)
    controller = AppController(
        machine=machine,
        settings=Settings(),
        settings_repository=repository,
        recognizer=recognizer,
        session=session,
        view=view,
        task_runner=runner,
        foreground_window=lambda: 321,
    )
    controller.start()
    runner.complete_next()
    controller.toggle_recording()
    controller.request_preview()
    controller.request_preview()

    controller.toggle_recording()

    assert view.states[-1] is AppState.FINALIZING
    assert view.timers_stopped == 1
    assert len(runner.tasks) == 1
    assert recorder.seal_calls == 1
    assert not recorder.started
    assert view.timers_stopped == 1
    runner.complete_next()
    assert len(runner.tasks) == 1
    assert recognizer.transcribe_calls == 0
    assert view.previews == []
    assert view.warnings == []
    runner.complete_next()
    assert paster.calls == [("final", 321)]
    assert controller.state is AppState.READY


def test_busy_preview_waits_for_next_timer_tick(tmp_path: Path) -> None:
    controller, recognizer, recorder, paster, view, repository = _controller(
        tmp_path, ["first", "latest"]
    )
    runner = DeferredRunner()
    machine = StateMachine()
    session = VoiceSession(machine, recorder, recognizer, paster)
    controller = AppController(
        machine=machine,
        settings=Settings(),
        settings_repository=repository,
        recognizer=recognizer,
        session=session,
        view=view,
        task_runner=runner,
        foreground_window=lambda: 321,
    )
    controller.start()
    runner.complete_next()
    controller.toggle_recording()
    controller.request_preview()

    controller.request_preview()
    controller.request_preview()

    assert len(runner.tasks) == 1
    runner.complete_next()
    assert view.previews == ["first"]
    assert runner.tasks == []

    controller.request_preview()
    assert len(runner.tasks) == 1
    runner.complete_next()

    assert recognizer.transcribe_calls == 2
    assert view.previews == ["first", "latest"]
    assert runner.tasks == []
    assert controller.state is AppState.RECORDING


def test_stopping_during_draft_preview_preserves_last_successful_draft(tmp_path, monkeypatch):
    _, recognizer, recorder, paster, view, repository = _controller(
        tmp_path, ["draft", "final"]
    )
    recognizer.supports_live_draft = True
    now = [1.0]
    monkeypatch.setattr("vim2.session.monotonic", lambda: now[0])
    monkeypatch.setattr("webrtcvad.Vad.is_speech", lambda self, data, rate: any(data))
    recorder.snapshot = lambda max_seconds=None: AudioArtifact(
        np.full(16_000, 0.1, dtype=np.float32), 16_000,
        start_frame=int(now[0] * 16_000),
    )
    drafts = []
    final_drafts = []

    def reset():
        drafts.clear()

    def preview(artifact, model_id, *, cancel_event=None):
        text = recognizer.transcribe(artifact, model_id, cancel_event=cancel_event)
        drafts[:] = [text]
        return text

    def final(artifact, model_id):
        final_drafts.append(list(drafts))
        return recognizer.transcribe(artifact, model_id)

    recognizer.reset_live_draft = reset
    recognizer.transcribe_preview = preview
    recognizer.transcribe_final = final
    runner = DeferredRunner()
    machine = StateMachine()
    controller = AppController(
        machine=machine, settings=Settings(), settings_repository=repository,
        recognizer=recognizer,
        session=VoiceSession(machine, recorder, recognizer, paster),
        view=view, task_runner=runner, foreground_window=lambda: 321,
    )
    controller.start()
    runner.complete_next()
    controller.toggle_recording()
    assert view.preview_intervals == [500]
    controller.request_preview()
    runner.complete_next()
    assert drafts == ["draft"]
    now[0] = 7.0
    controller.request_preview()
    controller.toggle_recording()
    runner.complete_next()
    assert drafts == ["draft"]
    assert recognizer.transcribe_calls == 1
    runner.complete_next()
    assert final_drafts == [["draft"]]
    assert drafts == []
    assert paster.calls == [("final", 321)]
    assert controller.state is AppState.READY


def test_skipped_preview_does_not_publish_none_or_erase_display(tmp_path):
    controller, _, _, _, view, _ = _controller(tmp_path, [])
    controller.start()
    controller.toggle_recording()
    controller._session.preview = lambda **kwargs: None

    controller.request_preview()

    assert view.previews == []
    assert view.warnings == []
    assert controller.state is AppState.RECORDING


def test_nonfatal_capture_warning_is_reported_after_result(
    tmp_path: Path,
) -> None:
    controller, _, recorder, _, view, _ = _controller(
        tmp_path, ["recognized"]
    )
    def stop_with_warning() -> AudioArtifact:
        recorder.started = False
        return AudioArtifact(
            np.zeros(16_000, dtype=np.float32),
            sample_rate=16_000,
            warnings=("input overflow",),
        )

    recorder.stop = stop_with_warning
    controller.start()
    controller.toggle_recording()
    controller.toggle_recording()

    assert view.errors == []
    assert view.warnings == ["录音期间出现 input overflow，结果可能不完整。"]


def test_live_preview_failure_warns_without_hiding_recording(
    tmp_path: Path,
) -> None:
    controller, _, _, _, view, _ = _controller(
        tmp_path, [RuntimeError("preview failed")]
    )
    controller.start()
    controller.toggle_recording()

    controller.request_preview()

    assert view.errors == []
    assert view.warnings == [
        "实时转写失败，将在下一次刷新时重试：preview failed"
    ]
    assert controller.state is AppState.RECORDING


def test_configured_preview_interval_is_forwarded_to_view(
    tmp_path: Path,
) -> None:
    _, recognizer, recorder, paster, view, repository = _controller(
        tmp_path, []
    )
    machine = StateMachine()
    session = VoiceSession(machine, recorder, recognizer, paster)
    controller = AppController(
        machine=machine,
        settings=Settings(preview_interval_ms=500),
        settings_repository=repository,
        recognizer=recognizer,
        session=session,
        view=view,
        task_runner=ImmediateRunner(),
        foreground_window=lambda: 321,
    )
    controller.start()
    controller.toggle_recording()

    assert view.preview_intervals == [500]


def test_idle_draft_preview_ticks_skip_full_snapshot_worker_and_ui_churn(
    tmp_path: Path, monkeypatch
) -> None:
    from test_audio import FakeSoundDevice
    from vim2.audio import AudioRecorder

    now = [0.5]
    monkeypatch.setattr("vim2.session.monotonic", lambda: now[0])
    monkeypatch.setattr("webrtcvad.Vad.is_speech", lambda self, data, rate: any(data))

    backend = FakeSoundDevice()
    recorder = AudioRecorder(sounddevice=backend)
    snapshot_calls: list[int | None] = []
    original_snapshot = recorder.snapshot

    def counting_snapshot(max_seconds=None):
        snapshot_calls.append(max_seconds)
        return original_snapshot(max_seconds=max_seconds)

    recorder.snapshot = counting_snapshot

    recognizer = FakeLifecycleRecognizer(["first", "second"])
    recognizer.supports_live_draft = True
    recognizer.reset_live_draft = lambda: None
    recognizer.transcribe_preview = recognizer.transcribe
    recognizer.transcribe_final = recognizer.transcribe

    machine = StateMachine()
    view = FakeView()
    runner = DeferredRunner()
    controller = AppController(
        machine=machine,
        settings=Settings(selected_model=ModelId.GPU),
        settings_repository=FakeSettingsRepository(),
        recognizer=recognizer,
        session=VoiceSession(machine, recorder, recognizer, FakePaster()),
        view=view,
        task_runner=runner,
        foreground_window=lambda: 321,
    )
    controller.start()
    runner.complete_next()
    controller.toggle_recording()
    callback = backend.stream.kwargs["callback"]
    callback(np.full((8_000, 1), 0.1, dtype=np.float32), 8_000, None, None)

    states_before = list(view.states)
    controller.request_preview()
    assert snapshot_calls == []
    assert runner.tasks == []
    assert view.states == states_before

    now[0] = 1.0
    callback(np.full((8_000, 1), 0.1, dtype=np.float32), 8_000, None, None)
    controller.request_preview()
    assert len(runner.tasks) == 1
    assert view.states[-1] is AppState.LIVE_TRANSCRIBING
    runner.complete_next()
    assert snapshot_calls == [60]
    assert view.previews == ["first"]

    states_after_first = list(view.states)
    for tick in (1.5, 2.0, 2.5, 3.0):
        now[0] = tick
        callback(np.full((8_000, 1), 0.1, dtype=np.float32), 8_000, None, None)
        controller.request_preview()
    assert snapshot_calls == [60]
    assert runner.tasks == []
    assert view.states == states_after_first
    recorder.cancel()


def test_controller_keeps_all_state_machine_transitions_on_ui_thread(
    tmp_path: Path,
) -> None:
    ui_thread_id = threading.get_ident()
    transition_threads: list[int] = []

    class RecordingStateMachine(StateMachine):
        def transition_to(self, next_state: AppState) -> None:
            transition_threads.append(threading.get_ident())
            super().transition_to(next_state)

    class ThreadedRunner:
        def submit(self, work, on_success, on_error) -> None:
            outcome: dict[str, object] = {}

            def run() -> None:
                try:
                    outcome["result"] = work()
                except Exception as exc:
                    outcome["error"] = exc

            thread = threading.Thread(target=run)
            thread.start()
            thread.join(timeout=2.0)
            assert not thread.is_alive()
            if "error" in outcome:
                on_error(outcome["error"])
            else:
                on_success(outcome["result"])

    machine = RecordingStateMachine()
    recognizer = FakeLifecycleRecognizer(
        ["preview text", RuntimeError("decode failed"), "final text"]
    )
    recorder = FakeRecorder(tmp_path)
    paster = FakePaster()
    view = FakeView()
    controller = AppController(
        machine=machine,
        settings=Settings(),
        settings_repository=FakeSettingsRepository(),
        recognizer=recognizer,
        session=VoiceSession(machine, recorder, recognizer, paster),
        view=view,
        task_runner=ThreadedRunner(),
        foreground_window=lambda: 321,
    )

    controller.start()
    controller.toggle_recording()
    controller.request_preview()
    controller.toggle_recording()
    assert controller.state is AppState.RETRY_PENDING
    controller.retry()
    assert controller.state is AppState.READY
    assert paster.calls == [("final text", 321)]
    assert transition_threads
    assert set(transition_threads) == {ui_thread_id}


def test_shutdown_during_finalizing_blocks_paste_and_late_callbacks(
    tmp_path: Path,
) -> None:
    runner = DeferredRunner()
    machine = StateMachine()
    recognizer = FakeLifecycleRecognizer(["never paste"])
    recorder = FakeRecorder(tmp_path)
    paster = FakePaster()
    view = FakeView()
    controller = AppController(
        machine=machine,
        settings=Settings(),
        settings_repository=FakeSettingsRepository(),
        recognizer=recognizer,
        session=VoiceSession(machine, recorder, recognizer, paster),
        view=view,
        task_runner=runner,
        foreground_window=lambda: 321,
    )
    controller.start()
    runner.complete_next()
    controller.toggle_recording()
    controller.toggle_recording()
    assert controller.state is AppState.FINALIZING
    assert len(runner.tasks) == 1

    controller.begin_shutdown()
    runner.complete_next()
    controller.finish_shutdown()

    assert paster.calls == []
    assert recognizer.unloaded is True
    assert controller.state is AppState.EXITING
    assert view.errors == []
    assert view.retry_errors == []


def test_cross_backend_model_switch_aborts_on_preflight_failure(
    tmp_path: Path,
) -> None:
    from vim2.preflight import PreflightResult

    machine = StateMachine()
    recognizer = FakeLifecycleRecognizer()
    recorder = FakeRecorder(tmp_path)
    paster = FakePaster()
    view = FakeView()
    repository = FakeSettingsRepository()
    restart_calls: list[bool] = []
    checked_models: list[ModelId] = []

    def failing_preflight(model_id: ModelId) -> PreflightResult:
        checked_models.append(model_id)
        return PreflightResult(
            ("Model is incomplete: missing weights", "Python dependency is missing: torch")
        )

    controller = AppController(
        machine=machine,
        settings=Settings(selected_model=ModelId.CPU),
        settings_repository=repository,
        recognizer=recognizer,
        session=VoiceSession(machine, recorder, recognizer, paster),
        view=view,
        task_runner=ImmediateRunner(),
        foreground_window=lambda: 321,
        restart_application=lambda: restart_calls.append(True),
        preflight_check=failing_preflight,
    )
    controller.start()

    controller.switch_model(ModelId.GPU)

    assert checked_models == [ModelId.GPU]
    assert controller.selected_model is ModelId.CPU
    assert controller.state is AppState.READY
    assert repository.saved_models == []
    assert repository.saved == []
    assert restart_calls == []
    assert recognizer.switched == []
    assert len(view.errors) == 1
    assert "Model is incomplete: missing weights" in view.errors[0]
    assert "Python dependency is missing: torch" in view.errors[0]


def test_cross_backend_model_switch_defaults_to_preflight_checker_with_paths(
    tmp_path: Path,
) -> None:
    from vim2.paths import AppPaths

    machine = StateMachine()
    recognizer = FakeLifecycleRecognizer()
    recognizer._paths = AppPaths.from_root(tmp_path)
    recorder = FakeRecorder(tmp_path)
    paster = FakePaster()
    view = FakeView()
    repository = FakeSettingsRepository()
    restart_calls: list[bool] = []
    controller = AppController(
        machine=machine,
        settings=Settings(selected_model=ModelId.CPU),
        settings_repository=repository,
        recognizer=recognizer,
        session=VoiceSession(machine, recorder, recognizer, paster),
        view=view,
        task_runner=ImmediateRunner(),
        foreground_window=lambda: 321,
        restart_application=lambda: restart_calls.append(True),
    )
    controller.start()

    controller.switch_model(ModelId.GPU)

    assert controller.selected_model is ModelId.CPU
    assert controller.state is AppState.READY
    assert repository.saved_models == []
    assert restart_calls == []
    assert len(view.errors) == 1
    assert "Model is incomplete" in view.errors[0]


def test_controller_toggles_public_place_mode_only_when_ready(
    tmp_path: Path,
) -> None:
    controller, _, _, _, view, repository = _controller(tmp_path, ["结果"])
    saved_flags: list[bool] = []
    repository.save_public_place_mode = saved_flags.append
    rendered_flags: list[bool] = []
    feedback_flags: list[bool] = []
    view.render_public_place_mode = rendered_flags.append
    view.show_public_place_mode_feedback = feedback_flags.append

    controller.start()
    assert controller.public_place_mode is False

    controller.set_public_place_mode(True)
    assert controller.public_place_mode is True
    assert controller._session.public_place_mode is True
    assert saved_flags == [True]
    assert rendered_flags[-1] is True
    assert feedback_flags == [True]

    # Switching while recording is blocked
    controller.toggle_recording()
    assert controller.state is AppState.RECORDING
    controller.set_public_place_mode(False)
    assert controller.public_place_mode is True
    assert saved_flags == [True]


def test_controller_enforces_voiceprint_prerequisite_and_downgrades_to_denoise_on_clear(
    tmp_path: Path,
) -> None:
    from vim2.config import PublicPlaceLevel
    from vim2.recognizer import TranscriptionCancelled

    enrolled_state = [False]
    should_cancel = [False]

    def _enroll() -> object:
        if should_cancel[0]:
            raise TranscriptionCancelled("cancelled")
        enrolled_state[0] = True
        return object()

    def _clear() -> None:
        enrolled_state[0] = False

    machine = StateMachine()
    recognizer = FakeLifecycleRecognizer(["ok"])
    recorder = FakeRecorder(tmp_path)
    paster = FakePaster()
    view = FakeView()
    repository = FakeSettingsRepository()
    saved_levels: list[PublicPlaceLevel] = []
    repository.save_public_place_level = saved_levels.append

    controller = AppController(
        machine=machine,
        settings=Settings(selected_model=ModelId.GPU),
        settings_repository=repository,
        recognizer=recognizer,
        session=VoiceSession(machine, recorder, recognizer, paster),
        view=view,
        task_runner=ImmediateRunner(),
        foreground_window=lambda: 321,
        enroll_speaker=_enroll,
        clear_speaker=_clear,
        speaker_status_provider=lambda: (enrolled_state[0], True),
    )
    controller.start()
    assert controller.public_place_level is PublicPlaceLevel.OFF

    # 1. Cancelled enrollment keeps previous tier (OFF) with no error balloon
    should_cancel[0] = True
    controller.set_public_place_level(PublicPlaceLevel.VOICEPRINT)
    assert controller.public_place_level is PublicPlaceLevel.OFF
    assert view.errors == []

    # 2. Successful enrollment automatically activates requested VOICEPRINT tier
    should_cancel[0] = False
    controller.set_public_place_level(PublicPlaceLevel.VOICEPRINT)
    assert enrolled_state[0] is True
    assert controller.public_place_level is PublicPlaceLevel.VOICEPRINT
    assert saved_levels[-1] is PublicPlaceLevel.VOICEPRINT

    # 3. Clearing voiceprint while in VOICEPRINT downgrades to nearest valid tier: DENOISE
    controller.clear_speaker_voice()
    assert enrolled_state[0] is False
    assert controller.public_place_level is PublicPlaceLevel.DENOISE
    assert saved_levels[-1] is PublicPlaceLevel.DENOISE

    # 4. Clearing voiceprint while in OFF stays OFF
    controller.set_public_place_level(PublicPlaceLevel.OFF)
    controller.clear_speaker_voice()
    assert controller.public_place_level is PublicPlaceLevel.OFF


def test_controller_cancel_during_finalizing_returns_to_ready_without_pasting(
    tmp_path: Path,
) -> None:
    from vim2.recognizer import TranscriptionCancelled

    machine = StateMachine()

    class CancellableRecognizer(FakeLifecycleRecognizer):
        def transcribe(self, artifact, model_id, *, cancel_event=None):
            if cancel_event is not None and cancel_event.is_set():
                raise TranscriptionCancelled("cancelled during finalizing")
            return super().transcribe(artifact, model_id, cancel_event=cancel_event)

    recognizer = CancellableRecognizer(["stale text"])
    recorder = FakeRecorder(tmp_path)
    paster = FakePaster()
    view = FakeView()
    repository = FakeSettingsRepository()
    runner = DeferredRunner()
    controller = AppController(
        machine=machine,
        settings=Settings(selected_model=ModelId.GPU),
        settings_repository=repository,
        recognizer=recognizer,
        session=VoiceSession(machine, recorder, recognizer, paster),
        view=view,
        task_runner=runner,
        foreground_window=lambda: 321,
    )
    controller.start()
    runner.complete_next()
    controller.toggle_recording()
    controller.toggle_recording()
    assert controller.state is AppState.FINALIZING
    assert len(runner.tasks) == 1

    # User presses Esc during FINALIZING
    controller.cancel()
    assert view.hide_count >= 1

    # Worker finishes unwinding with TranscriptionCancelled
    runner.complete_next()

    assert controller.state is AppState.READY
    assert paster.calls == []
    assert view.errors == []
    assert view.retry_errors == []


def test_late_preview_completion_after_stop_does_not_overwrite_finalizing_ui(
    tmp_path: Path,
) -> None:
    queued: list[tuple[object, object, object]] = []

    class _DeferredRunner:
        def submit(self, fn, on_success, on_error) -> None:
            queued.append((fn, on_success, on_error))

    machine = StateMachine()
    recognizer = FakeLifecycleRecognizer(["partial", "final"])
    recorder = FakeRecorder(tmp_path)
    paster = FakePaster()
    view = FakeView()
    repository = FakeSettingsRepository()
    controller = AppController(
        machine=machine,
        settings=Settings(selected_model=ModelId.CPU),
        settings_repository=repository,
        recognizer=recognizer,
        session=VoiceSession(machine, recorder, recognizer, paster),
        view=view,
        task_runner=_DeferredRunner(),
        foreground_window=lambda: 321,
    )
    controller.start()
    fn, ok, _ = queued.pop(0)
    ok(fn())

    controller.toggle_recording()
    controller.request_preview()
    assert len(queued) == 1

    # User presses stop while preview is still running -> UI enters FINALIZING
    controller.toggle_recording()
    assert view.states[-1] is AppState.FINALIZING

    # Late preview callback arrives after stop: must NOT call show_preview
    # and revert the overlay back to red recording state.
    _prev_fn, prev_ok, _ = queued.pop(0)
    prev_ok("partial")
    assert view.previews == []


def test_controller_start_warms_public_place_components_in_parallel(
    tmp_path: Path,
) -> None:
    machine = StateMachine()
    barrier = threading.Barrier(2)
    events: list[str] = []

    class _BarrierRecognizer(FakeLifecycleRecognizer):
        def load(self, model_id: ModelId) -> None:
            barrier.wait(timeout=2.0)
            events.append("model")
            super().load(model_id)

    class _DeferredAudioProcessor:
        def __init__(self) -> None:
            self.loaded = False

        def ensure_loaded(self) -> None:
            barrier.wait(timeout=2.0)
            self.loaded = True
            events.append("frontend")

        def unload(self) -> None:
            self.loaded = False

    recognizer = _BarrierRecognizer()
    audio_processor = _DeferredAudioProcessor()
    session = VoiceSession(
        machine,
        FakeRecorder(tmp_path),
        recognizer,
        FakePaster(),
        public_place_mode=True,
        audio_processor=audio_processor,
        defer_component_load=True,
    )
    assert audio_processor.loaded is False

    controller = AppController(
        machine=machine,
        settings=Settings(selected_model=ModelId.CPU),
        settings_repository=FakeSettingsRepository(),
        recognizer=recognizer,
        session=session,
        view=FakeView(),
        task_runner=ImmediateRunner(),
        foreground_window=lambda: 123,
    )
    controller.start()

    assert controller.state is AppState.READY
    assert audio_processor.loaded is True
    assert set(events) == {"model", "frontend"}

