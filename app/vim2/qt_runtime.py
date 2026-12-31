from __future__ import annotations

import ctypes
import logging
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

from PySide6.QtCore import (
    QObject,
    QRunnable,
    QThreadPool,
    QTimer,
    Signal,
    Slot,
)
from PySide6.QtWidgets import QApplication, QMessageBox, QSystemTrayIcon
from PySide6.QtMultimedia import QMediaDevices

from vim2.application import SingleInstanceGuard
from vim2.audio import AudioRecorder
from vim2.audio_frontend import PublicPlaceAudioProcessor
from vim2.clipboard import NativeWindowsApi, WindowsClipboardPaster
from vim2.config import PublicPlaceLevel, Settings, SettingsRepository
from vim2.controller import AppController
from vim2.diagnostics import clear_debug_recordings, has_debug_recordings
from vim2.foreground import ForegroundWindowTracker
from vim2.hotkey import (
    HotkeyDispatcher,
    WindowsHotkeyListener,
    parse_hotkey,
)
from vim2.hotwords import HotwordRepository
from vim2.models import ModelId
from vim2.paths import AppPaths
from vim2.polish import (
    DEFAULT_VRAM_RESERVE_GB,
    SEPARATION_VRAM_RESERVE_GB,
    LlamaServerManager,
    LocalLlmPolisher,
    has_llama_cuda_backend,
    resolve_llama_server_executable,
    resolve_polish_model_path,
)
from vim2.postprocessing import create_text_postprocessor
from vim2.preflight import PreflightChecker
from vim2.recognizer import QwenRecognizer, TranscriptionCancelled
from vim2.segment_audio import PublicPlaceSegmentPreparer
from vim2.session import VoiceSession
from vim2.speaker_guard import SpeakerGuard, SpeakerProfileStore
from vim2.state import AppState, StateMachine
from vim2.ui import DesktopView
from vim2.win32 import user32


RESTART_EXIT_CODE = 75


class _WorkerSignals(QObject):
    succeeded = Signal(object)
    failed = Signal(object)
    finished = Signal()


class _Worker(QRunnable):
    def __init__(self, work: Callable[[], object]) -> None:
        super().__init__()
        self.work = work
        self.signals = _WorkerSignals()

    @Slot()
    def run(self) -> None:
        try:
            result = self.work()
        except TranscriptionCancelled as exc:
            logging.getLogger(__name__).debug("Background task cancelled")
            self.signals.failed.emit(exc)
        except Exception as exc:
            logging.getLogger(__name__).exception("Background task failed")
            self.signals.failed.emit(exc)
        else:
            self.signals.succeeded.emit(result)
        finally:
            self.signals.finished.emit()


class QtTaskRunner:
    def __init__(self, pool: QThreadPool | None = None) -> None:
        self._pool = pool or QThreadPool.globalInstance()
        self._workers: set[_Worker] = set()

    def submit(
        self,
        work: Callable[[], object],
        on_success: Callable[[object], None],
        on_error: Callable[[Exception], None],
    ) -> None:
        worker = _Worker(work)
        self._workers.add(worker)
        worker.signals.succeeded.connect(on_success)
        worker.signals.failed.connect(on_error)
        worker.signals.finished.connect(
            lambda: self._workers.discard(worker)
        )
        self._pool.start(worker)

    def wait_for_done(self) -> None:
        self._pool.waitForDone()


class ProcessHandle(Protocol):
    def poll(self) -> int | None: ...


class HotwordEditorProcess(QObject):
    changed = Signal()

    def __init__(
        self,
        path: Path,
        *,
        launch: Callable[[list[str]], ProcessHandle] = subprocess.Popen,
    ) -> None:
        super().__init__()
        self._path = path.resolve()
        self._launch = launch
        self._process: ProcessHandle | None = None
        self._opened_modified_time_ns: int | None = None
        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(250)
        self._poll_timer.timeout.connect(self.check_process)

    def open(self) -> bool:
        if self._process is not None:
            if self._process.poll() is None:
                return True
            self._finish_process()
        HotwordRepository(self._path).ensure_file()
        self._opened_modified_time_ns = self._file_modified_time_ns()
        try:
            self._process = self._launch(
                ["notepad.exe", str(self._path)]
            )
        except OSError:
            logging.getLogger(__name__).exception(
                "Failed to open hotword editor"
            )
            self._process = None
            return False
        self._poll_timer.start()
        return True

    def check_process(self) -> None:
        if self._process is None or self._process.poll() is None:
            return
        self._finish_process()

    def stop(self) -> None:
        self._poll_timer.stop()
        self._process = None
        self._opened_modified_time_ns = None

    def _finish_process(self) -> None:
        self._process = None
        self._poll_timer.stop()
        modified_time_ns = self._file_modified_time_ns()
        if (
            modified_time_ns is not None
            and modified_time_ns != self._opened_modified_time_ns
        ):
            self.changed.emit()
        self._opened_modified_time_ns = None

    def _file_modified_time_ns(self) -> int | None:
        try:
            return self._path.stat().st_mtime_ns
        except FileNotFoundError:
            return None


class _HotkeyBridge(QObject):
    toggle_requested = Signal()
    cancel_requested = Signal()


class _PolishBridge(QObject):
    polishing_started = Signal(object)
    polishing_finished = Signal(object)


def _enable_per_monitor_dpi() -> None:
    user32().SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))


def _restart_process(
    paths: AppPaths,
    *,
    guard: SingleInstanceGuard | None = None,
) -> subprocess.Popen[bytes]:
    if guard is not None:
        guard.close()
    return subprocess.Popen(
        [
            sys.executable,
            "-m",
            "vim2",
            "--root",
            str(paths.root),
            "--windowed",
        ],
        close_fds=True,
    )


def _prepare_desktop_runtime(
    app: QApplication,
    view: DesktopView,
    recognizer: QwenRecognizer,
    controller: AppController,
) -> None:
    view.show()
    app.processEvents()
    recognizer.initialize_runtime(controller.selected_model)
    controller.start()


def _cleanup_desktop_runtime(
    *,
    hotkey,
    hotword_editor,
    controller,
    runner,
    view,
    foreground,
    guard,
) -> None:
    hotkey.stop()
    hotword_editor.stop()
    controller.begin_shutdown()
    runner.wait_for_done()
    controller.finish_shutdown()
    view.tray.hide()
    foreground.close()
    guard.close()


def run_qt_application(paths: AppPaths, settings: Settings) -> int:
    _enable_per_monitor_dpi()
    app = QApplication(sys.argv)
    app.setApplicationName("VIM2")
    app.setQuitOnLastWindowClosed(False)

    guard = SingleInstanceGuard()
    if not guard.acquire():
        QMessageBox.information(None, "VIM2", "VIM2 已经在运行。")
        return 0
    if not QSystemTrayIcon.isSystemTrayAvailable():
        QMessageBox.critical(None, "VIM2", "系统托盘不可用，VIM2 无法启动。")
        guard.close()
        return 1

    view = DesktopView()
    clipboard_owner = int(view.overlay.winId())
    machine = StateMachine()
    recognizer = QwenRecognizer(paths)
    media_devices = QMediaDevices(app)
    recorder = AudioRecorder(
        default_input_id=lambda: bytes(media_devices.defaultAudioInput().id())
    )
    windows_api = NativeWindowsApi(clipboard_owner=clipboard_owner)
    foreground = ForegroundWindowTracker(windows_api.set_foreground_window)
    bridge = _HotkeyBridge()
    enrollment_active_cancel: list[threading.Event] = []
    dispatcher = HotkeyDispatcher(
        parse_hotkey(settings.hotkey),
        on_toggle=bridge.toggle_requested.emit,
        on_cancel=bridge.cancel_requested.emit,
        is_cancellable=lambda: (
            machine.current
            in {
                AppState.RECORDING,
                AppState.LIVE_TRANSCRIBING,
                AppState.RETRY_PENDING,
            }
            or bool(enrollment_active_cancel)
        ),
    )
    hotkey = WindowsHotkeyListener(dispatcher)
    paster = WindowsClipboardPaster(
        windows_api,
        wait_until_hotkey_released=hotkey.wait_until_released,
    )
    polish_bridge = _PolishBridge()
    polish_bridge.polishing_started.connect(view.show_polishing)
    polish_bridge.polishing_finished.connect(view.show_polish_result)
    initial_level = settings.public_place_level
    if (
        initial_level is PublicPlaceLevel.SEPARATION
        and settings.selected_model is not ModelId.GPU
    ):
        initial_level = PublicPlaceLevel.VOICEPRINT
    speaker_guard = SpeakerGuard(
        model_path=paths.speaker_model_path,
        profile_store=SpeakerProfileStore(paths.speaker_profile_file),
        lazy=initial_level in (PublicPlaceLevel.OFF, PublicPlaceLevel.DENOISE),
    )
    # Startup self-healing: never enter VOICEPRINT or SEPARATION without a valid
    # enrolled voiceprint; downgrade cleanly to DENOISE and persist.
    if (
        initial_level
        in (PublicPlaceLevel.VOICEPRINT, PublicPlaceLevel.SEPARATION)
        and not speaker_guard.has_enrolled_profile
    ):
        logging.getLogger(__name__).info(
            "Startup public_place_level=%s requires an enrolled voiceprint; "
            "downgrading to denoise",
            initial_level.value,
        )
        initial_level = PublicPlaceLevel.DENOISE
        SettingsRepository(paths.config_dir).save_public_place_level(
            initial_level
        )
    if initial_level is not settings.public_place_level:
        from dataclasses import replace as _replace_settings

        settings = _replace_settings(
            settings,
            public_place_mode=initial_level is not PublicPlaceLevel.OFF,
            public_place_level=initial_level,
        )
    audio_processor = PublicPlaceAudioProcessor(
        denoiser_model_path=paths.denoiser_model_path,
        lazy=initial_level is PublicPlaceLevel.OFF,
    )
    gpu_separator = None
    if settings.selected_model is ModelId.GPU:
        from vim2.mossformer_engine import MossFormerGpuSeparator

        gpu_separator = MossFormerGpuSeparator(paths.separator_model_path)
    polish_server = LlamaServerManager(
        paths,
        reserve_vram_gb_provider=lambda: (
            SEPARATION_VRAM_RESERVE_GB
            if gpu_separator is not None and gpu_separator.is_loaded
            else DEFAULT_VRAM_RESERVE_GB
        ),
    )
    polisher = LocalLlmPolisher(
        polish_server,
        hotwords_provider=lambda: HotwordRepository(
            paths.hotwords_file
        ).load().entries,
        prompt_path=paths.polish_prompt_file,
        timeout_ms=settings.polish_timeout_ms,
        on_polishing=polish_bridge.polishing_started.emit,
        on_polished=polish_bridge.polishing_finished.emit,
    )
    segment_preparer = PublicPlaceSegmentPreparer(
        speaker_guard,
        separator=gpu_separator,
        separation_enabled=initial_level is PublicPlaceLevel.SEPARATION,
    )
    if speaker_guard.enrolled_profile is not None:
        audio_processor.calibrate_microphone(
            noise_rms=speaker_guard.enrolled_profile.mic_noise_rms,
            speech_rms=speaker_guard.enrolled_profile.mic_speech_rms,
        )

    shutdown_event = threading.Event()

    def _cancel_current_enrollment() -> None:
        for ev in list(enrollment_active_cancel):
            ev.set()

    def _enroll_speaker_sample() -> object:
        import numpy as np

        if shutdown_event.is_set():
            raise TranscriptionCancelled("Speaker enrollment cancelled on shutdown")
        cancel_ev = threading.Event()
        enrollment_active_cancel.append(cancel_ev)
        recorder.start()
        try:
            # Speech-driven capture: wait until >= 2.5s of active speech has been
            # spoken, then wait for 1.0s of natural trailing silence (hard cap 15s).
            min_speech_s = 2.5
            finish_silence_s = 1.0
            max_total_s = 15.0
            poll_s = 0.20
            started_at = time.monotonic()
            active_speech_s = 0.0
            trailing_silence_s = 0.0
            last_checked_frame = 0

            while True:
                if shutdown_event.is_set() or cancel_ev.wait(poll_s):
                    recorder.cancel()
                    raise TranscriptionCancelled(
                        "Speaker enrollment cancelled"
                    )
                if shutdown_event.is_set():
                    recorder.cancel()
                    raise TranscriptionCancelled(
                        "Speaker enrollment cancelled on shutdown"
                    )
                elapsed = time.monotonic() - started_at
                end_frame = recorder.captured_frames
                if end_frame > last_checked_frame:
                    delta = recorder.read_range(last_checked_frame, end_frame)
                    last_checked_frame = end_frame
                    try:
                        win = max(1, int(delta.sample_rate * 0.05))
                        n_win = delta.frame_count // win
                        if n_win > 0:
                            frames = delta.samples[: n_win * win].reshape(n_win, win)
                            rms_vals = np.sqrt(
                                np.mean(frames.astype(np.float64) ** 2, axis=1)
                            )
                            speech_mask = rms_vals >= 0.0025
                            active_speech_s += float(np.sum(speech_mask)) * 0.05
                            for is_sp in speech_mask:
                                if is_sp:
                                    trailing_silence_s = 0.0
                                else:
                                    trailing_silence_s += 0.05
                    finally:
                        recorder.discard(delta)

                if (
                    active_speech_s >= min_speech_s
                    and trailing_silence_s >= finish_silence_s
                ):
                    break
                if elapsed >= max_total_s:
                    break

            artifact = recorder.stop()
        except Exception:
            try:
                recorder.cancel()
            except Exception:
                pass
            raise
        finally:
            if cancel_ev in enrollment_active_cancel:
                enrollment_active_cancel.remove(cancel_ev)
        try:
            if shutdown_event.is_set() or cancel_ev.is_set():
                raise TranscriptionCancelled("Speaker enrollment cancelled")
            profile = speaker_guard.enroll(
                artifact.samples, artifact.sample_rate
            )
            audio_processor.calibrate_microphone(
                noise_rms=profile.mic_noise_rms,
                speech_rms=profile.mic_speech_rms,
            )
            return profile
        finally:
            recorder.discard(artifact)

    def _clear_speaker_sample() -> None:
        speaker_guard.clear_enrollment()
        audio_processor.reset_calibration()

    session = VoiceSession(
        machine,
        recorder,
        recognizer,
        paster,
        tail_overlap_seconds=settings.tail_overlap_seconds,
        preview_window_seconds=settings.preview_window_seconds,
        text_postprocessor=create_text_postprocessor(
            normalize_numbers=settings.normalize_numbers,
            polisher=polisher,
        ),
        public_place_mode=initial_level is not PublicPlaceLevel.OFF,
        public_place_level=initial_level,
        audio_processor=audio_processor,
        speaker_guard=speaker_guard,
        segment_preparer=segment_preparer,
        debug_mode=settings.debug_mode,
        debug_recordings_dir=paths.debug_recordings_dir,
    )
    runner = QtTaskRunner()
    hotword_editor = HotwordEditorProcess(paths.hotwords_file)
    controller = AppController(
        machine=machine,
        settings=settings,
        settings_repository=SettingsRepository(paths.config_dir),
        recognizer=recognizer,
        session=session,
        view=view,
        task_runner=runner,
        foreground_window=foreground,
        restart_application=lambda: app.exit(RESTART_EXIT_CODE),
        open_hotwords_file=hotword_editor.open,
        preflight_check=lambda model_id: PreflightChecker(paths).check(
            model_id, check_cuda=False
        ),
        polish_server=polish_server,
        enroll_speaker=_enroll_speaker_sample,
        clear_speaker=_clear_speaker_sample,
        speaker_status_provider=lambda: (
            speaker_guard.has_enrolled_profile,
            speaker_guard.is_available,
        ),
        clear_debug_recordings=lambda: (
            clear_debug_recordings(paths.debug_recordings_dir),
            not has_debug_recordings(paths.debug_recordings_dir),
        ),
        separation_available_provider=lambda: segment_preparer.has_gpu_separator,
        separation_reason_provider=lambda: segment_preparer.separation_unavailable_reason,
        cancel_speaker_enrollment=_cancel_current_enrollment,
    )
    hotword_editor.changed.connect(controller.hotwords_file_changed)
    bridge.toggle_requested.connect(controller.toggle_recording)
    bridge.cancel_requested.connect(controller.cancel)
    view.bind(
        controller,
        app.quit,
        restore_focus=foreground.restore_last_active,
    )
    view.bind_microphones(recorder)
    view.bind_model_availability(
        lambda mid: PreflightChecker(paths).model_unavailable_reason(mid)
    )
    view.bind_polish_availability(
        lambda: has_llama_cuda_backend(paths),
        model_provider=lambda mid: resolve_polish_model_path(
            paths, mid
        ).is_file(),
        runtime_provider=lambda dev: (
            resolve_llama_server_executable(paths, dev) is not None
        ),
    )
    view.render_public_place_level(
        initial_level,
        separation_available=segment_preparer.has_gpu_separator,
        separation_reason=segment_preparer.separation_unavailable_reason,
    )
    view.render_debug_mode(settings.debug_mode)

    try:
        hotkey.start()
    except (OSError, RuntimeError) as exc:
        foreground.close()
        QMessageBox.critical(
            None, "VIM2", f"无法注册全局热键 {settings.hotkey}：{exc}"
        )
        guard.close()
        return 1

    cleaned_up = False

    def cleanup() -> None:
        nonlocal cleaned_up
        if cleaned_up:
            return
        cleaned_up = True
        shutdown_event.set()
        _cancel_current_enrollment()
        segment_preparer.unload()
        audio_processor.unload()
        _cleanup_desktop_runtime(
            hotkey=hotkey,
            hotword_editor=hotword_editor,
            controller=controller,
            runner=runner,
            view=view,
            foreground=foreground,
            guard=guard,
        )

    app.aboutToQuit.connect(cleanup)
    _prepare_desktop_runtime(app, view, recognizer, controller)
    exit_code = app.exec()
    cleanup()
    if exit_code == RESTART_EXIT_CODE:
        logging.getLogger(__name__).info(
            "Restarting to isolate model backend"
        )
        _restart_process(paths, guard=guard)
        return 0
    return exit_code
