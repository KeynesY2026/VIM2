from __future__ import annotations

from dataclasses import replace
import logging
from pathlib import Path
import threading
from typing import Callable, Protocol

from vim2.config import PublicPlaceLevel, Settings
from vim2.hotwords import HotwordSnapshot
from vim2.models import MODEL_SPECS, ModelId
from vim2.paths import AppPaths
from vim2.polish import (
    PolishDevice,
    PolishModelId,
)
from vim2.preflight import PreflightChecker, PreflightResult
from vim2.recognizer import TranscriptionCancelled
from vim2.session import FinalRecognitionError, VoiceSession
from vim2.state import AppState, StateMachine


logger = logging.getLogger(__name__)


class SettingsWriter(Protocol):
    def save(self, settings: Settings) -> None: ...

    def save_selected_model(self, model_id: ModelId) -> None: ...


class ModelLifecycle(Protocol):
    @property
    def loaded_model(self) -> ModelId | None: ...

    def load(self, model_id: ModelId) -> None: ...

    def switch(self, model_id: ModelId) -> None: ...

    def unload(self) -> None: ...

    def reload_hotwords(self) -> HotwordSnapshot: ...


class PolishServerLifecycle(Protocol):
    @property
    def device(self) -> PolishDevice: ...

    @property
    def model_id(self) -> PolishModelId: ...

    @property
    def is_running(self) -> bool: ...

    def configure(
        self,
        device: PolishDevice,
        model_id: PolishModelId,
    ) -> None: ...

    def stop(self) -> None: ...


class ControllerView(Protocol):
    def render_state(self, state: AppState, model_id: ModelId) -> None: ...

    def start_recording_timers(
        self,
        max_seconds: int,
        target_window: int,
        preview_interval_ms: int,
    ) -> None: ...

    def stop_recording_timers(self) -> None: ...

    def show_preview(self, text: str) -> None: ...

    def show_error(self, message: str) -> None: ...

    def show_warning(self, message: str) -> None: ...

    def show_info(self, message: str) -> None: ...

    def show_retry_error(self, message: str) -> None: ...

    def hide_overlay(self) -> None: ...


class TaskRunner(Protocol):
    def submit(
        self,
        work: Callable[[], object],
        on_success: Callable[[object], None],
        on_error: Callable[[Exception], None],
    ) -> None: ...


class AppController:
    def __init__(
        self,
        *,
        machine: StateMachine,
        settings: Settings,
        settings_repository: SettingsWriter,
        recognizer: ModelLifecycle,
        session: VoiceSession,
        view: ControllerView,
        task_runner: TaskRunner,
        foreground_window: Callable[[], int],
        restart_application: Callable[[], None] = lambda: None,
        open_hotwords_file: Callable[[], bool] = lambda: False,
        preflight_check: Callable[[ModelId], PreflightResult] | None = None,
        polish_server: PolishServerLifecycle | None = None,
        enroll_speaker: Callable[[], object] | None = None,
        clear_speaker: Callable[[], None] | None = None,
        speaker_status_provider: Callable[[], tuple[bool, bool]] | None = None,
        clear_debug_recordings: Callable[[], object] | None = None,
        separation_available_provider: Callable[[], bool] | None = None,
        separation_reason_provider: Callable[[], str | None] | None = None,
        cancel_speaker_enrollment: Callable[[], None] | None = None,
    ) -> None:
        self._machine = machine
        self._settings = settings
        self._settings_repository = settings_repository
        self._recognizer = recognizer
        self._session = session
        self._view = view
        self._runner = task_runner
        self._foreground_window = foreground_window
        self._restart_application = restart_application
        self._open_hotwords_file = open_hotwords_file
        self._polish_server = polish_server
        self._enroll_speaker = enroll_speaker
        self._clear_speaker = clear_speaker
        self._speaker_status_provider = speaker_status_provider
        self._clear_debug_recordings = clear_debug_recordings
        self._separation_available_provider = separation_available_provider
        self._separation_reason_provider = separation_reason_provider
        self._cancel_speaker_enrollment = cancel_speaker_enrollment
        self._pending_public_place_level: PublicPlaceLevel | None = None
        self._enrolling_speaker = False
        if preflight_check is not None:
            self._preflight_check: Callable[[ModelId], PreflightResult] | None = (
                preflight_check
            )
        else:
            recognizer_paths = getattr(recognizer, "_paths", None)
            if isinstance(recognizer_paths, AppPaths):
                self._preflight_check = (
                    lambda model_id, paths=recognizer_paths: PreflightChecker(
                        paths
                    ).check(model_id, check_cuda=False)
                )
            else:
                self._preflight_check = None
        self._preview_busy = False
        self._preview_pending = False
        self._preview_cancel_event: threading.Event | None = None
        self._stop_requested = False
        self._cancel_requested = False
        self._operation_busy = False
        self._hotword_reload_pending = False
        self._shutting_down = False
        self._last_export_error: str | None = None

    @property
    def state(self) -> AppState:
        return self._machine.current

    @property
    def selected_model(self) -> ModelId:
        return self._settings.selected_model

    @property
    def polish_device(self) -> PolishDevice:
        return self._settings.polish_device

    @property
    def polish_model(self) -> PolishModelId:
        return self._settings.polish_model

    @property
    def public_place_mode(self) -> bool:
        return self._settings.public_place_mode

    @property
    def public_place_level(self) -> PublicPlaceLevel:
        return self._settings.public_place_level

    @property
    def debug_mode(self) -> bool:
        return self._settings.debug_mode

    @property
    def is_enrolling_speaker(self) -> bool:
        return self._enrolling_speaker

    @property
    def last_export_error(self) -> str | None:
        return self._last_export_error

    def start(self) -> None:
        self._machine.transition_to(AppState.MODEL_LOADING)
        self._render()
        self._operation_busy = True
        self._runner.submit(
            lambda: self._recognizer.load(self.selected_model),
            self._on_model_loaded,
            self._on_startup_error,
        )

    def _on_model_loaded(self, result: object) -> None:
        del result
        self._operation_busy = False
        if self._shutting_down or self.state is AppState.EXITING:
            return
        self._machine.transition_to(AppState.READY)
        self._render()
        # Load MossFormer2 BEFORE GPU polish on startup so free-VRAM detection
        # accounts for MossFormer2 and polish-ready overlay is never overwritten.
        if self.public_place_level is PublicPlaceLevel.SEPARATION:
            self._preload_separation_async(startup=True)
            return
        self._start_startup_polish_if_needed()

    def _start_startup_polish_if_needed(self) -> None:
        if (
            self._polish_server is not None
            and self._settings.polish_device is not PolishDevice.OFF
        ):
            self._apply_polish_configuration(
                self._settings.polish_device,
                self._settings.polish_model,
                persist=False,
                startup=True,
            )

    def _on_startup_error(self, error: Exception) -> None:
        self._operation_busy = False
        if self._shutting_down or self.state is AppState.EXITING:
            return
        self._machine.transition_to(AppState.ERROR)
        self._render()
        self._view.show_error(f"模型加载失败：{error}")

    def toggle_recording(self) -> None:
        if self._shutting_down or self.state is AppState.EXITING or self._operation_busy:
            return
        if self._preview_busy:
            self._preview_pending = False
            if self._preview_cancel_event is not None:
                self._preview_cancel_event.set()
            if not self._stop_requested and self._seal_recording():
                self._stop_requested = True
                self._view.render_state(
                    AppState.FINALIZING, self.selected_model
                )
            return
        if self.state is AppState.READY:
            self._start_recording()
        elif self.state is AppState.RECORDING:
            self._finalize()

    def _start_recording(self) -> None:
        self._preview_pending = False
        target_window = self._foreground_window()
        try:
            self._session.start(
                target_window=target_window,
                model_id=self.selected_model,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            self._view.show_error(f"无法开始录音：{exc}")
            return
        self._render()
        uses_two_pass = bool(getattr(self._session, "uses_two_pass", False))
        if uses_two_pass:
            max_seconds = 0
            preview_interval_ms = 150
        else:
            max_seconds = self._settings.max_recording_seconds or 300
            preview_interval_ms = (
                min(500, self._settings.preview_interval_ms)
                if self._session.uses_live_draft
                else self._settings.preview_interval_ms
            )
        self._view.start_recording_timers(
            max_seconds,
            target_window,
            preview_interval_ms,
        )

    def request_preview(self) -> None:
        if self._shutting_down or self.state is AppState.EXITING:
            return
        if self._preview_busy:
            if not self._stop_requested and not self._cancel_requested:
                self._preview_pending = True
            return
        if self.state is not AppState.RECORDING:
            return
        should_run_preview = getattr(
            self._session, "should_run_preview", None
        )
        if should_run_preview is not None:
            try:
                if not should_run_preview():
                    return
            except TranscriptionCancelled:
                return
            except (OSError, RuntimeError, ValueError) as exc:
                self._view.show_warning(
                    f"实时转写失败，将在下一次刷新时重试：{exc}"
                )
                return
        self._preview_busy = True
        cancel_event = threading.Event()
        self._preview_cancel_event = cancel_event
        self._machine.transition_to(AppState.LIVE_TRANSCRIBING)
        self._render()
        self._runner.submit(
            lambda: self._session.preview(
                cancel_event=cancel_event, manage_state=False
            ),
            self._on_preview,
            self._on_preview_error,
        )

    def _on_preview(self, result: object) -> None:
        self._preview_busy = False
        self._preview_cancel_event = None
        if self._shutting_down or self.state is AppState.EXITING:
            return
        if self.state is AppState.LIVE_TRANSCRIBING:
            self._machine.transition_to(AppState.RECORDING)
        if result is not None and not self._stop_requested and not self._cancel_requested:
            show_two_pass = getattr(self._view, "show_two_pass_preview", None)
            if (
                bool(getattr(self._session, "uses_two_pass", False))
                and callable(show_two_pass)
            ):
                finalized, pending, active = self._session.latest_two_pass_layers
                show_two_pass(finalized, pending, active)
            else:
                self._view.show_preview(str(result))
        self._after_preview()

    def _on_preview_error(self, error: Exception) -> None:
        self._preview_busy = False
        self._preview_cancel_event = None
        if self._shutting_down or self.state is AppState.EXITING:
            return
        if self.state is AppState.LIVE_TRANSCRIBING:
            self._machine.transition_to(AppState.RECORDING)
        if not isinstance(error, TranscriptionCancelled):
            self._view.show_warning(
                f"实时转写失败，将在下一次刷新时重试：{error}"
            )
        self._after_preview()

    def _after_preview(self) -> None:
        if self._shutting_down or self.state is AppState.EXITING:
            return
        if self._cancel_requested:
            self._cancel_requested = False
            self.cancel()
        elif self._stop_requested:
            self._stop_requested = False
            self._finalize()
        else:
            self._preview_pending = False
            self._render()

    def _finalize(self) -> None:
        self._preview_pending = False
        if not self._seal_recording():
            return
        self._machine.transition_to(AppState.FINALIZING)
        self._render()
        self._operation_busy = True
        self._runner.submit(
            lambda: self._session.stop(manage_state=False),
            self._on_finalized,
            self._on_final_error,
        )

    def _seal_recording(self) -> bool:
        self._view.stop_recording_timers()
        try:
            self._session.seal()
        except (OSError, RuntimeError) as exc:
            self._stop_requested = False
            self._render()
            self._view.show_error(f"无法停止录音：{exc}")
            return False
        return True

    def _on_finalized(self, result: object) -> None:
        del result
        self._operation_busy = False
        if self._shutting_down or self.state is AppState.EXITING:
            return
        if self.state is AppState.FINALIZING:
            self._machine.transition_to(AppState.READY)
        self._render()
        self._view.hide_overlay()
        if self._session.warnings:
            warnings = "；".join(self._session.warnings)
            self._view.show_warning(
                f"录音期间出现 {warnings}，结果可能不完整。"
            )

    def _on_final_error(self, error: Exception) -> None:
        self._operation_busy = False
        if self._shutting_down or self.state is AppState.EXITING:
            return
        if self.state is AppState.FINALIZING:
            next_state = (
                AppState.RETRY_PENDING
                if isinstance(error, FinalRecognitionError)
                else AppState.READY
            )
            self._machine.transition_to(next_state)
        self._render()
        if isinstance(error, FinalRecognitionError):
            self._view.show_retry_error(str(error))
        else:
            self._view.show_error(str(error))

    def cancel(self) -> None:
        if self._shutting_down or self.state is AppState.EXITING:
            return
        if self._enrolling_speaker:
            self._pending_public_place_level = None
            if self._cancel_speaker_enrollment is not None:
                self._cancel_speaker_enrollment()
            return
        self._preview_pending = False
        if self._preview_busy:
            if self._preview_cancel_event is not None:
                self._preview_cancel_event.set()
            self._cancel_requested = True
            self._stop_requested = False
            return
        if self.state not in {AppState.RECORDING, AppState.RETRY_PENDING}:
            return
        self._view.stop_recording_timers()
        self._session.cancel()
        self._render()
        self._view.hide_overlay()

    def retry(self) -> None:
        if (
            self._shutting_down
            or self.state is not AppState.RETRY_PENDING
            or self._operation_busy
        ):
            return
        self._machine.transition_to(AppState.FINALIZING)
        self._render()
        self._operation_busy = True
        self._runner.submit(
            lambda: self._session.retry(manage_state=False),
            self._on_finalized,
            self._on_final_error,
        )

    def export_failed_recording(
        self, destination: Path, *, audio_only: bool = False,
    ) -> bool:
        self._last_export_error = None
        export_format = "WAV" if audio_only else "ZIP"
        logger.info(
            "Failure recording export requested: destination=%s format=%s "
            "state=%s busy=%s",
            destination, export_format, self.state.value, self._operation_busy,
        )
        if self.state is not AppState.RETRY_PENDING or self._operation_busy:
            self._last_export_error = (
                f"当前没有可导出的失败录音，或识别仍在进行。\n保存位置：{destination}"
            )
            logger.warning(
                "Failure recording export rejected: destination=%s state=%s busy=%s",
                destination, self.state.value, self._operation_busy,
            )
            self._view.show_error(self._last_export_error)
            return False
        try:
            self._session.export_failed_recording(destination, audio_only=audio_only)
        except (OSError, RuntimeError, ValueError, TypeError, MemoryError) as exc:
            logger.exception(
                "Failed to export recognition failure case: destination=%s format=%s",
                destination, export_format,
            )
            self._last_export_error = (
                f"保存位置：{destination}\n{type(exc).__name__}: {exc}"
            )
            self._view.show_error(f"导出失败：{self._last_export_error}")
            return False
        logger.info(
            "Failure recording exported: destination=%s format=%s",
            destination, export_format,
        )
        label = "原始录音" if audio_only else "调试案例"
        self._view.show_info(f"{label}已保存：{destination}")
        return True

    def reload_hotwords(self) -> None:
        if (
            self._shutting_down
            or self.state is not AppState.READY
            or self._operation_busy
        ):
            return
        self._submit_hotword_reload(automatic=False)

    def hotwords_file_changed(self) -> None:
        if self._shutting_down or self.state is AppState.EXITING:
            return
        self._hotword_reload_pending = True
        self._reload_pending_hotwords()

    def _reload_pending_hotwords(self) -> None:
        if (
            self._shutting_down
            or not self._hotword_reload_pending
            or self.state is not AppState.READY
            or self._operation_busy
        ):
            return
        self._hotword_reload_pending = False
        self._submit_hotword_reload(automatic=True)

    def _set_view_busy(self, label: str | None) -> None:
        set_busy = getattr(self._view, "set_busy", None)
        if callable(set_busy):
            set_busy(label)

    def _submit_hotword_reload(self, *, automatic: bool) -> None:
        self._operation_busy = True
        self._set_view_busy("正在加载热词")
        self._runner.submit(
            self._recognizer.reload_hotwords,
            lambda result: self._on_hotwords_reloaded(
                result, automatic=automatic
            ),
            lambda error: self._on_hotword_reload_error(
                error, automatic=automatic
            ),
        )

    def _on_hotwords_reloaded(
        self, result: object, *, automatic: bool = False
    ) -> None:
        self._operation_busy = False
        self._set_view_busy(None)
        if self._shutting_down or self.state is AppState.EXITING:
            return
        if not isinstance(result, HotwordSnapshot):
            self._view.show_error("重新加载热词失败：返回了无效结果。")
            self._reload_pending_hotwords()
            return
        action = "自动加载" if automatic else "重新加载"
        self._view.show_info(f"已{action} {len(result.entries)} 个热词。")
        self._reload_pending_hotwords()

    def _on_hotword_reload_error(
        self, error: Exception, *, automatic: bool = False
    ) -> None:
        del automatic
        self._operation_busy = False
        self._set_view_busy(None)
        if self._shutting_down or self.state is AppState.EXITING:
            return
        self._view.show_error(
            "重新加载热词失败，继续使用上次成功的词表："
            f"{error}"
        )
        self._reload_pending_hotwords()

    def open_hotwords_file(self) -> None:
        try:
            opened = self._open_hotwords_file()
        except (OSError, RuntimeError):
            opened = False
        if not opened:
            self._view.show_error("无法打开热词文件。")

    def switch_model(self, model_id: ModelId) -> None:
        if (
            self._shutting_down
            or self.state is not AppState.READY
            or model_id is self.selected_model
            or self._operation_busy
        ):
            return
        if (
            MODEL_SPECS[model_id].backend
            is not MODEL_SPECS[self.selected_model].backend
        ):
            if self._preflight_check is not None:
                result = self._preflight_check(model_id)
                if not result.ok:
                    details = "\n".join(
                        f"- {error}" for error in result.errors
                    )
                    logger.warning(
                        "Cross-backend model switch to %s blocked by preflight: %s",
                        model_id,
                        "; ".join(result.errors),
                    )
                    self._view.show_error(
                        f"无法切换到模型 {MODEL_SPECS[model_id].display_name}：\n{details}"
                    )
                    self._render()
                    return
            self._settings = replace(
                self._settings, selected_model=model_id
            )
            self._settings_repository.save_selected_model(model_id)
            self._restart_application()
            return
        self._machine.transition_to(AppState.MODEL_SWITCHING)
        self._view.render_state(AppState.MODEL_SWITCHING, model_id)
        self._operation_busy = True
        self._runner.submit(
            lambda: self._recognizer.switch(model_id),
            lambda result: self._on_model_switched(model_id, result),
            self._on_model_switch_error,
        )

    def _on_model_switched(
        self, model_id: ModelId, result: object
    ) -> None:
        del result
        self._operation_busy = False
        if self._shutting_down or self.state is AppState.EXITING:
            return
        self._settings = replace(self._settings, selected_model=model_id)
        self._settings_repository.save_selected_model(model_id)
        self._machine.transition_to(AppState.READY)
        self._render()

    def _on_model_switch_error(self, error: Exception) -> None:
        self._operation_busy = False
        if self._shutting_down or self.state is AppState.EXITING:
            return
        next_state = (
            AppState.READY
            if self._recognizer.loaded_model is self.selected_model
            else AppState.ERROR
        )
        self._machine.transition_to(next_state)
        self._render()
        self._view.show_error(f"模型切换失败：{error}")

    def set_polish_device(self, device: PolishDevice) -> None:
        self.set_polish_option(device, self.polish_model)

    def set_polish_option(
        self, device: PolishDevice, model_id: PolishModelId
    ) -> None:
        if (
            self._shutting_down
            or self.state is not AppState.READY
            or self._operation_busy
        ):
            self._render_polish()
            return
        is_same_selection = device is self.polish_device and (
            device is PolishDevice.OFF or model_id is self.polish_model
        )
        if is_same_selection:
            # Clicking the already-selected GPU polish option reloads it to
            # re-detect live free VRAM; Off/CPU remain harmless no-ops.
            if (
                device is PolishDevice.GPU
                and self._polish_server is not None
            ):
                self._apply_polish_configuration(
                    device,
                    model_id,
                    persist=False,
                    startup=False,
                    force_restart=True,
                )
            else:
                self._render_polish()
            return
        if self._polish_server is None:
            self._settings = replace(
                self._settings,
                polish_device=device,
                polish_model=model_id,
            )
            self._save_polish_settings()
            self._render_polish()
            return
        self._apply_polish_configuration(
            device, model_id, persist=True, startup=False
        )

    def reload_polish_for_vram(self) -> None:
        if (
            self._shutting_down
            or self.state is not AppState.READY
            or self._operation_busy
            or self.polish_device is not PolishDevice.GPU
            or self._polish_server is None
        ):
            self._render_polish()
            return
        self._apply_polish_configuration(
            self.polish_device,
            self.polish_model,
            persist=False,
            startup=False,
            force_restart=True,
        )

    def _apply_polish_configuration(
        self,
        device: PolishDevice,
        model_id: PolishModelId,
        *,
        persist: bool,
        startup: bool,
        force_restart: bool = False,
    ) -> None:
        assert self._polish_server is not None
        self._operation_busy = True
        self._set_view_busy("正在加载润色模型")
        show_loading = getattr(self._view, "show_polish_loading", None)
        if show_loading is not None:
            show_loading(device, model_id, switching=not startup)

        def _configure() -> None:
            if force_restart:
                try:
                    self._polish_server.configure(
                        device, model_id, force_restart=True
                    )
                    return
                except TypeError:
                    pass
            self._polish_server.configure(device, model_id)

        self._runner.submit(
            _configure,
            lambda result: self._on_polish_configured(
                device, model_id, persist=persist, startup=startup
            ),
            lambda error: self._on_polish_configure_error(
                device, model_id, error, startup=startup
            ),
        )

    def _on_polish_configured(
        self,
        device: PolishDevice,
        model_id: PolishModelId,
        *,
        persist: bool,
        startup: bool,
    ) -> None:
        self._operation_busy = False
        self._set_view_busy(None)
        if self._shutting_down or self.state is AppState.EXITING:
            return
        self._settings = replace(
            self._settings,
            polish_device=device,
            polish_model=model_id,
        )
        if persist:
            self._save_polish_settings()
        self._render_polish()
        show_ready = getattr(self._view, "show_polish_ready", None)
        if show_ready is not None:
            gpu_layers = getattr(
                self._polish_server, "active_gpu_layers", None
            )
            try:
                show_ready(device, model_id, gpu_layers=gpu_layers)
            except TypeError:
                show_ready(device, model_id)
        self._reload_pending_hotwords()

    def _on_polish_configure_error(
        self,
        device: PolishDevice,
        model_id: PolishModelId,
        error: Exception,
        *,
        startup: bool,
    ) -> None:
        del model_id
        self._operation_busy = False
        self._set_view_busy(None)
        if self._shutting_down or self.state is AppState.EXITING:
            return
        if self._polish_server is not None and not self._polish_server.is_running:
            self._settings = replace(
                self._settings, polish_device=PolishDevice.OFF
            )
        self._render_polish()
        hide_loading = getattr(self._view, "hide_polish_loading", None)
        if hide_loading is not None:
            hide_loading()
        if startup:
            self._view.show_warning(
                f"本地文字润色（{device.value.upper()}）未启动，已暂时关闭：{error}"
            )
        else:
            self._view.show_error(f"切换文字润色失败：{error}")
        self._reload_pending_hotwords()

    def _save_polish_settings(self) -> None:
        save_fn = getattr(
            self._settings_repository, "save_polish_settings", None
        )
        if save_fn is not None:
            save_fn(self.polish_device, self.polish_model)

    def _render_polish(self) -> None:
        render_fn = getattr(self._view, "render_polish", None)
        if render_fn is not None:
            gpu_layers = (
                getattr(self._polish_server, "active_gpu_layers", None)
                if self._polish_server is not None
                else None
            )
            try:
                render_fn(
                    self.polish_device,
                    self.polish_model,
                    gpu_layers=gpu_layers,
                )
            except TypeError:
                render_fn(self.polish_device, self.polish_model)

    def set_public_place_mode(self, enabled: bool) -> None:
        self.set_public_place_level(
            PublicPlaceLevel.VOICEPRINT if enabled else PublicPlaceLevel.OFF
        )

    def set_public_place_level(self, level: PublicPlaceLevel) -> None:
        if (
            self._shutting_down
            or self.state is not AppState.READY
            or self._operation_busy
        ):
            self._render_public_place_mode()
            return
        if level is PublicPlaceLevel.SEPARATION and (
            self._separation_available_provider is not None
            and not self._separation_available_provider()
        ):
            reason = (
                self._separation_reason_provider()
                if self._separation_reason_provider is not None
                else None
            )
            # Allow explicit user retry after a transient CUDA load failure;
            # block structural missing requirements (CPU mode / missing model / missing ORT-GPU).
            if reason != "CUDA 加载失败":
                self._render_public_place_mode()
                return
        if level in (PublicPlaceLevel.VOICEPRINT, PublicPlaceLevel.SEPARATION):
            if self._speaker_status_provider is not None:
                enrolled, available = self._speaker_status_provider()
                if not available:
                    self._render_public_place_mode()
                    return
                if not enrolled:
                    # Keep current tier checked while running voiceprint calibration;
                    # only switch to target level if enrollment succeeds.
                    self._render_public_place_mode()
                    if self._enroll_speaker is not None:
                        self._pending_public_place_level = level
                        self.enroll_speaker_voice()
                    return
        if level is self.public_place_level:
            self._render_public_place_mode()
            return
        self._commit_public_place_level(level, show_feedback=True)

    def _commit_public_place_level(
        self, level: PublicPlaceLevel, *, show_feedback: bool
    ) -> None:
        set_session_level = getattr(
            self._session, "set_public_place_level", None
        )
        if level is PublicPlaceLevel.SEPARATION and callable(set_session_level):
            # Do NOT persist or flip settings to SEPARATION until MossFormer2
            # actually loads on CUDA; keep previous tier if loading fails.
            preparer = getattr(self._session, "_segment_preparer", None)
            separator = (
                getattr(preparer, "_separator", None)
                if preparer is not None
                else None
            )
            if separator is not None and not getattr(separator, "is_loaded", False):
                self._render_public_place_mode()
                self._preload_separation_async(
                    startup=False, show_feedback=show_feedback
                )
                return

        self._apply_committed_public_place_level(
            level, persist=True, show_feedback=show_feedback
        )

    def _apply_committed_public_place_level(
        self,
        level: PublicPlaceLevel,
        *,
        persist: bool,
        show_feedback: bool,
    ) -> None:
        previous_level = self._settings.public_place_level
        enabled = level is not PublicPlaceLevel.OFF
        self._settings = replace(
            self._settings,
            public_place_mode=enabled,
            public_place_level=level,
        )
        if persist:
            save_level = getattr(
                self._settings_repository, "save_public_place_level", None
            )
            if callable(save_level):
                save_level(level)
            else:
                save_fn = getattr(
                    self._settings_repository, "save_public_place_mode", None
                )
                if callable(save_fn):
                    save_fn(enabled)
        set_session_level = getattr(
            self._session, "set_public_place_level", None
        )
        if callable(set_session_level):
            set_session_level(level)
        else:
            set_session_mode = getattr(
                self._session, "set_public_place_mode", None
            )
            if callable(set_session_mode):
                set_session_mode(enabled)
        self._render_public_place_mode()
        if show_feedback:
            show_level_feedback = getattr(
                self._view, "show_public_place_level_feedback", None
            )
            if callable(show_level_feedback):
                show_level_feedback(level)
            else:
                show_feedback_fn = getattr(
                    self._view, "show_public_place_mode_feedback", None
                )
                if callable(show_feedback_fn):
                    show_feedback_fn(enabled)
        if (
            previous_level is PublicPlaceLevel.SEPARATION
            and level is not PublicPlaceLevel.SEPARATION
            and self.polish_device is PolishDevice.GPU
            and self._polish_server is not None
            and self.state is AppState.READY
            and not self._operation_busy
        ):
            self._apply_polish_configuration(
                self.polish_device,
                self.polish_model,
                persist=False,
                startup=False,
                force_restart=True,
            )

    def _preload_separation_async(
        self, *, startup: bool, show_feedback: bool = True
    ) -> None:
        preparer = getattr(self._session, "_segment_preparer", None)
        load_fn = getattr(preparer, "load_separator", None) if preparer is not None else None
        if not callable(load_fn):
            if startup:
                self._start_startup_polish_if_needed()
                return
            self._apply_committed_public_place_level(
                PublicPlaceLevel.SEPARATION,
                persist=True,
                show_feedback=show_feedback,
            )
            return

        separator = getattr(preparer, "_separator", None)
        if separator is not None and getattr(separator, "is_loaded", False):
            if startup:
                self._start_startup_polish_if_needed()
                return
            self._apply_committed_public_place_level(
                PublicPlaceLevel.SEPARATION,
                persist=True,
                show_feedback=show_feedback,
            )
            return

        restart_gpu_polish = (
            not startup
            and self._polish_server is not None
            and self.polish_device is PolishDevice.GPU
            and self._polish_server.is_running
        )
        self._operation_busy = True
        self._set_view_busy("正在加载强力分离模型")
        show_loading = getattr(self._view, "show_separation_loading", None)
        if callable(show_loading):
            show_loading()

        def _work() -> bool:
            # Always keep GPU load order: ASR -> MossFormer2 -> GPU polish.
            if restart_gpu_polish and self._polish_server is not None:
                self._polish_server.stop()
            ok, err = load_fn(retry=not startup)
            if not ok:
                raise RuntimeError(err)
            return True

        self._runner.submit(
            _work,
            lambda _res: self._on_separation_loaded(
                startup=startup,
                show_feedback=show_feedback,
                restart_gpu_polish=restart_gpu_polish,
            ),
            lambda error: self._on_separation_load_error(
                error,
                startup=startup,
                restart_gpu_polish=restart_gpu_polish,
            ),
        )

    def _on_separation_loaded(
        self,
        *,
        startup: bool,
        show_feedback: bool,
        restart_gpu_polish: bool = False,
    ) -> None:
        self._operation_busy = False
        self._set_view_busy(None)
        if self._shutting_down or self.state is AppState.EXITING:
            return
        self._apply_committed_public_place_level(
            PublicPlaceLevel.SEPARATION,
            persist=not startup,
            show_feedback=(show_feedback and not startup),
        )
        if startup and (
            self._polish_server is not None
            and self._settings.polish_device is not PolishDevice.OFF
        ):
            self._start_startup_polish_if_needed()
            return
        if (
            restart_gpu_polish
            and self._polish_server is not None
            and self.polish_device is PolishDevice.GPU
        ):
            self._apply_polish_configuration(
                self.polish_device,
                self.polish_model,
                persist=False,
                startup=False,
                force_restart=True,
            )
            return
        if startup:
            show_level_feedback = getattr(
                self._view, "show_public_place_level_feedback", None
            )
            if callable(show_level_feedback):
                show_level_feedback(PublicPlaceLevel.SEPARATION)
        self._reload_pending_hotwords()

    def _on_separation_load_error(
        self,
        error: Exception,
        *,
        startup: bool = False,
        restart_gpu_polish: bool = False,
    ) -> None:
        self._operation_busy = False
        self._set_view_busy(None)
        if self._shutting_down or self.state is AppState.EXITING:
            return
        self._view.hide_overlay()
        if startup:
            self._apply_committed_public_place_level(
                PublicPlaceLevel.VOICEPRINT,
                persist=True,
                show_feedback=False,
            )
            self._view.show_warning(
                f"强力分离模型加载失败（{error}），已自动降级为声纹过滤。"
            )
            self._start_startup_polish_if_needed()
            return
        self._render_public_place_mode()
        self._view.show_warning(
            f"强力分离模型加载失败（{error}），仍保持原模式。"
        )
        if (
            restart_gpu_polish
            and self._polish_server is not None
            and self.polish_device is PolishDevice.GPU
        ):
            self._apply_polish_configuration(
                self.polish_device,
                self.polish_model,
                persist=False,
                startup=False,
                force_restart=True,
            )
            return
        self._reload_pending_hotwords()

    def _render_public_place_mode(self) -> None:
        render_level = getattr(
            self._view, "render_public_place_level", None
        )
        if callable(render_level):
            sep_avail = (
                self._separation_available_provider()
                if self._separation_available_provider is not None
                else False
            )
            sep_reason = (
                self._separation_reason_provider()
                if self._separation_reason_provider is not None
                else None
            )
            try:
                render_level(
                    self.public_place_level,
                    separation_available=sep_avail,
                    separation_reason=sep_reason,
                )
            except TypeError:
                render_level(
                    self.public_place_level, separation_available=sep_avail
                )
            return
        render_fn = getattr(self._view, "render_public_place_mode", None)
        if render_fn is not None:
            render_fn(self.public_place_mode)

    def set_debug_mode(self, enabled: bool) -> None:
        target = bool(enabled)
        if (
            self._shutting_down
            or self.state is not AppState.READY
            or self._operation_busy
        ):
            self._render_debug_mode()
            return
        if target is self.debug_mode:
            self._render_debug_mode()
            return
        self._settings = replace(self._settings, debug_mode=target)
        save_fn = getattr(
            self._settings_repository, "save_debug_mode", None
        )
        if save_fn is not None:
            save_fn(target)
        set_session_debug = getattr(
            self._session, "set_debug_mode", None
        )
        if callable(set_session_debug):
            set_session_debug(target)
        cleared_all = True
        if not target and self._clear_debug_recordings is not None:
            result = self._clear_debug_recordings()
            if isinstance(result, tuple):
                removed, cleared_all = int(result[0]), bool(result[1])
            else:
                removed = int(result)
            logger.info(
                "Debug mode disabled; cleared %d cached debug file(s) (all_cleared=%s)",
                removed,
                cleared_all,
            )
        self._render_debug_mode()
        show_feedback = getattr(
            self._view, "show_debug_mode_feedback", None
        )
        if callable(show_feedback):
            try:
                show_feedback(target, cleared_all=cleared_all)
            except TypeError:
                show_feedback(target)

    def _render_debug_mode(self) -> None:
        render_fn = getattr(self._view, "render_debug_mode", None)
        if render_fn is not None:
            render_fn(self.debug_mode)

    def _render_speaker_enrollment(self) -> None:
        render_fn = getattr(self._view, "render_speaker_enrollment", None)
        if render_fn is None or self._speaker_status_provider is None:
            return
        enrolled, available = self._speaker_status_provider()
        render_fn(enrolled=enrolled, available=available)

    def toggle_speaker_voice(self, enabled: bool) -> None:
        if enabled:
            self.enroll_speaker_voice()
        else:
            self.clear_speaker_voice()

    def enroll_speaker_voice(self) -> None:
        if (
            self._shutting_down
            or self.state is not AppState.READY
            or self._operation_busy
            or self._enroll_speaker is None
        ):
            self._pending_public_place_level = None
            self._render_speaker_enrollment()
            return
        self._operation_busy = True
        self._enrolling_speaker = True
        self._set_view_busy("正在校准声纹")
        show_progress = getattr(
            self._view, "show_speaker_enrollment_progress", None
        )
        if callable(show_progress):
            show_progress()
        self._runner.submit(
            self._enroll_speaker,
            self._on_speaker_enrolled,
            self._on_speaker_enroll_error,
        )

    def _on_speaker_enrolled(self, result: object) -> None:
        del result
        self._operation_busy = False
        self._enrolling_speaker = False
        self._set_view_busy(None)
        pending_level = self._pending_public_place_level
        self._pending_public_place_level = None
        if self._shutting_down or self.state is AppState.EXITING:
            return
        self._render_speaker_enrollment()
        if pending_level is not None:
            self._commit_public_place_level(
                pending_level,
                show_feedback=(pending_level is PublicPlaceLevel.SEPARATION),
            )
            if self._operation_busy:
                return
        show_result = getattr(
            self._view, "show_speaker_enrollment_result", None
        )
        if callable(show_result):
            try:
                show_result(enrolled=True, activated_level=pending_level)
            except TypeError:
                show_result(enrolled=True)
        self._reload_pending_hotwords()

    def _on_speaker_enroll_error(self, error: Exception) -> None:
        self._operation_busy = False
        self._enrolling_speaker = False
        self._set_view_busy(None)
        self._pending_public_place_level = None
        if self._shutting_down or self.state is AppState.EXITING:
            return
        self._render_public_place_mode()
        self._render_speaker_enrollment()
        if isinstance(error, TranscriptionCancelled):
            show_cancelled = getattr(
                self._view, "show_speaker_enrollment_cancelled", None
            )
            if callable(show_cancelled):
                show_cancelled()
            else:
                self._view.hide_overlay()
        else:
            self._view.hide_overlay()
            self._view.show_error(f"声纹校准失败，仍保持原模式：{error}")
        self._reload_pending_hotwords()

    def clear_speaker_voice(self) -> None:
        if (
            self._shutting_down
            or self.state is not AppState.READY
            or self._operation_busy
            or self._clear_speaker is None
        ):
            return
        self._clear_speaker()
        downgraded = False
        if self.public_place_level in (
            PublicPlaceLevel.VOICEPRINT,
            PublicPlaceLevel.SEPARATION,
        ):
            self._commit_public_place_level(
                PublicPlaceLevel.DENOISE, show_feedback=False
            )
            downgraded = True
        self._render_public_place_mode()
        self._render_speaker_enrollment()
        show_result = getattr(
            self._view, "show_speaker_enrollment_result", None
        )
        if callable(show_result):
            try:
                show_result(enrolled=False, downgraded_to_denoise=downgraded)
            except TypeError:
                show_result(enrolled=False)

    def begin_shutdown(self) -> None:
        self._shutting_down = True
        self._preview_pending = False
        self._hotword_reload_pending = False
        self._stop_requested = False
        self._cancel_requested = False
        if self._preview_cancel_event is not None:
            self._preview_cancel_event.set()
        self._view.stop_recording_timers()
        self._view.hide_overlay()
        self._session.begin_shutdown()

    def finish_shutdown(self) -> None:
        self._shutting_down = True
        self._session.finish_shutdown()
        if self._polish_server is not None:
            self._polish_server.stop()
        self._recognizer.unload()
        if self.state is not AppState.EXITING:
            self._machine.transition_to(AppState.EXITING)

    def shutdown(self) -> None:
        self.begin_shutdown()
        self.finish_shutdown()

    def _render(self) -> None:
        self._view.render_state(self.state, self.selected_model)
        self._render_polish()
        self._render_public_place_mode()
        self._render_debug_mode()
        self._render_speaker_enrollment()
        self._reload_pending_hotwords()
