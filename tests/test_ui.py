import ctypes
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QRect, Qt, QTimer
from PySide6.QtGui import QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QSystemTrayIcon
import pytest

import vim2.ui as ui_module
from vim2.models import ModelId
from vim2.state import AppState
from vim2.ui import (
    STATUS_COLORS,
    STATUS_TOOLTIPS,
    DesktopView,
    TrayIconFactory,
    UiCapabilities,
    VoiceOverlay,
)


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


@pytest.mark.parametrize("save", [True, False])
@pytest.mark.parametrize("audio_only", [True, False])
def test_failure_dialog_export_keeps_recording_until_user_discards(
    tmp_path, monkeypatch, save, audio_only,
) -> None:
    from test_controller import _controller

    _app()
    controller, _, recorder, _, notifications, _ = _controller(
        tmp_path, [RuntimeError("decode failed")]
    )
    controller.start()
    controller.toggle_recording()
    controller.toggle_recording()
    view = DesktopView()
    view.bind(controller, lambda: None)
    choices = iter(["仅保存录音 WAV" if audio_only else "导出调试案例", "放弃"])
    destination = tmp_path / ("audio.wav" if audio_only else "failure.zip")

    def exec_dialog(dialog):
        assert controller.state is AppState.RETRY_PENDING
        assert recorder.discarded == []
        choice = next(choices)
        button = next((b for b in dialog.buttons() if b.text() == choice), None)
        assert button is not None, f"Missing failure action: {choice}"
        button.click()
        return 0

    monkeypatch.setattr(ui_module.QMessageBox, "exec", exec_dialog)
    monkeypatch.setattr(
        ui_module.QFileDialog, "getSaveFileName",
        lambda *args, **kwargs: (str(destination) if save else "", "ZIP (*.zip)"),
    )
    try:
        view.show_retry_error("decode failed")
        assert destination.exists() is save
        assert controller.state is AppState.READY
        assert len(recorder.discarded) == 1
        assert not notifications.errors
    finally:
        view.overlay.close()


@pytest.mark.parametrize("audio_only", [True, False])
def test_failure_dialog_can_export_then_retry_with_real_qt_events(
    tmp_path, monkeypatch, audio_only,
) -> None:
    from test_controller import _controller

    app = _app()
    controller, _, _, paster, _, _ = _controller(
        tmp_path, [RuntimeError("decode failed"), "recovered"]
    )
    controller.start()
    controller.toggle_recording()
    controller.toggle_recording()
    view = DesktopView()
    view.bind(controller, lambda: None)
    destination = tmp_path / ("audio.wav" if audio_only else "failure.zip")
    export_choice = "仅保存录音 WAV" if audio_only else "导出调试案例"
    monkeypatch.setattr(
        ui_module.QFileDialog, "getSaveFileName",
        lambda *args, **kwargs: (str(destination), "ZIP (*.zip)"),
    )
    clicked = []

    def choose(text):
        dialog = app.activeModalWidget()
        if isinstance(dialog, ui_module.QMessageBox):
            button = next((b for b in dialog.buttons() if b.text() == text), None)
            if button is not None:
                clicked.append(text)
                button.click()
                return
            dialog.reject()

    def export():
        choose(export_choice)
        QTimer.singleShot(0, lambda: choose("重试"))

    def timeout():
        clicked.append("timeout")
        dialog = app.activeModalWidget()
        if dialog is not None:
            dialog.close()

    watchdog = QTimer()
    watchdog.setSingleShot(True)
    watchdog.timeout.connect(timeout)
    watchdog.start(3_000)
    QTimer.singleShot(0, export)
    try:
        view.show_retry_error("decode failed")
        assert clicked == [export_choice, "重试"]
        assert destination.is_file()
        if audio_only:
            import soundfile

            assert soundfile.info(destination).frames == 16000
        assert controller.state is AppState.READY
        assert paster.calls == [("recovered", 321)]
    finally:
        watchdog.stop()
        view.overlay.close()


def test_failure_dialog_keeps_export_error_and_can_save_wav(tmp_path, monkeypatch):
    import soundfile
    from test_controller import _controller

    _app()
    controller, _, recorder, _, _, _ = _controller(
        tmp_path, [RuntimeError("decode failed")]
    )
    controller.start()
    controller.toggle_recording()
    controller.toggle_recording()
    view = DesktopView()
    view.bind(controller, lambda: None)
    choices = iter(["导出调试案例", "仅保存录音 WAV", "放弃"])
    destinations = iter([
        tmp_path / "missing" / "case.zip", tmp_path / "audio.wav"
    ])
    errors = []

    def exec_dialog(dialog):
        choice = next(choices)
        if choice == "仅保存录音 WAV":
            errors.append(dialog.informativeText())
            assert "FileNotFoundError" in dialog.informativeText()
            assert str(tmp_path / "missing" / "case.zip") in dialog.informativeText()
            assert "FileNotFoundError" in dialog.detailedText()
            assert recorder.discarded == []
        if choice == "放弃":
            assert not dialog.detailedText()
            assert soundfile.info(tmp_path / "audio.wav").frames == 16000
        button = next(b for b in dialog.buttons() if b.text() == choice)
        button.click()
        return 0

    monkeypatch.setattr(ui_module.QMessageBox, "exec", exec_dialog)
    monkeypatch.setattr(
        ui_module.QFileDialog, "getSaveFileName",
        lambda *args, **kwargs: (str(next(destinations)), ""),
    )
    try:
        view.show_retry_error("decode failed")
        assert len(errors) == 1
        assert controller.state is AppState.READY
    finally:
        view.overlay.close()


def test_save_dialog_error_is_logged_and_keeps_retry_dialog(tmp_path, monkeypatch, caplog):
    from test_controller import _controller

    _app()
    controller, _, recorder, _, _, _ = _controller(
        tmp_path, [RuntimeError("decode failed")]
    )
    controller.start()
    controller.toggle_recording()
    controller.toggle_recording()
    view = DesktopView()
    view.bind(controller, lambda: None)
    choices = iter(["导出调试案例", "放弃"])
    inspected = []

    def exec_dialog(dialog):
        choice = next(choices)
        if choice == "放弃":
            inspected.append(dialog.informativeText())
            assert "chooser unavailable" in dialog.informativeText()
            assert "chooser unavailable" in dialog.detailedText()
            assert controller.state is AppState.RETRY_PENDING
            assert recorder.discarded == []
        next(b for b in dialog.buttons() if b.text() == choice).click()
        return 0

    def fail_chooser(*args, **kwargs):
        raise RuntimeError("chooser unavailable")

    monkeypatch.setattr(ui_module.QMessageBox, "exec", exec_dialog)
    monkeypatch.setattr(ui_module.QFileDialog, "getSaveFileName", fail_chooser)
    try:
        view.show_retry_error("decode failed")
        assert inspected
        assert "chooser unavailable" in caplog.text
    finally:
        view.overlay.close()


def test_microphone_menu_shows_actual_input_and_allows_session_selection(
    monkeypatch,
) -> None:
    from test_audio import ReloadableSoundDevice
    from vim2.audio import AudioRecorder

    _app()
    backend = ReloadableSoundDevice()
    recorder = AudioRecorder(sounddevice=backend)
    view = DesktopView()
    view.bind_microphones(recorder)
    view.render_state(AppState.READY, ModelId.CPU)
    view.menu.aboutToShow.emit()

    assert "Mic A" in view.microphone_menu.title()
    actions = view.microphone_menu.actions()
    assert [action.text() for action in actions] == [
        "跟随 Windows 默认", "Mic A（系统默认）", "Mic B"
    ]
    assert actions[0].isChecked()
    actions[-1].trigger()
    assert not recorder.follows_default
    assert "Mic B" in view.microphone_menu.title()
    assert view.microphone_menu.actions()[-1].isChecked()
    assert view.microphone_menu.actions()[1].text() == "Mic A（系统默认）"
    assert not view.microphone_menu.actions()[1].isChecked()

    backend.default_index = 1
    view.menu.aboutToShow.emit()
    assert [action.text() for action in view.microphone_menu.actions()] == [
        "跟随 Windows 默认", "Mic A", "Mic B（系统默认）"
    ]

    recorder.start()
    view.render_state(AppState.RECORDING, ModelId.CPU)
    calls = list(backend.calls)
    view.menu.aboutToShow.emit()
    assert backend.calls == calls
    assert "Mic B" in view.microphone_menu.title()
    assert all(not action.isEnabled() for action in view.microphone_menu.actions())
    recorder.cancel()
    view.overlay.close()


def test_microphone_menu_reports_enumeration_errors(monkeypatch) -> None:
    from test_audio import ReloadableSoundDevice
    from vim2.audio import AudioRecorder

    _app()
    backend = ReloadableSoundDevice(
        fail_initialize=RuntimeError("device enumeration failed")
    )
    view = DesktopView()
    view.bind_microphones(AudioRecorder(sounddevice=backend))
    view.render_state(AppState.READY, ModelId.CPU)
    warnings = []
    monkeypatch.setattr(view, "show_warning", warnings.append)

    view.menu.aboutToShow.emit()

    assert warnings and "device enumeration failed" in warnings[0]
    assert "不可用" in view.microphone_menu.title()
    view.overlay.close()


def test_tray_icon_is_16px_transparent_canvas_with_12px_state_dot() -> None:
    _app()
    image = TrayIconFactory.create(AppState.READY).pixmap(16, 16).toImage()

    assert image.width() == 16
    assert image.height() == 16
    assert image.pixelColor(0, 0).alpha() == 0
    assert image.pixelColor(8, 8).getRgb()[:3] == STATUS_COLORS[
        AppState.READY
    ]


def test_status_tooltips_keep_v1_semantics() -> None:
    assert STATUS_TOOLTIPS[AppState.MODEL_LOADING] == "VIM2 · 正在加载识别模型"
    assert STATUS_TOOLTIPS[AppState.READY] == "VIM2 · 已就绪"
    assert STATUS_TOOLTIPS[AppState.RECORDING] == "VIM2 · 正在录音"
    assert STATUS_TOOLTIPS[AppState.FINALIZING] == "VIM2 · 正在识别"


def test_only_ready_state_allows_model_switching() -> None:
    assert UiCapabilities.for_state(AppState.READY).can_switch_model
    for state in (
        AppState.MODEL_LOADING,
        AppState.RECORDING,
        AppState.LIVE_TRANSCRIBING,
        AppState.FINALIZING,
        AppState.RETRY_PENDING,
        AppState.MODEL_SWITCHING,
    ):
        assert not UiCapabilities.for_state(state).can_switch_model


def test_overlay_is_non_activating_click_through_compact_capsule() -> None:
    _app()
    overlay = VoiceOverlay()

    assert overlay.height() == 32
    assert overlay.testAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
    assert overlay.testAttribute(
        Qt.WidgetAttribute.WA_TransparentForMouseEvents
    )
    assert overlay.windowFlags() & Qt.WindowType.WindowStaysOnTopHint
    assert overlay.windowFlags() & Qt.WindowType.NoDropShadowWindowHint
    assert not overlay.windowFlags() & Qt.WindowType.WindowMinMaxButtonsHint


def test_overlay_uses_cursor_monitor_instead_of_target_window(
    monkeypatch,
) -> None:
    _app()
    overlay = VoiceOverlay()

    class FakeScreen:
        def __init__(self, area: QRect) -> None:
            self._area = area

        def availableGeometry(self) -> QRect:
            return self._area

    left_screen = FakeScreen(QRect(0, 0, 1_000, 800))
    right_screen = FakeScreen(QRect(1_000, 0, 1_000, 800))
    cursor_position = [200, 300]

    class FakeApplication:
        @staticmethod
        def instance():
            return FakeApplication()

        def screenAt(self, point):
            return left_screen if point.x() < 1_000 else right_screen

        def primaryScreen(self):
            return right_screen

    class FakeCursor:
        @staticmethod
        def pos():
            return ui_module.QPoint(*cursor_position)

    class FakeFunction:
        def __init__(self, callback) -> None:
            self._callback = callback
            self.argtypes = None
            self.restype = None

        def __call__(self, *args):
            return self._callback(*args)

    class FakeUser32:
        def __init__(self) -> None:
            self.GetWindowRect = FakeFunction(self._get_window_rect)
            self.GetCursorPos = FakeFunction(self._get_cursor_pos)
            self.SetWindowPos = FakeFunction(lambda *args: 1)

        @staticmethod
        def _get_window_rect(window, rect_pointer):
            del window
            rect = rect_pointer._obj
            rect.left = 1_200
            rect.right = 1_800
            rect.top = 100
            rect.bottom = 700
            return 1

        @staticmethod
        def _get_cursor_pos(point_pointer):
            point = point_pointer._obj
            point.x = 1_500
            point.y = 300
            return 1

    monkeypatch.setattr(ui_module, "QApplication", FakeApplication)
    monkeypatch.setattr(ui_module, "QCursor", FakeCursor, raising=False)
    monkeypatch.setattr(
        ctypes,
        "WinDLL",
        lambda *args, **kwargs: FakeUser32(),
        raising=False,
    )

    overlay.show_for_cursor(123)

    assert overlay.x() == 445
    assert overlay.y() == 708

    cursor_position[:] = [1_500, 300]
    overlay.set_recording(preview="preview text " * 20)
    resized_x = overlay.x()
    overlay.set_message("正在识别", overlay.current_preview)
    overlay.show_on_current_screen()

    assert 0 <= resized_x < 1_000
    assert overlay.x() == resized_x


def test_overlay_paints_v1_translucent_background() -> None:
    app = _app()
    overlay = VoiceOverlay()
    overlay.set_recording(preview="")
    overlay.show_for_window()
    QTest.qWait(220)

    background = overlay.grab().toImage().pixelColor(
        overlay.width() - 20, 16
    )

    assert background.red() == 25
    assert background.green() == 25
    assert background.blue() == 32
    assert background.alpha() >= 220


def test_overlay_background_does_not_darken_when_children_repaint() -> None:
    _app()
    overlay = VoiceOverlay()
    overlay.set_message("正在识别", "实时识别文字")
    overlay._opacity.setOpacity(1.0)
    image = QImage(
        overlay.size(), QImage.Format.Format_ARGB32_Premultiplied
    )
    image.fill(Qt.GlobalColor.transparent)

    overlay.render(image)
    first_background = image.pixelColor(25, 16)
    overlay.render(image)
    second_background = image.pixelColor(25, 16)

    assert second_background == first_background


def test_recording_overlay_stays_compact_and_draws_red_dot() -> None:
    app = _app()
    overlay = VoiceOverlay()
    overlay.set_recording(preview="")
    overlay.show_for_window()
    QTest.qWait(220)

    dot = overlay._dot.grab().toImage().pixelColor(5, 5)

    assert overlay.width() < 300
    assert dot.red() >= 220
    assert dot.green() < 100
    assert dot.alpha() > 0


def test_overlay_retains_full_preview_while_showing_tail() -> None:
    _app()
    overlay = VoiceOverlay()
    full_text = "前缀" + ("very long mixed text " * 30) + "结尾"

    overlay.set_recording(preview=full_text)

    assert overlay.current_preview == full_text
    assert overlay.displayed_text.endswith("结尾")
    assert overlay.status_text == "正在录音"
    assert overlay._preview.alignment() & Qt.AlignmentFlag.AlignRight


def test_live_transcribing_updates_intermediate_preview() -> None:
    _app()
    view = DesktopView()
    view.start_recording_timers(
        max_seconds=90,
        target_window=123,
        preview_interval_ms=1_000,
    )
    view.render_state(AppState.LIVE_TRANSCRIBING, model_id=ModelId.GPU)

    view.show_preview("实时转录结果")

    assert view.overlay.current_preview == "实时转录结果"
    assert view.overlay.displayed_text == "实时转录结果"
    assert view.overlay.status_text == "正在录音"


def test_identical_preview_does_not_repaint_overlay() -> None:
    _app()
    view = DesktopView()
    updates = []
    original_set_recording = view.overlay.set_recording

    def record_update(*, preview: str) -> None:
        updates.append(preview)
        original_set_recording(preview=preview)

    view.overlay.set_recording = record_update

    view.show_preview("相同文本")
    view.show_preview("相同文本")

    assert updates == ["相同文本"]


def test_finalizing_shows_recognizing_state_with_latest_preview() -> None:
    _app()
    view = DesktopView()
    view.start_recording_timers(
        max_seconds=90,
        target_window=123,
        preview_interval_ms=1_000,
    )
    view.show_preview("这是最新识别出来的文字")

    view.render_state(AppState.FINALIZING, model_id=ModelId.GPU)

    dot = view.overlay._dot.grab().toImage().pixelColor(5, 5)

    assert view.overlay.current_preview == "这是最新识别出来的文字"
    assert view.overlay.displayed_text == "这是最新识别出来的文字"
    assert view.overlay.status_text == "正在识别"
    assert dot.red() >= 220
    assert 150 <= dot.green() <= 210
    assert dot.blue() < 80


def test_tray_menu_reflects_state_and_selected_model() -> None:
    _app()
    view = DesktopView()

    view.render_state(AppState.READY, model_id=ModelId.GPU)

    assert view.tray.toolTip() == "VIM2 · 已就绪"
    assert "开始录音" not in [
        action.text() for action in view.menu.actions()
    ]
    assert "停止录音" not in [
        action.text() for action in view.menu.actions()
    ]
    assert view.gpu_model_action.isChecked()
    assert view.gpu_model_action.isEnabled()

    view.render_state(
        AppState.FINALIZING, model_id=ModelId.GPU
    )

    assert not view.gpu_model_action.isEnabled()


@pytest.mark.parametrize(
    ("reasons", "expected_calls"),
    [
        ((QSystemTrayIcon.ActivationReason.Trigger,), ["restore", "toggle"]),
        ((QSystemTrayIcon.ActivationReason.DoubleClick,), []),
        ((QSystemTrayIcon.ActivationReason.Context,), []),
        (
            (
                QSystemTrayIcon.ActivationReason.Trigger,
                QSystemTrayIcon.ActivationReason.DoubleClick,
            ),
            ["restore", "toggle"],
        ),
    ],
)
def test_tray_activation_restores_focus_before_toggling_only_on_click(
    reasons, expected_calls
) -> None:
    _app()
    view = DesktopView()

    calls: list[str] = []

    class Controller:
        def toggle_recording(self) -> None:
            calls.append("toggle")

        def switch_model(self, model_id: ModelId) -> None:
            del model_id

        def open_hotwords_file(self) -> None:
            pass

        def reload_hotwords(self) -> None:
            pass

    controller = Controller()
    view.bind(
        controller,
        lambda: None,
        restore_focus=lambda: calls.append("restore"),
    )
    for reason in reasons:
        view.tray.activated.emit(reason)

    assert calls == expected_calls


def test_tray_menu_supports_cpu_model() -> None:
    _app()
    view = DesktopView()

    view.render_state(AppState.READY, model_id=ModelId.CPU)

    assert view.model_menu.title() == "识别模型：CPU"
    assert view.cpu_model_action.text() == "CPU · Qwen3-ASR 0.6B INT8"
    assert view.cpu_model_action.isChecked()
    assert not view.gpu_model_action.isChecked()


def test_tray_menu_styles_unavailable_items_with_icon_strikethrough_and_reason() -> None:
    from vim2.config import PublicPlaceLevel
    from vim2.polish import PolishDevice, PolishModelId

    _app()
    view = DesktopView()
    try:
        view.bind_model_availability(
            lambda mid: "缺少 torch / transformers" if mid is ModelId.GPU else None
        )
        view.bind_polish_availability(
            lambda: False,
            model_provider=lambda mid: mid is PolishModelId.QWEN3_1_7B,
            runtime_provider=lambda dev: dev is PolishDevice.GPU,
        )
        view.render_state(AppState.READY, model_id=ModelId.CPU)
        view.render_polish(PolishDevice.OFF, PolishModelId.QWEN3_1_7B)
        view.render_public_place_level(
            PublicPlaceLevel.OFF,
            separation_available=False,
            separation_reason="缺少 onnxruntime-gpu",
        )
        view.render_speaker_enrollment(enrolled=False, available=False)

        # Available CPU ASR model has clean normal style
        assert view.cpu_model_action.isEnabled()
        assert view.cpu_model_action.icon().isNull()
        assert not view.cpu_model_action.font().strikeOut()

        # Unavailable GPU ASR model has prohibited icon + strikethrough + reason
        assert not view.gpu_model_action.isEnabled()
        assert not view.gpu_model_action.icon().isNull()
        assert view.gpu_model_action.font().strikeOut()
        assert "不可用：缺少 torch / transformers" in view.gpu_model_action.text()

        # Missing llama-server on CPU polish and missing CUDA on GPU polish
        assert not view.polish_cpu_action.isEnabled()
        assert view.polish_cpu_action.font().strikeOut()
        assert not view.polish_cpu_action.icon().isNull()
        assert "不可用：缺少 llama-server" in view.polish_cpu_action.text()

        assert not view.polish_gpu_action.isEnabled()
        assert view.polish_gpu_action.font().strikeOut()
        assert not view.polish_gpu_action.icon().isNull()
        assert "不可用：未检测到 CUDA" in view.polish_gpu_action.text()

        # Missing speaker model and onnxruntime-gpu in public-place menu
        assert not view.enroll_speaker_action.isEnabled()
        assert view.enroll_speaker_action.font().strikeOut()
        assert "不可用：缺少声纹模型" in view.enroll_speaker_action.text()

        assert not view.public_place_voiceprint_action.isEnabled()
        assert view.public_place_voiceprint_action.font().strikeOut()
        assert "不可用：缺少声纹模型" in view.public_place_voiceprint_action.text()

        assert not view.public_place_separation_action.isEnabled()
        assert view.public_place_separation_action.font().strikeOut()
        assert "不可用：缺少 onnxruntime-gpu" in view.public_place_separation_action.text()

        # Transient CUDA load failure remains clickable for retry (no strikethrough)
        view.render_speaker_enrollment(enrolled=True, available=True)
        view.render_public_place_level(
            PublicPlaceLevel.VOICEPRINT,
            separation_available=False,
            separation_reason="CUDA 加载失败",
        )
        assert view.public_place_separation_action.isEnabled()
        assert not view.public_place_separation_action.font().strikeOut()
        assert view.public_place_separation_action.icon().isNull()
        assert "点击重试" in view.public_place_separation_action.text()
    finally:
        view.overlay.close()


def test_unlimited_recording_timer_and_three_layer_preview() -> None:
    _app()
    view = DesktopView()

    view.start_recording_timers(0, target_window=1, preview_interval_ms=150)
    assert not view._max_timer.isActive()
    assert view._preview_timer.interval() == 150

    view.show_two_pass_preview("第一句。", "第二句", "正在说")
    assert view.overlay.current_preview == "第一句。第二句正在说"
    assert "第一句。" in view.overlay.displayed_text
    assert "正在说" in view.overlay.displayed_text
    view.stop_recording_timers()


def test_tray_menu_exposes_hotword_file_and_ready_only_reload() -> None:
    _app()
    view = DesktopView()

    view.render_state(AppState.READY, model_id=ModelId.GPU)

    assert view.open_hotwords_action.text() == "打开热词文件"
    assert view.reload_hotwords_action.text() == "重新加载热词"
    assert view.open_hotwords_action.isEnabled()
    assert view.reload_hotwords_action.isEnabled()

    view.render_state(AppState.RECORDING, model_id=ModelId.GPU)

    assert view.open_hotwords_action.isEnabled()
    assert not view.reload_hotwords_action.isEnabled()


def test_live_preview_timer_uses_configured_interval() -> None:
    _app()
    view = DesktopView()

    view.start_recording_timers(
        max_seconds=90,
        target_window=123,
        preview_interval_ms=500,
    )

    assert view._preview_timer.interval() == 500


def test_error_overlay_stays_for_ten_seconds_then_fades() -> None:
    _app()
    view = DesktopView()

    view.show_error("Microphone unavailable")

    assert view.overlay.x() != -9999
    assert view._error_hide_timer.isActive()
    assert view._error_hide_timer.interval() == 10_000

    view._error_hide_timer.timeout.emit()
    QTest.qWait(250)

    assert view.overlay.x() == -9999


def _record_tray_messages(view: DesktopView) -> list[str]:
    messages: list[str] = []
    view.tray.showMessage = (
        lambda title, message, icon, timeout: messages.append(message)
    )
    return messages


def test_repeated_identical_error_shows_a_single_notification() -> None:
    _app()
    view = DesktopView()
    messages = _record_tray_messages(view)

    view.show_error("Microphone unavailable")
    view.show_error("Microphone unavailable")
    view.show_error("Microphone unavailable")

    assert messages == ["Microphone unavailable"]


def test_different_messages_are_never_suppressed() -> None:
    _app()
    view = DesktopView()
    messages = _record_tray_messages(view)

    view.show_error("Microphone unavailable")
    view.show_warning("Live preview failed")

    assert messages == ["Microphone unavailable", "Live preview failed"]


def test_identical_error_notifies_again_once_the_balloon_expired(
    monkeypatch,
) -> None:
    _app()
    view = DesktopView()
    messages = _record_tray_messages(view)
    clock = iter([100.0, 104.0, 108.0])
    monkeypatch.setattr(ui_module.time, "monotonic", lambda: next(clock))

    view.show_error("Microphone unavailable")
    view.show_error("Microphone unavailable")
    view.show_error("Microphone unavailable")

    assert messages == ["Microphone unavailable", "Microphone unavailable"]


def test_ready_state_parks_loading_overlay_off_screen() -> None:
    _app()
    view = DesktopView()
    view.render_state(AppState.MODEL_LOADING, ModelId.GPU)
    assert view.overlay.isVisible()

    view.render_state(AppState.READY, ModelId.GPU)
    QTest.qWait(250)

    assert view.overlay.isVisible()
    assert view.overlay.x() == -9999


def test_tray_icon_factory_caches_icons_by_state_color() -> None:
    _app()
    recording_icon = TrayIconFactory.create(AppState.RECORDING)
    live_icon = TrayIconFactory.create(AppState.LIVE_TRANSCRIBING)
    ready_icon = TrayIconFactory.create(AppState.READY)

    assert recording_icon is live_icon
    assert recording_icon is not ready_icon


def test_render_state_skips_redundant_icon_and_microphone_menu_rebuilds(
    monkeypatch,
) -> None:
    from test_audio import ReloadableSoundDevice
    from vim2.audio import AudioRecorder

    _app()
    backend = ReloadableSoundDevice()
    recorder = AudioRecorder(sounddevice=backend)
    view = DesktopView()
    view.bind_microphones(recorder)
    view.render_state(AppState.READY, ModelId.GPU)
    recorder.start()
    view.render_state(AppState.RECORDING, ModelId.GPU)

    icon_updates = []
    original_set_icon = view.tray.setIcon
    monkeypatch.setattr(
        view.tray,
        "setIcon",
        lambda icon: icon_updates.append(icon) or original_set_icon(icon),
    )
    menu_clears = []
    original_clear = view.microphone_menu.clear
    monkeypatch.setattr(
        view.microphone_menu,
        "clear",
        lambda: menu_clears.append(True) or original_clear(),
    )

    view.render_state(AppState.LIVE_TRANSCRIBING, ModelId.GPU)
    view.render_state(AppState.RECORDING, ModelId.GPU)
    view.render_state(AppState.LIVE_TRANSCRIBING, ModelId.GPU)

    assert icon_updates == []
    assert menu_clears == []
    recorder.cancel()
    view.overlay.close()


def test_desktop_view_public_place_mode_action_overlay_and_tooltip() -> None:
    from vim2.config import PublicPlaceLevel

    _app()
    view = DesktopView()

    assert view.public_place_menu.title() == "公共场所模式：关闭"
    assert view.public_place_off_action.isChecked()
    assert view.debug_mode_action.text() == "调试模式"

    view.render_state(AppState.READY, ModelId.CPU)
    assert view.public_place_menu.isEnabled()

    view.render_speaker_enrollment(enrolled=False, available=True)
    view.render_public_place_level(
        PublicPlaceLevel.VOICEPRINT, separation_available=False
    )
    assert view.public_place_menu.title() == "公共场所模式：声纹过滤"
    assert view.public_place_voiceprint_action.isChecked()
    assert not view.public_place_separation_action.isEnabled()
    assert view.tray.toolTip() == "VIM2 · 已就绪 · 公共场所模式（声纹过滤）"

    view.overlay.set_recording(preview="测试")
    assert view.overlay.status_text == "声纹录音"
    view.overlay.set_two_pass_preview("一", "二", "三")
    assert view.overlay.status_text == "声纹录音"

    view.render_public_place_level(PublicPlaceLevel.DENOISE)
    view.overlay.set_recording(preview="测试")
    assert view.overlay.status_text == "降噪录音"

    view.render_public_place_level(
        PublicPlaceLevel.SEPARATION, separation_available=True
    )
    view.overlay.set_recording(preview="测试")
    assert view.overlay.status_text == "分离录音"

    view.render_public_place_level(
        PublicPlaceLevel.VOICEPRINT, separation_available=False
    )

    view.render_state(AppState.RECORDING, ModelId.CPU)
    assert not view.public_place_menu.isEnabled()
    assert view.tray.toolTip() == "VIM2 · 正在录音 · 公共场所模式（声纹过滤）"

    view.render_public_place_level(PublicPlaceLevel.OFF)
    view.overlay.set_recording(preview="测试")
    assert view.overlay.status_text == "正在录音"
    assert "公共场所模式" not in view.tray.toolTip()

    view.render_state(AppState.READY, ModelId.GPU)
    view.render_public_place_level(
        PublicPlaceLevel.SEPARATION, separation_available=True
    )
    assert view.public_place_separation_action.isEnabled()
    assert view.public_place_separation_action.isChecked()
    assert view.enroll_speaker_action.text() == "校准声纹"
    assert view.enroll_speaker_action.isEnabled()
    assert not view.clear_speaker_action.isEnabled()

    view.render_speaker_enrollment(enrolled=True, available=True)
    assert view.enroll_speaker_action.text() == "重新校准声纹（已校准）"
    assert view.clear_speaker_action.text() == "清除声纹"
    assert view.clear_speaker_action.isEnabled()

    # Busy state while READY disables config actions and updates tooltip
    view.set_busy("正在校准声线")
    assert view.tray.toolTip() == "VIM2 · 正在校准声线 · 公共场所模式（强力分离）"
    assert not view.public_place_menu.isEnabled()
    assert not view.enroll_speaker_action.isEnabled()
    assert not view.debug_mode_action.isEnabled()
    view.set_busy(None)
    assert view.tray.toolTip() == "VIM2 · 已就绪 · 公共场所模式（强力分离）"
    assert view.public_place_menu.isEnabled()

    # Long CJK preview must trim from the left to pixel width so latest tail is always visible
    long_final = "这是一段非常非常长的测试文字用来验证弹出窗口达到最大宽度以后"
    long_active = "最新正在说出的末尾内容必须始终可见"
    view.overlay.set_two_pass_preview(long_final, "", long_active)
    assert view.overlay._plain_preview.startswith("…")
    assert view.overlay._plain_preview.endswith("必须始终可见")
    assert (
        view.overlay._preview.fontMetrics().horizontalAdvance(
            view.overlay._plain_preview
        )
        <= view.overlay._available_preview_px()
    )
    view.overlay.close()

