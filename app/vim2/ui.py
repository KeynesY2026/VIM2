from __future__ import annotations

import ctypes
from ctypes import wintypes
import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import (
    QEasingCurve,
    QPoint,
    QPropertyAnimation,
    QRectF,
    Qt,
    QTimer,
)
from PySide6.QtGui import (
    QAction,
    QActionGroup,
    QColor,
    QCursor,
    QIcon,
    QPainter,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QGraphicsOpacityEffect,
    QHBoxLayout,
    QLabel,
    QMenu,
    QMessageBox,
    QSizePolicy,
    QSystemTrayIcon,
    QWidget,
)

from vim2.audio import AudioRecorder, InputDevice
from vim2.config import PublicPlaceLevel
from vim2.models import MODEL_SPECS, ModelId
from vim2.version import BuildInfo, get_build_info
from vim2.polish import (
    DEFAULT_POLISH_DEVICE,
    DEFAULT_POLISH_MODE,
    DEFAULT_POLISH_MODEL,
    POLISH_MODE_DISPLAY_NAMES,
    POLISH_MODEL_SPECS,
    PolishDevice,
    PolishMode,
    PolishModelId,
    PolishOutcome,
)
from vim2.state import AppState
from vim2.win32 import user32

STATUS_COLORS: dict[AppState, tuple[int, int, int]] = {
    AppState.STARTING: (150, 150, 150),
    AppState.MODEL_LOADING: (150, 150, 150),
    AppState.READY: (60, 180, 75),
    AppState.RECORDING: (220, 50, 50),
    AppState.LIVE_TRANSCRIBING: (220, 50, 50),
    AppState.FINALIZING: (230, 180, 30),
    AppState.RETRY_PENDING: (230, 180, 30),
    AppState.MODEL_SWITCHING: (150, 150, 150),
    AppState.ERROR: (220, 50, 50),
    AppState.EXITING: (150, 150, 150),
}

STATUS_TOOLTIPS: dict[AppState, str] = {
    AppState.STARTING: "VIM2 · 正在启动",
    AppState.MODEL_LOADING: "VIM2 · 正在加载识别模型",
    AppState.READY: "VIM2 · 已就绪",
    AppState.RECORDING: "VIM2 · 正在录音",
    AppState.LIVE_TRANSCRIBING: "VIM2 · 正在录音",
    AppState.FINALIZING: "VIM2 · 正在识别",
    AppState.RETRY_PENDING: "VIM2 · 识别失败，等待处理",
    AppState.MODEL_SWITCHING: "VIM2 · 正在切换模型",
    AppState.ERROR: "VIM2 · 发生错误",
    AppState.EXITING: "VIM2 · 正在退出",
}


@dataclass(frozen=True, slots=True)
class UiCapabilities:
    can_switch_model: bool
    can_retry: bool
    can_discard: bool

    @classmethod
    def for_state(cls, state: AppState) -> UiCapabilities:
        return cls(
            can_switch_model=state is AppState.READY,
            can_retry=state is AppState.RETRY_PENDING,
            can_discard=state is AppState.RETRY_PENDING,
        )


class TrayIconFactory:
    _cache: dict[tuple[int, tuple[int, int, int]], QIcon] = {}

    @classmethod
    def create(cls, state: AppState) -> QIcon:
        color = STATUS_COLORS[state]
        app = QApplication.instance()
        cache_key = (id(app), color)
        cached = cls._cache.get(cache_key)
        if cached is not None:
            return cached
        pixmap = QPixmap(16, 16)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(*color))
        painter.drawEllipse(2, 2, 12, 12)
        painter.end()
        icon = QIcon(pixmap)
        if app is not None:
            cls._cache[cache_key] = icon
        return icon


class _StatusDot(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setFixedSize(10, 10)
        self._color = QColor(230, 60, 60)
        self._opacity = 1.0

    def set_color(self, color: QColor) -> None:
        self._color = color
        self.update()

    def set_pulse_opacity(self, opacity: float) -> None:
        self._opacity = opacity
        self.update()

    def paintEvent(self, event) -> None:
        del event
        color = QColor(self._color)
        color.setAlphaF(self._opacity)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)
        painter.drawEllipse(QRectF(0.5, 0.5, 9, 9))
        painter.end()


class VoiceOverlay(QWidget):
    _MINIMUM_WIDTH = 110
    _MAXIMUM_WIDTH = 560

    def __init__(self) -> None:
        super().__init__(
            None,
            Qt.WindowType.Tool
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.NoDropShadowWindowHint,
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setFixedSize(self._MINIMUM_WIDTH, 32)
        self.setStyleSheet(
            """
            QLabel {
                color: #F0F0F5;
                font-family: "Segoe UI";
                font-size: 12px;
                background: transparent;
            }
            """
        )

        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 0, 12, 0)
        layout.setSpacing(8)
        self._dot = _StatusDot()
        self._status = QLabel()
        self._preview = QLabel()
        self._preview.setTextInteractionFlags(
            Qt.TextInteractionFlag.NoTextInteraction
        )
        self._preview.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        self._preview.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        layout.addWidget(self._dot)
        layout.addWidget(self._status)
        layout.addWidget(self._preview, 1)

        self.current_preview = ""
        self._public_place_level = PublicPlaceLevel.OFF
        self._pulse_phase = 0.0
        self._pulse_timer = QTimer(self)
        self._pulse_timer.setInterval(50)
        self._pulse_timer.timeout.connect(self._pulse)
        self._opacity = QGraphicsOpacityEffect(self)
        self.setGraphicsEffect(self._opacity)
        self._fade = QPropertyAnimation(self._opacity, b"opacity", self)
        self._fade.setDuration(200)
        self._fade.setEasingCurve(QEasingCurve.Type.InOutQuad)
        self._fade.finished.connect(self._park_if_transparent)
        self._opacity.setOpacity(0.0)
        self._fade_target_visible = False
        self._target_window: int | None = None
        self._target_screen = None
        self.move(-9999, 0)
        self.show()

    @property
    def displayed_text(self) -> str:
        return self._preview.text()

    @property
    def status_text(self) -> str:
        return self._status.text()

    _RECORDING_STATUS_LABELS: dict[PublicPlaceLevel, str] = {
        PublicPlaceLevel.OFF: "正在录音",
        PublicPlaceLevel.DENOISE: "降噪录音",
        PublicPlaceLevel.VOICEPRINT: "声纹录音",
    }

    def set_public_place_level(self, level: PublicPlaceLevel) -> None:
        self._public_place_level = level

    def set_public_place_mode(self, enabled: bool) -> None:
        self._public_place_level = (
            PublicPlaceLevel.VOICEPRINT if enabled else PublicPlaceLevel.OFF
        )

    def _recording_status_text(self) -> str:
        return self._RECORDING_STATUS_LABELS[self._public_place_level]

    def _available_preview_px(self) -> int:
        metrics = self._status.fontMetrics()
        status_w = metrics.horizontalAdvance(self._status.text())
        # 10 (left) + 10 (dot) + 8 + status + 8 + 12 (right) + 8 (safety pad)
        return max(120, self._MAXIMUM_WIDTH - status_w - 56)

    def _fit_tail_start(self, text: str) -> int:
        """Return the smallest start index so `… + text[start:]` fits within available px."""
        if not text:
            return 0
        metrics = self._preview.fontMetrics()
        max_px = self._available_preview_px()
        if metrics.horizontalAdvance(text) <= max_px:
            return 0
        ellipsis_w = metrics.horizontalAdvance("…")
        budget = max(40, max_px - ellipsis_w)
        # Binary-search the earliest suffix start that fits inside `budget`.
        lo, hi = 0, len(text)
        while lo < hi:
            mid = (lo + hi) // 2
            if metrics.horizontalAdvance(text[mid:]) <= budget:
                hi = mid
            else:
                lo = mid + 1
        return min(lo, len(text))

    def set_recording(self, *, preview: str) -> None:
        self.current_preview = preview
        self._status.setText(self._recording_status_text())
        overflow = self._fit_tail_start(preview)
        self._plain_preview = (
            f"…{preview[overflow:]}" if overflow > 0 else preview
        )
        self._preview.setTextFormat(Qt.TextFormat.PlainText)
        self._preview.setText(self._plain_preview)
        self._dot.set_color(QColor(230, 60, 60))
        self._resize_to_content()
        if not self._pulse_timer.isActive():
            self._pulse_timer.start()

    def set_two_pass_preview(
        self, finalized: str, pending: str, active: str
    ) -> None:
        import html

        combined = f"{finalized}{pending}{active}"
        self.current_preview = combined
        self._status.setText(self._recording_status_text())
        overflow = self._fit_tail_start(combined)
        if overflow > 0:
            prefix = "…"
            if overflow < len(finalized):
                f_disp = finalized[overflow:]
                p_disp = pending
                a_disp = active
            elif overflow < len(finalized) + len(pending):
                f_disp = ""
                p_disp = pending[overflow - len(finalized) :]
                a_disp = active
            else:
                f_disp = ""
                p_disp = ""
                a_disp = active[overflow - len(finalized) - len(pending) :]
        else:
            prefix = ""
            f_disp, p_disp, a_disp = finalized, pending, active
        self._plain_preview = f"{prefix}{f_disp}{p_disp}{a_disp}"
        parts = [html.escape(prefix)] if prefix else []
        if f_disp:
            parts.append(f"<span style='color:#FFFFFF;'>{html.escape(f_disp)}</span>")
        if p_disp:
            parts.append(f"<span style='color:#CBD5E1;'>{html.escape(p_disp)}</span>")
        if a_disp:
            parts.append(
                f"<span style='color:#94A3B8;font-style:italic;'>{html.escape(a_disp)}</span>"
            )
        self._preview.setTextFormat(Qt.TextFormat.RichText)
        self._preview.setText("".join(parts))
        self._dot.set_color(QColor(230, 60, 60))
        self._resize_to_content()
        if not self._pulse_timer.isActive():
            self._pulse_timer.start()

    def set_message(
        self,
        title: str,
        detail: str = "",
        *,
        dot_color: QColor | None = None,
    ) -> None:
        self.current_preview = detail
        self._plain_preview = self._tail(detail)
        self._status.setText(title)
        self._preview.setTextFormat(Qt.TextFormat.PlainText)
        self._preview.setText(self._plain_preview)
        self._dot.set_color(dot_color or QColor(230, 180, 30))
        self._pulse_timer.stop()
        self._dot.set_pulse_opacity(1.0)
        self._resize_to_content()

    @staticmethod
    def _tail(text: str, limit: int = 72) -> str:
        return text if len(text) <= limit else f"…{text[-limit:]}"

    def show_for_window(self, target_window: int | None = None) -> None:
        self._target_window = target_window
        self._target_screen = None
        self._show_on_target_screen()

    def show_for_cursor(self, target_window: int) -> None:
        self._target_window = target_window
        self._target_screen = self._screen_for_cursor()
        self._show_on_target_screen()

    def show_on_current_screen(self) -> None:
        self._show_on_target_screen()

    def _show_on_target_screen(self) -> None:
        self._move_on_screen()
        self._fade.stop()
        self._fade_target_visible = True
        self._fade.setStartValue(self._opacity.opacity())
        self._fade.setEndValue(1.0)
        self._ensure_topmost()
        self._fade.start()

    def _move_on_screen(self) -> None:
        screen = self._target_screen or self._screen_for_window(
            self._target_window
        )
        area = screen.availableGeometry()
        self.move(
            area.x() + (area.width() - self.width()) // 2,
            area.bottom() - self.height() - 60 + 1,
        )

    def _resize_to_content(self) -> None:
        status_width = self._status.fontMetrics().horizontalAdvance(
            self._status.text()
        )
        preview_width = self._preview.fontMetrics().horizontalAdvance(
            getattr(self, "_plain_preview", self._preview.text())
        )
        content_width = 50 + status_width
        if self._preview.text():
            content_width += 8 + preview_width
        self.setFixedWidth(
            max(self._MINIMUM_WIDTH, min(self._MAXIMUM_WIDTH, content_width))
        )
        if self._fade_target_visible:
            self._move_on_screen()

    def fade_out(self) -> None:
        self._pulse_timer.stop()
        self._fade.stop()
        self._fade_target_visible = False
        self._fade.setStartValue(self._opacity.opacity())
        self._fade.setEndValue(0.0)
        self._fade.start()

    def _park_if_transparent(self) -> None:
        if not self._fade_target_visible:
            self.move(-9999, 0)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setCompositionMode(
            QPainter.CompositionMode.CompositionMode_Source
        )
        painter.fillRect(self.rect(), Qt.GlobalColor.transparent)
        painter.setBrush(QColor(25, 25, 32, 224))
        pen = painter.pen()
        pen.setColor(QColor(80, 80, 100, 80))
        pen.setWidthF(1.0)
        painter.setPen(pen)
        bounds = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        painter.drawRoundedRect(bounds, 14, 14)
        painter.end()
        super().paintEvent(event)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if hasattr(ctypes, "WinDLL"):
            user32_dll = user32()
            get_window_long = user32_dll.GetWindowLongPtrW
            set_window_long = user32_dll.SetWindowLongPtrW
            handle = int(self.winId())
            extended_style = get_window_long(handle, -20)
            set_window_long(
                handle,
                -20,
                extended_style | 0x00000080 | 0x00000020 | 0x08000000,
            )

    def _ensure_topmost(self) -> None:
        if not hasattr(ctypes, "WinDLL"):
            return
        user32().SetWindowPos(
            int(self.winId()),
            ctypes.c_void_p(-1),
            0,
            0,
            0,
            0,
            0x0002 | 0x0001 | 0x0010 | 0x0040,
        )

    def _screen_for_window(self, target_window: int | None):
        app = QApplication.instance()
        if target_window and hasattr(ctypes, "WinDLL"):
            rect = wintypes_rect()
            if user32().GetWindowRect(target_window, ctypes.byref(rect)):
                point = QPoint(
                    (rect.left + rect.right) // 2,
                    (rect.top + rect.bottom) // 2,
                )
                screen = app.screenAt(point)
                if screen:
                    return screen
        return app.primaryScreen()

    @staticmethod
    def _screen_for_cursor():
        app = QApplication.instance()
        screen = app.screenAt(QCursor.pos())
        if screen:
            return screen
        return app.primaryScreen()

    def _pulse(self) -> None:
        self._pulse_phase = (self._pulse_phase + 0.2) % (2 * math.pi)
        opacity = 0.65 + 0.35 * math.sin(self._pulse_phase)
        self._dot.set_pulse_opacity(max(0.3, min(1.0, opacity)))


_Rect = wintypes.RECT


def wintypes_rect() -> _Rect:
    return _Rect()


def _create_unavailable_menu_icon() -> QIcon:
    pixmap = QPixmap(16, 16)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    pen = QPen(QColor(185, 85, 85))
    pen.setWidthF(1.6)
    painter.setPen(pen)
    painter.drawEllipse(QRectF(2.0, 2.0, 12.0, 12.0))
    painter.drawLine(4, 12, 12, 4)
    painter.end()
    return QIcon(pixmap)


class DesktopView:
    # Windows shows each tray balloon for a limited time; re-issuing the same
    # message while one is still showing only fills the notification queue.
    # Suppress a message that is already showing so the tray stays calm.
    _TRAY_MESSAGE_SUPPRESS_SECONDS = 6.0

    def __init__(self) -> None:
        self.overlay = VoiceOverlay()
        self.tray = QSystemTrayIcon()
        self._last_tray_message: tuple[str, float] | None = None
        self.menu = QMenu()
        self.model_menu = self.menu.addMenu("识别模型：待加载")
        self.polish_menu = self.menu.addMenu("文字润色：关闭")
        self.microphone_menu = self.menu.addMenu("麦克风：待检测")
        self._recorder: AudioRecorder | None = None
        self._microphone_selection_enabled = False
        self._busy_label: str | None = None
        self._unavailable_icon = _create_unavailable_menu_icon()
        self._model_availability_provider: (
            Callable[[ModelId], str | None] | None
        ) = None
        self._cached_model_unavailable: dict[ModelId, str | None] = {}
        self._polish_gpu_availability_provider: (
            Callable[[], bool] | None
        ) = None
        self._polish_model_availability_provider: (
            Callable[[PolishModelId], bool] | None
        ) = None
        self._polish_runtime_availability_provider: (
            Callable[[PolishDevice], bool] | None
        ) = None
        self._rendered_polish_device = DEFAULT_POLISH_DEVICE
        self._rendered_polish_model = DEFAULT_POLISH_MODEL
        self._rendered_polish_mode = DEFAULT_POLISH_MODE
        self._rendered_polish_gpu_layers: int | None = None
        self._model_action_group = QActionGroup(self.model_menu)
        self._model_action_group.setExclusive(True)
        self.cpu_model_action = QAction(
            "CPU · Qwen3-ASR 0.6B INT8", self.model_menu
        )
        self.gpu_model_action = QAction(
            "GPU · Fun-ASR-Nano 2512", self.model_menu
        )
        for action in (
            self.cpu_model_action,
            self.gpu_model_action,
        ):
            action.setCheckable(True)
            self._model_action_group.addAction(action)
        self._polish_action_group = QActionGroup(self.polish_menu)
        self._polish_action_group.setExclusive(True)
        self.polish_off_action = QAction("关闭", self.polish_menu)
        self.polish_cpu_action = QAction("CPU · Qwen3-1.7B", self.polish_menu)
        self.polish_gpu_action = QAction("GPU · Qwen3-1.7B", self.polish_menu)
        self.polish_cpu_4b_action = QAction("CPU · Qwen3-4B", self.polish_menu)
        self.polish_gpu_4b_action = QAction("GPU · Qwen3-4B", self.polish_menu)
        for action in (
            self.polish_off_action,
            self.polish_cpu_action,
            self.polish_gpu_action,
            self.polish_cpu_4b_action,
            self.polish_gpu_4b_action,
        ):
            action.setCheckable(True)
            self._polish_action_group.addAction(action)
        self.polish_off_action.setChecked(True)
        self._polish_mode_action_group = QActionGroup(self.polish_menu)
        self._polish_mode_action_group.setExclusive(True)
        self.polish_mode_faithful_action = QAction(
            "模式：保守润色（默认）", self.polish_menu
        )
        self.polish_mode_readable_action = QAction(
            "模式：流畅润色", self.polish_menu
        )
        self.polish_mode_ai_prompt_action = QAction(
            "模式：AI 提示词润色", self.polish_menu
        )
        for action in (
            self.polish_mode_faithful_action,
            self.polish_mode_readable_action,
            self.polish_mode_ai_prompt_action,
        ):
            action.setCheckable(True)
            self._polish_mode_action_group.addAction(action)
        self.polish_mode_faithful_action.setChecked(True)
        self._microphone_action_group = QActionGroup(self.microphone_menu)
        self._microphone_action_group.setExclusive(True)
        self._rendered_public_place_level = PublicPlaceLevel.OFF
        self._rendered_public_place_mode = False
        self._rendered_debug_mode = False
        self._rendered_speaker_enrolled = False
        self._rendered_speaker_available = False
        self.public_place_menu = QMenu("公共场所模式：关闭", self.menu)
        self._public_place_action_group = QActionGroup(self.public_place_menu)
        self._public_place_action_group.setExclusive(True)
        self.public_place_off_action = QAction("关闭", self.public_place_menu)
        self.public_place_denoise_action = QAction("仅降噪", self.public_place_menu)
        self.public_place_voiceprint_action = QAction("声纹过滤", self.public_place_menu)
        for action in (
            self.public_place_off_action,
            self.public_place_denoise_action,
            self.public_place_voiceprint_action,
        ):
            action.setCheckable(True)
            action.setEnabled(False)
            self._public_place_action_group.addAction(action)
        self.public_place_off_action.setChecked(True)
        self.enroll_speaker_action = QAction("校准声纹", self.public_place_menu)
        self.enroll_speaker_action.setEnabled(False)
        self.clear_speaker_action = QAction("清除声纹", self.public_place_menu)
        self.clear_speaker_action.setEnabled(False)
        self.public_place_menu.addAction(self.public_place_off_action)
        self.public_place_menu.addAction(self.public_place_denoise_action)
        self.public_place_menu.addAction(self.public_place_voiceprint_action)
        self.public_place_menu.addSeparator()
        self.public_place_menu.addAction(self.enroll_speaker_action)
        self.public_place_menu.addAction(self.clear_speaker_action)
        self.debug_mode_action = QAction("调试模式")
        self.debug_mode_action.setCheckable(True)
        self.debug_mode_action.setChecked(False)
        self.debug_mode_action.setEnabled(False)
        self.open_hotwords_action = QAction("打开热词文件")
        self.reload_hotwords_action = QAction("重新加载热词")
        self._build_info: BuildInfo = get_build_info()
        self.about_action = QAction(f"关于 VIM2（{self._build_info.menu_label}）")
        self.exit_action = QAction("退出 VIM2")

        self.model_menu.addAction(self.cpu_model_action)
        self.model_menu.addAction(self.gpu_model_action)
        self.polish_menu.addAction(self.polish_off_action)
        self.polish_menu.addSeparator()
        self.polish_menu.addAction(self.polish_cpu_action)
        self.polish_menu.addAction(self.polish_cpu_4b_action)
        self.polish_menu.addSeparator()
        self.polish_menu.addAction(self.polish_gpu_action)
        self.polish_menu.addAction(self.polish_gpu_4b_action)
        self.polish_menu.addSeparator()
        self.polish_menu.addAction(self.polish_mode_faithful_action)
        self.polish_menu.addAction(self.polish_mode_readable_action)
        self.polish_menu.addAction(self.polish_mode_ai_prompt_action)
        self.menu.addSeparator()
        self.menu.addMenu(self.public_place_menu)
        self.menu.addSeparator()
        self.menu.addAction(self.open_hotwords_action)
        self.menu.addAction(self.reload_hotwords_action)
        self.menu.addAction(self.debug_mode_action)
        self.menu.addSeparator()
        self.menu.addAction(self.about_action)
        self.menu.addAction(self.exit_action)
        self.tray.setContextMenu(self.menu)
        self.menu.aboutToShow.connect(self._sync_interactive_controls)
        self.tray.setIcon(TrayIconFactory.create(AppState.STARTING))
        self.tray.setToolTip(STATUS_TOOLTIPS[AppState.STARTING])
        self._rendered_state: AppState | None = None
        self._rendered_model: ModelId | None = None
        self._rendered_icon_color: tuple[int, int, int] | None = STATUS_COLORS[
            AppState.STARTING
        ]
        self._rendered_tooltip: str | None = STATUS_TOOLTIPS[AppState.STARTING]
        self._rendered_mic_signature: tuple[object, ...] | None = None

        self._controller = None
        self._restore_focus: Callable[[], None] | None = None
        self._target_window: int | None = None
        self._latest_preview = ""
        self._preview_timer = QTimer()
        self._preview_timer.setInterval(1_000)
        self._preview_timer.timeout.connect(self._on_preview_tick)
        self._max_timer = QTimer()
        self._max_timer.setSingleShot(True)
        self._max_timer.timeout.connect(self._on_max_duration)
        self._error_hide_timer = QTimer()
        self._error_hide_timer.setSingleShot(True)
        self._error_hide_timer.setInterval(10_000)
        self._error_hide_timer.timeout.connect(self.overlay.fade_out)
        self._polish_feedback_pending = False
        self._polish_feedback_timer = QTimer()
        self._polish_feedback_timer.setSingleShot(True)
        self._polish_feedback_timer.setInterval(1_000)
        self._polish_feedback_timer.timeout.connect(
            self._finish_polish_feedback
        )

    def bind(
        self,
        controller,
        quit_callback,
        *,
        restore_focus: Callable[[], None] | None = None,
    ) -> None:
        self._controller = controller
        self._restore_focus = restore_focus
        self.tray.activated.connect(self._on_tray_activated)
        self.cpu_model_action.triggered.connect(
            lambda: controller.switch_model(ModelId.CPU)
        )
        self.gpu_model_action.triggered.connect(
            lambda: controller.switch_model(ModelId.GPU)
        )
        self.polish_off_action.triggered.connect(
            lambda: controller.set_polish_device(PolishDevice.OFF)
        )
        self.polish_cpu_action.triggered.connect(
            lambda: getattr(
                controller,
                "set_polish_option",
                lambda dev, _mid: controller.set_polish_device(dev),
            )(PolishDevice.CPU, PolishModelId.QWEN3_1_7B)
        )
        self.polish_gpu_action.triggered.connect(
            lambda: getattr(
                controller,
                "set_polish_option",
                lambda dev, _mid: controller.set_polish_device(dev),
            )(PolishDevice.GPU, PolishModelId.QWEN3_1_7B)
        )
        self.polish_cpu_4b_action.triggered.connect(
            lambda: getattr(
                controller,
                "set_polish_option",
                lambda dev, _mid: controller.set_polish_device(dev),
            )(PolishDevice.CPU, PolishModelId.QWEN3_4B)
        )
        self.polish_gpu_4b_action.triggered.connect(
            lambda: getattr(
                controller,
                "set_polish_option",
                lambda dev, _mid: controller.set_polish_device(dev),
            )(PolishDevice.GPU, PolishModelId.QWEN3_4B)
        )
        self.polish_mode_faithful_action.triggered.connect(
            lambda: getattr(controller, "set_polish_mode", lambda _m: None)(
                PolishMode.FAITHFUL
            )
        )
        self.polish_mode_ai_prompt_action.triggered.connect(
            lambda: getattr(controller, "set_polish_mode", lambda _m: None)(
                PolishMode.AI_PROMPT
            )
        )
        self.polish_mode_readable_action.triggered.connect(
            lambda: getattr(controller, "set_polish_mode", lambda _m: None)(
                PolishMode.READABLE
            )
        )
        self.public_place_off_action.triggered.connect(
            lambda: getattr(
                controller, "set_public_place_level", lambda _v: None
            )(PublicPlaceLevel.OFF)
        )
        self.public_place_denoise_action.triggered.connect(
            lambda: getattr(
                controller, "set_public_place_level", lambda _v: None
            )(PublicPlaceLevel.DENOISE)
        )
        self.public_place_voiceprint_action.triggered.connect(
            lambda: getattr(
                controller, "set_public_place_level", lambda _v: None
            )(PublicPlaceLevel.VOICEPRINT)
        )
        self.enroll_speaker_action.triggered.connect(
            lambda: getattr(
                controller, "enroll_speaker_voice", lambda: None
            )()
        )
        self.clear_speaker_action.triggered.connect(
            lambda: getattr(
                controller, "clear_speaker_voice", lambda: None
            )()
        )
        self.debug_mode_action.triggered.connect(
            lambda checked=False: getattr(
                controller, "set_debug_mode", lambda _v: None
            )(bool(checked))
        )
        self.open_hotwords_action.triggered.connect(
            controller.open_hotwords_file
        )
        self.reload_hotwords_action.triggered.connect(
            controller.reload_hotwords
        )
        self.about_action.triggered.connect(self._show_about)
        self.exit_action.triggered.connect(quit_callback)

    def _on_tray_activated(
        self, reason: QSystemTrayIcon.ActivationReason
    ) -> None:
        if reason is QSystemTrayIcon.ActivationReason.Trigger:
            if self._restore_focus is not None:
                self._restore_focus()
            self._controller.toggle_recording()

    def show(self) -> None:
        self.tray.show()

    def bind_microphones(self, recorder: AudioRecorder) -> None:
        self._recorder = recorder
        self.menu.aboutToShow.connect(self._refresh_microphones)

    def bind_model_availability(
        self,
        provider: Callable[[ModelId], str | None],
    ) -> None:
        self._model_availability_provider = provider
        self.menu.aboutToShow.connect(self._refresh_model_availability)
        self._refresh_model_availability()

    def _refresh_model_availability(self) -> None:
        if self._model_availability_provider is None:
            return
        self._cached_model_unavailable = {
            mid: self._model_availability_provider(mid)
            for mid in (ModelId.CPU, ModelId.GPU)
        }
        self._sync_interactive_controls()

    def bind_polish_availability(
        self,
        provider: Callable[[], bool],
        *,
        model_provider: Callable[[PolishModelId], bool] | None = None,
        runtime_provider: Callable[[PolishDevice], bool] | None = None,
    ) -> None:
        self._polish_gpu_availability_provider = provider
        if model_provider is not None:
            self._polish_model_availability_provider = model_provider
        if runtime_provider is not None:
            self._polish_runtime_availability_provider = runtime_provider
        self.menu.aboutToShow.connect(self._refresh_polish_menu)

    def _apply_action_availability(
        self,
        action: QAction,
        label: str,
        *,
        unavailable_reason: str | None,
        enabled: bool,
    ) -> None:
        font = action.font()
        if unavailable_reason:
            action.setText(f"{label}（不可用：{unavailable_reason}）")
            action.setIcon(self._unavailable_icon)
            font.setStrikeOut(True)
            action.setFont(font)
            action.setToolTip(f"不可用：{unavailable_reason}")
            action.setEnabled(False)
        else:
            action.setText(label)
            action.setIcon(QIcon())
            font.setStrikeOut(False)
            action.setFont(font)
            action.setToolTip("")
            action.setEnabled(enabled)

    def _refresh_polish_menu(self) -> None:
        self.render_polish(
            self._rendered_polish_device,
            self._rendered_polish_model,
            gpu_layers=self._rendered_polish_gpu_layers,
            mode=self._rendered_polish_mode,
        )

    @staticmethod
    def _format_gpu_layers_tag(
        model_id: PolishModelId, gpu_layers: int | None
    ) -> str:
        if gpu_layers is None:
            return ""
        total = POLISH_MODEL_SPECS[model_id].total_layers
        if gpu_layers >= total:
            return f"全 GPU {total}/{total}层"
        return f"GPU {gpu_layers}/{total}层"

    def render_polish(
        self,
        device: PolishDevice,
        model_id: PolishModelId,
        *,
        gpu_layers: int | None = None,
        mode: PolishMode | None = None,
    ) -> None:
        self._rendered_polish_device = device
        self._rendered_polish_model = model_id
        if mode is not None:
            self._rendered_polish_mode = mode
        active_mode = self._rendered_polish_mode
        self._rendered_polish_gpu_layers = (
            gpu_layers if device is PolishDevice.GPU else None
        )
        gpu_available = (
            self._polish_gpu_availability_provider()
            if self._polish_gpu_availability_provider is not None
            else True
        )

        def _has_model(mid: PolishModelId) -> bool:
            if self._polish_model_availability_provider is None:
                return True
            return bool(self._polish_model_availability_provider(mid))

        def _has_runtime(dev: PolishDevice) -> bool:
            if self._polish_runtime_availability_provider is None:
                return True
            return bool(self._polish_runtime_availability_provider(dev))

        has_1_7b = _has_model(PolishModelId.QWEN3_1_7B)
        has_4b = _has_model(PolishModelId.QWEN3_4B)
        has_cpu_runtime = _has_runtime(PolishDevice.CPU)
        has_gpu_runtime = _has_runtime(PolishDevice.GPU)

        spec = POLISH_MODEL_SPECS[model_id]
        mode_label = POLISH_MODE_DISPLAY_NAMES[active_mode]
        if device is PolishDevice.OFF:
            self.polish_menu.setTitle("文字润色：关闭")
        else:
            short_name = spec.display_name.split("（", 1)[0]
            self.polish_menu.setTitle(
                f"文字润色：{device.value.upper()} · {short_name} · {mode_label}"
            )

        can_switch = (
            (
                self._rendered_state is AppState.READY
                or self._rendered_state is None
            )
            and self._busy_label is None
        )
        self.polish_off_action.setChecked(device is PolishDevice.OFF)
        self.polish_cpu_action.setChecked(
            device is PolishDevice.CPU and model_id is PolishModelId.QWEN3_1_7B
        )
        self.polish_gpu_action.setChecked(
            device is PolishDevice.GPU and model_id is PolishModelId.QWEN3_1_7B
        )
        self.polish_cpu_4b_action.setChecked(
            device is PolishDevice.CPU and model_id is PolishModelId.QWEN3_4B
        )
        self.polish_gpu_4b_action.setChecked(
            device is PolishDevice.GPU and model_id is PolishModelId.QWEN3_4B
        )
        self.polish_off_action.setEnabled(can_switch)

        def _cpu_reason(has_model: bool) -> str | None:
            if not has_cpu_runtime:
                return "缺少 llama-server"
            if not has_model:
                return "缺少模型"
            return None

        def _gpu_reason(has_model: bool) -> str | None:
            if not has_gpu_runtime:
                return "缺少 llama-server"
            if not gpu_available:
                return "未检测到 CUDA"
            if not has_model:
                return "缺少模型"
            return None

        self._apply_action_availability(
            self.polish_cpu_action,
            "CPU · Qwen3-1.7B",
            unavailable_reason=_cpu_reason(has_1_7b),
            enabled=can_switch,
        )

        gpu_1_7b_label = "GPU · Qwen3-1.7B"
        if (
            device is PolishDevice.GPU
            and model_id is PolishModelId.QWEN3_1_7B
            and self._rendered_polish_gpu_layers is not None
        ):
            tag = self._format_gpu_layers_tag(
                PolishModelId.QWEN3_1_7B, self._rendered_polish_gpu_layers
            )
            gpu_1_7b_label = f"GPU · Qwen3-1.7B（{tag}）"
        self._apply_action_availability(
            self.polish_gpu_action,
            gpu_1_7b_label,
            unavailable_reason=_gpu_reason(has_1_7b),
            enabled=can_switch,
        )

        self._apply_action_availability(
            self.polish_cpu_4b_action,
            "CPU · Qwen3-4B",
            unavailable_reason=_cpu_reason(has_4b),
            enabled=can_switch,
        )

        gpu_4b_label = "GPU · Qwen3-4B"
        if (
            device is PolishDevice.GPU
            and model_id is PolishModelId.QWEN3_4B
            and self._rendered_polish_gpu_layers is not None
        ):
            tag = self._format_gpu_layers_tag(
                PolishModelId.QWEN3_4B, self._rendered_polish_gpu_layers
            )
            gpu_4b_label = f"GPU · Qwen3-4B（{tag}）"
        self._apply_action_availability(
            self.polish_gpu_4b_action,
            gpu_4b_label,
            unavailable_reason=_gpu_reason(has_4b),
            enabled=can_switch,
        )
        self.polish_mode_faithful_action.setChecked(
            active_mode is PolishMode.FAITHFUL
        )
        self.polish_mode_ai_prompt_action.setChecked(
            active_mode is PolishMode.AI_PROMPT
        )
        self.polish_mode_readable_action.setChecked(
            active_mode is PolishMode.READABLE
        )
        for mode_action in (
            self.polish_mode_faithful_action,
            self.polish_mode_ai_prompt_action,
            self.polish_mode_readable_action,
        ):
            mode_action.setEnabled(can_switch)

    def show_polish_loading(
        self,
        device: PolishDevice,
        model_id: PolishModelId,
        *,
        switching: bool = False,
    ) -> None:
        self._polish_feedback_timer.stop()
        self._polish_feedback_pending = True
        if device is PolishDevice.OFF:
            self.overlay.set_message("正在关闭文字润色", "")
        else:
            short_name = POLISH_MODEL_SPECS[model_id].display_name.split(
                "（", 1
            )[0]
            title = "正在切换润色模型" if switching else "正在加载润色模型"
            self.overlay.set_message(
                title, f"{device.value.upper()} · {short_name}"
            )
        self.overlay.show_for_window()

    def show_polish_ready(
        self,
        device: PolishDevice,
        model_id: PolishModelId,
        *,
        gpu_layers: int | None = None,
    ) -> None:
        self._polish_feedback_timer.stop()
        self._polish_feedback_pending = True
        if device is PolishDevice.OFF:
            self.overlay.set_message(
                "已关闭文字润色", "", dot_color=QColor(60, 180, 75)
            )
        else:
            short_name = POLISH_MODEL_SPECS[model_id].display_name.split(
                "（", 1
            )[0]
            detail = f"{device.value.upper()} · {short_name}"
            if device is PolishDevice.GPU and gpu_layers is not None:
                tag = self._format_gpu_layers_tag(model_id, gpu_layers)
                detail = f"{detail} · {tag}"
            self.overlay.set_message(
                "润色模型已就绪",
                detail,
                dot_color=QColor(60, 180, 75),
            )
        self.overlay.show_for_window()
        self._polish_feedback_timer.start()

    def hide_polish_loading(self) -> None:
        self._polish_feedback_timer.stop()
        self._polish_feedback_pending = False
        self.overlay.fade_out()

    def show_polishing(
        self,
        device: PolishDevice | None = None,
    ) -> None:
        self._polish_feedback_timer.stop()
        self._polish_feedback_pending = False
        prefix = (
            f"{device.value.upper()} "
            if device in (PolishDevice.CPU, PolishDevice.GPU)
            else ""
        )
        self.overlay.set_message(f"{prefix}润色中…", self._latest_preview)
        self.overlay.show_on_current_screen()

    def show_polish_result(self, outcome: PolishOutcome) -> None:
        device_label = outcome.device.value.upper()
        if outcome.status == "modified":
            title = f"{device_label} 已润色"
            detail = (
                f"{outcome.elapsed_seconds:.2f}s"
                f"（{outcome.original_length}→{outcome.output_length}字）"
            )
            dot_color = QColor(60, 180, 75)
        elif outcome.status == "unchanged":
            title = f"{device_label} 已校验"
            detail = f"{outcome.elapsed_seconds:.2f}s（原文准确）"
            dot_color = QColor(60, 180, 75)
        elif outcome.status == "partial_fallback":
            title = f"{device_label} 部分润色"
            detail = (
                f"{outcome.elapsed_seconds:.2f}s"
                f"（{outcome.fallback_chunks}/{outcome.chunk_count}段保留原文）"
            )
            dot_color = QColor(230, 180, 30)
        else:
            title = "已保留原文"
            detail = f"润色未采用（{outcome.elapsed_seconds:.2f}s）"
            dot_color = QColor(230, 180, 30)
        self._polish_feedback_pending = True
        self.overlay.set_message(title, detail, dot_color=dot_color)
        self.overlay.show_on_current_screen()
        self._polish_feedback_timer.start()

    def _finish_polish_feedback(self) -> None:
        self._polish_feedback_pending = False
        self.overlay.fade_out()

    def _refresh_microphones(self) -> None:
        if self._recorder is None:
            return
        if self._microphone_selection_enabled:
            try:
                self._recorder.input_devices()
            except RuntimeError as exc:
                self.show_warning(f"无法刷新麦克风列表：{exc}")
                self.microphone_menu.clear()
                self.microphone_menu.setTitle("麦克风：不可用")
                self._rendered_mic_signature = None
                return
        self._render_microphones()

    def _render_microphones(self) -> None:
        recorder = self._recorder
        if recorder is None:
            return
        current = recorder.current_input
        devices = (
            recorder.input_devices_cached
            if self._microphone_selection_enabled
            else ()
        )
        signature = (
            self._microphone_selection_enabled,
            recorder.follows_default,
            current.key if current is not None else None,
            current.name if current is not None else None,
            tuple(
                (device.key, device.name, device.is_default)
                for device in devices
            ),
        )
        if signature == self._rendered_mic_signature:
            return
        self._rendered_mic_signature = signature
        name = current.name if current is not None else "不可用"
        self.microphone_menu.setTitle(f"麦克风：{name}")
        # Do not enumerate or reinitialize PortAudio while a stream is open.
        for existing in list(self._microphone_action_group.actions()):
            self._microphone_action_group.removeAction(existing)
        self.microphone_menu.clear()
        default_action = self.microphone_menu.addAction("跟随 Windows 默认")
        default_action.setCheckable(True)
        default_action.setChecked(recorder.follows_default)
        default_action.setEnabled(self._microphone_selection_enabled)
        self._microphone_action_group.addAction(default_action)
        default_action.triggered.connect(lambda: self._select_microphone(None))
        if not self._microphone_selection_enabled:
            return
        for device in devices:
            label = f"{device.name}（系统默认）" if device.is_default else device.name
            action = self.microphone_menu.addAction(label)
            action.setCheckable(True)
            action.setChecked(
                not recorder.follows_default
                and current is not None
                and device.key == current.key
            )
            self._microphone_action_group.addAction(action)
            action.triggered.connect(
                lambda _checked=False, selected=device: self._select_microphone(selected)
            )

    def _select_microphone(self, device: InputDevice | None) -> None:
        if self._recorder is None or not self._microphone_selection_enabled:
            return
        try:
            self._recorder.select_input(device)
        except RuntimeError as exc:
            logging.getLogger(__name__).exception("Microphone selection failed")
            self.show_warning(f"无法切换麦克风：{exc}")
        self._render_microphones()

    _PUBLIC_PLACE_LABELS: dict[PublicPlaceLevel, str] = {
        PublicPlaceLevel.OFF: "关闭",
        PublicPlaceLevel.DENOISE: "仅降噪",
        PublicPlaceLevel.VOICEPRINT: "声纹过滤",
    }

    def _tooltip_for_state(self, state: AppState) -> str:
        if self._busy_label is not None and state is AppState.READY:
            base = f"VIM2 · {self._busy_label}"
        else:
            base = STATUS_TOOLTIPS[state]
        if self._rendered_public_place_level is not PublicPlaceLevel.OFF:
            label = self._PUBLIC_PLACE_LABELS[self._rendered_public_place_level]
            return f"{base} · 公共场所模式（{label}）"
        return base

    def set_busy(self, label: str | None) -> None:
        if label == self._busy_label:
            return
        self._busy_label = label
        self._sync_interactive_controls()
        state = self._rendered_state or AppState.STARTING
        tooltip = self._tooltip_for_state(state)
        if tooltip != self._rendered_tooltip:
            self.tray.setToolTip(tooltip)
            self._rendered_tooltip = tooltip

    def _sync_interactive_controls(self) -> None:
        state = self._rendered_state or AppState.STARTING
        capabilities = UiCapabilities.for_state(state)
        can_configure = capabilities.can_switch_model and self._busy_label is None
        self.model_menu.setEnabled(can_configure)
        self.polish_menu.setEnabled(can_configure)
        for model_id, action, base_label in (
            (ModelId.CPU, self.cpu_model_action, "CPU · Qwen3-ASR 0.6B INT8"),
            (ModelId.GPU, self.gpu_model_action, "GPU · Fun-ASR-Nano 2512"),
        ):
            reason = (
                self._cached_model_unavailable.get(model_id)
                if model_id is not self._rendered_model
                else None
            )
            self._apply_action_availability(
                action,
                base_label,
                unavailable_reason=reason,
                enabled=can_configure,
            )
        if self._rendered_model is not None:
            self.cpu_model_action.setChecked(
                self._rendered_model is ModelId.CPU
            )
            self.gpu_model_action.setChecked(
                self._rendered_model is ModelId.GPU
            )
        self.public_place_menu.setEnabled(can_configure)
        self.public_place_menu.menuAction().setEnabled(can_configure)
        self.public_place_off_action.setEnabled(can_configure)
        self.public_place_denoise_action.setEnabled(can_configure)
        self.debug_mode_action.setEnabled(can_configure)
        self.reload_hotwords_action.setEnabled(can_configure)
        self._microphone_selection_enabled = can_configure
        self._render_microphones()
        self._refresh_polish_menu()
        self.render_speaker_enrollment(
            enrolled=self._rendered_speaker_enrolled,
            available=self._rendered_speaker_available,
        )

    def render_public_place_level(
        self,
        level: PublicPlaceLevel,
    ) -> None:
        self._rendered_public_place_level = level
        self._rendered_public_place_mode = level is not PublicPlaceLevel.OFF
        label = self._PUBLIC_PLACE_LABELS[level]
        self.public_place_menu.setTitle(f"公共场所模式：{label}")
        self.public_place_off_action.setChecked(level is PublicPlaceLevel.OFF)
        self.public_place_denoise_action.setChecked(
            level is PublicPlaceLevel.DENOISE
        )
        self.public_place_voiceprint_action.setChecked(
            level is PublicPlaceLevel.VOICEPRINT
        )
        self.overlay.set_public_place_level(level)
        self._sync_interactive_controls()
        state = self._rendered_state or AppState.STARTING
        tooltip = self._tooltip_for_state(state)
        if tooltip != self._rendered_tooltip:
            self.tray.setToolTip(tooltip)
            self._rendered_tooltip = tooltip

    def render_public_place_mode(self, enabled: bool) -> None:
        self.render_public_place_level(
            PublicPlaceLevel.VOICEPRINT if enabled else PublicPlaceLevel.OFF
        )

    def show_public_place_level_feedback(self, level: PublicPlaceLevel) -> None:
        self._polish_feedback_timer.stop()
        self._polish_feedback_pending = True
        if level is PublicPlaceLevel.OFF:
            self.overlay.set_message(
                "已关闭公共场所模式",
                "已释放降噪与声纹模型",
                dot_color=QColor(60, 180, 75),
            )
        elif level is PublicPlaceLevel.DENOISE:
            self.overlay.set_message(
                "已切换：仅降噪",
                "0 显存 · 无需声纹校准",
                dot_color=QColor(60, 180, 75),
            )
        else:
            self.overlay.set_message(
                "已切换：声纹过滤",
                "0 显存 · 降噪 · 声纹过滤旁人",
                dot_color=QColor(60, 180, 75),
            )
        self.overlay.show_for_window()
        self._polish_feedback_timer.start()

    def show_public_place_mode_feedback(self, enabled: bool) -> None:
        self.show_public_place_level_feedback(
            PublicPlaceLevel.VOICEPRINT if enabled else PublicPlaceLevel.OFF
        )

    def render_debug_mode(self, enabled: bool) -> None:
        self._rendered_debug_mode = bool(enabled)
        self.debug_mode_action.setChecked(self._rendered_debug_mode)

    def show_debug_mode_feedback(
        self, enabled: bool, *, cleared_all: bool = True
    ) -> None:
        self._polish_feedback_timer.stop()
        self._polish_feedback_pending = True
        if enabled:
            self.overlay.set_message(
                "已开启调试模式",
                "本机保留最近 100 条录音及相关信息",
                dot_color=QColor(60, 180, 75),
            )
        elif cleared_all:
            self.overlay.set_message(
                "已关闭调试模式",
                "缓存已清除",
                dot_color=QColor(60, 180, 75),
            )
        else:
            self.overlay.set_message(
                "调试模式已关闭",
                "部分缓存未能删除，请检查缓存目录",
                dot_color=QColor(230, 180, 30),
            )
        self.overlay.show_for_window()
        self._polish_feedback_timer.start()

    def render_speaker_enrollment(
        self, *, enrolled: bool, available: bool
    ) -> None:
        self._rendered_speaker_enrolled = bool(enrolled)
        self._rendered_speaker_available = bool(available)
        ready_and_idle = (
            self._rendered_state is AppState.READY and self._busy_label is None
        )
        can_clear = ready_and_idle and enrolled
        enroll_label = "重新校准声纹（已校准）" if enrolled else "校准声纹"
        self._apply_action_availability(
            self.enroll_speaker_action,
            enroll_label,
            unavailable_reason=None if available else "缺少声纹模型",
            enabled=ready_and_idle,
        )
        self.clear_speaker_action.setEnabled(can_clear)
        voiceprint_label = "声纹过滤" if enrolled else "声纹过滤（需先校准）"
        self._apply_action_availability(
            self.public_place_voiceprint_action,
            voiceprint_label,
            unavailable_reason=None if available else "缺少声纹模型",
            enabled=ready_and_idle,
        )

    def show_speaker_enrollment_progress(self) -> None:
        self._polish_feedback_timer.stop()
        self._polish_feedback_pending = True
        self.overlay.set_message(
            "请朗读（说完停顿1秒完成，Esc取消）",
            "今天天气不错，我正在校准语音输入，测试一二三四五",
            dot_color=QColor(220, 50, 50),
        )
        self.overlay.show_for_window()

    def show_speaker_enrollment_cancelled(self) -> None:
        self._polish_feedback_timer.stop()
        self._polish_feedback_pending = True
        self.overlay.set_message(
            "已取消声纹校准",
            "仍保持原模式",
            dot_color=QColor(230, 180, 30),
        )
        self.overlay.show_for_window()
        self._polish_feedback_timer.start()

    def show_speaker_enrollment_result(
        self,
        *,
        enrolled: bool,
        activated_level: PublicPlaceLevel | None = None,
        downgraded_to_denoise: bool = False,
    ) -> None:
        self._polish_feedback_timer.stop()
        self._polish_feedback_pending = True
        if enrolled:
            if activated_level is not None and activated_level in self._PUBLIC_PLACE_LABELS:
                detail = f"已开启{self._PUBLIC_PLACE_LABELS[activated_level]}"
            else:
                detail = "公共场所模式将优先识别你的声音"
            self.overlay.set_message(
                "声纹校准完成",
                detail,
                dot_color=QColor(60, 180, 75),
            )
        else:
            detail = "已自动切换为仅降噪" if downgraded_to_denoise else ""
            self.overlay.set_message(
                "已清除声纹",
                detail,
                dot_color=QColor(60, 180, 75),
            )
        self.overlay.show_for_window()
        self._polish_feedback_timer.start()

    def render_state(self, state: AppState, model_id: ModelId) -> None:
        state_changed = state is not self._rendered_state
        model_changed = model_id is not self._rendered_model
        icon_color = STATUS_COLORS[state]
        if icon_color != self._rendered_icon_color:
            self.tray.setIcon(TrayIconFactory.create(state))
            self._rendered_icon_color = icon_color
        tooltip = self._tooltip_for_state(state)
        if tooltip != self._rendered_tooltip:
            self.tray.setToolTip(tooltip)
            self._rendered_tooltip = tooltip
        if model_changed:
            short_model = "CPU" if model_id is ModelId.CPU else "GPU"
            self.model_menu.setTitle(f"识别模型：{short_model}")
            self.cpu_model_action.setChecked(model_id is ModelId.CPU)
            self.gpu_model_action.setChecked(model_id is ModelId.GPU)
        if state_changed:
            self._rendered_state = state
            self._sync_interactive_controls()
        else:
            self._render_microphones()

        if state_changed or model_changed:
            if state is AppState.MODEL_LOADING:
                self.overlay.set_message(
                    "正在加载识别模型", MODEL_SPECS[model_id].display_name
                )
                self.overlay.show_for_window()
            elif state is AppState.MODEL_SWITCHING:
                self.overlay.set_message(
                    "正在切换识别模型", MODEL_SPECS[model_id].display_name
                )
                self.overlay.show_for_window()
            elif state is AppState.FINALIZING:
                self.overlay.set_message("正在识别", self._latest_preview)
                self.overlay.show_on_current_screen()
            elif state is AppState.READY:
                if not self._polish_feedback_pending:
                    self.overlay.fade_out()
        self._rendered_state = state
        self._rendered_model = model_id

    def start_recording_timers(
        self,
        max_seconds: int,
        target_window: int,
        preview_interval_ms: int,
    ) -> None:
        self._target_window = target_window
        self._latest_preview = ""
        self._error_hide_timer.stop()
        self._polish_feedback_timer.stop()
        self._polish_feedback_pending = False
        self.overlay.set_recording(preview="")
        self.overlay.show_for_cursor(target_window)
        self._preview_timer.setInterval(preview_interval_ms)
        self._preview_timer.start()
        if max_seconds > 0:
            self._max_timer.start(max_seconds * 1000)
        else:
            self._max_timer.stop()

    def stop_recording_timers(self) -> None:
        self._preview_timer.stop()
        self._max_timer.stop()

    def show_preview(self, text: str) -> None:
        if text == self._latest_preview:
            return
        self._latest_preview = text
        self.overlay.set_recording(preview=text)

    def show_two_pass_preview(
        self, finalized: str, pending: str, active: str
    ) -> None:
        combined = f"{finalized}{pending}{active}"
        self._latest_preview = combined
        self.overlay.set_two_pass_preview(finalized, pending, active)

    def _show_tray_message(
        self,
        message: str,
        icon: QSystemTrayIcon.MessageIcon,
        timeout_ms: int,
    ) -> None:
        now = time.monotonic()
        if self._last_tray_message is not None:
            previous, shown_at = self._last_tray_message
            if (
                message == previous
                and now - shown_at < self._TRAY_MESSAGE_SUPPRESS_SECONDS
            ):
                return
        self._last_tray_message = (message, now)
        self.tray.showMessage("VIM2", message, icon, timeout_ms)

    def show_error(self, message: str) -> None:
        self._polish_feedback_timer.stop()
        self._polish_feedback_pending = False
        self._show_tray_message(
            message,
            QSystemTrayIcon.MessageIcon.Critical,
            7000,
        )
        self.overlay.set_message("发生错误", message)
        self.overlay.show_for_window(self._target_window)
        self._error_hide_timer.start()

    def show_warning(self, message: str) -> None:
        self._show_tray_message(
            message,
            QSystemTrayIcon.MessageIcon.Warning,
            5000,
        )

    def show_info(self, message: str) -> None:
        self._show_tray_message(
            message,
            QSystemTrayIcon.MessageIcon.Information,
            5000,
        )

    def show_retry_error(self, message: str) -> None:
        if self._controller is None:
            return
        dialog = QMessageBox()
        dialog.setIcon(QMessageBox.Icon.Critical)
        dialog.setWindowTitle("VIM2 识别失败")
        dialog.setTextFormat(Qt.TextFormat.PlainText)
        dialog.setText(f"识别失败：{message}")
        retry_button = dialog.addButton(
            "重试", QMessageBox.ButtonRole.AcceptRole
        )
        export_button = dialog.addButton(
            "导出调试案例", QMessageBox.ButtonRole.ActionRole
        )
        audio_button = dialog.addButton(
            "仅保存录音 WAV", QMessageBox.ButtonRole.ActionRole
        )
        dialog.addButton("放弃", QMessageBox.ButtonRole.RejectRole)
        dialog.setInformativeText(
            "可导出调试案例，或仅保存原始录音 WAV，均只保存到本机。\n"
            "重试会清空草稿并使用完整录音重新识别。\n"
            "放弃或退出后无法导出；分享调试案例前请确认其中的隐私内容。"
        )
        while True:
            dialog.exec()
            clicked = dialog.clickedButton()
            if clicked in (export_button, audio_button):
                audio_only = clicked is audio_button
                extension = "wav" if audio_only else "zip"
                logging.getLogger(__name__).info(
                    "Opening failure recording save dialog: format=%s", extension,
                )
                try:
                    filename, _ = QFileDialog.getSaveFileName(
                        dialog, "保存原始录音" if audio_only else "导出失败识别调试案例",
                        f"vim2-failure-{datetime.now():%Y%m%d-%H%M%S}.{extension}",
                        "WAV (*.wav)" if audio_only else "ZIP (*.zip)",
                    )
                except (OSError, RuntimeError) as exc:
                    logging.getLogger(__name__).exception(
                        "Failure recording save dialog failed: format=%s", extension,
                    )
                    error = f"{type(exc).__name__}: {exc}"
                    dialog.setDetailedText(error)
                    dialog.setInformativeText(
                        f"无法选择保存位置，录音仍保留。\n{error}\n"
                        "可重新选择保存位置，或重试识别。"
                    )
                    continue
                if filename:
                    if self._controller.export_failed_recording(
                        Path(filename), audio_only=audio_only,
                    ):
                        label = "原始录音" if audio_only else "调试案例"
                        dialog.setDetailedText("")
                        dialog.setInformativeText(
                            f"{label}已保存：{filename}\n仍可重试或放弃。"
                        )
                    else:
                        error = self._controller.last_export_error
                        dialog.setDetailedText(error or "")
                        dialog.setInformativeText(
                            f"导出失败，录音仍保留。\n{error}\n"
                            "可换位置重试，或选择“仅保存录音 WAV”。"
                        )
                else:
                    logging.getLogger(__name__).info(
                        "Failure recording save dialog cancelled: format=%s", extension,
                    )
                continue
            if clicked is retry_button:
                self._controller.retry()
            else:
                self._controller.cancel()
            return

    def hide_overlay(self) -> None:
        self._error_hide_timer.stop()
        if self._polish_feedback_pending:
            return
        self.overlay.fade_out()

    def _on_preview_tick(self) -> None:
        if self._controller is not None:
            self._controller.request_preview()

    def _on_max_duration(self) -> None:
        if self._controller is not None:
            self._controller.toggle_recording()

    def _show_about(self) -> None:
        QMessageBox.information(
            None,
            "关于 VIM2",
            self._build_info.about_text,
        )
