from __future__ import annotations

import ctypes
import logging
import time
from ctypes import wintypes
from typing import Callable, Protocol

from vim2.hotkey import VIM2_INPUT_MARKER
from vim2.win32 import (
    GuiThreadInfo as _GuiThreadInfo,
    Input as _Input,
    InputUnion as _InputUnion,
    KeyboardInput as _KeyboardInput,
    kernel32,
    user32,
)

CF_UNICODETEXT = 13
GHND = 0x0042
INPUT_KEYBOARD = 1
KEYEVENTF_KEYUP = 0x0002
VK_CONTROL = 0x11
VK_MENU = 0x12
VK_V = 0x56
VK_ESCAPE = 0x1B
SW_SHOW = 5
SW_RESTORE = 9
GUI_INMENUMODE = 0x00000004
GUI_SYSTEMMENUMODE = 0x00000008
GUI_POPUPMENUMODE = 0x00000010
CLIPBOARD_SYNC_DELAY_SECONDS = 0.3
CLIPBOARD_RETRY_ATTEMPTS = 10
CLIPBOARD_RETRY_DELAY_SECONDS = 0.02
FOREGROUND_POLL_TIMEOUT_SECONDS = 0.3
FOREGROUND_POLL_INTERVAL_SECONDS = 0.02

logger = logging.getLogger(__name__)


class ClipboardPasteError(RuntimeError):
    pass


class WindowsApi(Protocol):
    def set_clipboard_text(self, text: str) -> None: ...

    def set_foreground_window(self, handle: int) -> bool: ...

    def exit_menu_mode(self, handle: int) -> None: ...

    def wait_for_clipboard_sync(self) -> None: ...

    def send_ctrl_v(self) -> bool: ...


class NativeWindowsApi:
    def __init__(
        self,
        *,
        clipboard_owner: Callable[[], int | None] | int | None = None,
        retry_attempts: int = CLIPBOARD_RETRY_ATTEMPTS,
        retry_delay_seconds: float = CLIPBOARD_RETRY_DELAY_SECONDS,
    ) -> None:
        self._user32 = user32()
        self._kernel32 = kernel32()
        self._clipboard_owner = clipboard_owner
        self._retry_attempts = max(1, retry_attempts)
        self._retry_delay_seconds = retry_delay_seconds

    def _resolve_clipboard_owner(self) -> int | None:
        owner = (
            self._clipboard_owner()
            if callable(self._clipboard_owner)
            else self._clipboard_owner
        )
        if not owner:
            return None
        if self._user32.IsWindow(owner):
            return owner
        return None

    def set_clipboard_text(self, text: str) -> None:
        encoded = text.encode("utf-16-le") + b"\0\0"
        last_error: OSError | None = None
        for attempt in range(self._retry_attempts):
            owner = self._resolve_clipboard_owner()
            try:
                self._write_clipboard_once(encoded, owner)
                return
            except OSError as exc:
                last_error = exc
                if attempt + 1 < self._retry_attempts:
                    logger.debug(
                        "Clipboard write attempt %d/%d failed (%s); retrying",
                        attempt + 1,
                        self._retry_attempts,
                        exc,
                    )
                    time.sleep(self._retry_delay_seconds)
        assert last_error is not None
        raise last_error

    def _write_clipboard_once(
        self, encoded: bytes, owner: int | None
    ) -> None:
        if not self._user32.OpenClipboard(owner):
            raise OSError(
                ctypes.get_last_error(), "Cannot open the Windows clipboard"
            )

        memory = None
        try:
            if not self._user32.EmptyClipboard():
                raise OSError(
                    ctypes.get_last_error(), "Cannot clear the Windows clipboard"
                )
            memory = self._kernel32.GlobalAlloc(GHND, len(encoded))
            if not memory:
                raise MemoryError("Cannot allocate clipboard memory")
            pointer = self._kernel32.GlobalLock(memory)
            if not pointer:
                raise OSError(
                    ctypes.get_last_error(), "Cannot lock clipboard memory"
                )
            try:
                ctypes.memmove(pointer, encoded, len(encoded))
            finally:
                self._kernel32.GlobalUnlock(memory)
            if not self._user32.SetClipboardData(CF_UNICODETEXT, memory):
                raise OSError(
                    ctypes.get_last_error(), "Cannot write recognized text"
                )
            memory = None
        finally:
            self._user32.CloseClipboard()
            if memory:
                self._kernel32.GlobalFree(memory)

    def _is_iconic(self, handle: int) -> bool:
        is_iconic = getattr(self._user32, "IsIconic", None)
        if not callable(is_iconic):
            return False
        return bool(is_iconic(handle))

    def _activate_window(
        self, handle: int, *, use_alt_unlock: bool = False
    ) -> None:
        foreground = self._user32.GetForegroundWindow()
        target_thread = self._user32.GetWindowThreadProcessId(handle, None)
        foreground_thread = (
            self._user32.GetWindowThreadProcessId(foreground, None)
            if foreground
            else 0
        )
        current_thread = self._kernel32.GetCurrentThreadId()
        attached_foreground = (
            foreground_thread
            and foreground_thread != current_thread
            and self._user32.AttachThreadInput(
                current_thread, foreground_thread, True
            )
        )
        attached_target = (
            target_thread
            and target_thread != current_thread
            and target_thread != foreground_thread
            and self._user32.AttachThreadInput(
                current_thread, target_thread, True
            )
        )
        try:
            if use_alt_unlock:
                self._send_keys(
                    (
                        self._key_event(VK_MENU, 0),
                        self._key_event(VK_MENU, KEYEVENTF_KEYUP),
                    )
                )
            show_cmd = SW_RESTORE if self._is_iconic(handle) else SW_SHOW
            self._user32.ShowWindow(handle, show_cmd)
            self._user32.BringWindowToTop(handle)
            self._user32.SetForegroundWindow(handle)
        finally:
            if attached_target:
                self._user32.AttachThreadInput(
                    current_thread, target_thread, False
                )
            if attached_foreground:
                self._user32.AttachThreadInput(
                    current_thread, foreground_thread, False
                )

    def _wait_for_foreground(
        self, handle: int, timeout_seconds: float
    ) -> bool:
        if self._user32.GetForegroundWindow() == handle:
            return True
        deadline = time.monotonic() + max(0.0, timeout_seconds)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(FOREGROUND_POLL_INTERVAL_SECONDS, remaining))
            if self._user32.GetForegroundWindow() == handle:
                return True
        return self._user32.GetForegroundWindow() == handle

    def set_foreground_window(self, handle: int) -> bool:
        if not handle or not self._user32.IsWindow(handle):
            foreground_hwnd = self._user32.GetForegroundWindow()
            logger.warning(
                "Failed to restore target window focus: target_hwnd=%#x "
                "foreground_hwnd=%#x is_window=%s is_iconic=%s",
                handle or 0,
                foreground_hwnd or 0,
                False,
                False,
            )
            return False
        if self._user32.GetForegroundWindow() == handle:
            if self._is_iconic(handle):
                self._user32.ShowWindow(handle, SW_RESTORE)
            return True

        self._activate_window(handle, use_alt_unlock=False)
        if self._wait_for_foreground(handle, FOREGROUND_POLL_TIMEOUT_SECONDS):
            return True

        if self._user32.IsWindow(handle):
            self._activate_window(handle, use_alt_unlock=True)
            if self._wait_for_foreground(
                handle, FOREGROUND_POLL_TIMEOUT_SECONDS
            ):
                return True

        foreground_hwnd = self._user32.GetForegroundWindow()
        is_window = bool(self._user32.IsWindow(handle))
        is_iconic = self._is_iconic(handle) if is_window else False
        logger.warning(
            "Failed to restore target window focus: target_hwnd=%#x "
            "foreground_hwnd=%#x is_window=%s is_iconic=%s",
            handle,
            foreground_hwnd or 0,
            is_window,
            is_iconic,
        )
        return False

    def exit_menu_mode(self, handle: int) -> None:
        target_thread = self._user32.GetWindowThreadProcessId(handle, None)
        if not target_thread:
            return
        info = _GuiThreadInfo(cbSize=ctypes.sizeof(_GuiThreadInfo))
        if not self._user32.GetGUIThreadInfo(
            target_thread, ctypes.byref(info)
        ):
            return
        menu_mask = (
            GUI_INMENUMODE | GUI_SYSTEMMENUMODE | GUI_POPUPMENUMODE
        )
        if not info.flags & menu_mask:
            return
        self._send_keys(
            (
                self._key_event(VK_ESCAPE, 0),
                self._key_event(VK_ESCAPE, KEYEVENTF_KEYUP),
            )
        )
        time.sleep(0.01)

    def send_ctrl_v(self) -> bool:
        return self._send_keys(
            (
                self._key_event(VK_CONTROL, 0),
                self._key_event(VK_V, 0),
                self._key_event(VK_V, KEYEVENTF_KEYUP),
                self._key_event(VK_CONTROL, KEYEVENTF_KEYUP),
            )
        )

    def wait_for_clipboard_sync(self) -> None:
        time.sleep(CLIPBOARD_SYNC_DELAY_SECONDS)

    def _send_keys(self, keys: tuple[_Input, ...]) -> bool:
        events = (_Input * len(keys))(*keys)
        return self._user32.SendInput(
            len(events), events, ctypes.sizeof(_Input)
        ) == len(events)

    @staticmethod
    def _key_event(key: int, flags: int) -> _Input:
        return _Input(
            type=INPUT_KEYBOARD,
            value=_InputUnion(
                ki=_KeyboardInput(
                    wVk=key,
                    wScan=0,
                    dwFlags=flags,
                    time=0,
                    dwExtraInfo=VIM2_INPUT_MARKER,
                )
            ),
        )


class WindowsClipboardPaster:
    def __init__(
        self,
        api: WindowsApi | None = None,
        *,
        wait_until_hotkey_released: Callable[[], None],
    ) -> None:
        self._api = api or NativeWindowsApi()
        self._wait_until_hotkey_released = wait_until_hotkey_released

    def paste(self, text: str, target_window: int) -> None:
        self._wait_until_hotkey_released()
        try:
            self._api.set_clipboard_text(text)
        except (OSError, MemoryError) as exc:
            raise ClipboardPasteError(
                f"Cannot copy recognized text to the clipboard: {exc}"
            ) from exc
        if not self._api.set_foreground_window(target_window):
            raise ClipboardPasteError(
                "Cannot restore the target window; recognized text remains "
                "in the clipboard."
            )
        self._api.exit_menu_mode(target_window)
        self._api.wait_for_clipboard_sync()
        if not self._api.send_ctrl_v():
            raise ClipboardPasteError(
                "Cannot send Ctrl+V; recognized text remains in the clipboard."
            )
