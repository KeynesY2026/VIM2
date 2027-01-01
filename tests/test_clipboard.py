import ctypes

import pytest

import vim2.clipboard as clipboard_module
from vim2.clipboard import (
    ClipboardPasteError,
    NativeWindowsApi,
    VK_CONTROL,
    WindowsClipboardPaster,
    _Input,
)

VIM2_INPUT_MARKER = 0x56494D32
ERROR_CLIPBOARD_NOT_OPEN = 1418


class FakeWindowsApi:
    def __init__(self, *, foreground_ok: bool = True, send_ok: bool = True):
        self.foreground_ok = foreground_ok
        self.send_ok = send_ok
        self.calls: list[tuple[str, object]] = []
        self.clipboard_text = ""

    def set_clipboard_text(self, text: str) -> None:
        self.calls.append(("clipboard", text))
        self.clipboard_text = text

    def set_foreground_window(self, handle: int) -> bool:
        self.calls.append(("foreground", handle))
        return self.foreground_ok

    def send_ctrl_v(self) -> bool:
        self.calls.append(("ctrl_v", None))
        return self.send_ok

    def exit_menu_mode(self, handle: int) -> None:
        self.calls.append(("menu", handle))

    def wait_for_clipboard_sync(self) -> None:
        self.calls.append(("clipboard_sync", None))


def test_paste_waits_for_hotkey_release_and_targets_original_window() -> None:
    api = FakeWindowsApi()
    calls: list[str] = []
    paster = WindowsClipboardPaster(
        api,
        wait_until_hotkey_released=lambda: calls.append("released"),
    )

    paster.paste("Unicode 文本", target_window=123)

    assert calls == ["released"]
    assert api.calls == [
        ("clipboard", "Unicode 文本"),
        ("foreground", 123),
        ("menu", 123),
        ("clipboard_sync", None),
        ("ctrl_v", None),
    ]


def test_foreground_failure_preserves_recognized_text_in_clipboard() -> None:
    api = FakeWindowsApi(foreground_ok=False)
    paster = WindowsClipboardPaster(
        api, wait_until_hotkey_released=lambda: None
    )

    with pytest.raises(ClipboardPasteError, match="target window"):
        paster.paste("recoverable text", target_window=123)

    assert api.clipboard_text == "recoverable text"
    assert ("ctrl_v", None) not in api.calls


def test_send_input_failure_is_reported_without_clearing_clipboard() -> None:
    api = FakeWindowsApi(send_ok=False)
    paster = WindowsClipboardPaster(
        api, wait_until_hotkey_released=lambda: None
    )

    with pytest.raises(ClipboardPasteError, match="Ctrl\\+V"):
        paster.paste("recoverable text", target_window=123)

    assert api.clipboard_text == "recoverable text"


def test_send_input_structure_matches_native_windows_abi() -> None:
    expected_size = 40 if ctypes.sizeof(ctypes.c_void_p) == 8 else 28

    assert ctypes.sizeof(_Input) == expected_size


def test_generated_key_events_are_marked_as_vim2_input() -> None:
    event = NativeWindowsApi._key_event(VK_CONTROL, 0)

    assert event.ki.dwExtraInfo == VIM2_INPUT_MARKER


class _FakeKernel32:
    def __init__(self) -> None:
        self._next_handle = 1
        self.buffers: dict[int, ctypes.Array[ctypes.c_char]] = {}
        self.allocated: list[int] = []
        self.unlocked: list[int] = []
        self.freed: list[int] = []

    def GlobalAlloc(self, flags: int, size: int) -> int:
        del flags
        handle = self._next_handle
        self._next_handle += 1
        self.buffers[handle] = ctypes.create_string_buffer(size)
        self.allocated.append(handle)
        return handle

    def GlobalLock(self, handle: int) -> int:
        return ctypes.addressof(self.buffers[handle])

    def GlobalUnlock(self, handle: int) -> int:
        self.unlocked.append(handle)
        return 1

    def GlobalFree(self, handle: int) -> int:
        self.freed.append(handle)
        return 0


class _FakeUser32:
    def __init__(
        self,
        *,
        valid_windows: set[int] | None = None,
        open_results: list[tuple[int, int]] | None = None,
        empty_results: list[tuple[int, int]] | None = None,
        set_results: list[tuple[int, int]] | None = None,
    ) -> None:
        self.valid_windows = valid_windows or set()
        self._open_results = list(open_results or [])
        self._empty_results = list(empty_results or [])
        self._set_results = list(set_results or [])
        self.open_owners: list[int | None] = []
        self.close_count = 0
        self.set_handles: list[int] = []

    def IsWindow(self, handle: int) -> int:
        return 1 if handle in self.valid_windows else 0

    def OpenClipboard(self, owner: int | None) -> int:
        self.open_owners.append(owner)
        if self._open_results:
            ok, err = self._open_results.pop(0)
            if not ok:
                ctypes.set_last_error(err)
            return ok
        return 1

    def EmptyClipboard(self) -> int:
        if self._empty_results:
            ok, err = self._empty_results.pop(0)
            if not ok:
                ctypes.set_last_error(err)
            return ok
        return 1

    def SetClipboardData(self, fmt: int, handle: int) -> int:
        del fmt
        self.set_handles.append(handle)
        if self._set_results:
            ok, err = self._set_results.pop(0)
            if not ok:
                ctypes.set_last_error(err)
                return 0
            return handle
        return handle

    def CloseClipboard(self) -> int:
        self.close_count += 1
        return 1


def test_native_clipboard_retries_error_1418_and_frees_failed_memory(
    monkeypatch,
) -> None:
    fake_user32 = _FakeUser32(
        valid_windows={0x1234},
        set_results=[
            (0, ERROR_CLIPBOARD_NOT_OPEN),
            (0, ERROR_CLIPBOARD_NOT_OPEN),
            (1, 0),
        ],
    )
    fake_kernel32 = _FakeKernel32()
    sleeps: list[float] = []
    monkeypatch.setattr(clipboard_module, "user32", lambda: fake_user32)
    monkeypatch.setattr(clipboard_module, "kernel32", lambda: fake_kernel32)
    monkeypatch.setattr(clipboard_module.time, "sleep", sleeps.append)

    api = NativeWindowsApi(
        clipboard_owner=0x1234,
        retry_attempts=5,
        retry_delay_seconds=0.015,
    )
    api.set_clipboard_text("你好 VIM2")

    assert fake_user32.open_owners == [0x1234, 0x1234, 0x1234]
    assert fake_user32.close_count == 3
    assert fake_kernel32.allocated == [1, 2, 3]
    assert fake_kernel32.unlocked == [1, 2, 3]
    assert fake_kernel32.freed == [1, 2]
    assert fake_kernel32.buffers[3].raw == "你好 VIM2".encode("utf-16-le") + b"\0\0"
    assert sleeps == [0.015, 0.015]


def test_native_clipboard_retries_open_and_empty_without_closing_unopened(
    monkeypatch,
) -> None:
    fake_user32 = _FakeUser32(
        open_results=[(0, 5), (1, 0), (1, 0)],
        empty_results=[(0, ERROR_CLIPBOARD_NOT_OPEN), (1, 0)],
    )
    fake_kernel32 = _FakeKernel32()
    sleeps: list[float] = []
    monkeypatch.setattr(clipboard_module, "user32", lambda: fake_user32)
    monkeypatch.setattr(clipboard_module, "kernel32", lambda: fake_kernel32)
    monkeypatch.setattr(clipboard_module.time, "sleep", sleeps.append)

    api = NativeWindowsApi(
        clipboard_owner=0x9999,
        retry_attempts=5,
        retry_delay_seconds=0.02,
    )
    api.set_clipboard_text("ok")

    assert fake_user32.open_owners == [None, None, None]
    assert fake_user32.close_count == 2
    assert fake_kernel32.allocated == [1]
    assert fake_kernel32.freed == []
    assert sleeps == [0.02, 0.02]


def test_native_clipboard_exhausts_retries_and_cleans_up_every_attempt(
    monkeypatch,
) -> None:
    fake_user32 = _FakeUser32(
        set_results=[(0, ERROR_CLIPBOARD_NOT_OPEN)] * 3,
    )
    fake_kernel32 = _FakeKernel32()
    sleeps: list[float] = []
    monkeypatch.setattr(clipboard_module, "user32", lambda: fake_user32)
    monkeypatch.setattr(clipboard_module, "kernel32", lambda: fake_kernel32)
    monkeypatch.setattr(clipboard_module.time, "sleep", sleeps.append)

    api = NativeWindowsApi(retry_attempts=3, retry_delay_seconds=0.02)
    paster = WindowsClipboardPaster(
        api, wait_until_hotkey_released=lambda: None
    )

    with pytest.raises(
        ClipboardPasteError, match="Cannot write recognized text"
    ) as exc_info:
        paster.paste("failed text", target_window=123)

    assert "1418" in str(exc_info.value)
    assert fake_user32.close_count == 3
    assert fake_kernel32.allocated == [1, 2, 3]
    assert fake_kernel32.freed == [1, 2, 3]
    assert sleeps == [0.02, 0.02]


class _FakeFocusKernel32:
    def GetCurrentThreadId(self) -> int:
        return 100


class _FakeFocusUser32:
    def __init__(
        self,
        *,
        valid_windows: set[int],
        iconic_windows: set[int] | None = None,
        foreground_hwnd: int = 0x2222,
        succeed_after_polls: int | None = None,
        succeed_on_alt_unlock: bool = False,
    ) -> None:
        self.valid_windows = set(valid_windows)
        self.iconic_windows = set(iconic_windows or set())
        self.foreground_hwnd = foreground_hwnd
        self.succeed_after_polls = succeed_after_polls
        self.succeed_on_alt_unlock = succeed_on_alt_unlock
        self.show_calls: list[tuple[int, int]] = []
        self.set_foreground_calls: list[int] = []
        self.sent_vks: list[int] = []
        self._polls_after_set = 0
        self._alt_unlocked = False

    def IsWindow(self, handle: int) -> int:
        return 1 if handle in self.valid_windows else 0

    def IsIconic(self, handle: int) -> int:
        return 1 if handle in self.iconic_windows else 0

    def GetForegroundWindow(self) -> int:
        if self.set_foreground_calls and self.succeed_after_polls is not None:
            if self._polls_after_set >= self.succeed_after_polls:
                self.foreground_hwnd = self.set_foreground_calls[-1]
            self._polls_after_set += 1
        return self.foreground_hwnd

    def GetWindowThreadProcessId(self, handle: int, pid_ptr: object) -> int:
        del pid_ptr
        return 200 if handle == 0x2222 else 300

    def AttachThreadInput(self, id_attach: int, id_attach_to: int, attach: bool) -> int:
        del id_attach, id_attach_to, attach
        return 1

    def ShowWindow(self, handle: int, cmd: int) -> int:
        self.show_calls.append((handle, cmd))
        if cmd == clipboard_module.SW_RESTORE:
            self.iconic_windows.discard(handle)
        return 1

    def BringWindowToTop(self, handle: int) -> int:
        del handle
        return 1

    def SetForegroundWindow(self, handle: int) -> int:
        self.set_foreground_calls.append(handle)
        if self.succeed_on_alt_unlock and self._alt_unlocked:
            self.foreground_hwnd = handle
        elif self.succeed_after_polls == 0:
            self.foreground_hwnd = handle
        return 1

    def SendInput(self, count: int, events: object, size: int) -> int:
        del size
        for i in range(count):
            vk = events[i].ki.wVk
            self.sent_vks.append(vk)
            if vk == clipboard_module.VK_MENU:
                self._alt_unlocked = True
        return count


def test_set_foreground_window_restores_minimized_window_with_sw_restore(
    monkeypatch,
) -> None:
    fake_user32 = _FakeFocusUser32(
        valid_windows={0x1111, 0x2222},
        iconic_windows={0x1111},
        succeed_after_polls=0,
    )
    monkeypatch.setattr(clipboard_module, "user32", lambda: fake_user32)
    monkeypatch.setattr(clipboard_module, "kernel32", lambda: _FakeFocusKernel32())

    api = NativeWindowsApi()
    assert api.set_foreground_window(0x1111) is True
    assert fake_user32.show_calls == [(0x1111, clipboard_module.SW_RESTORE)]


def test_set_foreground_window_polls_until_delayed_activation_succeeds(
    monkeypatch,
) -> None:
    fake_user32 = _FakeFocusUser32(
        valid_windows={0x1111, 0x2222},
        succeed_after_polls=3,
    )
    now = [0.0]
    sleeps: list[float] = []

    def _fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    monkeypatch.setattr(clipboard_module, "user32", lambda: fake_user32)
    monkeypatch.setattr(clipboard_module, "kernel32", lambda: _FakeFocusKernel32())
    monkeypatch.setattr(clipboard_module.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(clipboard_module.time, "sleep", _fake_sleep)

    api = NativeWindowsApi()
    assert api.set_foreground_window(0x1111) is True
    assert len(fake_user32.set_foreground_calls) == 1
    assert fake_user32.sent_vks == []
    assert len(sleeps) >= 1


def test_set_foreground_window_retries_with_alt_unlock_when_first_attempt_fails(
    monkeypatch,
) -> None:
    fake_user32 = _FakeFocusUser32(
        valid_windows={0x1111, 0x2222},
        succeed_on_alt_unlock=True,
    )
    now = [0.0]

    def _fake_sleep(seconds: float) -> None:
        now[0] += seconds

    monkeypatch.setattr(clipboard_module, "user32", lambda: fake_user32)
    monkeypatch.setattr(clipboard_module, "kernel32", lambda: _FakeFocusKernel32())
    monkeypatch.setattr(clipboard_module.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(clipboard_module.time, "sleep", _fake_sleep)

    api = NativeWindowsApi()
    assert api.set_foreground_window(0x1111) is True
    assert fake_user32.set_foreground_calls == [0x1111, 0x1111]
    assert clipboard_module.VK_MENU in fake_user32.sent_vks


def test_set_foreground_window_logs_diagnostic_warning_on_failure(
    monkeypatch, caplog
) -> None:
    import logging

    fake_user32 = _FakeFocusUser32(
        valid_windows={0x1111, 0x2222},
        iconic_windows={0x1111},
    )
    # Keep iconic true even after ShowWindow to verify diagnostic logging
    fake_user32.IsIconic = lambda handle: 1 if handle == 0x1111 else 0  # type: ignore[method-assign]
    now = [0.0]

    def _fake_sleep(seconds: float) -> None:
        now[0] += seconds

    monkeypatch.setattr(clipboard_module, "user32", lambda: fake_user32)
    monkeypatch.setattr(clipboard_module, "kernel32", lambda: _FakeFocusKernel32())
    monkeypatch.setattr(clipboard_module.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(clipboard_module.time, "sleep", _fake_sleep)

    api = NativeWindowsApi()
    with caplog.at_level(logging.WARNING, logger="vim2.clipboard"):
        assert api.set_foreground_window(0x1111) is False

    assert "target_hwnd=0x1111" in caplog.text
    assert "foreground_hwnd=0x2222" in caplog.text
    assert "is_window=True" in caplog.text
    assert "is_iconic=True" in caplog.text

