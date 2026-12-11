import ctypes
from ctypes import wintypes

import pytest

from vim2 import win32


def test_user32_and_kernel32_declare_complete_64bit_signatures() -> None:
    u32 = win32.user32()
    k32 = win32.kernel32()

    assert win32.user32() is u32
    assert win32.kernel32() is k32

    for name, (expected_args, expected_restype) in win32._USER32_SIGNATURES.items():
        func = getattr(u32, name)
        assert tuple(func.argtypes) == expected_args
        assert func.restype == expected_restype

    for name, (expected_args, expected_restype) in win32._KERNEL32_SIGNATURES.items():
        func = getattr(k32, name)
        assert tuple(func.argtypes) == expected_args
        assert func.restype == expected_restype

    pointer_size = ctypes.sizeof(ctypes.c_void_p)
    assert ctypes.sizeof(u32.UnhookWindowsHookEx.argtypes[0]) == pointer_size
    assert ctypes.sizeof(u32.ShowWindow.argtypes[0]) == pointer_size
    assert ctypes.sizeof(u32.BringWindowToTop.argtypes[0]) == pointer_size
    assert ctypes.sizeof(u32.PostThreadMessageW.argtypes[2]) == pointer_size
    assert ctypes.sizeof(u32.PostThreadMessageW.argtypes[3]) == pointer_size
    assert ctypes.sizeof(u32.DispatchMessageW.restype) == pointer_size
    assert ctypes.sizeof(u32.SetProcessDpiAwarenessContext.argtypes[0]) == pointer_size
    assert ctypes.sizeof(k32.CloseHandle.argtypes[0]) == pointer_size
    assert k32.GetCurrentThreadId.argtypes == ()
    assert k32.GetCurrentThreadId.restype == wintypes.DWORD


def test_win32_respects_monkeypatched_windll_factory(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeFunc:
        def __init__(self) -> None:
            self.argtypes = None
            self.restype = None

    class FakeUser32:
        def __init__(self) -> None:
            self.ShowWindow = FakeFunc()
            self.UnhookWindowsHookEx = FakeFunc()

    created: list[tuple[str, bool]] = []

    def fake_windll(name: str, *, use_last_error: bool = False) -> FakeUser32:
        created.append((name, use_last_error))
        return FakeUser32()

    monkeypatch.setattr(ctypes, "WinDLL", fake_windll)

    dll = win32.user32()
    assert created == [("user32", True)]
    assert dll.ShowWindow.argtypes == (wintypes.HWND, ctypes.c_int)
    assert dll.ShowWindow.restype == wintypes.BOOL
    assert dll.UnhookWindowsHookEx.argtypes == (wintypes.HHOOK,)
    assert dll.UnhookWindowsHookEx.restype == wintypes.BOOL
