from __future__ import annotations

import ctypes
from ctypes import wintypes
from typing import Any


class KeyboardInput(ctypes.Structure):
    _fields_ = (
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", wintypes.WPARAM),
    )


class MouseInput(ctypes.Structure):
    _fields_ = (
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", wintypes.WPARAM),
    )


class HardwareInput(ctypes.Structure):
    _fields_ = (
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    )


class InputUnion(ctypes.Union):
    _fields_ = (
        ("mi", MouseInput),
        ("ki", KeyboardInput),
        ("hi", HardwareInput),
    )


class Input(ctypes.Structure):
    _anonymous_ = ("value",)
    _fields_ = (("type", wintypes.DWORD), ("value", InputUnion))


class GuiThreadInfo(ctypes.Structure):
    _fields_ = (
        ("cbSize", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("hwndActive", wintypes.HWND),
        ("hwndFocus", wintypes.HWND),
        ("hwndCapture", wintypes.HWND),
        ("hwndMenuOwner", wintypes.HWND),
        ("hwndMoveSize", wintypes.HWND),
        ("hwndCaret", wintypes.HWND),
        ("rcCaret", wintypes.RECT),
    )


if hasattr(ctypes, "WINFUNCTYPE"):
    LOW_LEVEL_KEYBOARD_PROC = ctypes.WINFUNCTYPE(
        wintypes.LPARAM, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM
    )
    WIN_EVENT_PROC = ctypes.WINFUNCTYPE(
        None,
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.HWND,
        wintypes.LONG,
        wintypes.LONG,
        wintypes.DWORD,
        wintypes.DWORD,
    )
else:
    LOW_LEVEL_KEYBOARD_PROC = None
    WIN_EVENT_PROC = None


_USER32_SIGNATURES: dict[str, tuple[tuple[Any, ...], Any]] = {
    "OpenClipboard": ((wintypes.HWND,), wintypes.BOOL),
    "EmptyClipboard": ((), wintypes.BOOL),
    "CloseClipboard": ((), wintypes.BOOL),
    "SetClipboardData": ((wintypes.UINT, wintypes.HANDLE), wintypes.HANDLE),
    "GetForegroundWindow": ((), wintypes.HWND),
    "IsWindow": ((wintypes.HWND,), wintypes.BOOL),
    "IsIconic": ((wintypes.HWND,), wintypes.BOOL),
    "ShowWindow": ((wintypes.HWND, ctypes.c_int), wintypes.BOOL),
    "BringWindowToTop": ((wintypes.HWND,), wintypes.BOOL),
    "SetForegroundWindow": ((wintypes.HWND,), wintypes.BOOL),
    "GetWindowThreadProcessId": (
        (wintypes.HWND, ctypes.POINTER(wintypes.DWORD)),
        wintypes.DWORD,
    ),
    "AttachThreadInput": (
        (wintypes.DWORD, wintypes.DWORD, wintypes.BOOL),
        wintypes.BOOL,
    ),
    "GetGUIThreadInfo": (
        (wintypes.DWORD, ctypes.POINTER(GuiThreadInfo)),
        wintypes.BOOL,
    ),
    "SendInput": (
        (wintypes.UINT, ctypes.POINTER(Input), ctypes.c_int),
        wintypes.UINT,
    ),
    "GetClassNameW": (
        (wintypes.HWND, wintypes.LPWSTR, ctypes.c_int),
        ctypes.c_int,
    ),
    "UnhookWinEvent": ((wintypes.HANDLE,), wintypes.BOOL),
    "CallNextHookEx": (
        (wintypes.HHOOK, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM),
        wintypes.LPARAM,
    ),
    "UnhookWindowsHookEx": ((wintypes.HHOOK,), wintypes.BOOL),
    "PostThreadMessageW": (
        (wintypes.DWORD, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM),
        wintypes.BOOL,
    ),
    "GetMessageW": (
        (ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT),
        wintypes.BOOL,
    ),
    "TranslateMessage": ((ctypes.POINTER(wintypes.MSG),), wintypes.BOOL),
    "DispatchMessageW": ((ctypes.POINTER(wintypes.MSG),), wintypes.LPARAM),
    "SetProcessDpiAwarenessContext": ((wintypes.HANDLE,), wintypes.BOOL),
    "MessageBoxW": (
        (wintypes.HWND, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.UINT),
        ctypes.c_int,
    ),
    "GetWindowLongPtrW": ((wintypes.HWND, ctypes.c_int), ctypes.c_ssize_t),
    "SetWindowLongPtrW": (
        (wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t),
        ctypes.c_ssize_t,
    ),
    "SetWindowPos": (
        (
            wintypes.HWND,
            wintypes.HWND,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            wintypes.UINT,
        ),
        wintypes.BOOL,
    ),
    "GetWindowRect": (
        (wintypes.HWND, ctypes.POINTER(wintypes.RECT)),
        wintypes.BOOL,
    ),
}

if LOW_LEVEL_KEYBOARD_PROC is not None:
    _USER32_SIGNATURES["SetWindowsHookExW"] = (
        (
            ctypes.c_int,
            LOW_LEVEL_KEYBOARD_PROC,
            wintypes.HINSTANCE,
            wintypes.DWORD,
        ),
        wintypes.HHOOK,
    )
if WIN_EVENT_PROC is not None:
    _USER32_SIGNATURES["SetWinEventHook"] = (
        (
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.HMODULE,
            WIN_EVENT_PROC,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.DWORD,
        ),
        wintypes.HANDLE,
    )

_KERNEL32_SIGNATURES: dict[str, tuple[tuple[Any, ...], Any]] = {
    "CreateMutexW": (
        (wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR),
        wintypes.HANDLE,
    ),
    "CloseHandle": ((wintypes.HANDLE,), wintypes.BOOL),
    "GetCurrentThreadId": ((), wintypes.DWORD),
    "GetModuleHandleW": ((wintypes.LPCWSTR,), wintypes.HMODULE),
    "GlobalAlloc": ((wintypes.UINT, ctypes.c_size_t), wintypes.HGLOBAL),
    "GlobalLock": ((wintypes.HGLOBAL,), wintypes.LPVOID),
    "GlobalUnlock": ((wintypes.HGLOBAL,), wintypes.BOOL),
    "GlobalFree": ((wintypes.HGLOBAL,), wintypes.HGLOBAL),
    "OpenProcess": (
        (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD),
        wintypes.HANDLE,
    ),
    "QueryFullProcessImageNameW": (
        (
            wintypes.HANDLE,
            wintypes.DWORD,
            wintypes.LPWSTR,
            ctypes.POINTER(wintypes.DWORD),
        ),
        wintypes.BOOL,
    ),
}

_DEFAULT_WINDLL = getattr(ctypes, "WinDLL", None)
_DLL_CACHE: dict[str, Any] = {}


def _configure_dll(
    dll: Any,
    signatures: dict[str, tuple[tuple[Any, ...], Any]],
    *,
    strict: bool,
) -> Any:
    for name, (argtypes, restype) in signatures.items():
        if strict:
            func = getattr(dll, name)
        else:
            func = getattr(dll, name, None)
            if func is None:
                continue
        func.argtypes = argtypes
        func.restype = restype
    return dll


def _load_dll(
    name: str, signatures: dict[str, tuple[tuple[Any, ...], Any]]
) -> Any:
    factory = getattr(ctypes, "WinDLL", None)
    if factory is None:
        raise RuntimeError("WinDLL is only available on Windows")
    if factory is _DEFAULT_WINDLL:
        cached = _DLL_CACHE.get(name)
        if cached is None:
            cached = _configure_dll(
                factory(name, use_last_error=True), signatures, strict=True
            )
            _DLL_CACHE[name] = cached
        return cached
    return _configure_dll(
        factory(name, use_last_error=True), signatures, strict=False
    )


def user32() -> Any:
    return _load_dll("user32", _USER32_SIGNATURES)


def kernel32() -> Any:
    return _load_dll("kernel32", _KERNEL32_SIGNATURES)
