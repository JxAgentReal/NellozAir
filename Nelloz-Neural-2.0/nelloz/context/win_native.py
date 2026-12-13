import ctypes as C
from ctypes import wintypes as W

from .windows_context import GuiThreadInfo


user = C.WinDLL("user32", use_last_error=True)
kernel = C.WinDLL("kernel32", use_last_error=True)


def bind(dll, name, result, *args):
    fn = getattr(dll, name)
    fn.restype = result
    fn.argtypes = args
    return fn


EventCallback = C.WINFUNCTYPE(None, W.HANDLE, W.DWORD, W.HWND, W.LONG, W.LONG, W.DWORD, W.DWORD)
SetWinEventHook = bind(user, "SetWinEventHook", W.HANDLE, W.DWORD, W.DWORD, W.HMODULE,
                       EventCallback, W.DWORD, W.DWORD, W.DWORD)
UnhookWinEvent = bind(user, "UnhookWinEvent", W.BOOL, W.HANDLE)
GetForegroundWindow = bind(user, "GetForegroundWindow", W.HWND)
GetWindowThreadProcessId = bind(user, "GetWindowThreadProcessId", W.DWORD, W.HWND, C.POINTER(W.DWORD))
GetGUIThreadInfo = bind(user, "GetGUIThreadInfo", W.BOOL, W.DWORD, C.POINTER(GuiThreadInfo))
GetCursorPos = bind(user, "GetCursorPos", W.BOOL, C.POINTER(W.POINT))
GetWindowRect = bind(user, "GetWindowRect", W.BOOL, W.HWND, C.POINTER(W.RECT))
GetClassNameW = bind(user, "GetClassNameW", C.c_int, W.HWND, W.LPWSTR, C.c_int)
PeekMessageW = bind(user, "PeekMessageW", W.BOOL, C.POINTER(W.MSG), W.HWND, W.UINT, W.UINT, W.UINT)
GetMessageW = bind(user, "GetMessageW", C.c_int, C.POINTER(W.MSG), W.HWND, W.UINT, W.UINT)
PostThreadMessageW = bind(user, "PostThreadMessageW", W.BOOL, W.DWORD, W.UINT, W.WPARAM, W.LPARAM)
DispatchMessageW = bind(user, "DispatchMessageW", W.LPARAM, C.POINTER(W.MSG))
GetCurrentThreadId = bind(kernel, "GetCurrentThreadId", W.DWORD)
