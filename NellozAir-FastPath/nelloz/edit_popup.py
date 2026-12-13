"""A small Win32 tool window that leaves the source selection focused."""
import ctypes as C
from ctypes import wintypes as W

from .windows import api


user = C.WinDLL("user32", use_last_error=True)
kernel = C.WinDLL("kernel32", use_last_error=True)
gdi = C.WinDLL("gdi32", use_last_error=True)
WndProc = C.WINFUNCTYPE(C.c_ssize_t, W.HWND, W.UINT, W.WPARAM, W.LPARAM)


class WindowClass(C.Structure):
    _fields_ = [
        ("style", W.UINT), ("proc", WndProc), ("class_extra", C.c_int), ("window_extra", C.c_int),
        ("instance", W.HINSTANCE), ("icon", W.HICON), ("cursor", W.HANDLE), ("background", W.HBRUSH),
        ("menu", W.LPCWSTR), ("name", W.LPCWSTR),
    ]


class MonitorInfo(C.Structure):
    _fields_ = [("size", W.DWORD), ("monitor", W.RECT), ("work", W.RECT), ("flags", W.DWORD)]


RegisterClass = api(user, "RegisterClassW", W.ATOM, C.POINTER(WindowClass))
UnregisterClass = api(user, "UnregisterClassW", W.BOOL, W.LPCWSTR, W.HINSTANCE)
DefWindowProc = api(user, "DefWindowProcW", C.c_ssize_t, W.HWND, W.UINT, W.WPARAM, W.LPARAM)
CreateWindow = api(user, "CreateWindowExW", W.HWND, W.DWORD, W.LPCWSTR, W.LPCWSTR, W.DWORD,
                   C.c_int, C.c_int, C.c_int, C.c_int, W.HWND, W.HMENU, W.HINSTANCE, W.LPVOID)
DestroyWindow = api(user, "DestroyWindow", W.BOOL, W.HWND)
ShowWindow = api(user, "ShowWindow", W.BOOL, W.HWND, C.c_int)
SetWindowPos = api(user, "SetWindowPos", W.BOOL, W.HWND, W.HWND, C.c_int, C.c_int, C.c_int, C.c_int, W.UINT)
GetCursorPos = api(user, "GetCursorPos", W.BOOL, C.POINTER(W.POINT))
GetModuleHandle = api(kernel, "GetModuleHandleW", W.HMODULE, W.LPCWSTR)
GetStockObject = api(gdi, "GetStockObject", W.HANDLE, C.c_int)
SendMessage = api(user, "SendMessageW", C.c_ssize_t, W.HWND, W.UINT, W.WPARAM, W.LPARAM)
SetWindowText = api(user, "SetWindowTextW", W.BOOL, W.HWND, W.LPCWSTR)
LoadCursor = api(user, "LoadCursorW", W.HANDLE, W.HINSTANCE, C.c_void_p)
MonitorFromPoint = api(user, "MonitorFromPoint", W.HANDLE, W.POINT, W.DWORD)
GetMonitorInfo = api(user, "GetMonitorInfoW", W.BOOL, W.HANDLE, C.POINTER(MonitorInfo))
PeekMessage = api(user, "PeekMessageW", W.BOOL, C.POINTER(W.MSG), W.HWND, W.UINT, W.UINT, W.UINT)
DispatchMessage = api(user, "DispatchMessageW", C.c_ssize_t, C.POINTER(W.MSG))

WIDTH = 326
ROW = 30


class EditPopup:
    def __init__(self):
        self.hwnd = self.status = None
        self.visible = False
        self.next_update = 0.
        self.pending = None
        self.name = f"NellozFastPathEdit{id(self):x}"
        self.instance = GetModuleHandle(None)
        self.proc = WndProc(self.message)
        self.registered = False

    def message(self, hwnd, message, wparam, lparam):
        if message == 0x0021:  # WM_MOUSEACTIVATE
            return 3  # MA_NOACTIVATE
        if message == 0x0111 and self.visible and lparam and wparam >> 16 == 0:  # BN_CLICKED
            index = (wparam & 0xFFFF) - 100
            if 0 <= index < len(self.commands):
                self.pending = self.commands[index][0]
                return 0
        return DefWindowProc(hwnd, message, wparam, lparam)

    def child(self, kind, text, identifier, x, y, width, height):
        hwnd = CreateWindow(0, kind, text, 0x50000000, x, y, width, height, self.hwnd,
                            W.HMENU(identifier), self.instance, None)
        if not hwnd:
            raise C.WinError(C.get_last_error())
        SendMessage(hwnd, 0x0030, GetStockObject(17), 1)  # WM_SETFONT, DEFAULT_GUI_FONT
        return hwnd

    def show(self, commands, select):
        self.select = select
        self.commands = commands
        height = ROW * len(commands) + 35
        if self.hwnd is None:
            window = WindowClass(0, self.proc, 0, 0, self.instance, None,
                                 LoadCursor(None, 32512), W.HBRUSH(6), None, self.name)
            if not RegisterClass(C.byref(window)):
                raise C.WinError(C.get_last_error())
            self.registered = True
            self.hwnd = CreateWindow(0x08000088, self.name, "Nelloz", 0x80800000, 0, 0, WIDTH, height,
                                     None, None, self.instance, None)
            if not self.hwnd:
                raise C.WinError(C.get_last_error())
            for index, (_, title, sequence, _) in enumerate(commands):
                top = 7 + index * ROW
                self.child("BUTTON", title, 100 + index, 7, top, 244, 26)
                self.child("STATIC", " ".join(sequence), 0, 259, top + 5, 60, 19)
            self.status = self.child("STATIC", "", 0, 9, 10 + ROW * len(commands), WIDTH - 20, 20)
        self.hint("")
        point = W.POINT()
        GetCursorPos(C.byref(point))
        area = MonitorInfo()
        area.size = C.sizeof(MonitorInfo)
        x, y = point.x + 12, point.y + 10
        if GetMonitorInfo(MonitorFromPoint(point, 2), C.byref(area)):
            x = max(area.work.left, min(x, area.work.right - WIDTH))
            y = max(area.work.top, min(y, area.work.bottom - height))
        if not SetWindowPos(self.hwnd, W.HWND(-1), x, y, WIDTH, height, 0x0050):  # NOACTIVATE | SHOWWINDOW
            raise C.WinError(C.get_last_error())
        self.visible = True

    def hint(self, prefix):
        SetWindowText(self.status, "Geste  " + " ".join(prefix) if prefix else
                      "R Rechtsklick  ·  L Linksklick  ·  M Mittelfinger")

    def tick(self, now):
        if not self.visible or now < self.next_update:
            return
        self.next_update = now + .025
        message = W.MSG()
        while PeekMessage(C.byref(message), self.hwnd, 0, 0, 1):
            DispatchMessage(C.byref(message))
        if self.pending is not None:
            action, self.pending = self.pending, None
            self.select(action)

    def close(self):
        if self.visible:
            self.visible = False
            self.pending = None
            ShowWindow(self.hwnd, 0)

    def destroy(self):
        self.close()
        if self.hwnd is not None:
            DestroyWindow(self.hwnd)
            self.hwnd = None
        if self.registered:
            UnregisterClass(self.name, self.instance)
            self.registered = False
