"""Windows desktop I/O. The control interface stays in the terminal."""

import ctypes as C
from ctypes import wintypes as W
import subprocess
import threading
import time

from .fastpath import active_trace


user = C.WinDLL("user32", use_last_error=True)
gdi = C.WinDLL("gdi32", use_last_error=True)


def api(library, name, result, *args):
    func = getattr(library, name)
    func.restype = result
    func.argtypes = args
    return func


class MouseInput(C.Structure):
    _fields_ = [("dx", W.LONG), ("dy", W.LONG), ("data", W.DWORD),
                ("flags", W.DWORD), ("time", W.DWORD), ("extra", C.c_size_t)]


class KeyInput(C.Structure):
    _fields_ = [("key", W.WORD), ("scan", W.WORD), ("flags", W.DWORD),
                ("time", W.DWORD), ("extra", C.c_size_t)]


class InputData(C.Union):
    _fields_ = [("mouse", MouseInput), ("keyboard", KeyInput)]


class Input(C.Structure):
    _fields_ = [("kind", W.DWORD), ("data", InputData)]


class BitmapInfo(C.Structure):
    _fields_ = [("size", W.DWORD), ("width", W.LONG), ("height", W.LONG),
                ("planes", W.WORD), ("depth", W.WORD), ("compression", W.DWORD),
                ("image_size", W.DWORD), ("x_pixels", W.LONG), ("y_pixels", W.LONG),
                ("colors_used", W.DWORD), ("colors_important", W.DWORD)]


class IconInfo(C.Structure):
    _fields_ = [("is_icon", W.BOOL), ("x_hotspot", W.DWORD), ("y_hotspot", W.DWORD),
                ("mask", W.HBITMAP), ("color", W.HBITMAP)]


SendInput = api(user, "SendInput", W.UINT, W.UINT, C.POINTER(Input), C.c_int)
GetCursorPos = api(user, "GetCursorPos", W.BOOL, C.POINTER(W.POINT))
SetCursorPos = api(user, "SetCursorPos", W.BOOL, C.c_int, C.c_int)
GetForegroundWindow = api(user, "GetForegroundWindow", W.HWND)
GetWindowThreadProcessId = api(user, "GetWindowThreadProcessId", W.DWORD, W.HWND, C.POINTER(W.DWORD))
GetKeyboardLayout = api(user, "GetKeyboardLayout", W.HANDLE, W.DWORD)
VkKeyScan = api(user, "VkKeyScanExW", W.SHORT, W.WCHAR, W.HANDLE)
MapVirtualKey = api(user, "MapVirtualKeyExW", W.UINT, W.UINT, W.UINT, W.HANDLE)
GetSystemMetrics = api(user, "GetSystemMetrics", C.c_int, C.c_int)
GetClipboardSequenceNumber = api(user, "GetClipboardSequenceNumber", W.DWORD)
GetAsyncKeyState = api(user, "GetAsyncKeyState", W.SHORT, C.c_int)
GetKeyState = api(user, "GetKeyState", W.SHORT, C.c_int)
RegisterHotKey = api(user, "RegisterHotKey", W.BOOL, W.HWND, C.c_int, W.UINT, W.UINT)
UnregisterHotKey = api(user, "UnregisterHotKey", W.BOOL, W.HWND, C.c_int)
PeekMessage = api(user, "PeekMessageW", W.BOOL, C.POINTER(W.MSG), W.HWND, W.UINT, W.UINT, W.UINT)
SystemParametersInfo = api(user, "SystemParametersInfoW", W.BOOL, W.UINT, W.UINT, W.LPVOID, W.UINT)
SetSystemCursor = api(user, "SetSystemCursor", W.BOOL, W.HANDLE, W.DWORD)
CreateIconIndirect = api(user, "CreateIconIndirect", W.HANDLE, C.POINTER(IconInfo))
DestroyCursor = api(user, "DestroyCursor", W.BOOL, W.HANDLE)
CreateDIBSection = api(gdi, "CreateDIBSection", W.HBITMAP, W.HDC, C.POINTER(BitmapInfo),
                       W.UINT, C.POINTER(W.LPVOID), W.HANDLE, W.DWORD)
CreateBitmap = api(gdi, "CreateBitmap", W.HBITMAP, C.c_int, C.c_int, W.UINT, W.UINT, W.LPVOID)
DeleteObject = api(gdi, "DeleteObject", W.BOOL, W.HANDLE)


def inputs(items):
    batch = (Input * len(items))(*items)
    trace = active_trace.get()
    if trace is None:
        return SendInput(len(items), batch, C.sizeof(Input))
    start = time.perf_counter_ns()
    sent = SendInput(len(items), batch, C.sizeof(Input))
    trace.native("sendinput", start, time.perf_counter_ns(), len(items), sent)
    return sent


def set_cursor(x, y):
    trace = active_trace.get()
    if trace is None:
        return SetCursorPos(x, y)
    start = time.perf_counter_ns()
    sent = SetCursorPos(x, y)
    trace.native("setcursorpos", start, time.perf_counter_ns(), 1, int(bool(sent)))
    return sent


HOTKEYS = {
    1: (0x4001, "S", "pause"),
    2: (0x4003, "K", "keyboard"),
    3: (0x4003, "G", "game"),
    4: (0x4003, "V", "calibrate"),
    5: (0x4003, "R", "learn-scroll"),
}
MODIFIERS = (0x10, 0x11, 0x12, 0x5B, 0x5C)
EXTENDED_MODIFIERS = {0x5B, 0x5C, 0xA3, 0xA5}
MOVEMENT_SCANS = {ord("W"): 0x11, ord("A"): 0x1E, ord("S"): 0x1F, ord("D"): 0x20}


def key_event(vk=0, flags=0, scan=0):
    return Input(1, InputData(keyboard=KeyInput(key=vk, scan=scan, flags=flags)))


def unicode_events(text):
    data = text.encode("utf-16-le")
    return [key_event(scan=int.from_bytes(data[i:i+2], "little"), flags=flag)
            for i in range(0, len(data), 2) for flag in (4, 6)]


def keyboard_layout(window):
    return GetKeyboardLayout(GetWindowThreadProcessId(window, None) if window else 0)


class KeySpeech:
    def __init__(self):
        self.worker = None

    def say(self, label):
        try:
            if self.worker is None or self.worker.poll() is not None:
                # Windows text-to-speech is local. The label is input data to the script.
                script = ("Add-Type -AssemblyName System.Speech; "
                          "$voice = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                          "$german = $voice.GetInstalledVoices() | Where-Object { "
                          "$_.Enabled -and $_.VoiceInfo.Culture.TwoLetterISOLanguageName -eq 'de' "
                          "} | Select-Object -First 1; "
                          "if ($german) { $voice.SelectVoice($german.VoiceInfo.Name) }; "
                          "$voice.Rate = 2; "
                          "[Console]::InputEncoding = [Text.Encoding]::UTF8; "
                          "while ($null -ne ($line = [Console]::ReadLine())) { "
                          "$voice.SpeakAsyncCancelAll(); $null = $voice.SpeakAsync($line) }")
                self.worker = subprocess.Popen(
                    ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
                    creationflags=subprocess.CREATE_NO_WINDOW, stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, encoding="utf-8")
            self.worker.stdin.write(label + "\n")
            self.worker.stdin.flush()
        except OSError:
            self.close()

    def close(self):
        if self.worker is None:
            return
        worker, self.worker = self.worker, None
        try:
            worker.stdin.close()
        except OSError:
            pass
        if worker.poll() is None:
            worker.terminate()


def pointer_handle(size):
    outline = [(0.10, 0.075), (0.83, 0.59), (0.56, 0.62),
               (0.70, 0.85), (0.54, 0.94), (0.39, 0.69), (0.17, 0.85)]
    inner = [(0.185, 0.205), (0.64, 0.54), (0.425, 0.56),
             (0.60, 0.82), (0.57, 0.84), (0.405, 0.56), (0.237, 0.705)]

    def contains(x, y, polygon):
        crossings = 0
        for (x1, y1), (x2, y2) in zip(polygon, polygon[1:] + polygon[:1]):
            if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
                crossings += 1
        return crossings % 2

    target = W.LPVOID()
    bmp = CreateDIBSection(None, C.byref(BitmapInfo(C.sizeof(BitmapInfo), size, -size, 1, 32)),
                           0, C.byref(target), None, 0)
    if not bmp:
        raise C.WinError(C.get_last_error())
    mask = None
    try:
        pixels = (C.c_uint32 * (size * size)).from_address(target.value)
        for iy in range(size):
            for ix in range(size):
                x, y = (ix + 0.5) / size, (iy + 0.5) / size
                if contains(x, y, inner):
                    pixels[iy * size + ix] = 0xFF142035
                elif contains(x, y, outline):
                    pixels[iy * size + ix] = 0xFF58B8FF
        mask_bytes = ((size + 15) // 16 * 2) * size
        transparent_mask = (C.c_ubyte * mask_bytes)()
        mask = CreateBitmap(size, size, 1, 1, transparent_mask)
        if not mask:
            raise C.WinError(C.get_last_error())
        handle = CreateIconIndirect(C.byref(IconInfo(False, round(size * .10),
                                                     round(size * .075), mask, bmp)))
        if not handle:
            raise C.WinError(C.get_last_error())
        return handle
    finally:
        if mask:
            DeleteObject(mask)
        DeleteObject(bmp)


_edit_class = api(user,"GetClassNameW",C.c_int,W.HWND,W.LPWSTR,C.c_int)
_edit_range = api(user,"SendMessageTimeoutW",W.LPARAM,W.HWND,W.UINT,W.WPARAM,W.LPARAM,
                  W.UINT,W.UINT,C.POINTER(C.c_size_t))

def native_edit_selected(control):
    # Read only the selection offsets. Use the actual HWND class rather than a UIA alias.
    try:
        if control.ControlTypeName!='EditControl' or control.IsPassword or not control.IsEnabled:
            return False
        hwnd=control.NativeWindowHandle
        name=C.create_unicode_buffer(64)
        if not hwnd or not _edit_class(hwnd,name,len(name)):return False
        if name.value.lower() not in ('edit','richedit','richedit20w','richedit20a','richedit50w','richeditd2dpt'):
            return False
        result=C.c_size_t()
        # EM_GETSEL, SMTO_ABORTIFHUNG. Fail closed if selection offsets exceed 16 bits.
        if not _edit_range(hwnd,0x00B0,0,0,2,35,C.byref(result)):return False
        packed=result.value & 0xffffffff
        return packed!=0xffffffff and (packed & 0xffff)!=(packed >> 16)
    except Exception:
        return False


class FocusMonitor:
    def __init__(self, *, writing, clipboard, dictation=False):
        try:
            import uiautomation
        except ImportError as exc:
            raise RuntimeError("Die UI-Erkennung benötigt die Pakete aus requirements.txt.") from exc
        self.ui = uiautomation
        self.writing = writing
        self.clipboard = clipboard
        self.dictation = dictation
        self.focus = None
        self.clipboard_focus = None
        self.editor = None
        self.empty = None
        self.done = threading.Event()
        self.thread = threading.Thread(target=self.poll, daemon=True)
        self.thread.start()

    def poll(self):
        with self.ui.UIAutomationInitializerInThread():
            while not self.done.is_set():
                try:
                    foreground = GetForegroundWindow()
                    focused = self.ui.GetFocusedControl()
                    valid = bool(foreground and focused is not None and not focused.IsPassword and focused.IsEnabled)
                    target = self.target(foreground, focused) if valid and (self.writing or self.dictation or self.clipboard) else None
                    self.focus = target
                    stamp = time.monotonic()
                    self.empty = (target, stamp) if self.dictation and target and self.is_empty(focused) else None
                    if valid and self.clipboard:
                        try:
                            selected = self.has_selection(focused)
                        except Exception:
                            selected = False
                        self.clipboard_focus = (foreground, stamp, selected)
                        self.editor = ((foreground, tuple(focused.GetRuntimeId())), stamp, selected)
                    else:
                        self.clipboard_focus = None
                        self.editor = None
                except Exception:
                    self.focus = None
                    self.clipboard_focus = None
                    self.empty = self.editor = None
                self.done.wait(0.09)

    def target(self, foreground, focused, *, allow_selection=False):
        if focused.ControlTypeName not in ("EditControl", "DocumentControl"):
            return None
        try:
            editable = not focused.GetValuePattern().IsReadOnly
        except Exception:
            try:
                # UIA_IsReadOnlyAttributeId on an editable document's text range.
                editable = focused.GetTextPattern().DocumentRange.GetAttributeValue(40015) is False
            except Exception:
                return None
        if not editable or foreground != GetForegroundWindow():
            return None
        if not allow_selection and self.has_text_selection(focused):
            return None
        return foreground, tuple(focused.GetRuntimeId())

    def has_text_selection(self, control):
        if native_edit_selected(control):return True
        try:
            # Browser text and generic panes can implement TextPattern even
            # when the wrapper only exposes GetPattern on that control class.
            try:
                text = control.GetTextPattern()
            except Exception:
                text = None
            if not text:
                text = control.GetPattern(self.ui.PatternId.TextPattern)
            endpoints = self.ui.TextPatternRangeEndpoint
            # The bundled UIA wrapper passes a Python TextRange to COM instead
            # of its IUIAutomationTextRange pointer. Compare the native ranges.
            if text:
                for span in text.GetSelection():
                    native=getattr(span,"textRange",span)
                    try:
                        if native.CompareEndpoints(endpoints.Start,native,endpoints.End)!=0:
                            return True
                    except Exception:
                        # Some providers return a range but cannot compare endpoints.
                        # Probe for a non-empty range without logging selected text.
                        if span.GetText(1):
                            return True
            return False
        except Exception:
            return False

    def is_empty(self, focused):
        try:
            return focused.GetValuePattern().Value == ""
        except Exception:
            try:
                return focused.GetTextPattern().DocumentRange.GetText(3) in ("", "\r", "\n", "\r\n")
            except Exception:
                return False

    def has_selection(self, focused):
        patterns = self.ui.PatternId
        if focused.ControlTypeName in ('TabControl','TabItemControl'):return False
        try:
            item = focused.GetPattern(patterns.SelectionItemPattern)
            if item and item.IsSelected:
                return True
        except Exception:
            pass
        control = focused
        for depth in range(7):
            if (control is None or control.IsPassword or not control.IsEnabled
                    or control.ControlTypeName in ('TabControl','TabItemControl')):
                return False
            if self.has_text_selection(control):
                return True
            if depth<3:
                try:
                    selection = control.GetPattern(patterns.SelectionPattern)
                    if selection and selection.GetSelection():
                        return True
                except Exception:
                    pass
            # Don't borrow text from another edit field, or a tab's selected item.
            if control.ControlTypeName in ('EditControl','DocumentControl','WindowControl'):
                break
            control = control.GetParentControl()
        return False

    def clipboard_target(self, *, selection=False):
        focus = self.clipboard_focus
        if focus is None:
            return None
        foreground, observed, selected = focus
        if foreground != GetForegroundWindow() or time.monotonic() - observed > .28:
            return None
        return foreground if selected or not selection else None

    def current(self):
        focus = self.focus
        return focus if focus and focus[0] == GetForegroundWindow() else None

    def current_edit(self, *, selection=False):
        if self.editor is None:
            return None
        target, stamp, selected = self.editor
        return (target if target[0] == GetForegroundWindow() and time.monotonic() - stamp <= .28
                and (selected or not selection) else None)

    def current_empty(self):
        if self.empty is None:
            return None
        target, stamp = self.empty
        return target if target[0] == GetForegroundWindow() and time.monotonic() - stamp <= .28 else None

    def confirm(self, expected, *, selection=False, editable=False, empty=False, selected_text=False):
        try:
            with self.ui.UIAutomationInitializerInThread():
                window = GetForegroundWindow()
                focused = self.ui.GetFocusedControl()
                if (not focused or focused.IsPassword or not focused.IsEnabled or
                        expected != (window, tuple(focused.GetRuntimeId()))):
                    return False
                if selection and not self.has_selection(focused):
                    return False
                if selected_text and (self.target(window,focused,allow_selection=True)!=expected
                                      or not self.has_text_selection(focused)):
                    return False
                if (editable or empty) and self.target(window, focused) != expected:
                    return False
                if empty and not self.is_empty(focused):
                    return False
                return window == GetForegroundWindow()
        except Exception:
            return False

    def close(self):
        self.done.set()
        self.thread.join(0.25)


class Desktop:
    def __init__(self, *, writing, size=48, clipboard=False, dictation=False):
        self.monitor = (FocusMonitor(writing=writing, clipboard=clipboard, dictation=dictation)
                        if writing or clipboard or dictation else None)
        self.edit_click = None
        self.size = size
        self.hotkeys = set()
        self.changed_cursor = False
        self.relative_mouse = False
        self.aim_suppressed = False
        self.game_keys = {}

    def __enter__(self):
        # Set up the message queue before registering the thread hotkey.
        msg = W.MSG()
        PeekMessage(C.byref(msg), None, 0, 0, 0)
        for identifier, (flags, letter, _action) in HOTKEYS.items():
            if RegisterHotKey(None, identifier, flags, ord(letter)):
                self.hotkeys.add(identifier)
            else:
                key = "Alt+S" if identifier == 1 else f"Strg+Alt+{letter}"
                print(f"{key} ist hier bereits belegt.", flush=True)
        return self

    def cursor(self, active):
        if active and not self.changed_cursor:
            cursor = pointer_handle(self.size)
            if not SetSystemCursor(cursor, 32512):
                DestroyCursor(cursor)
                raise C.WinError(C.get_last_error())
            self.changed_cursor = True
        elif not active and self.changed_cursor:
            if SystemParametersInfo(0x0057, 0, None, 0):
                self.changed_cursor = False

    def hotkey(self):
        msg = W.MSG()
        if PeekMessage(C.byref(msg), None, 0x0312, 0x0312, 1):
            hotkey = HOTKEYS.get(msg.wParam)
            return hotkey[2] if hotkey else None
        return None

    def foreground(self):
        return GetForegroundWindow()

    def focus(self):
        return self.monitor.current() if self.monitor is not None else None

    def empty_focus(self):
        return self.monitor.current_empty() if self.monitor else None

    def edit_target(self, *, selection=False):
        return self.monitor.current_edit(selection=selection) if self.monitor else None

    def default_gain(self):
        return max(16.0, min(40.0, GetSystemMetrics(0) / 90.0))

    def move(self, dx, dy):
        if self.aim_suppressed:
            return
        if self.relative_mouse:
            inputs([Input(0, InputData(mouse=MouseInput(dx=dx, dy=dy, flags=0x2001)))])
            return
        pos = W.POINT()
        if GetCursorPos(C.byref(pos)):
            set_cursor(pos.x + dx, pos.y + dy)

    def button(self, side, down):
        flags = {"left": (0x02, 0x04), "right": (0x08, 0x10)}
        inputs([Input(0, InputData(mouse=MouseInput(flags=flags[side][not down])))])

    def click(self, side):
        handler = getattr(self, "edit_click", None)
        if handler and handler(side, time.monotonic()):
            return
        flags = (0x02, 0x04) if side == "left" else (0x08, 0x10)
        events = [Input(0, InputData(mouse=MouseInput(flags=flag))) for flag in flags]
        count = inputs(events)
        if count == 1:
            count += inputs(events[1:])
        if count != len(events):
            button = "Rechtsklick" if side == "right" else "Linksklick"
            print(f"Windows hat den {button} nicht vollständig angenommen.", flush=True)
        elif side == "right":
            print("Rechtsklick an Windows gesendet.", flush=True)

    def scroll(self, steps):
        if inputs([Input(0, InputData(mouse=MouseInput(data=(120 * steps) & 0xFFFFFFFF, flags=0x0800)))]) != 1:
            print("Windows hat das Scrollereignis nicht angenommen.", flush=True)

    def enter(self):
        events = [Input(1, InputData(keyboard=KeyInput(key=0x0D, flags=flag))) for flag in (0, 2)]
        if inputs(events) == 1:
            inputs(events[1:])

    def key(self, vk, modifiers=(), text=None, extended=False):
        if any(GetAsyncKeyState(modifier) & 0x8000 for modifier in MODIFIERS):
            return False
        target = self.foreground()
        if not target:
            return False
        if text is not None:
            caps_lock = text.isalpha() and bool(GetKeyState(0x14) & 1)
            code = VkKeyScan(text, keyboard_layout(target)) if len(text) == 1 and not caps_lock else -1
            if code < 0 or code >> 8 & ~7:
                events = unicode_events(text)
                return self.foreground() == target and inputs(events) == len(events)
            vk, state = code & 0xFF, code >> 8
            modifiers = tuple(key for i, key in enumerate(MODIFIERS[:3]) if state & (1 << i))
        if not vk:
            return False
        codes = modifiers + (vk,)
        flags = tuple(1 if key in EXTENDED_MODIFIERS else 0 for key in modifiers) + (int(extended),)
        downs = [key_event(key, flag) for key, flag in zip(codes, flags)]
        ups = [key_event(key, flag | 2) for key, flag in reversed(tuple(zip(codes, flags)))]
        if self.foreground() != target:
            return False
        count = inputs(downs + ups)
        if 0 < count < 2 * len(codes):
            inputs(ups[max(0, count - len(codes), len(codes) - count):])
        return count == len(downs) + len(ups)

    def game_key(self, vk, down):
        if down:
            if vk in self.game_keys:
                return True
            if GetAsyncKeyState(vk) & 0x8000:
                return False
            mapped = MOVEMENT_SCANS.get(vk) or MapVirtualKey(vk, 4, keyboard_layout(self.foreground()))
            scan = mapped & 0xFF if mapped >> 8 in (0, 0xE0) else 0
            flags = (8 | int(mapped >> 8 == 0xE0)) if scan else 0
        else:
            previous = self.game_keys.get(vk)
            if previous is None:
                return True
            scan, flags = previous
        event = key_event(0 if scan else vk, flags | (0 if down else 2), scan)
        if inputs([event]) != 1:
            return False
        if down:
            self.game_keys[vk] = (scan, flags)
        else:
            del self.game_keys[vk]
        return True

    def hand_command(self, command):
        shortcut = {
            "undo": (ord("Z"), (0x11,)), "app-next": (0x09, (0x12,)),
            "window-next": (0x1B, (0x12,)), "window-close": (0x73, (0x12,)),
            "desktop": (ord("D"), (0x5B,)), "fullscreen": (0x7A, ()),
            "screenshot": (0x2C, (0x5B,)), "volume-up": (0xAF, ()), "volume-down": (0xAE, ()),
        }
        if command in shortcut:
            key, modifiers = shortcut[command]
            return self.key(key, modifiers, extended=command in ("screenshot", "volume-up", "volume-down"))
        if command == "cut":
            return self.cut_selected() is not None
        if command == "select":
            self.click("left")
            return True
        if command in ("zoom-in", "zoom-out"):
            if any(GetAsyncKeyState(modifier) & 0x8000 for modifier in MODIFIERS):
                return False
            delta = 120 if command == "zoom-in" else -120
            count = inputs([key_event(0x11, 0), Input(0, InputData(
                mouse=MouseInput(data=delta & 0xFFFFFFFF, flags=0x0800))), key_event(0x11, 2)])
            if 0 < count < 3:
                inputs([key_event(0x11, 2)])
            return count == 3
        raise ValueError(f"Unknown hand command: {command}")

    def clipboard_shortcut(self, key):
        if any(GetAsyncKeyState(modifier) & 0x8000 for modifier in (0x10, 0x11, 0x12, 0x5B, 0x5C)):
            return False
        sequence = [(0x11, 0), (ord(key), 0), (ord(key), 2), (0x11, 2)]
        return inputs([Input(1, InputData(keyboard=KeyInput(key=code, flags=flags)))
                       for code, flags in sequence]) == len(sequence)

    def copy_selected(self, *, expected=None):
        return self.clipboard_selection("C",expected=expected)

    def cut_selected(self):
        return self.clipboard_selection("X")

    def cut_confirmed_text(self,expected):
        return bool(self.monitor and self.monitor.confirm(expected,selected_text=True)
                    and self.clipboard_shortcut("X"))

    def edit_shortcut(self, action, key, target):
        return bool(self.monitor and self.monitor.confirm(target, selection=action in ("copy", "cut"))
                    and self.clipboard_shortcut(key))

    def native_context_menu(self, target):
        return bool(self.monitor and self.monitor.confirm(target) and self.key(0x79, (0x10,)))

    def clipboard_selection(self, key, *, expected=None):
        target = self.edit_target(selection=True)
        if expected is not None and target!=expected:return None
        if target is None or not self.monitor.confirm(target, selection=True):
            return None
        previous = GetClipboardSequenceNumber()
        if target[0] == GetForegroundWindow() and self.clipboard_shortcut(key):
            return target[0], previous
        return None

    def copy_result(self, ticket):
        foreground, previous = ticket
        current = GetClipboardSequenceNumber()
        return current if current and current != previous and foreground == GetForegroundWindow() else None

    def paste_clipboard(self, sequence, *, expected=None):
        focus = self.focus()
        if expected is not None and focus!=expected:return False
        return bool(focus and self.monitor.confirm(focus, editable=True)
                    and GetClipboardSequenceNumber() == sequence and self.clipboard_shortcut("V"))

    def clipboard_changed(self,sequence):
        return GetClipboardSequenceNumber()!=sequence

    def begin_dictation(self, focus):
        return bool(self.monitor and self.monitor.confirm(focus, empty=True))

    def write_dictation(self, text, focus):
        if not self.begin_dictation(focus):
            return False
        events = unicode_events(text)
        return inputs(events) == len(events)

    def word(self, text, focus):
        if focus != self.focus():
            return
        inputs(unicode_events(text))

    def __exit__(self, *exc):
        for vk in tuple(self.game_keys):
            self.game_key(vk, False)
        self.cursor(False)
        for identifier in self.hotkeys:
            UnregisterHotKey(None, identifier)
        self.hotkeys.clear()
        if self.monitor is not None:
            self.monitor.close()
