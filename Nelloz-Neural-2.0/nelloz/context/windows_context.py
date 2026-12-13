"""Event-driven Win32 invalidation with UI Automation on a dedicated COM thread."""
import asyncio
import ctypes as C
from ctypes import wintypes as W
import hashlib
import os
from pathlib import Path
from queue import Empty, Full, Queue
import threading
import time

from .actions import REGISTRY, fixed_key, same_target, supports
from .datasets import role_for
from .schema import Action, Context, Snapshot, bounded, category_for


WAKE = 0x8001
INVALIDATE = 0x8002
HOOK_EVENTS = (0x0003, 0x0004, 0x0005, 0x0006, 0x0007, 0x8005, 0x8006, 0x8007, 0x8008, 0x8009)
SCROLL_ANCESTOR_LIMIT = 12


class GuiThreadInfo(C.Structure):
    _fields_ = [("size", W.DWORD), ("flags", W.DWORD), ("active", W.HWND), ("focus", W.HWND),
                ("capture", W.HWND), ("menu_owner", W.HWND), ("move_size", W.HWND),
                ("caret", W.HWND), ("caret_rect", W.RECT)]


def optionally(operation, default=None):
    try:
        return operation()
    except (OSError, ValueError, AttributeError, RuntimeError):
        return default


def runtime_id(control):
    return tuple(optionally(control.GetRuntimeId, ()) or ()) if control is not None else ()


class WindowsContext:
    def __init__(self, *, initialize=None, finalize=None):
        if os.name != "nt":
            raise RuntimeError("The live context inspector requires Windows")
        # Import Win32/UIA on the context worker only.
        self.started = threading.Event()
        self.stopped = threading.Event()
        self.queue = Queue(24)
        self.snapshot = Snapshot()
        self.error = None
        self.epoch = 0
        self.thread_id = 0
        self.initialize = initialize
        self.finalize = finalize
        self.pending_invalidation = False
        self.native = None
        self.thread = threading.Thread(target=self.loop, name="Nelloz-Context", daemon=True)
        self.thread.start()

    def submit(self, job):
        if self.stopped.is_set() or not self.thread_id or self.error:
            return False
        try:
            self.queue.put_nowait(job)
        except Full:
            return False
        return bool(self.native.PostThreadMessageW(self.thread_id, WAKE, 0, 0))

    def inspect(self, timeout=1.5):
        if not self.started.wait(timeout) or self.error:
            return self.snapshot
        finished = threading.Event()
        result = []

        def capture():
            try:
                self.snapshot = self.capture()[0]
                result.append(self.snapshot)
            finally:
                finished.set()

        if self.submit(capture):
            finished.wait(timeout)
        return result[0] if result else Snapshot()

    def loop(self):
        from . import win_native
        try:
            self.native = win_native
            import uiautomation as ui
            self.ui = ui
            with ui.UIAutomationInitializerInThread():
                self.messages()
        except Exception as error:
            self.error = type(error).__name__
        finally:
            self.started.set()

    def messages(self):
        n = self.native
        msg = W.MSG()
        n.PeekMessageW(C.byref(msg), None, 0, 0, 0)
        self.thread_id = n.GetCurrentThreadId()
        hooks = []

        @n.EventCallback
        def changed(_hook, _event, _window, _obj, _child, _thread, _when):
            self.epoch += 1
            if not self.pending_invalidation:
                self.pending_invalidation = True
                n.PostThreadMessageW(self.thread_id, INVALIDATE, 0, 0)

        try:
            for event in HOOK_EVENTS:
                hook = n.SetWinEventHook(event, event, None, changed, 0, 0, 0x0002)
                if hook:
                    hooks.append(hook)
            self.hooks_available = len(hooks) == len(HOOK_EVENTS)
            if self.initialize:
                self.initialize()
            self.started.set()
            while not self.stopped.is_set() and n.GetMessageW(C.byref(msg), None, 0, 0) > 0:
                if msg.message == WAKE:
                    try:
                        job = self.queue.get_nowait()
                    except Empty:
                        continue
                    try:
                        job()
                    except Exception:
                        self.snapshot = Snapshot()
                elif msg.message == INVALIDATE:
                    self.pending_invalidation = False
                    # Invalidate cheaply. Resolve focus and hover on request.
                    self.snapshot = Snapshot(epoch=self.epoch)
                else:
                    n.DispatchMessageW(C.byref(msg))
        finally:
            if self.finalize:
                self.finalize()
            for hook in hooks:
                n.UnhookWinEvent(hook)

    def native_state(self):
        n = self.native
        window = n.GetForegroundWindow() or 0
        if not window:
            return 0, 0, (0, 0), None, None, None
        pid = W.DWORD()
        thread = n.GetWindowThreadProcessId(window, C.byref(pid))
        info = GuiThreadInfo()
        info.size = C.sizeof(info)
        menu = bool(info.flags & 0x001C) if n.GetGUIThreadInfo(thread, C.byref(info)) else None
        point = W.POINT()
        position = (point.x, point.y) if n.GetCursorPos(C.byref(point)) else (0, 0)
        rect = W.RECT()
        bounds = rect if n.GetWindowRect(window, C.byref(rect)) else None
        name = C.create_unicode_buffer(256)
        name_length = n.GetClassNameW(window, name, len(name))
        return window, pid.value, position, bounds, menu, name.value == "#32770" if name_length else None

    def app_id(self, pid):
        # Local pseudonym. The executable path never leaves this function.
        import psutil
        try:
            name = Path(psutil.Process(pid).exe()).name.casefold()
        except (psutil.Error, OSError):
            return ""
        return hashlib.sha256(("nelloz-app/" + name).encode("utf-8")).hexdigest()[:16]

    def pattern(self, control, name):
        if control is None:
            return None
        return optionally(lambda: control.GetPattern(getattr(self.ui.PatternId, name)))

    def scroll_target(self, control, pid):
        deadline = time.monotonic() + .040
        for _ in range(SCROLL_ANCESTOR_LIMIT):
            if control is None or optionally(lambda: control.ProcessId) != pid:
                break
            pattern = self.pattern(control, "ScrollPattern")
            if pattern and optionally(lambda: pattern.VerticallyScrollable):
                return control, pattern
            if time.monotonic() >= deadline:
                break
            control = optionally(control.GetParentControl)
        return None, None

    def capture(self, mode="desktop", history=(), elapsed=None, *, include_app=True):
        n = self.native
        began = time.monotonic()
        window, pid, point, bounds, menu, dialog = self.native_state()
        focus = optionally(self.ui.GetFocusedControl)
        hover = optionally(lambda: self.ui.ControlFromPoint(*point))
        if optionally(lambda: focus.ProcessId) != pid:
            focus = None
        if optionally(lambda: hover.ProcessId) != pid:
            hover = None
        fr = role_for(optionally(lambda: focus.ControlTypeName))
        hr = role_for(optionally(lambda: hover.ControlTypeName))
        password = optionally(lambda: bool(focus.IsPassword))
        enabled = optionally(lambda: bool(focus.IsEnabled))
        if password is not False:
            return Snapshot(Context(mode=mode, menu=menu, dialog=dialog, password=password),
                            window=window, process=pid, observed_at=began, epoch=self.epoch), None
        if dialog is False:
            top = optionally(lambda: self.ui.ControlFromHandle(window))
            window_pattern = self.pattern(top, "WindowPattern")
            dialog = optionally(lambda: bool(window_pattern.IsModal), False) if window_pattern else False
        if fr == "menu" or hr == "menu":
            menu = True
        text = self.pattern(focus, "TextPattern")
        value = self.pattern(focus, "ValuePattern")
        scroll_control, scroll = self.scroll_target(hover, pid)
        caps = set()
        if scroll:
            caps.add("scroll")
        if text:
            caps.add("text")
        if (value and optionally(lambda: not value.IsReadOnly)) or fr == "edit":
            caps.add("editable")
        for cap, pattern in (("invoke", "InvokePattern"), ("select", "SelectionItemPattern"),
                             ("range", "RangeValuePattern"), ("expand", "ExpandCollapsePattern"),
                             ("toggle", "TogglePattern")):
            if self.pattern(focus, pattern) or self.pattern(hover, pattern):
                caps.add(cap)
        if fr == "tab" or hr == "tab":
            caps.add("tabs")
        selection = "unknown"
        if text:
            endpoints = self.ui.TextPatternRangeEndpoint
            selected = optionally(lambda: any(r.CompareEndpoints(endpoints.Start, r, endpoints.End) != 0
                                              for r in text.GetSelection()))
            if selected is not None:
                selection = "present" if selected else "none"
        if selection == "unknown":
            item = self.pattern(focus, "SelectionItemPattern")
            if item:
                selected = optionally(lambda: bool(item.IsSelected))
                if selected is not None:
                    selection = "present" if selected else "none"
        x = y = None
        if bounds is not None and bounds.right > bounds.left and bounds.bottom > bounds.top:
            x = bounded((point[0] - bounds.left) / (bounds.right - bounds.left))
            y = bounded((point[1] - bounds.top) / (bounds.bottom - bounds.top))
        focus_id, hover_id = runtime_id(focus), runtime_id(scroll_control if scroll else hover)
        if window != n.GetForegroundWindow():
            return Snapshot(), None
        result = Context(category_for(fr, caps, menu=menu, dialog=dialog), fr, hr, tuple(sorted(caps)), selection,
                         mode, menu, dialog, enabled, password, bool(focus_id), x, y, tuple(history), elapsed)
        app = self.app_id(pid) if include_app else ""
        return Snapshot(result, window, pid, focus_id, hover_id, app, point, began, self.epoch), scroll

    def scroll(self, before, sign, still_enabled):
        if not self.hooks_available or sign not in {-1, 1} or not still_enabled():
            return False
        after, pattern = self.capture(before.context.mode, include_app=False)
        if (not pattern or not same_target(before, after) or not supports(Action.SCROLL, after.context)
                or not still_enabled() or time.monotonic() - before.observed_at > .15
                or self.native.GetForegroundWindow() != after.window):
            return False
        # UIA ScrollAmount.SmallIncrement (4) / SmallDecrement (1);
        # NoAmount (2) leaves the horizontal axis untouched.
        return bool(pattern.Scroll(2, 4 if sign > 0 else 1, waitTime=0))

    def execute_confirmed(self, action, before, sign, *, confirmed, desktop):
        """Explicit operator API. The inference runtime never calls this method."""
        if not confirmed or action == Action.NONE or not before.focus_id:
            return False
        after, _ = self.capture(before.context.mode, include_app=False)
        if (time.monotonic() - before.observed_at > .15 or not same_target(before, after)
                or not supports(action, after.context) or self.native.GetForegroundWindow() != before.window):
            return False
        method = REGISTRY[action].method
        if method == "uia_scroll":
            return self.scroll(after, sign, lambda: self.native.GetForegroundWindow() == before.window)
        if method in {"media_play", "media_pause"}:
            return self.media(method == "media_play", before.window)
        if method in {"uia_invoke", "uia_select"}:
            focus = optionally(self.ui.GetFocusedControl)
            if runtime_id(focus) != before.focus_id:
                return False
            pattern_name = "InvokePattern" if method == "uia_invoke" else "SelectionItemPattern"
            pattern = self.pattern(focus, pattern_name)
            if not pattern or self.native.GetForegroundWindow() != before.window:
                return False
            operation = pattern.Invoke if method == "uia_invoke" else pattern.Select
            return bool(optionally(lambda: operation(waitTime=0), False))
        key = fixed_key(method, sign)
        return bool(key and self.native.GetForegroundWindow() == before.window
                    and desktop.key(key[0], key[1], extended=method == "navigation"))

    def media(self, play, window):
        try:
            from winrt.windows.media.control import GlobalSystemMediaTransportControlsSessionManager
        except ImportError:
            return False

        async def change():
            manager = await GlobalSystemMediaTransportControlsSessionManager.request_async()
            session = manager.get_current_session()
            if not session or self.native.GetForegroundWindow() != window:
                return False
            return bool(await (session.try_play_async() if play else session.try_pause_async()))

        return bool(optionally(lambda: asyncio.run(asyncio.wait_for(change(), .3)), False))

    def close(self):
        self.stopped.set()
        if self.thread_id and self.native:
            self.native.PostThreadMessageW(self.thread_id, 0x0012, 0, 0)
        self.thread.join(.35)
