"""Only our own hidden Win32 Edit, without modifying focus, sending shortcuts or reading clipboard contents."""
import ctypes as c,sys,threading,queue
from ctypes import wintypes as w
from pathlib import Path
src=Path(__file__).resolve().parents[3]/'NellozAir-FastPath'
sys.path[:0]=[str(src),str(src/'.deps')]
import uiautomation as ui
from nelloz.windows import FocusMonitor
u=c.WinDLL("user32",use_last_error=True)
create=u.CreateWindowExW
create.argtypes=[w.DWORD,w.LPCWSTR,w.LPCWSTR,w.DWORD,c.c_int,c.c_int,c.c_int,c.c_int,w.HWND,w.HMENU,w.HINSTANCE,c.c_void_p]
create.restype=w.HWND
send=u.SendMessageW
send.argtypes=[w.HWND,w.UINT,w.WPARAM,w.LPARAM]
send.restype=w.LPARAM
handles=queue.Queue()
def app():
    hwnd=create(0,"EDIT","Nelloz Test",0x80000000,0,0,120,40,None,None,None,None)
    handles.put(hwnd)
    if not hwnd:return
    m=w.MSG()
    while u.GetMessageW(c.byref(m),None,0,0)>0:
        u.TranslateMessage(c.byref(m));u.DispatchMessageW(c.byref(m))
threading.Thread(target=app,daemon=True).start()
h=handles.get(timeout=2)
assert h
try:
    monitor=FocusMonitor.__new__(FocusMonitor)
    monitor.ui=ui
    ctrl=ui.ControlFromHandle(h)
    for start,end in [(0,0),(0,6),(4,4)]:
        send(h,0xb1,start,end)
        from unittest.mock import patch
        with patch("nelloz.windows.GetForegroundWindow",return_value=h):
            target=monitor.target(h,ctrl)
            print("editable without selection",bool(target))
            assert bool(target)==(start==end)
        actual=monitor.has_selection(ctrl)
        print(ctrl.ControlTypeName,start,end,actual)
        assert actual==(start!=end)
finally:send(h,0x10,0,0)

