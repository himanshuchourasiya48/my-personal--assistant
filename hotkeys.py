import ctypes
from ctypes import wintypes
import threading
from typing import Callable

MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_NOREPEAT = 0x4000
VK_SPACE = 0x20
WM_HOTKEY = 0x0312
WM_QUIT = 0x0012


class GlobalHotkeyListener:
    """
    Listen for a system-wide Windows shortcut (default: Ctrl+Shift+Space)
    using RegisterHotKey without requiring administrator rights.
    """

    def __init__(
        self,
        on_trigger: Callable[[], None],
        modifiers: int = MOD_CONTROL | MOD_SHIFT | MOD_NOREPEAT,
        vk: int = VK_SPACE,
        hotkey_id: int = 1,
    ) -> None:
        self.on_trigger = on_trigger
        self.modifiers = modifiers
        self.vk = vk
        self.hotkey_id = hotkey_id
        self._thread: threading.Thread | None = None
        self._thread_id: int | None = None
        self._ready_event = threading.Event()
        self.registered = False
        self.error: str | None = None

    def start(self) -> tuple[bool, str]:
        """Start the Win32 message loop thread and register the global hotkey."""
        if self._thread is not None and self._thread.is_alive():
            return self.registered, "Hotkey listener already running."

        self._ready_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        self._ready_event.wait(timeout=2.0)

        if self.registered:
            return True, "Global shortcut active: Ctrl+Shift+Space"
        return False, self.error or "Could not register Ctrl+Shift+Space."

    def _run(self) -> None:
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        self._thread_id = kernel32.GetCurrentThreadId()

        if not user32.RegisterHotKey(None, self.hotkey_id, self.modifiers, self.vk):
            err_code = kernel32.GetLastError()
            self.registered = False
            self.error = f"Hotkey Ctrl+Shift+Space unavailable (WinError {err_code})."
            self._ready_event.set()
            return

        self.registered = True
        self._ready_event.set()

        msg = wintypes.MSG()
        try:
            while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                if msg.message == WM_HOTKEY and msg.wParam == self.hotkey_id:
                    try:
                        self.on_trigger()
                    except Exception:
                        pass
                user32.TranslateMessage(ctypes.byref(msg))
                user32.DispatchMessageW(ctypes.byref(msg))
        finally:
            user32.UnregisterHotKey(None, self.hotkey_id)

    def stop(self) -> None:
        """Unregister the hotkey and stop the background Win32 thread."""
        if self._thread_id is not None:
            try:
                ctypes.windll.user32.PostThreadMessageW(self._thread_id, WM_QUIT, 0, 0)
            except Exception:
                pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self.registered = False
