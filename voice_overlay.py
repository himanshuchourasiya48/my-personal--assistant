import ctypes
import math
import time
import tkinter as tk
from ctypes import wintypes


PANEL_WIDTH = 400
PANEL_HEIGHT = 124
TOP_GAP = 16
ANIMATION_MS = 300
FRAME_MS = 16
GWL_EXSTYLE = -20
GWLP_HWNDPARENT = -8
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_NOACTIVATE = 0x08000000
SWP_NOACTIVATE = 0x0010
SWP_SHOWWINDOW = 0x0040
HWND_TOPMOST = -1
MONITOR_DEFAULTTOPRIMARY = 1
MONITOR_DEFAULTTONEAREST = 2
SPI_GETUIEFFECTS = 0x103E
SPI_GETCLIENTAREAANIMATION = 0x1042


class _MonitorInfo(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("rcMonitor", wintypes.RECT),
        ("rcWork", wintypes.RECT),
        ("dwFlags", wintypes.DWORD),
    ]


def windows_prefers_reduced_motion() -> bool:
    try:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        get_system_parameter = user32.SystemParametersInfoW
        get_system_parameter.argtypes = [
            wintypes.UINT,
            wintypes.UINT,
            ctypes.c_void_p,
            wintypes.UINT,
        ]
        get_system_parameter.restype = wintypes.BOOL
        client_animation = wintypes.BOOL()
        if get_system_parameter(
            SPI_GETCLIENTAREAANIMATION,
            0,
            ctypes.byref(client_animation),
            0,
        ):
            return not bool(client_animation.value)
        ui_effects = wintypes.BOOL()
        if get_system_parameter(
            SPI_GETUIEFFECTS,
            0,
            ctypes.byref(ui_effects),
            0,
        ):
            return not bool(ui_effects.value)
    except (AttributeError, OSError):
        return False
    return False


class VoiceOverlay:
    """Reusable, non-activating Windows voice-status panel."""

    def __init__(self, parent: tk.Tk, fade_only: bool = False) -> None:
        self.parent = parent
        self.fade_only = fade_only
        self.window: tk.Toplevel | None = None
        self.canvas: tk.Canvas | None = None
        self._is_visible = False
        self._status = "Listening..."
        self._transcript = ""
        self._mode = "listening"
        self._smoothed_volume = 0.0
        self._target_volume = 0.0
        self._animation_after: str | None = None
        self._visual_after: str | None = None
        self._ripple_after: str | None = None
        self._demo_afters: list[str] = []
        self._generation = 0
        self._x = 0
        self._top = 0
        self._width = PANEL_WIDTH
        self._height = PANEL_HEIGHT
        self._target_y = 0
        self._hidden_y = -PANEL_HEIGHT
        self._alpha = 0.0
        self._bars: list[int] = []
        self._status_item: int | None = None
        self._transcript_item: int | None = None
        self._halo_item: int | None = None
        self._orbit_item: int | None = None
        self._ripple_item: int | None = None

    def set_fade_only(self, enabled: bool) -> None:
        self.fade_only = bool(enabled)

    def show(self, status: str = "Listening...", transcript: str = "") -> None:
        self._cancel_transition()
        self._ensure_window()
        self._status = status
        self._transcript = transcript
        self._mode = self._state_mode(status)
        self._update_text()
        self._generation += 1
        generation = self._generation
        was_visible = self._is_visible
        self._is_visible = True
        self._measure_target()
        self._ensure_visual_animation()

        if not was_visible:
            self._position(self._x, self._hidden_y if not self._reduce_motion() else self._target_y)
            self.window.attributes("-alpha", 0.0)
            self.window.deiconify()
            self._set_native_window_styles()
            self._position(self._x, self._hidden_y if not self._reduce_motion() else self._target_y)
            self._alpha = 0.0
            self._animate(True, generation)
        else:
            self._position(self._x, self._target_y)
            self.window.attributes("-alpha", 0.96)
            self._alpha = 0.96
        self._start_ripple()

    def set_state(self, status: str, transcript: str | None = None) -> None:
        if transcript is not None:
            self._transcript = transcript
        self._status = status
        self._mode = self._state_mode(status)
        if self._is_visible:
            self._update_text()

    def set_volume(self, rms: float) -> None:
        self._target_volume = max(0.0, min(1.0, float(rms) * 12.0))

    def hide(self) -> None:
        if not self._is_visible or self.window is None or not self.window.winfo_exists():
            return
        self._cancel_transition()
        self._generation += 1
        self._animate(False, self._generation)

    def run_test(self) -> None:
        self._cancel_demo()
        self.show("Listening...", "Test animation")
        self.set_volume(0.045)
        self._demo_afters.append(
            self.parent.after(850, lambda: self.set_state("Thinking...", "Test animation"))
        )
        self._demo_afters.append(
            self.parent.after(
                1650,
                lambda: self.set_state(
                    "Speaking",
                    "This is a simulated wake-to-response preview.",
                ),
            )
        )
        self._demo_afters.append(self.parent.after(3600, self.hide))
        self._demo_afters.append(self.parent.after(3950, self._cancel_demo))

    def destroy(self) -> None:
        self._generation += 1
        self._cancel_transition()
        self._cancel_visual_animation()
        self._cancel_demo()
        if self.window is not None and self.window.winfo_exists():
            self.window.destroy()
        self.window = None
        self.canvas = None
        self._is_visible = False

    def _ensure_window(self) -> None:
        if self.window is not None and self.window.winfo_exists():
            return
        window = tk.Toplevel(self.parent)
        window.withdraw()
        window.overrideredirect(True)
        window.attributes("-topmost", True)
        window.attributes("-alpha", 0.0)
        window.configure(bg="#0b1020")
        width, height = self._panel_size()
        window.geometry(f"{width}x{height}+0-200")
        canvas = tk.Canvas(
            window,
            width=width,
            height=height,
            bg="#0b1020",
            highlightthickness=0,
            bd=0,
            takefocus=False,
        )
        canvas.pack(fill=tk.BOTH, expand=True)
        self.window = window
        self.canvas = canvas
        self._draw_panel(width, height)
        window.update_idletasks()
        self._set_native_window_styles()

    def _draw_panel(self, width: int, height: int) -> None:
        if self.canvas is None:
            return
        canvas = self.canvas
        canvas.create_polygon(
            14, 2, width - 14, 2, width - 4, 12, width - 4, height - 12,
            width - 14, height - 2, 14, height - 2, 4, height - 12, 4, 12,
            fill="#111827",
            outline="#5b6ee8",
            width=1,
            smooth=True,
            splinesteps=12,
        )
        canvas.create_line(24, 5, width - 24, 5, fill="#778bff", width=1)
        canvas.create_line(118, 19, 118, height - 19, fill="#29334c", width=1)
        canvas.create_text(
            138,
            25,
            anchor=tk.W,
            text="ATLAS  /  VOICE ASSISTANT",
            fill="#9da9ff",
            font=("Segoe UI", 8, "bold"),
        )
        self._status_item = canvas.create_text(
            138,
            48,
            anchor=tk.W,
            text=self._status,
            fill="#f4f6ff",
            font=("Segoe UI", 13, "bold"),
        )
        self._transcript_item = canvas.create_text(
            138,
            75,
            anchor=tk.NW,
            text=self._transcript,
            fill="#c4cce2",
            font=("Segoe UI", 9),
            width=width - 160,
            justify=tk.LEFT,
        )
        center_x, center_y = 63, height // 2
        canvas.create_oval(
            center_x - 39,
            center_y - 39,
            center_x + 39,
            center_y + 39,
            fill="#1b2550",
            outline="#384bad",
            width=1,
        )
        self._halo_item = canvas.create_oval(
            center_x - 34,
            center_y - 34,
            center_x + 34,
            center_y + 34,
            fill="#273b94",
            outline="#667bff",
            width=1,
        )
        canvas.create_oval(
            center_x - 26,
            center_y - 26,
            center_x + 26,
            center_y + 26,
            fill="#3856c8",
            outline="#9daaff",
            width=1,
        )
        canvas.create_oval(
            center_x - 17,
            center_y - 17,
            center_x + 17,
            center_y + 17,
            fill="#596de8",
            outline="",
        )
        self._bars = []
        for index in range(7):
            x = center_x - 12 + index * 4
            self._bars.append(
                canvas.create_rectangle(
                    x,
                    center_y - 3,
                    x + 2,
                    center_y + 3,
                    fill="#f0f4ff",
                    outline="",
                )
            )
        self._orbit_item = canvas.create_oval(0, 0, 0, 0, fill="#b5c4ff", outline="")
        canvas.itemconfigure(self._orbit_item, state=tk.HIDDEN)

    def _panel_size(self) -> tuple[int, int]:
        area = self._work_area()
        return min(PANEL_WIDTH, max(300, area[2] - area[0] - 24)), PANEL_HEIGHT

    def _work_area(self) -> tuple[int, int, int, int]:
        try:
            user32 = ctypes.WinDLL("user32", use_last_error=True)
            get_foreground_window = user32.GetForegroundWindow
            get_foreground_window.restype = wintypes.HWND
            monitor_from_window = user32.MonitorFromWindow
            monitor_from_window.argtypes = [wintypes.HWND, wintypes.DWORD]
            monitor_from_window.restype = wintypes.HANDLE
            get_monitor_info = user32.GetMonitorInfoW
            get_monitor_info.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(_MonitorInfo),
            ]
            get_monitor_info.restype = wintypes.BOOL
            foreground = get_foreground_window()
            monitor = monitor_from_window(
                foreground,
                MONITOR_DEFAULTTONEAREST,
            ) if foreground else 0
            if not monitor:
                monitor = monitor_from_window(None, MONITOR_DEFAULTTOPRIMARY)
            info = _MonitorInfo()
            info.cbSize = ctypes.sizeof(_MonitorInfo)
            if monitor and get_monitor_info(monitor, ctypes.byref(info)):
                rect = info.rcWork
                if rect.right > rect.left and rect.bottom > rect.top:
                    return rect.left, rect.top, rect.right, rect.bottom
        except (AttributeError, OSError):
            pass
        width = self.parent.winfo_screenwidth()
        height = self.parent.winfo_screenheight()
        return 0, 0, width, height

    def _measure_target(self) -> None:
        left, top, right, _bottom = self._work_area()
        width, height = self._panel_size()
        self._width, self._height = width, height
        self._x = left + max(0, (right - left - width) // 2)
        self._top = top
        self._target_y = top + TOP_GAP
        self._hidden_y = top - height - 2

    def _position(self, x: int, y: int) -> None:
        if self.window is None or not self.window.winfo_exists():
            return
        geometry = f"{self._width}x{self._height}{x:+d}{y:+d}"
        self.window.geometry(geometry)
        self._set_native_position(x, y, self._width, self._height)

    def _native_window_handle(self, user32) -> wintypes.HWND:
        if self.window is None:
            return wintypes.HWND()
        get_parent = user32.GetParent
        get_parent.argtypes = [wintypes.HWND]
        get_parent.restype = wintypes.HWND
        child = wintypes.HWND(self.window.winfo_id())
        return get_parent(child) or child

    def _set_native_window_styles(self) -> None:
        if self.window is None or not self.window.winfo_exists():
            return
        try:
            user32 = ctypes.WinDLL("user32", use_last_error=True)
            hwnd = self._native_window_handle(user32)
            get_style = getattr(user32, "GetWindowLongPtrW", user32.GetWindowLongW)
            set_style = getattr(user32, "SetWindowLongPtrW", user32.SetWindowLongW)
            get_style.argtypes = [wintypes.HWND, ctypes.c_int]
            get_style.restype = ctypes.c_ssize_t
            set_style.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t]
            set_style.restype = ctypes.c_ssize_t
            style = get_style(hwnd, GWL_EXSTYLE)
            style |= WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE
            set_style(hwnd, GWL_EXSTYLE, style)
            set_style(hwnd, GWLP_HWNDPARENT, 0)
        except (AttributeError, OSError):
            return

    def _set_native_position(self, x: int, y: int, width: int, height: int) -> None:
        if self.window is None or not self.window.winfo_exists():
            return
        try:
            user32 = ctypes.WinDLL("user32", use_last_error=True)
            hwnd = self._native_window_handle(user32)
            set_position = user32.SetWindowPos
            set_position.argtypes = [
                wintypes.HWND,
                wintypes.HWND,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                wintypes.UINT,
            ]
            set_position.restype = wintypes.BOOL
            set_position(
                hwnd,
                wintypes.HWND(HWND_TOPMOST),
                x,
                y,
                width,
                height,
                SWP_NOACTIVATE | SWP_SHOWWINDOW,
            )
        except (AttributeError, OSError):
            pass

    def _reduce_motion(self) -> bool:
        return self.fade_only or windows_prefers_reduced_motion()

    def _animate(self, showing: bool, generation: int) -> None:
        if self.window is None or not self.window.winfo_exists():
            return
        reduce_motion = self._reduce_motion()
        current_y = self.window.winfo_y()
        current_alpha = self._alpha
        start_y = current_y
        end_y = self._target_y if showing or reduce_motion else self._hidden_y
        start_alpha = current_alpha
        end_alpha = 0.96 if showing else 0.0
        started_at = time.perf_counter()
        duration = ANIMATION_MS / 1000

        def _step() -> None:
            if generation != self._generation or self.window is None:
                return
            progress = min(1.0, (time.perf_counter() - started_at) / duration)
            eased = 1.0 - (1.0 - progress) ** 3
            y = round(start_y + (end_y - start_y) * eased)
            alpha = start_alpha + (end_alpha - start_alpha) * eased
            self._alpha = alpha
            self._position(self._x, y)
            self.window.attributes("-alpha", alpha)
            if progress >= 1.0:
                self._animation_after = None
                if not showing:
                    self.window.withdraw()
                    self._is_visible = False
                    self._cancel_visual_animation()
                return
            self._animation_after = self.parent.after(FRAME_MS, _step)

        _step()

    def _state_mode(self, status: str) -> str:
        lowered = status.lower()
        if "thinking" in lowered or "processing" in lowered:
            return "thinking"
        if "speaking" in lowered:
            return "speaking"
        return "listening"

    def _update_text(self) -> None:
        if self.canvas is None:
            return
        if self._status_item is not None:
            self.canvas.itemconfigure(self._status_item, text=self._status)
        if self._transcript_item is not None:
            self.canvas.itemconfigure(self._transcript_item, text=self._transcript[:180])

    def _ensure_visual_animation(self) -> None:
        if self._visual_after is None:
            self._visual_tick()

    def _visual_tick(self) -> None:
        self._visual_after = None
        if not self._is_visible or self.canvas is None:
            return
        self._smoothed_volume += (self._target_volume - self._smoothed_volume) * 0.24
        elapsed = time.perf_counter()
        center_x, center_y = 63, PANEL_HEIGHT // 2
        for index, item in enumerate(self._bars):
            phase = elapsed * 9.0 + index * 0.85
            if self._mode == "thinking":
                level = 0.12 + 0.12 * (0.5 + 0.5 * math.sin(phase * 0.35))
            elif self._mode == "speaking":
                level = 0.2 + 0.25 * (0.5 + 0.5 * math.sin(phase))
            else:
                level = self._smoothed_volume * (0.45 + 0.55 * abs(math.sin(phase)))
            half_height = max(2.0, min(12.0, 2.0 + level * 22.0))
            x = center_x - 12 + index * 4
            self.canvas.coords(item, x, center_y - half_height, x + 2, center_y + half_height)
        if self._halo_item is not None and self._mode == "thinking":
            radius = 34 + 1.5 * math.sin(elapsed * 1.5)
            self.canvas.coords(
                self._halo_item,
                center_x - radius,
                center_y - radius,
                center_x + radius,
                center_y + radius,
            )
            if self._orbit_item is not None:
                angle = elapsed * 1.9
                orbit_x = center_x + 37 * math.cos(angle)
                orbit_y = center_y + 37 * math.sin(angle)
                self.canvas.coords(
                    self._orbit_item,
                    orbit_x - 2,
                    orbit_y - 2,
                    orbit_x + 2,
                    orbit_y + 2,
                )
                self.canvas.itemconfigure(self._orbit_item, state=tk.NORMAL)
        else:
            if self._orbit_item is not None:
                self.canvas.itemconfigure(self._orbit_item, state=tk.HIDDEN)
            if self._halo_item is not None:
                self.canvas.coords(
                    self._halo_item,
                    center_x - 34,
                    center_y - 34,
                    center_x + 34,
                    center_y + 34,
                )
        self._visual_after = self.parent.after(50, self._visual_tick)

    def _start_ripple(self) -> None:
        if self.canvas is None or not self._is_visible:
            return
        if self._ripple_after is not None:
            self.parent.after_cancel(self._ripple_after)
            self._ripple_after = None
        if self._ripple_item is not None:
            self.canvas.delete(self._ripple_item)
        center_x, center_y = 63, PANEL_HEIGHT // 2
        started_at = time.perf_counter()

        def _step() -> None:
            if self.canvas is None or not self._is_visible:
                return
            progress = (time.perf_counter() - started_at) / 0.42
            if progress >= 1.0:
                if self._ripple_item is not None:
                    self.canvas.delete(self._ripple_item)
                    self._ripple_item = None
                self._ripple_after = None
                return
            radius = 38 + progress * 27
            color = "#4359a8" if progress < 0.35 else "#26345f"
            coords = (
                center_x - radius,
                center_y - radius,
                center_x + radius,
                center_y + radius,
            )
            if self._ripple_item is None:
                self._ripple_item = self.canvas.create_oval(
                    *coords,
                    outline=color,
                    width=2,
                )
            else:
                self.canvas.coords(self._ripple_item, *coords)
                self.canvas.itemconfigure(self._ripple_item, outline=color)
            self._ripple_after = self.parent.after(FRAME_MS, _step)

        _step()

    def _cancel_transition(self) -> None:
        if self._animation_after is not None:
            self.parent.after_cancel(self._animation_after)
            self._animation_after = None

    def _cancel_visual_animation(self) -> None:
        if self._visual_after is not None:
            self.parent.after_cancel(self._visual_after)
            self._visual_after = None
        if self._ripple_after is not None:
            self.parent.after_cancel(self._ripple_after)
            self._ripple_after = None

    def _cancel_demo(self) -> None:
        for after_id in self._demo_afters:
            try:
                self.parent.after_cancel(after_id)
            except tk.TclError:
                pass
        self._demo_afters.clear()
