import ctypes
import tkinter as tk

CHROMA_KEY = "#010203"
GWL_EXSTYLE = -20
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020


class GuidanceOverlay:
    """
    Click-through transparent Skydive-style overlay that draws circles,
    pointer arrows, and numbered step notes over target windows.
    """

    def __init__(self, parent: tk.Tk) -> None:
        self.parent = parent
        self.window: tk.Toplevel | None = None
        self.canvas: tk.Canvas | None = None

    def _ensure_window(self) -> None:
        if self.window is not None and self.window.winfo_exists():
            return

        win = tk.Toplevel(self.parent)
        win.overrideredirect(True)
        win.attributes("-topmost", True)
        win.attributes("-transparentcolor", CHROMA_KEY)
        win.configure(bg=CHROMA_KEY)

        sw = win.winfo_screenwidth()
        sh = win.winfo_screenheight()
        win.geometry(f"{sw}x{sh}+0+0")

        canvas = tk.Canvas(win, bg=CHROMA_KEY, highlightthickness=0)
        canvas.pack(fill=tk.BOTH, expand=True)

        win.update_idletasks()
        # Make the overlay click-through on Windows so users can interact with the app underneath
        try:
            hwnd = ctypes.windll.user32.GetParent(win.winfo_id()) or win.winfo_id()
            style = ctypes.windll.user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            ctypes.windll.user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style | WS_EX_LAYERED | WS_EX_TRANSPARENT)
        except Exception:
            pass

        self.window = win
        self.canvas = canvas

    def clear(self) -> None:
        """Remove all on-screen pointers, circles, and notes."""
        if self.window is not None and self.window.winfo_exists():
            self.window.destroy()
        self.window = None
        self.canvas = None

    def show_guidance(
        self,
        targets: list[dict] | None = None,
        steps: list[str] | None = None,
        region_bbox: tuple[int, int, int, int] | None = None,
    ) -> None:
        """Render circles/arrows on matched UI targets and a step-by-step callout card."""
        self.clear()
        targets = targets or []
        steps = steps or []
        if not targets and not steps and region_bbox is None:
            return

        self._ensure_window()
        assert self.canvas is not None and self.window is not None
        c = self.canvas

        # Highlight the inspected window/region outline subtly
        if region_bbox is not None:
            l, t, r, b = region_bbox
            c.create_rectangle(l, t, r, b, outline="#38bdf8", width=2, dash=(6, 4))

        # Draw Skydive-style glowing circle + pointer arrow + note for each matched control
        for idx, target in enumerate(targets, start=1):
            l, t, r, b = target["bbox"]
            pad = 8
            cx = (l + r) // 2
            cy = (t + b) // 2
            radius = max(22, min(70, max(r - l, b - t) // 2 + pad))

            # Outer glow ring + crisp highlight circle
            c.create_oval(
                cx - radius - 3, cy - radius - 3, cx + radius + 3, cy + radius + 3,
                outline="#0284c7", width=5,
            )
            c.create_oval(
                cx - radius, cy - radius, cx + radius, cy + radius,
                outline="#38bdf8", width=3,
            )

            # Callout badge above or below target
            note = f"Step {idx}: {target.get('note', target.get('label', 'Target'))}"
            note_x = max(140, min(self.window.winfo_screenwidth() - 180, cx))
            above = t > 90
            note_y = (t - radius - 34) if above else (b + radius + 34)
            arrow_end_y = (cy - radius - 4) if above else (cy + radius + 4)

            c.create_line(
                note_x, note_y + (16 if above else -16), cx, arrow_end_y,
                fill="#facc15", width=3, arrow=tk.LAST,
            )
            box_w = min(340, max(160, len(note) * 7 + 24))
            c.create_rectangle(
                note_x - box_w // 2, note_y - 16, note_x + box_w // 2, note_y + 16,
                fill="#0f172a", outline="#facc15", width=2,
            )
            c.create_text(
                note_x, note_y, text=note[:48],
                fill="#fef08a", font=("Segoe UI", 9, "bold"),
            )

        # Floating step-by-step notes panel in top-left if steps were produced
        if steps:
            panel_lines = steps[:5]
            panel_h = 34 + len(panel_lines) * 22
            panel_w = 420
            c.create_rectangle(24, 24, 24 + panel_w, 24 + panel_h, fill="#0f172a", outline="#38bdf8", width=2)
            c.create_text(36, 38, anchor=tk.W, text="On-Screen Guidance", fill="#38bdf8", font=("Segoe UI", 10, "bold"))
            for row_i, step_text in enumerate(panel_lines):
                c.create_text(
                    36, 60 + row_i * 22, anchor=tk.W,
                    text=step_text[:58], fill="#f8fafc", font=("Segoe UI", 9),
                )
