import base64
import ctypes
from ctypes import wintypes
import io
import json
import os
import re
import subprocess
import threading
import tkinter as tk
import urllib.error
import urllib.request
from dataclasses import dataclass

from PIL import Image, ImageGrab
from rapidfuzz import fuzz

VISION_MODEL = "moondream"
OLLAMA_URL = "http://localhost:11434/api/chat"


def enable_dpi_awareness() -> None:
    """Ensure Win32 rects and Pillow ImageGrab use matching physical screen pixels."""
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


@dataclass
class UIElementInfo:
    name: str
    control_type: str
    bbox: tuple[int, int, int, int]  # (left, top, right, bottom)


@dataclass
class ScreenCapture:
    source: str  # "window" or "region"
    title: str
    bbox: tuple[int, int, int, int]
    image_b64: str
    width: int
    height: int
    ui_elements: list[UIElementInfo]
    ocr_lines: list[str]


def get_window_title(hwnd: int) -> str:
    length = ctypes.windll.user32.GetWindowTextLengthW(hwnd)
    if length <= 0:
        return ""
    buf = ctypes.create_unicode_buffer(length + 1)
    ctypes.windll.user32.GetWindowTextW(hwnd, buf, length + 1)
    return buf.value.strip()


def get_window_rect(hwnd: int) -> tuple[int, int, int, int] | None:
    rect = wintypes.RECT()
    if not ctypes.windll.user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        return None
    if rect.right <= rect.left or rect.bottom <= rect.top:
        return None
    return (int(rect.left), int(rect.top), int(rect.right), int(rect.bottom))


def find_target_window(exclude_pid: int | None = None) -> tuple[int, str, tuple[int, int, int, int]] | None:
    """Find the top-most visible non-assistant application window in Z-order."""
    user32 = ctypes.windll.user32
    GW_HWNDNEXT = 2
    pid_to_skip = exclude_pid if exclude_pid is not None else os.getpid()

    hwnd = user32.GetTopWindow(None)
    while hwnd:
        if user32.IsWindowVisible(hwnd) and not user32.IsIconic(hwnd):
            proc_id = wintypes.DWORD()
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(proc_id))
            if proc_id.value != pid_to_skip:
                title = get_window_title(hwnd)
                rect = get_window_rect(hwnd)
                if title and rect and (rect[2] - rect[0] >= 120) and (rect[3] - rect[1] >= 80):
                    return int(hwnd), title, rect
        hwnd = user32.GetWindow(hwnd, GW_HWNDNEXT)
    return None


def _image_to_base64(img: Image.Image, max_dim: int = 1024) -> str:
    work = img.copy()
    if max(work.size) > max_dim:
        work.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    work.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def inspect_window_elements(hwnd: int, max_elements: int = 70) -> list[UIElementInfo]:
    """Read visible control names and screen bounding boxes via Windows UI Automation."""
    elements: list[UIElementInfo] = []
    com_init = False
    try:
        import pythoncom

        pythoncom.CoInitialize()
        com_init = True
    except Exception:
        pass

    try:
        import comtypes.client

        comtypes.client.GetModule("UIAutomationCore.dll")
        from comtypes.gen.UIAutomationClient import CUIAutomation, TreeScope_Descendants

        uia = comtypes.client.CreateObject(CUIAutomation)
        root_el = uia.ElementFromHandle(hwnd)
        if not root_el:
            return elements

        true_cond = uia.CreateTrueCondition()
        found = root_el.FindAll(TreeScope_Descendants, true_cond)
        if not found:
            return elements

        count = min(found.Length, 250)
        seen: set[tuple[str, tuple[int, int, int, int]]] = set()
        for i in range(count):
            el = found.GetElement(i)
            try:
                name = (el.CurrentName or "").strip()
                if not name:
                    continue
                rect = el.CurrentBoundingRectangle
                bbox = (int(rect.left), int(rect.top), int(rect.right), int(rect.bottom))
                if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                    continue
                key = (name, bbox)
                if key in seen:
                    continue
                seen.add(key)
                ctrl_name = (el.CurrentLocalizedControlType or "control").strip()
                elements.append(UIElementInfo(name=name[:120], control_type=ctrl_name, bbox=bbox))
                if len(elements) >= max_elements:
                    break
            except Exception:
                continue
    except Exception:
        pass
    finally:
        if com_init:
            try:
                import pythoncom

                pythoncom.CoUninitialize()
            except Exception:
                pass
    return elements


_OCR_PS_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
$b64 = [Console]::In.ReadToEnd().Trim()
if (-not $b64) { Write-Output '{"lines":[],"words":[]}'; exit 0 }
Add-Type -AssemblyName System.Runtime.WindowsRuntime
[Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime] | Out-Null
[Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime] | Out-Null
$asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
})[0]
function Await($op, $t) {
    $net = $asTask.MakeGenericMethod($t).Invoke($null, @($op))
    $net.GetAwaiter().GetResult()
}
$bytes = [Convert]::FromBase64String($b64)
$ms = New-Object System.IO.MemoryStream(,$bytes)
try {
    $ras = [System.IO.WindowsRuntimeStreamExtensions]::AsRandomAccessStream($ms)
    $dec = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($ras)) ([Windows.Graphics.Imaging.BitmapDecoder])
    $bmp = Await ($dec.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
    $eng = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
    if (-not $eng) { Write-Output '{"lines":[],"words":[]}'; exit 0 }
    $res = Await ($eng.RecognizeAsync($bmp)) ([Windows.Media.Ocr.OcrResult])
    $lines = @()
    $words = @()
    foreach ($ln in $res.Lines) {
        $lines += $ln.Text
        foreach ($w in $ln.Words) {
            $r = $w.BoundingRect
            $words += @{
                text = $w.Text
                x = [int][Math]::Round($r.X)
                y = [int][Math]::Round($r.Y)
                w = [int][Math]::Round($r.Width)
                h = [int][Math]::Round($r.Height)
            }
        }
    }
    @{ lines = $lines; words = $words } | ConvertTo-Json -Compress -Depth 4
} finally {
    $ms.Dispose()
}
"""


def run_windows_ocr(img: Image.Image, origin_x: int, origin_y: int) -> tuple[list[str], list[UIElementInfo]]:
    """Run built-in offline Windows OCR in memory (no disk writes) to get lines and word boxes."""
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    png_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", _OCR_PS_SCRIPT],
            input=png_b64,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=15,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return [], []
        data = json.loads(proc.stdout.strip())
    except Exception:
        return [], []

    lines = [str(x).strip() for x in data.get("lines", []) if str(x).strip()]
    ocr_elements: list[UIElementInfo] = []
    for w in data.get("words", []):
        txt = str(w.get("text", "")).strip()
        if not txt:
            continue
        x1 = origin_x + int(w.get("x", 0))
        y1 = origin_y + int(w.get("y", 0))
        x2 = x1 + max(8, int(w.get("w", 0)))
        y2 = y1 + max(8, int(w.get("h", 0)))
        ocr_elements.append(UIElementInfo(name=txt[:120], control_type="ocr_text", bbox=(x1, y1, x2, y2)))
    return lines, ocr_elements


def capture_window(hwnd: int | None = None, title: str | None = None) -> ScreenCapture | None:
    """Capture the target active window (excluding our assistant PID) plus UIA + OCR controls."""
    enable_dpi_awareness()
    if hwnd is None:
        found = find_target_window()
        if found is None:
            return None
        hwnd, title, bbox = found
    else:
        bbox = get_window_rect(hwnd)
        if bbox is None:
            return None
        title = title or get_window_title(hwnd) or "Active Window"

    img = ImageGrab.grab(bbox=bbox, all_screens=True)
    uia_elements = inspect_window_elements(hwnd)
    ocr_lines, ocr_elements = run_windows_ocr(img, bbox[0], bbox[1])
    return ScreenCapture(
        source="window",
        title=title,
        bbox=bbox,
        image_b64=_image_to_base64(img),
        width=img.width,
        height=img.height,
        ui_elements=uia_elements + ocr_elements,
        ocr_lines=ocr_lines,
    )


def capture_region(bbox: tuple[int, int, int, int]) -> ScreenCapture:
    """Capture a user-selected screen rectangle with offline OCR."""
    enable_dpi_awareness()
    img = ImageGrab.grab(bbox=bbox, all_screens=True)
    ocr_lines, ocr_elements = run_windows_ocr(img, bbox[0], bbox[1])
    return ScreenCapture(
        source="region",
        title=f"Selected Region ({bbox[2]-bbox[0]}x{bbox[3]-bbox[1]})",
        bbox=bbox,
        image_b64=_image_to_base64(img),
        width=img.width,
        height=img.height,
        ui_elements=ocr_elements,
        ocr_lines=ocr_lines,
    )


def select_screen_region(parent: tk.Tk) -> tuple[int, int, int, int] | None:
    """Let the user drag a rectangle over the screen (Esc cancels)."""
    enable_dpi_awareness()
    result: dict[str, tuple[int, int, int, int] | None] = {"bbox": None}

    picker = tk.Toplevel(parent)
    picker.overrideredirect(True)
    picker.attributes("-topmost", True)
    picker.attributes("-alpha", 0.28)
    picker.configure(bg="#0f172a", cursor="crosshair")

    sw = picker.winfo_screenwidth()
    sh = picker.winfo_screenheight()
    picker.geometry(f"{sw}x{sh}+0+0")

    canvas = tk.Canvas(picker, bg="#0f172a", highlightthickness=0)
    canvas.pack(fill=tk.BOTH, expand=True)
    canvas.create_text(
        sw // 2,
        36,
        text="Drag to select a screen region for the assistant (Esc to cancel)",
        fill="#f8fafc",
        font=("Segoe UI", 12, "bold"),
    )

    drag = {"x0": 0, "y0": 0, "rect": None}

    def _on_down(ev):
        drag["x0"], drag["y0"] = ev.x_root, ev.y_root
        if drag["rect"]:
            canvas.delete(drag["rect"])
        drag["rect"] = canvas.create_rectangle(ev.x, ev.y, ev.x, ev.y, outline="#38bdf8", width=3)

    def _on_move(ev):
        if drag["rect"]:
            canvas.coords(drag["rect"], drag["x0"], drag["y0"], ev.x_root, ev.y_root)

    def _on_up(ev):
        x1, x2 = sorted((drag["x0"], ev.x_root))
        y1, y2 = sorted((drag["y0"], ev.y_root))
        if (x2 - x1) >= 20 and (y2 - y1) >= 20:
            result["bbox"] = (int(x1), int(y1), int(x2), int(y2))
        picker.destroy()

    def _on_cancel(_ev=None):
        result["bbox"] = None
        picker.destroy()

    canvas.bind("<ButtonPress-1>", _on_down)
    canvas.bind("<B1-Motion>", _on_move)
    canvas.bind("<ButtonRelease-1>", _on_up)
    picker.bind("<Escape>", _on_cancel)
    picker.focus_force()
    picker.grab_set()
    parent.wait_window(picker)
    return result["bbox"]


def match_ui_targets(question: str, ui_elements: list[UIElementInfo], limit: int = 3) -> list[dict]:
    """Match elements referenced in the user's question against live UIA controls."""
    if not ui_elements:
        return []

    stop_words = {
        "where", "is", "the", "this", "that", "what", "does", "mean", "button", "click",
        "find", "show", "me", "in", "on", "to", "a", "an", "of", "for", "error", "kahan", "hai",
    }
    tokens = [t for t in re.findall(r"[a-z0-9\u0900-\u097f]+", question.lower()) if t not in stop_words and len(t) >= 2]
    if not tokens:
        return []

    scored: list[tuple[float, UIElementInfo]] = []
    for el in ui_elements:
        el_lower = el.name.lower()
        best = 0.0
        for tok in tokens:
            if el_lower == tok:
                best = max(best, 100.0)
            elif tok in el_lower:
                best = max(best, 92.0)
            else:
                best = max(best, float(fuzz.ratio(tok, el_lower)))
        if best >= 75.0:
            if el.control_type != "ocr_text":
                best += 2.0
            scored.append((best, el))

    scored.sort(key=lambda item: item[0], reverse=True)
    targets = []
    for score, el in scored[:limit]:
        targets.append({
            "label": el.name,
            "control_type": el.control_type,
            "bbox": el.bbox,
            "score": round(score, 1),
            "note": f"Click '{el.name}' ({el.control_type})",
        })
    return targets


def ask_vision_model(
    capture: ScreenCapture,
    question: str,
    mode: str = "guide",
    model: str = VISION_MODEL,
    cancel_event: threading.Event | None = None,
) -> dict:
    """
    Analyze a captured window/region using Windows UIA matches + local Ollama vision model.
    Returns {"answer": str, "targets": list[dict], "steps": list[str], "cancelled": bool}.
    """
    if cancel_event is not None and cancel_event.is_set():
        return {"answer": "", "targets": [], "steps": [], "cancelled": True}

    targets = match_ui_targets(question, capture.ui_elements)
    uia_only = [el for el in capture.ui_elements if el.control_type != "ocr_text"]
    ui_context = ", ".join(
        f"{el.name} ({el.control_type})" for el in uia_only[:25]
    ) or "None detected"
    ocr_context = " | ".join(capture.ocr_lines[:25]) or "None detected"

    mode_note = (
        "Give short numbered step-by-step guidance so the user can do it."
        if mode == "guide"
        else (
            "Describe what is visible and give the exact steps, but do not claim to have "
            "performed any action. Desktop actions are executed only when the separate "
            "action planner produces a confirmed plan."
        )
    )
    prompt = (
        f"Window: {capture.title}\n"
        f"Visible screen text (OCR): {ocr_context}\n"
        f"Detected UI controls: {ui_context}\n"
        f"User question: {question}\n"
        f"Instruction: {mode_note} Be concise and accurate based only on what is shown."
    )

    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt, "images": [capture.image_b64]}],
        "stream": False,
    }).encode("utf-8")

    request = urllib.request.Request(
        OLLAMA_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            if cancel_event is not None and cancel_event.is_set():
                return {"answer": "", "targets": [], "steps": [], "cancelled": True}
            data = json.loads(response.read().decode("utf-8"))
            answer = data["message"]["content"].strip()
    except (urllib.error.URLError, urllib.error.HTTPError) as err:
        answer = f"[Vision error: {err}]"

    # If UIA matched exact buttons/controls, mention their presence clearly too
    steps: list[str] = []
    for line in answer.splitlines():
        stripped = line.strip()
        if re.match(r"^(?:\d+[.)]|[-*])\s+", stripped):
            steps.append(stripped)
    if not steps and targets:
        steps = [f"1. {t['note']}" for t in targets]

    return {
        "answer": answer,
        "targets": targets,
        "steps": steps,
        "cancelled": False,
    }
