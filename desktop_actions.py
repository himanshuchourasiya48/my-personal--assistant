import ctypes
from ctypes import wintypes
import json
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Callable

import assistant_core
import screen_capture

user32 = ctypes.windll.user32

INPUT_MOUSE = 0
INPUT_KEYBOARD = 1

MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_WHEEL = 0x0800

KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_UNICODE = 0x0004

VK_MAP = {
    "ctrl": 0x11,
    "control": 0x11,
    "alt": 0x12,
    "shift": 0x10,
    "win": 0x5B,
    "enter": 0x0D,
    "return": 0x0D,
    "tab": 0x09,
    "esc": 0x1B,
    "escape": 0x1B,
    "space": 0x20,
    "backspace": 0x08,
    "delete": 0x2E,
    "up": 0x26,
    "down": 0x28,
    "left": 0x25,
    "right": 0x27,
    "home": 0x24,
    "end": 0x23,
    "f1": 0x70,
    "f2": 0x71,
    "f4": 0x73,
    "f5": 0x74,
    "f11": 0x7A,
    "f12": 0x7B,
}

HIGH_RISK_PATTERNS = (
    r"\bsend\b",
    r"\bsubmit\b",
    r"\bpurchase\b",
    r"\bbuy\b",
    r"\bcheckout\b",
    r"\bpay\b",
    r"\bplace\s+order\b",
    r"\bdelete\b",
    r"\bremove\b",
    r"\berase\b",
    r"\btrash\b",
)

# Win32 SendInput structs
class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT)]


class INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("union", _INPUT_UNION)]


def get_cursor_pos() -> tuple[int, int]:
    pt = wintypes.POINT()
    user32.GetCursorPos(ctypes.byref(pt))
    return int(pt.x), int(pt.y)


def _send_mouse(flags: int, data: int = 0) -> None:
    inp = INPUT(type=INPUT_MOUSE)
    inp.union.mi = MOUSEINPUT(0, 0, data, flags, 0, None)
    user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))


def _send_vk(vk: int, key_up: bool = False) -> None:
    flags = KEYEVENTF_KEYUP if key_up else 0
    inp = INPUT(type=INPUT_KEYBOARD)
    inp.union.ki = KEYBDINPUT(vk, 0, flags, 0, None)
    user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))


def _send_unicode_char(ch: str) -> None:
    code = ord(ch)
    for flags in (KEYEVENTF_UNICODE, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP):
        inp = INPUT(type=INPUT_KEYBOARD)
        inp.union.ki = KEYBDINPUT(0, code, flags, 0, None)
        user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))


def _any_external_key_pressed(ignore_vks: set[int] | None = None) -> bool:
    """Detect if the user physically pressed a non-modifier key to take over control."""
    skip = ignore_vks or set()
    # Check letters, digits, Enter, Space, Esc, Backspace, Delete, arrows
    watch_vks = list(range(0x30, 0x5B)) + [0x08, 0x0D, 0x1B, 0x20, 0x25, 0x26, 0x27, 0x28, 0x2E]
    for vk in watch_vks:
        if vk in skip:
            continue
        if user32.GetAsyncKeyState(vk) & 0x8000:
            return True
    return False


def _vk_from_name(token: str) -> int | None:
    t = token.strip().lower()
    if t in VK_MAP:
        return VK_MAP[t]
    if len(t) == 1 and t.isalnum():
        return ord(t.upper())
    return None


@dataclass
class DesktopStep:
    action: str  # open_app | click | type | shortcut | scroll
    target: str = ""
    value: str = ""
    description: str = ""


def assess_risk(request_text: str, steps: list[DesktopStep]) -> list[str]:
    """Return high-risk reasons if any step involves sending, submitting, purchasing, or deleting."""
    combined = request_text + " " + " ".join(f"{s.description} {s.target} {s.value}" for s in steps)
    reasons = []
    for pat in HIGH_RISK_PATTERNS:
        if re.search(pat, combined, re.IGNORECASE):
            word = pat.replace(r"\b", "").replace(r"\s+", " ")
            reasons.append(word)
    return sorted(set(reasons))


def parse_action_steps(request_text: str) -> list[DesktopStep]:
    """
    Parse straightforward action chains deterministically first (e.g.
    'Open Notepad, type Hello World, and press Ctrl+S'), falling back to Ollama JSON if needed.
    """
    # Split on commas or ' and ' / ' then ' outside quotes
    parts = [p.strip() for p in re.split(r"\s*(?:,|;|\band\b|\bthen\b)\s*", request_text.strip(), flags=re.IGNORECASE) if p.strip()]
    steps: list[DesktopStep] = []

    for part in parts:
        lower = part.lower()

        # open <app>
        m_open = re.match(r"^(?:open|launch|start)\s+(.+)$", part, re.IGNORECASE)
        if m_open:
            app_name = m_open.group(1).strip()
            steps.append(DesktopStep(action="open_app", target=app_name, description=f"Open {app_name}"))
            continue

        # type <text>
        m_type = re.match(r"^(?:type|write|enter)\s+['\"]?(.+?)['\"]?$", part, re.IGNORECASE)
        if m_type:
            txt = m_type.group(1)
            steps.append(DesktopStep(action="type", value=txt, description=f"Type '{txt[:30]}'"))
            continue

        # press <shortcut>
        m_key = re.match(r"^(?:press|shortcut|hit)\s+([a-z0-9+_-]+)$", part, re.IGNORECASE)
        if m_key:
            combo = m_key.group(1).strip()
            steps.append(DesktopStep(action="shortcut", value=combo, description=f"Press {combo}"))
            continue

        # scroll up/down
        if "scroll" in lower:
            direction = "up" if "up" in lower else "down"
            steps.append(DesktopStep(action="scroll", value=direction, description=f"Scroll {direction}"))
            continue

        # click <target>
        m_click = re.match(r"^(?:click|select|press|open\s+menu)\s+(?:on\s+)?(?:the\s+)?(.+?)(?:\s+button|\s+menu)?$", part, re.IGNORECASE)
        if m_click:
            tgt = m_click.group(1).strip()
            steps.append(DesktopStep(action="click", target=tgt, description=f"Click '{tgt}'"))
            continue

    if steps:
        return steps

    action_hint = re.search(
        r"\b(open|launch|click|press|type|write|scroll|select|submit|send|delete|close|switch|menu|button|tab|window)\b",
        request_text,
        re.IGNORECASE,
    )
    if not action_hint:
        return []

    # Fallback: ask local Ollama to produce JSON steps
    prompt = (
        "Convert this Windows desktop instruction into a JSON array of steps. "
        "Allowed actions: open_app (target), click (target), type (value), shortcut (value like ctrl+s), scroll (value up/down). "
        f"Instruction: {request_text}\n"
        "Reply ONLY with a JSON array."
    )
    try:
        raw = assistant_core.ask_ollama([{"role": "user", "content": prompt}])
        match = re.search(r"\[.*\]", raw, re.DOTALL)
        if match:
            arr = json.loads(match.group(0))
            for item in arr[:8]:
                if isinstance(item, dict) and item.get("action"):
                    steps.append(
                        DesktopStep(
                            action=str(item["action"]),
                            target=str(item.get("target", "")),
                            value=str(item.get("value", "")),
                            description=str(item.get("description") or f"{item['action']} {item.get('target') or item.get('value')}"),
                        )
                    )
    except Exception:
        pass
    return steps


class DesktopExecutor:
    """Executes Windows desktop actions via UIA first, then SendInput, with speed & takeover safety."""

    def __init__(self) -> None:
        self.speed: float = 1.0  # 0.25 (slow) .. 2.0 (fast)
        self._pause_event = threading.Event()
        self._pause_event.set()  # set = running, clear = paused
        self._cancel_event = threading.Event()

    def set_speed(self, speed: float) -> None:
        self.speed = max(0.25, min(2.0, float(speed)))

    def request_stop(self) -> None:
        self._cancel_event.set()
        self._pause_event.set()

    def request_pause(self) -> None:
        self._pause_event.clear()

    def resume(self) -> None:
        self._pause_event.set()

    def _wait_if_paused_or_stopped(self) -> bool:
        """Return False if stopped, True when clear to proceed."""
        while not self._pause_event.is_set():
            if self._cancel_event.is_set():
                return False
            time.sleep(0.05)
        return not self._cancel_event.is_set()

    def _move_cursor_smoothly(
        self,
        target_x: int,
        target_y: int,
        on_takeover: Callable[[str], None] | None = None,
    ) -> bool:
        """Glide cursor smoothly while watching for user mouse/keyboard takeover."""
        start_x, start_y = get_cursor_pos()
        steps = max(6, int(14 / self.speed))
        delay = (0.24 / self.speed) / steps
        last_expected = (start_x, start_y)

        for i in range(1, steps + 1):
            if not self._wait_if_paused_or_stopped():
                return False

            cur_x, cur_y = get_cursor_pos()
            if abs(cur_x - last_expected[0]) > 18 or abs(cur_y - last_expected[1]) > 18:
                self.request_pause()
                if on_takeover:
                    on_takeover("Paused: you moved the mouse. Click Resume or Stop.")
                if not self._wait_if_paused_or_stopped():
                    return False
                start_x, start_y = get_cursor_pos()

            if _any_external_key_pressed():
                self.request_pause()
                if on_takeover:
                    on_takeover("Paused: keyboard input detected. Click Resume or Stop.")
                if not self._wait_if_paused_or_stopped():
                    return False

            nx = int(start_x + (target_x - start_x) * (i / steps))
            ny = int(start_y + (target_y - start_y) * (i / steps))
            user32.SetCursorPos(nx, ny)
            last_expected = (nx, ny)
            time.sleep(delay)
        return True

    def _try_uia_invoke(self, target_name: str, hwnd: int) -> tuple[bool, str, tuple[int, int, int, int] | None]:
        """Try activating a control via Windows UI Automation (accessibility) first."""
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
            from comtypes.gen.UIAutomationClient import (
                CUIAutomation,
                IUIAutomationInvokePattern,
                IUIAutomationSelectionItemPattern,
                TreeScope_Descendants,
            )

            uia = comtypes.client.CreateObject(CUIAutomation)
            root_el = uia.ElementFromHandle(hwnd)
            if not root_el:
                return False, "", None

            found = root_el.FindAll(TreeScope_Descendants, uia.CreateTrueCondition())
            if not found:
                return False, "", None

            needle = target_name.lower().strip()
            best_el = None
            best_bbox = None
            for i in range(min(found.Length, 250)):
                el = found.GetElement(i)
                name = (el.CurrentName or "").strip()
                if not name:
                    continue
                if needle == name.lower() or needle in name.lower():
                    rect = el.CurrentBoundingRectangle
                    bbox = (int(rect.left), int(rect.top), int(rect.right), int(rect.bottom))
                    if bbox[2] > bbox[0] and bbox[3] > bbox[1]:
                        best_el = el
                        best_bbox = bbox
                        if needle == name.lower():
                            break

            if best_el is None:
                return False, "", None

            # Try InvokePattern (10000) or SelectionItemPattern (10010)
            for pat_id, iface in ((10000, IUIAutomationInvokePattern), (10010, IUIAutomationSelectionItemPattern)):
                try:
                    pat = best_el.GetCurrentPattern(pat_id)
                    if pat:
                        typed = pat.QueryInterface(iface)
                        if pat_id == 10000:
                            typed.Invoke()
                        else:
                            typed.Select()
                        return True, f"Accessibility invoked '{best_el.CurrentName}'", best_bbox
                except Exception:
                    continue

            return False, f"UIA located '{best_el.CurrentName}'", best_bbox
        except Exception:
            return False, "", None
        finally:
            if com_init:
                try:
                    import pythoncom

                    pythoncom.CoUninitialize()
                except Exception:
                    pass

    def _find_screen_target_bbox(
        self,
        target_name: str,
        capture: screen_capture.ScreenCapture | None,
    ) -> tuple[int, int, int, int] | None:
        if capture is None:
            capture = screen_capture.capture_window()
        if capture is None:
            return None
        matches = screen_capture.match_ui_targets(target_name, capture.ui_elements, limit=1)
        if matches:
            return matches[0]["bbox"]
        return None

    def execute_plan(
        self,
        steps: list[DesktopStep],
        capture: screen_capture.ScreenCapture | None = None,
        on_progress: Callable[[str], None] | None = None,
        on_highlight: Callable[[tuple[int, int, int, int], str], None] | None = None,
        on_takeover: Callable[[str], None] | None = None,
    ) -> tuple[bool, list[str]]:
        """Execute a list of DesktopStep items with UIA-first control and safety checks."""
        screen_capture.enable_dpi_awareness()
        self._cancel_event.clear()
        self._pause_event.set()
        logs: list[str] = []
        # Brief pause so the user releasing Enter/mouse after submitting doesn't false-trigger takeover
        time.sleep(0.18)

        for idx, step in enumerate(steps, start=1):
            if not self._wait_if_paused_or_stopped():
                logs.append("Stopped by user.")
                return False, logs

            if on_progress:
                on_progress(f"Step {idx}/{len(steps)}: {step.description}")

            if step.action == "open_app":
                resolved = assistant_core.resolve_safe_app(step.target)
                if resolved:
                    label, exe = resolved
                    subprocess.Popen([exe])
                    logs.append(f"Opened {label} ({exe}).")
                else:
                    # Try launching common executable name safely via shell-less Popen or Start menu search fallback
                    subprocess.Popen(["cmd", "/c", "start", "", step.target], shell=False)
                    logs.append(f"Launched '{step.target}'.")
                time.sleep(max(0.5, 0.8 / self.speed))

            elif step.action == "click":
                found_win = screen_capture.find_target_window()
                hwnd = found_win[0] if found_win else None
                invoked = False
                bbox = None

                if hwnd is not None:
                    invoked, uia_msg, bbox = self._try_uia_invoke(step.target, hwnd)
                    if invoked:
                        if bbox and on_highlight:
                            on_highlight(bbox, step.description)
                        logs.append(uia_msg)

                if not invoked:
                    if bbox is None:
                        bbox = self._find_screen_target_bbox(step.target, capture)
                    if bbox is None:
                        logs.append(f"Could not locate '{step.target}' on screen.")
                        return False, logs
                    if on_highlight:
                        on_highlight(bbox, step.description)
                    cx = (bbox[0] + bbox[2]) // 2
                    cy = (bbox[1] + bbox[3]) // 2
                    if not self._move_cursor_smoothly(cx, cy, on_takeover=on_takeover):
                        logs.append("Stopped during mouse move.")
                        return False, logs
                    _send_mouse(MOUSEEVENTF_LEFTDOWN)
                    _send_mouse(MOUSEEVENTF_LEFTUP)
                    logs.append(f"Clicked '{step.target}' at ({cx}, {cy}).")

            elif step.action == "type":
                char_delay = 0.025 / self.speed
                for ch in step.value:
                    if not self._wait_if_paused_or_stopped():
                        logs.append("Stopped while typing.")
                        return False, logs
                    if _any_external_key_pressed():
                        self.request_pause()
                        if on_takeover:
                            on_takeover("Paused: keyboard input detected. Click Resume or Stop.")
                        if not self._wait_if_paused_or_stopped():
                            logs.append("Stopped after takeover.")
                            return False, logs
                    _send_unicode_char(ch)
                    time.sleep(char_delay)
                logs.append(f"Typed {len(step.value)} characters.")

            elif step.action == "shortcut":
                tokens = [t.strip() for t in step.value.split("+") if t.strip()]
                vks = [_vk_from_name(t) for t in tokens]
                if any(v is None for v in vks) or not vks:
                    logs.append(f"Unsupported shortcut '{step.value}'.")
                    return False, logs
                vk_list = [int(v) for v in vks if v is not None]
                for vk in vk_list:
                    _send_vk(vk, key_up=False)
                    time.sleep(0.03)
                for vk in reversed(vk_list):
                    _send_vk(vk, key_up=True)
                    time.sleep(0.02)
                logs.append(f"Pressed shortcut {step.value}.")

            elif step.action == "scroll":
                delta = 240 if step.value.lower() == "up" else -240
                _send_mouse(MOUSEEVENTF_WHEEL, data=delta)
                logs.append(f"Scrolled {step.value}.")

            time.sleep(0.35 / self.speed)

        return True, logs
