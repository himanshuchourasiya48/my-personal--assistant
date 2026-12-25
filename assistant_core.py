import json
import re
import subprocess
import threading
import urllib.error
import urllib.request
from typing import Callable

import classifier
import memory_db

MODEL = "qwen2.5:3b"
OLLAMA_URL = "http://localhost:11434/api/chat"
CONFIDENCE_THRESHOLD = 0.45

BASE_SYSTEM_PROMPT = (
    "You are a helpful personal AI assistant running locally on Windows. "
    "The user may write in English, Hindi (Devanagari), or Hinglish (Hindi in Roman script). "
    "Reply clearly in the same language or mix the user used unless a saved user preference "
    "specifies otherwise, and keep answers concise."
)

SAFE_APPS = {
    "notepad": ("Notepad", "notepad.exe"),
    "नोटपैड": ("Notepad", "notepad.exe"),
    "calculator": ("Calculator", "calc.exe"),
    "calc": ("Calculator", "calc.exe"),
    "कैलकुलेटर": ("Calculator", "calc.exe"),
    "paint": ("Paint", "mspaint.exe"),
    "mspaint": ("Paint", "mspaint.exe"),
    "explorer": ("File Explorer", "explorer.exe"),
}

HELP_TEXT = """
Commands:
  /tasks                 List all tasks
  /done <id>             Mark task as done
  /deltask <id>          Delete a task
  /notes                 List saved notes
  /delnote <id>          Delete a note
  /memory                List saved preferences (what I remember)
  /editpref <id> <text>  Edit a saved preference
  /delpref <id>          Delete a saved preference
  /correct <label>       Correct & approve last message for training
  /train                 Train now and test on English/Hindi/Hinglish eval set
  /training              Show active model, pending examples, and training history
  /rollback              Revert to the previous saved model version
  /labels                List valid command labels
  /clear                 Clear conversation history
  /help                  Show this help message
  exit                   Quit
""".strip()


def build_system_prompt() -> str:
    """Combine the base system prompt with live preferences from SQLite."""
    prefs = memory_db.list_preferences()
    if not prefs:
        return BASE_SYSTEM_PROMPT

    pref_lines = "\n".join(f"- {row['pref_value']}" for row in prefs)
    return (
        f"Saved User Preferences (HIGHEST PRIORITY — follow these strictly):\n{pref_lines}\n\n"
        f"{BASE_SYSTEM_PROMPT}"
    )


def build_outgoing_user_message(user_text: str) -> str:
    """Attach active preferences transiently so small local models obey them immediately."""
    prefs = memory_db.list_preferences()
    if not prefs:
        return user_text
    pref_summary = "; ".join(row["pref_value"] for row in prefs)
    return (
        f"{user_text}\n\n"
        f"[Apply any relevant saved preference above: {pref_summary}. "
        "If Hinglish is preferred for this topic, write Hindi in Roman script mixed with English technical terms.]"
    )


def ask_ollama(chat_history: list[dict], model: str = MODEL) -> str:
    """Send conversation history to Ollama and wait for the full reply."""
    payload = json.dumps({
        "model": model,
        "messages": chat_history,
        "stream": False,
    }).encode("utf-8")

    request = urllib.request.Request(
        OLLAMA_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urllib.request.urlopen(request, timeout=120) as response:
        data = json.loads(response.read().decode("utf-8"))
        return data["message"]["content"]


def ask_ollama_stream(
    chat_history: list[dict],
    model: str = MODEL,
    cancel_event: threading.Event | None = None,
    on_token: Callable[[str], None] | None = None,
) -> tuple[str, bool]:
    """
    Stream Ollama's reply token-by-token so the user can interrupt mid-response.
    Returns (reply_text, was_cancelled).
    """
    payload = json.dumps({
        "model": model,
        "messages": chat_history,
        "stream": True,
    }).encode("utf-8")

    request = urllib.request.Request(
        OLLAMA_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    chunks: list[str] = []
    with urllib.request.urlopen(request, timeout=120) as response:
        for raw_line in response:
            if cancel_event is not None and cancel_event.is_set():
                return "".join(chunks), True
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            data = json.loads(line)
            token = data.get("message", {}).get("content", "")
            if token:
                chunks.append(token)
                if on_token is not None:
                    on_token(token)
            if data.get("done"):
                break
    return "".join(chunks), False


def format_tasks() -> str:
    rows = memory_db.list_tasks()
    if not rows:
        return "No tasks saved yet."
    lines = ["Tasks:"]
    for row in rows:
        mark = "x" if row["status"] == "done" else " "
        lines.append(f"  [{mark}] #{row['id']}: {row['title']}")
    return "\n".join(lines)


def format_notes() -> str:
    rows = memory_db.list_notes()
    if not rows:
        return "No notes saved yet."
    lines = ["Notes:"]
    for row in rows:
        lines.append(f"  #{row['id']}: {row['content']}")
    return "\n".join(lines)


def format_preferences() -> str:
    rows = memory_db.list_preferences()
    if not rows:
        return "No saved preferences yet."
    lines = ["Saved preferences (memory):"]
    for row in rows:
        lines.append(f"  #{row['id']} [{row['pref_key']}]: {row['pref_value']}")
    return "\n".join(lines)


def format_training_report(result: dict) -> str:
    """Format what changed after a manual or daily catch-up training run."""
    old_pct = result["old_accuracy"] * 100
    new_pct = result["new_accuracy"] * 100
    lang_str = ", ".join(
        f"{lang}: {acc * 100:.0f}%" for lang, acc in sorted(result["new_by_language"].items())
    )
    decision = (
        f"Promoted v{result['active_version']} (previous v{result['previous_version']} kept available)."
        if result["status"] == "promoted"
        else f"Rolled back — kept v{result['active_version']} because candidate v{result['candidate_version']} scored lower."
    )
    return (
        f"Training complete ({result['trigger']}):\n"
        f"  New approved examples added: {result['examples_added']}\n"
        f"  Total training examples: {result['total_examples']}\n"
        f"  Holdout accuracy: {old_pct:.1f}% -> {new_pct:.1f}% ({lang_str})\n"
        f"  Result: {decision}"
    )


def format_training_status() -> str:
    info = classifier.get_training_status()
    lines = [
        f"Active classifier: v{info['active_version']} (previous: v{info['previous_version']})",
        f"Approved examples: {info['total_approved_examples']} total, {info['pending_examples']} pending training",
    ]
    if info["recent_runs"]:
        lines.append("Recent training runs:")
        for r in info["recent_runs"]:
            lines.append(
                f"  #{r['id']} v{r['model_version']} [{r['status']}] "
                f"+{r['examples_added']} ex | acc {r['old_accuracy']*100:.1f}% -> {r['new_accuracy']*100:.1f}%"
            )
    return "\n".join(lines)


def _make_pref_key(statement: str) -> str:
    topic_match = re.search(r"\bfor\s+([a-z0-9\s_-]{2,40})$", statement, re.IGNORECASE)
    if topic_match:
        slug = re.sub(r"[^a-z0-9]+", "_", topic_match.group(1).lower()).strip("_")
        if slug:
            return f"topic_{slug}"
    slug = re.sub(r"[^a-z0-9]+", "_", statement.lower()).strip("_")
    return slug[:40] or "preference"


def _parse_id(arg: str) -> int | None:
    try:
        return int(arg.strip().lstrip("#"))
    except ValueError:
        return None


def _clean_pref_text(text: str) -> str:
    return re.sub(
        r"^(?:remember(?:\s+that)?|yaad\s+rakho(?:\s+ki)?|yaad\s+rakhna(?:\s+ki)?)\s+",
        "",
        text.strip(),
        flags=re.IGNORECASE,
    ).strip()


def _clean_task_text(text: str) -> str:
    return re.sub(
        r"^(?:add\s+(?:a\s+)?task:?|remind\s+me\s+to|task\s+add\s+karo:?)\s+",
        "",
        text.strip(),
        flags=re.IGNORECASE,
    ).strip()


def _clean_note_text(text: str) -> str:
    return re.sub(
        r"^(?:save\s+(?:a\s+)?note:?|note:?|note\s+likh\s+lo:?)\s+",
        "",
        text.strip(),
        flags=re.IGNORECASE,
    ).strip()


def resolve_safe_app(user_text: str) -> tuple[str, str] | None:
    lower = user_text.lower()
    for keyword, pair in SAFE_APPS.items():
        if keyword in lower:
            return pair
    return None


class AssistantEngine:
    """Shared offline assistant core used by both the CLI and Desktop GUI."""

    def __init__(self, model_name: str = MODEL) -> None:
        self.model_name = model_name
        memory_db.init_db()
        self.classifier_model = classifier.ensure_base_model()
        self.last_input: str | None = None
        self.last_predicted_intent: str | None = None
        self.startup_catchup_report: str | None = None

        catchup = classifier.run_daily_training_if_due()
        if catchup is not None:
            self.classifier_model = classifier.load_active_model()
            self.startup_catchup_report = format_training_report(catchup)

    def refresh_classifier(self) -> None:
        self.classifier_model = classifier.load_active_model()

    def train_now(self) -> dict:
        result = classifier.train_and_evaluate(trigger="manual")
        self.refresh_classifier()
        return result

    def correct_last(self, label: str, text_override: str | None = None) -> tuple[bool, str]:
        clean_label = label.strip().lower()
        if clean_label not in classifier.INTENT_LABELS:
            return False, f"Invalid label '{clean_label}'. Valid labels: {', '.join(classifier.INTENT_LABELS)}"
        target = text_override.strip() if text_override else self.last_input
        if not target:
            return False, "No previous message to correct. Send a message first."
        ex_id = memory_db.add_training_example(target, clean_label, approved=True, source="user_correction")
        return True, (
            f"Saved approved training example #{ex_id}: '{target}' -> {clean_label}.\n"
            "Click 'Train now' (or run /train) to update the classifier."
        )

    def handle_slash_command(self, user_text: str) -> str | None:
        if not user_text.startswith("/"):
            return None

        parts = user_text.split(maxsplit=2)
        cmd = parts[0].lower()

        if cmd == "/help":
            return HELP_TEXT
        if cmd == "/labels":
            return "Valid intent labels: " + ", ".join(classifier.INTENT_LABELS)
        if cmd == "/tasks":
            return format_tasks()
        if cmd == "/notes":
            return format_notes()
        if cmd in {"/memory", "/prefs"}:
            return format_preferences()
        if cmd == "/clear":
            memory_db.clear_messages()
            return "Conversation history cleared."
        if cmd == "/training":
            return format_training_status()
        if cmd == "/train":
            return format_training_report(self.train_now())
        if cmd == "/rollback":
            _, msg = classifier.rollback_model()
            self.refresh_classifier()
            return msg

        if cmd == "/correct":
            if len(parts) < 2:
                return f"Usage: /correct <label>  (valid: {', '.join(classifier.INTENT_LABELS)})"
            override = parts[2] if len(parts) == 3 else None
            _, msg = self.correct_last(parts[1], override)
            return msg

        if cmd == "/done" and len(parts) >= 2:
            task_id = _parse_id(parts[1])
            if task_id is None:
                return "Usage: /done <id>"
            return f"Task #{task_id} marked done." if memory_db.complete_task(task_id) else f"Task #{task_id} not found."

        if cmd == "/deltask" and len(parts) >= 2:
            task_id = _parse_id(parts[1])
            if task_id is None:
                return "Usage: /deltask <id>"
            return f"Deleted task #{task_id}." if memory_db.delete_task(task_id) else f"Task #{task_id} not found."

        if cmd == "/delnote" and len(parts) >= 2:
            note_id = _parse_id(parts[1])
            if note_id is None:
                return "Usage: /delnote <id>"
            return f"Deleted note #{note_id}." if memory_db.delete_note(note_id) else f"Note #{note_id} not found."

        if cmd == "/delpref" and len(parts) >= 2:
            pref_id = _parse_id(parts[1])
            if pref_id is None:
                return "Usage: /delpref <id>"
            return f"Deleted preference #{pref_id}." if memory_db.delete_preference(pref_id) else f"Preference #{pref_id} not found."

        if cmd == "/editpref" and len(parts) == 3:
            pref_id = _parse_id(parts[1])
            if pref_id is None:
                return "Usage: /editpref <id> <new text>"
            return f"Updated preference #{pref_id}." if memory_db.update_preference(pref_id, parts[2]) else f"Preference #{pref_id} not found."

        return f"Unknown or incomplete command '{cmd}'. Type /help for options."

    def _handle_exact_memory_phrase(self, user_text: str) -> tuple[str, str] | None:
        text = user_text.strip()
        lower = text.lower()

        pref_match = re.match(r"^(?:remember(?:\s+that)?|yaad\s+rakho(?:\s+ki)?)\s+(.+)$", text, re.IGNORECASE)
        if pref_match:
            statement = pref_match.group(1).strip()
            pref_key = _make_pref_key(statement)
            pref_id = memory_db.set_preference(pref_key, statement)
            return "save_preference", f"Got it! Saved preference #{pref_id} [{pref_key}]: {statement}"

        task_match = re.match(r"^(?:add\s+task:?|remind\s+me\s+to)\s+(.+)$", text, re.IGNORECASE)
        if task_match:
            title = task_match.group(1).strip()
            task_id = memory_db.add_task(title)
            return "add_task", f"Added task #{task_id}: {title}"

        if lower in {"show tasks", "my tasks", "list tasks"}:
            return "show_tasks", format_tasks()

        note_match = re.match(r"^(?:save\s+note:?|note:)\s+(.+)$", text, re.IGNORECASE)
        if note_match:
            content = note_match.group(1).strip()
            note_id = memory_db.save_note(content)
            return "save_note", f"Saved note #{note_id}: {content}"

        if lower in {"show notes", "my notes", "list notes"}:
            return "show_notes", format_notes()

        if lower in {"what do you remember", "show memory", "show preferences"}:
            return "show_preferences", format_preferences()

        return None

    def _execute_classified_intent(
        self,
        intent: str,
        user_text: str,
        confirm_app: Callable[[str, str], bool] | None = None,
    ) -> str | None:
        if intent == "add_task":
            title = _clean_task_text(user_text)
            task_id = memory_db.add_task(title)
            return f"Added task #{task_id}: {title}"
        if intent == "show_tasks":
            return format_tasks()
        if intent == "save_note":
            content = _clean_note_text(user_text)
            note_id = memory_db.save_note(content)
            return f"Saved note #{note_id}: {content}"
        if intent == "show_notes":
            return format_notes()
        if intent == "save_preference":
            statement = _clean_pref_text(user_text)
            pref_key = _make_pref_key(statement)
            pref_id = memory_db.set_preference(pref_key, statement)
            return f"Saved preference #{pref_id} [{pref_key}]: {statement}"
        if intent == "open_app":
            resolved = resolve_safe_app(user_text)
            if resolved is None:
                return (
                    "Detected an open_app request, but only safe built-in apps "
                    "(Notepad, Calculator, Paint, File Explorer) are enabled."
                )
            label, exe = resolved
            if confirm_app is not None and not confirm_app(label, exe):
                return f"Cancelled opening {label}."
            subprocess.Popen([exe])
            return f"Opened {label}."
        return None

    def process_turn(
        self,
        user_text: str,
        cancel_event: threading.Event | None = None,
        on_token: Callable[[str], None] | None = None,
        confirm_app: Callable[[str, str], bool] | None = None,
        chat_streamer: Callable[
            [list[dict], threading.Event | None, Callable[[str], None] | None],
            tuple[str, bool],
        ] | None = None,
    ) -> dict:
        """Process one user message through slash -> exact -> classifier -> Ollama."""
        slash_reply = self.handle_slash_command(user_text)
        if slash_reply is not None:
            return {
                "reply": slash_reply,
                "intent": "slash",
                "confidence": 1.0,
                "source": "slash",
                "hint": "",
            }

        self.last_input = user_text

        exact_match = self._handle_exact_memory_phrase(user_text)
        if exact_match is not None:
            intent_label, reply = exact_match
            self.last_predicted_intent = intent_label
            return {
                "reply": reply,
                "intent": intent_label,
                "confidence": 1.0,
                "source": "exact",
                "hint": f"intent: {intent_label} (exact) | /correct <label> if wrong",
            }

        pred_label, conf = self.classifier_model.predict(user_text)
        effective_label = pred_label if (pred_label == "chat" or conf >= CONFIDENCE_THRESHOLD) else "chat"
        self.last_predicted_intent = effective_label

        local_reply = self._execute_classified_intent(effective_label, user_text, confirm_app=confirm_app)
        if local_reply is not None:
            return {
                "reply": local_reply,
                "intent": effective_label,
                "confidence": conf,
                "source": "classifier",
                "hint": f"intent: {effective_label} ({conf:.2f}) | /correct <label> if wrong",
            }

        chat_history = [{"role": "system", "content": build_system_prompt()}]
        chat_history.extend(memory_db.get_recent_messages(limit=15))
        chat_history.append({"role": "user", "content": build_outgoing_user_message(user_text)})

        try:
            if on_token is not None or cancel_event is not None:
                if chat_streamer is not None:
                    reply, cancelled = chat_streamer(chat_history, cancel_event, on_token)
                else:
                    reply, cancelled = ask_ollama_stream(
                        chat_history,
                        model=self.model_name,
                        cancel_event=cancel_event,
                        on_token=on_token,
                    )
                if cancelled:
                    return {
                        "reply": reply,
                        "intent": "chat",
                        "confidence": conf,
                        "source": "cancelled",
                        "hint": "Interrupted by user.",
                    }
            else:
                reply = ask_ollama(chat_history, model=self.model_name)
        except urllib.error.HTTPError as err:
            details = err.read().decode("utf-8", errors="replace")
            return {
                "reply": f"[Error] Ollama returned HTTP {err.code}: {details}",
                "intent": "chat",
                "confidence": conf,
                "source": "error",
                "hint": "",
            }
        except urllib.error.URLError as err:
            return {
                "reply": f"[Error] Could not reach Ollama at {OLLAMA_URL}: {err}\nMake sure Ollama is running and the model is pulled.",
                "intent": "chat",
                "confidence": conf,
                "source": "error",
                "hint": "",
            }
        except RuntimeError as err:
            return {
                "reply": f"[Error] {err}",
                "intent": "chat",
                "confidence": conf,
                "source": "error",
                "hint": "",
            }

        memory_db.save_message("user", user_text)
        memory_db.save_message("assistant", reply)
        hint = (
            f"intent: chat (low conf {conf:.2f} for {pred_label}) | /correct <label> if wrong"
            if effective_label != pred_label
            else f"intent: chat ({conf:.2f}) | /correct <label> if wrong"
        )
        return {
            "reply": reply,
            "intent": "chat",
            "confidence": conf,
            "source": "ollama",
            "hint": hint,
        }
