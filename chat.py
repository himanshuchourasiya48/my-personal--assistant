import sys

import assistant_core
import memory_db

# Keep module-level constants/helpers accessible for existing scripts/tests
MODEL = assistant_core.MODEL
OLLAMA_URL = assistant_core.OLLAMA_URL
SYSTEM_PROMPT = assistant_core.BASE_SYSTEM_PROMPT
ask_ollama = assistant_core.ask_ollama

# Ensure Hindi (Devanagari) input/output works cleanly in Windows PowerShell
if hasattr(sys.stdin, "reconfigure"):
    sys.stdin.reconfigure(encoding="utf-8")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def _confirm_app_cli(label: str, exe: str) -> bool:
    try:
        answer = input(f"Confirm launch {label} ({exe})? [y/N]: ").strip().lower()
        return answer in {"y", "yes"}
    except (EOFError, KeyboardInterrupt):
        return False


def main() -> None:
    engine = assistant_core.AssistantEngine(model_name=MODEL)
    print(
        f"Offline Assistant ready (LLM: {MODEL} | Classifier: v{engine.classifier_model.version} | db: {memory_db.DB_PATH.name})."
    )
    if engine.startup_catchup_report:
        print(f"\n{engine.startup_catchup_report}\n")
    print("Type /help for commands, /correct <label> to teach phrasing, or 'exit' to quit.\n")

    while True:
        try:
            user_text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_text:
            continue
        if user_text.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        result = engine.process_turn(user_text, confirm_app=_confirm_app_cli)
        if result["hint"]:
            print(f"\nAssistant: {result['reply']}\n[{result['hint']}]\n")
        else:
            print(f"\nAssistant: {result['reply']}\n")


if __name__ == "__main__":
    main()
