import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import memory_db

MODELS_DIR = Path(__file__).resolve().parent / "models"
REGISTRY_PATH = MODELS_DIR / "registry.json"

INTENT_LABELS = (
    "add_task",
    "show_tasks",
    "save_note",
    "show_notes",
    "save_preference",
    "open_app",
    "chat",
)

# Starter multilingual training set (English, Hinglish, Hindi).
# Intentionally kept separate from HOLDOUT_EVAL_SET.
SEED_EXAMPLES: list[tuple[str, str]] = [
    # add_task
    ("add task submit assignment", "add_task"),
    ("remind me to buy milk tomorrow", "add_task"),
    ("create a todo for physics exam", "add_task"),
    ("mujhe kal assignment submit karne ka task add karo", "add_task"),
    ("ek naya task jodo homework complete karna", "add_task"),
    ("टास्क जोड़ो कल प्रोजेक्ट पूरा करना है", "add_task"),
    ("मुझे कल सुबह पढ़ाई करने की याद दिलाना", "add_task"),
    # show_tasks
    ("show my tasks", "show_tasks"),
    ("what is on my todo list", "show_tasks"),
    ("list pending tasks", "show_tasks"),
    ("mere tasks dikhao", "show_tasks"),
    ("aaj ka kya kaam pending hai", "show_tasks"),
    ("मेरे सारे टास्क दिखाओ", "show_tasks"),
    ("आज के बचे हुए काम बताओ", "show_tasks"),
    # save_note
    ("save note tcp uses three way handshake", "save_note"),
    ("write down a note meeting at 5pm", "save_note"),
    ("keep a note wifi password is 1234", "save_note"),
    ("note likh lo kal lab test hai", "save_note"),
    ("yeh note save karo python list mutable hoti hai", "save_note"),
    ("नोट सेव करो परीक्षा शुक्रवार को है", "save_note"),
    ("यह बात नोट कर लो", "save_note"),
    # show_notes
    ("show my notes", "show_notes"),
    ("read saved notes", "show_notes"),
    ("mere notes dikhao", "show_notes"),
    ("maine kya notes save kiye the", "show_notes"),
    ("मेरे नोट्स दिखाओ", "show_notes"),
    ("सेव किए हुए नोट दिखाओ", "show_notes"),
    # save_preference
    ("remember that i prefer dark mode", "save_preference"),
    ("remember i like short answers", "save_preference"),
    ("yaad rakho mujhe hinglish pasand hai", "save_preference"),
    ("yaad rakhna main subah padhta hoon", "save_preference"),
    ("याद रखो मुझे छोटे जवाब पसंद हैं", "save_preference"),
    ("यह याद रखना मैं शाम को काम करता हूँ", "save_preference"),
    # open_app
    ("open notepad", "open_app"),
    ("launch calculator", "open_app"),
    ("start paint app", "open_app"),
    ("notepad kholo", "open_app"),
    ("calculator chalu karo", "open_app"),
    ("नोटपैड खोलो", "open_app"),
    ("कैलकुलेटर चालू करो", "open_app"),
    # chat
    ("what is machine learning", "chat"),
    ("explain recursion with an example", "chat"),
    ("how does the internet work", "chat"),
    ("deadlock kya hota hai explain karo", "chat"),
    ("python aur java mein kya difference hai", "chat"),
    ("ऑपरेटिंग सिस्टम क्या होता है", "chat"),
    ("सूरज पूर्व में क्यों निकलता है", "chat"),
]

# Fixed separate holdout evaluation set across English (en), Hinglish (hg), and Hindi (hi).
# Never mixed into training_examples so every update is tested fairly.
HOLDOUT_EVAL_SET: list[tuple[str, str, str]] = [
    ("add a task to call the dentist", "add_task", "en"),
    ("mera gym jaane ka task add kar do", "add_task", "hg"),
    ("नया टास्क बनाओ किताब वापस करनी है", "add_task", "hi"),
    ("show all my pending tasks", "show_tasks", "en"),
    ("mere sabhi tasks list karo", "show_tasks", "hg"),
    ("मेरे पेंडिंग टास्क दिखाओ", "show_tasks", "hi"),
    ("save a note that exam starts monday", "save_note", "en"),
    ("ek note save karo roll number 42", "save_note", "hg"),
    ("नोट लिखो कल क्लास नौ बजे है", "save_note", "hi"),
    ("display all my saved notes", "show_notes", "en"),
    ("mere purane notes dikha do", "show_notes", "hg"),
    ("मेरे सभी सेव किए गए नोट्स दिखाओ", "show_notes", "hi"),
    ("remember that i prefer concise bullet points", "save_preference", "en"),
    ("yaad rakho mujhe coding examples chahiye", "save_preference", "hg"),
    ("याद रखो मुझे आसान हिंदी में समझाना", "save_preference", "hi"),
    ("open the calculator app", "open_app", "en"),
    ("file explorer kholo", "open_app", "hg"),
    ("कैलकुलेटर ऐप खोलो", "open_app", "hi"),
    ("why is the sky blue", "chat", "en"),
    ("tcp aur udp mein kya antar hai", "chat", "hg"),
    ("डेटाबेस इंडेक्स कैसे काम करता है", "chat", "hi"),
]


def _extract_features(text: str) -> list[str]:
    """Extract word unigrams/bigrams plus character 3-4 grams for multilingual matching."""
    cleaned = re.sub(r"\s+", " ", text.lower().strip())
    if not cleaned:
        return []

    tokens = re.findall(r"[^\s.,!?;:\"'()\[\]{}]+", cleaned)
    features: list[str] = [f"w:{tok}" for tok in tokens]
    for idx in range(len(tokens) - 1):
        features.append(f"w2:{tokens[idx]}_{tokens[idx + 1]}")

    for tok in tokens:
        padded = f"^{tok}$"
        for n in (3, 4):
            if len(padded) >= n:
                for pos in range(len(padded) - n + 1):
                    features.append(f"c{n}:{padded[pos : pos + n]}")
    return features


class IntentClassifier:
    """Lightweight TF-IDF + Multinomial Naive Bayes classifier backed by JSON + NumPy."""

    def __init__(
        self,
        vocab: dict[str, int],
        idf: list[float],
        classes: list[str],
        log_priors: list[float],
        log_likelihoods: list[list[float]],
        version: int = 1,
        num_examples: int = 0,
        trained_at: str = "",
    ) -> None:
        self.vocab = vocab
        self.idf = np.asarray(idf, dtype=np.float64)
        self.classes = classes
        self.log_priors = np.asarray(log_priors, dtype=np.float64)
        self.log_likelihoods = np.asarray(log_likelihoods, dtype=np.float64)
        self.version = version
        self.num_examples = num_examples
        self.trained_at = trained_at

    @classmethod
    def fit(
        cls,
        examples: list[tuple[str, str]],
        version: int = 1,
        alpha: float = 0.25,
    ) -> "IntentClassifier":
        """Train a new TF-IDF + Multinomial NB model from (text, label) pairs."""
        doc_feats = [_extract_features(text) for text, _ in examples]
        df_counts: Counter[str] = Counter()
        for feats in doc_feats:
            df_counts.update(set(feats))

        vocab = {feat: idx for idx, feat in enumerate(sorted(df_counts.keys()))}
        num_docs = len(examples)
        num_feats = len(vocab)

        idf = np.zeros(num_feats, dtype=np.float64)
        for feat, idx in vocab.items():
            idf[idx] = math.log((1.0 + num_docs) / (1.0 + df_counts[feat])) + 1.0

        classes = sorted({label for _, label in examples})
        class_to_idx = {label: i for i, label in enumerate(classes)}
        class_counts = np.zeros(len(classes), dtype=np.float64)
        feat_weights = np.zeros((len(classes), num_feats), dtype=np.float64)

        for feats, (_, label) in zip(doc_feats, examples):
            c_idx = class_to_idx[label]
            class_counts[c_idx] += 1.0
            tf = Counter(feats)
            vec = np.zeros(num_feats, dtype=np.float64)
            for feat, count in tf.items():
                f_idx = vocab[feat]
                vec[f_idx] = (1.0 + math.log(count)) * idf[f_idx]
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec /= norm
            feat_weights[c_idx] += vec

        log_priors = np.log(class_counts / num_docs)
        smoothed = feat_weights + alpha
        row_totals = smoothed.sum(axis=1, keepdims=True)
        log_likelihoods = np.log(smoothed / row_totals)

        return cls(
            vocab=vocab,
            idf=idf.tolist(),
            classes=classes,
            log_priors=log_priors.tolist(),
            log_likelihoods=log_likelihoods.tolist(),
            version=version,
            num_examples=num_docs,
            trained_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )

    def _vectorize(self, text: str) -> np.ndarray:
        vec = np.zeros(len(self.vocab), dtype=np.float64)
        tf = Counter(_extract_features(text))
        for feat, count in tf.items():
            f_idx = self.vocab.get(feat)
            if f_idx is not None:
                vec[f_idx] = (1.0 + math.log(count)) * self.idf[f_idx]
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec

    def predict(self, text: str) -> tuple[str, float]:
        """Return (predicted_label, confidence_score)."""
        vec = self._vectorize(text)
        scores = self.log_priors + self.log_likelihoods @ vec
        shifted = scores - np.max(scores)
        probs = np.exp(shifted)
        probs /= probs.sum()
        best_idx = int(np.argmax(probs))
        return self.classes[best_idx], float(probs[best_idx])

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "num_examples": self.num_examples,
            "trained_at": self.trained_at,
            "vocab": self.vocab,
            "idf": self.idf.tolist(),
            "classes": self.classes,
            "log_priors": self.log_priors.tolist(),
            "log_likelihoods": self.log_likelihoods.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "IntentClassifier":
        return cls(
            vocab=data["vocab"],
            idf=data["idf"],
            classes=data["classes"],
            log_priors=data["log_priors"],
            log_likelihoods=data["log_likelihoods"],
            version=data.get("version", 1),
            num_examples=data.get("num_examples", 0),
            trained_at=data.get("trained_at", ""),
        )


def _model_path(version: int) -> Path:
    return MODELS_DIR / f"intent_model_v{version}.json"


def _load_registry() -> dict:
    if not REGISTRY_PATH.exists():
        return {"active_version": None, "previous_version": None, "next_version": 1}
    return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))


def _save_registry(registry: dict) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REGISTRY_PATH.write_text(json.dumps(registry, indent=2), encoding="utf-8")


def save_model_file(model: IntentClassifier, suffix: str = "") -> Path:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    path = MODELS_DIR / f"intent_model_v{model.version}{suffix}.json"
    path.write_text(json.dumps(model.to_dict()), encoding="utf-8")
    return path


def load_active_model() -> IntentClassifier:
    """Load the active model, creating starter v1 if none exists yet."""
    registry = _load_registry()
    active_ver = registry.get("active_version")
    if active_ver is not None and _model_path(active_ver).exists():
        data = json.loads(_model_path(active_ver).read_text(encoding="utf-8"))
        return IntentClassifier.from_dict(data)

    return ensure_base_model()


def ensure_base_model() -> IntentClassifier:
    """Build and register starter v1 from SEED_EXAMPLES if no active model exists."""
    registry = _load_registry()
    active_ver = registry.get("active_version")
    if active_ver is not None and _model_path(active_ver).exists():
        return load_active_model()

    base_model = IntentClassifier.fit(SEED_EXAMPLES, version=1)
    save_model_file(base_model)
    _save_registry({"active_version": 1, "previous_version": None, "next_version": 2})

    metrics = evaluate_model(base_model)
    memory_db.log_training_run(
        model_version=1,
        previous_version=None,
        examples_added=len(SEED_EXAMPLES),
        total_examples=len(SEED_EXAMPLES),
        old_accuracy=0.0,
        new_accuracy=metrics["overall_accuracy"],
        status="initialized",
        details_json=json.dumps({"trigger": "initial_seed", "by_language": metrics["by_language"]}),
    )
    return base_model


def evaluate_model(
    model: IntentClassifier,
    eval_set: list[tuple[str, str, str]] = HOLDOUT_EVAL_SET,
) -> dict:
    """Evaluate a model on the fixed holdout set and return overall + per-language accuracy."""
    correct = 0
    by_lang: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    mistakes: list[dict] = []

    for text, gold_label, lang in eval_set:
        pred_label, conf = model.predict(text)
        by_lang[lang][1] += 1
        if pred_label == gold_label:
            correct += 1
            by_lang[lang][0] += 1
        else:
            mistakes.append(
                {"text": text, "expected": gold_label, "predicted": pred_label, "conf": round(conf, 2)}
            )

    total = len(eval_set)
    lang_summary = {
        lang: round(hits / count, 4) if count else 0.0
        for lang, (hits, count) in by_lang.items()
    }
    return {
        "overall_accuracy": round(correct / total, 4) if total else 0.0,
        "correct": correct,
        "total": total,
        "by_language": lang_summary,
        "mistakes": mistakes,
    }


def train_and_evaluate(
    trigger: str = "manual",
    eval_set: list[tuple[str, str, str]] = HOLDOUT_EVAL_SET,
) -> dict:
    """
    Train a candidate model on SEED_EXAMPLES + approved SQLite examples,
    test against HOLDOUT_EVAL_SET, and promote only if accuracy does not drop.
    """
    old_model = ensure_base_model()
    registry = _load_registry()

    approved_rows = memory_db.list_approved_training_examples(only_pending=False)
    pending_rows = [row for row in approved_rows if row["used_in_training"] == 0]
    training_pairs = list(SEED_EXAMPLES) + [(r["text"], r["label"]) for r in approved_rows]

    new_version = int(registry.get("next_version", old_model.version + 1))
    candidate = IntentClassifier.fit(training_pairs, version=new_version)

    old_eval = evaluate_model(old_model, eval_set=eval_set)
    new_eval = evaluate_model(candidate, eval_set=eval_set)

    old_acc = old_eval["overall_accuracy"]
    new_acc = new_eval["overall_accuracy"]
    examples_added = len(pending_rows)

    if new_acc >= old_acc:
        save_model_file(candidate)
        registry["previous_version"] = old_model.version
        registry["active_version"] = new_version
        registry["next_version"] = new_version + 1
        _save_registry(registry)

        memory_db.mark_examples_trained([int(r["id"]) for r in pending_rows])
        status = "promoted"
        active_version = new_version
    else:
        save_model_file(candidate, suffix="_rejected")
        registry["next_version"] = new_version + 1
        _save_registry(registry)
        status = "rolled_back"
        active_version = old_model.version

    details = {
        "trigger": trigger,
        "old_by_language": old_eval["by_language"],
        "new_by_language": new_eval["by_language"],
        "new_mistakes": new_eval["mistakes"],
    }
    memory_db.log_training_run(
        model_version=new_version,
        previous_version=old_model.version,
        examples_added=examples_added,
        total_examples=len(training_pairs),
        old_accuracy=old_acc,
        new_accuracy=new_acc,
        status=status,
        details_json=json.dumps(details),
    )

    return {
        "status": status,
        "trigger": trigger,
        "candidate_version": new_version,
        "active_version": active_version,
        "previous_version": registry.get("previous_version"),
        "examples_added": examples_added,
        "total_examples": len(training_pairs),
        "old_accuracy": old_acc,
        "new_accuracy": new_acc,
        "old_by_language": old_eval["by_language"],
        "new_by_language": new_eval["by_language"],
    }


def rollback_model() -> tuple[bool, str]:
    """Revert the active model to the previous saved version."""
    registry = _load_registry()
    prev_ver = registry.get("previous_version")
    curr_ver = registry.get("active_version")
    if prev_ver is None or not _model_path(prev_ver).exists():
        return False, "No previous model version is available to roll back to."

    registry["active_version"] = prev_ver
    registry["previous_version"] = curr_ver
    _save_registry(registry)
    return True, f"Rolled back active model from v{curr_ver} to v{prev_ver}."


def run_daily_training_if_due(now_utc: datetime | None = None) -> dict | None:
    """
    Check on launch whether approved corrections are pending and >= 24h (or a new local day)
    has passed since the last training run—handling laptops that were off at scheduled time.
    """
    ensure_base_model()
    pending = memory_db.list_approved_training_examples(only_pending=True)
    if not pending:
        return None

    last_run = memory_db.get_last_training_run()
    if last_run is None:
        return train_and_evaluate(trigger="daily_catchup")

    now = now_utc or datetime.now(timezone.utc)
    last_dt = datetime.fromisoformat(last_run["created_at"])
    elapsed_hours = (now - last_dt).total_seconds() / 3600.0
    if elapsed_hours >= 24.0 or last_dt.astimezone().date() < now.astimezone().date():
        return train_and_evaluate(trigger="daily_catchup")

    return None


def get_training_status() -> dict:
    """Return current active/previous versions, pending approved count, and recent runs."""
    ensure_base_model()
    registry = _load_registry()
    pending = memory_db.list_approved_training_examples(only_pending=True)
    all_approved = memory_db.list_approved_training_examples(only_pending=False)
    runs = memory_db.list_training_runs(limit=5)
    return {
        "active_version": registry.get("active_version"),
        "previous_version": registry.get("previous_version"),
        "pending_examples": len(pending),
        "total_approved_examples": len(all_approved),
        "recent_runs": [dict(r) for r in runs],
    }
