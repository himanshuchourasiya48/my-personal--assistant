import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

DB_PATH = Path(__file__).resolve().parent / "assistant.db"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def get_connection(db_path: Path = DB_PATH) -> Iterator[sqlite3.Connection]:
    """Open, commit/rollback, and close a SQLite connection cleanly."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path = DB_PATH) -> None:
    """Create all Milestone 2 tables if they do not exist yet."""
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS tasks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS notes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                content TEXT NOT NULL,
                topic TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS preferences (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                pref_key TEXT UNIQUE NOT NULL,
                pref_value TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS training_examples (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                text TEXT NOT NULL,
                label TEXT NOT NULL,
                approved INTEGER NOT NULL DEFAULT 1,
                used_in_training INTEGER NOT NULL DEFAULT 0,
                source TEXT NOT NULL DEFAULT 'correction',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS training_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_version INTEGER NOT NULL,
                previous_version INTEGER,
                examples_added INTEGER NOT NULL,
                total_examples INTEGER NOT NULL,
                old_accuracy REAL NOT NULL,
                new_accuracy REAL NOT NULL,
                status TEXT NOT NULL,
                details_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )


# --- Tasks ---

def add_task(title: str, db_path: Path = DB_PATH) -> int:
    """Insert a new pending task and return its ID."""
    with get_connection(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO tasks (title, status, created_at) VALUES (?, 'pending', ?)",
            (title.strip(), _now_iso()),
        )
        return cur.lastrowid


def list_tasks(status: str | None = None, db_path: Path = DB_PATH) -> list[sqlite3.Row]:
    """Return tasks, optionally filtered by status ('pending' or 'done')."""
    with get_connection(db_path) as conn:
        if status:
            return conn.execute(
                "SELECT id, title, status, created_at FROM tasks WHERE status = ? ORDER BY id",
                (status,),
            ).fetchall()
        return conn.execute(
            "SELECT id, title, status, created_at FROM tasks ORDER BY id"
        ).fetchall()


def complete_task(task_id: int, db_path: Path = DB_PATH) -> bool:
    """Mark a task as done. Returns True if a row was updated."""
    with get_connection(db_path) as conn:
        cur = conn.execute(
            "UPDATE tasks SET status = 'done' WHERE id = ?",
            (task_id,),
        )
        return cur.rowcount > 0


def delete_task(task_id: int, db_path: Path = DB_PATH) -> bool:
    """Delete a task by ID. Returns True if deleted."""
    with get_connection(db_path) as conn:
        cur = conn.execute("DELETE FROM tasks WHERE id = ?", (task_id,))
        return cur.rowcount > 0


# --- Notes ---

def save_note(content: str, topic: str = "", db_path: Path = DB_PATH) -> int:
    """Save a note and return its ID."""
    with get_connection(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO notes (content, topic, created_at) VALUES (?, ?, ?)",
            (content.strip(), topic.strip(), _now_iso()),
        )
        return cur.lastrowid


def list_notes(limit: int = 20, db_path: Path = DB_PATH) -> list[sqlite3.Row]:
    """Return saved notes ordered by newest first."""
    with get_connection(db_path) as conn:
        return conn.execute(
            "SELECT id, content, topic, created_at FROM notes ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()


def delete_note(note_id: int, db_path: Path = DB_PATH) -> bool:
    """Delete a note by ID. Returns True if deleted."""
    with get_connection(db_path) as conn:
        cur = conn.execute("DELETE FROM notes WHERE id = ?", (note_id,))
        return cur.rowcount > 0


# --- Preferences (Editable Memory) ---

def set_preference(pref_key: str, pref_value: str, db_path: Path = DB_PATH) -> int:
    """Insert or update a preference by key and return its row ID."""
    clean_key = pref_key.strip().lower()
    clean_val = pref_value.strip()
    now = _now_iso()
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO preferences (pref_key, pref_value, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(pref_key) DO UPDATE SET
                pref_value = excluded.pref_value,
                updated_at = excluded.updated_at
            """,
            (clean_key, clean_val, now),
        )
        row = conn.execute(
            "SELECT id FROM preferences WHERE pref_key = ?",
            (clean_key,),
        ).fetchone()
        return int(row["id"])


def list_preferences(db_path: Path = DB_PATH) -> list[sqlite3.Row]:
    """Return all saved user preferences ordered by ID."""
    with get_connection(db_path) as conn:
        return conn.execute(
            "SELECT id, pref_key, pref_value, updated_at FROM preferences ORDER BY id"
        ).fetchall()


def update_preference(pref_id: int, new_value: str, db_path: Path = DB_PATH) -> bool:
    """Edit an existing preference's value by ID."""
    with get_connection(db_path) as conn:
        cur = conn.execute(
            "UPDATE preferences SET pref_value = ?, updated_at = ? WHERE id = ?",
            (new_value.strip(), _now_iso(), pref_id),
        )
        return cur.rowcount > 0


def delete_preference(pref_id: int, db_path: Path = DB_PATH) -> bool:
    """Delete a preference by ID."""
    with get_connection(db_path) as conn:
        cur = conn.execute("DELETE FROM preferences WHERE id = ?", (pref_id,))
        return cur.rowcount > 0


# --- Conversation History ---

def save_message(role: str, content: str, db_path: Path = DB_PATH) -> None:
    """Persist a single chat turn ('user' or 'assistant')."""
    with get_connection(db_path) as conn:
        conn.execute(
            "INSERT INTO messages (role, content, created_at) VALUES (?, ?, ?)",
            (role, content, _now_iso()),
        )


def get_recent_messages(limit: int = 16, db_path: Path = DB_PATH) -> list[dict]:
    """Return the most recent conversation turns in chronological order."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT role, content FROM messages ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [{"role": row["role"], "content": row["content"]} for row in reversed(rows)]


def clear_messages(db_path: Path = DB_PATH) -> None:
    """Delete saved conversation history."""
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM messages")


# --- Training Examples & Daily Training Runs ---

def add_training_example(
    text: str,
    label: str,
    approved: bool = True,
    source: str = "correction",
    db_path: Path = DB_PATH,
) -> int:
    """Save an explicitly approved training example (never private emails/chats by default)."""
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO training_examples (text, label, approved, used_in_training, source, created_at)
            VALUES (?, ?, ?, 0, ?, ?)
            """,
            (text.strip(), label.strip(), 1 if approved else 0, source, _now_iso()),
        )
        return cur.lastrowid


def list_approved_training_examples(
    only_pending: bool = False,
    db_path: Path = DB_PATH,
) -> list[sqlite3.Row]:
    """Return approved training examples, optionally filtering to unused ones."""
    with get_connection(db_path) as conn:
        if only_pending:
            return conn.execute(
                """
                SELECT id, text, label, used_in_training, source, created_at
                FROM training_examples
                WHERE approved = 1 AND used_in_training = 0
                ORDER BY id
                """
            ).fetchall()
        return conn.execute(
            """
            SELECT id, text, label, used_in_training, source, created_at
            FROM training_examples
            WHERE approved = 1
            ORDER BY id
            """
        ).fetchall()


def mark_examples_trained(example_ids: list[int], db_path: Path = DB_PATH) -> None:
    """Mark approved training examples as included in a promoted model."""
    if not example_ids:
        return
    placeholders = ",".join("?" for _ in example_ids)
    with get_connection(db_path) as conn:
        conn.execute(
            f"UPDATE training_examples SET used_in_training = 1 WHERE id IN ({placeholders})",
            example_ids,
        )


def log_training_run(
    model_version: int,
    previous_version: int | None,
    examples_added: int,
    total_examples: int,
    old_accuracy: float,
    new_accuracy: float,
    status: str,
    details_json: str,
    db_path: Path = DB_PATH,
) -> int:
    """Record a manual or daily training evaluation run."""
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO training_runs (
                model_version, previous_version, examples_added, total_examples,
                old_accuracy, new_accuracy, status, details_json, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                model_version,
                previous_version,
                examples_added,
                total_examples,
                old_accuracy,
                new_accuracy,
                status,
                details_json,
                _now_iso(),
            ),
        )
        return cur.lastrowid


def get_last_training_run(db_path: Path = DB_PATH) -> sqlite3.Row | None:
    """Return the most recent training run, or None if never trained."""
    with get_connection(db_path) as conn:
        return conn.execute(
            "SELECT * FROM training_runs ORDER BY id DESC LIMIT 1"
        ).fetchone()


def list_training_runs(limit: int = 10, db_path: Path = DB_PATH) -> list[sqlite3.Row]:
    """Return recent training runs newest first."""
    with get_connection(db_path) as conn:
        return conn.execute(
            "SELECT * FROM training_runs ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
