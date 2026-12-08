"""Small SQLite layer. All queries are parameterised (no SQL injection)."""
import sqlite3
from contextlib import contextmanager


@contextmanager
def connect(path: str):
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        with conn:  # commits on success, rolls back on error
            yield conn
    finally:
        conn.close()


def init(path: str) -> None:
    with connect(path) as c:
        c.execute("""CREATE TABLE IF NOT EXISTS tickets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            text TEXT NOT NULL,
            category TEXT NOT NULL,
            confidence REAL NOT NULL,
            needs_review INTEGER NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""")


def insert(path: str, text: str, category: str, confidence: float, needs_review: bool) -> int:
    with connect(path) as c:
        cur = c.execute(
            "INSERT INTO tickets (text, category, confidence, needs_review) VALUES (?, ?, ?, ?)",
            (text, category, confidence, int(needs_review)),
        )
        return cur.lastrowid


def fetch(path: str, category: str | None = None) -> list[dict]:
    query, params = "SELECT * FROM tickets", ()
    if category:
        query, params = query + " WHERE category = ?", (category,)
    with connect(path) as c:
        return [dict(r) for r in c.execute(query + " ORDER BY id DESC", params)]


def stats(path: str) -> dict:
    with connect(path) as c:
        rows = c.execute("SELECT category, COUNT(*) AS n FROM tickets GROUP BY category")
        return {r["category"]: r["n"] for r in rows}
