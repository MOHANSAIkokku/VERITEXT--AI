"""SQLite analysis history. Only summary metadata is stored — never the submitted text."""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from typing import Dict, List, Optional

from ..config import get_settings

_SCHEMA = """
CREATE TABLE IF NOT EXISTS analyses (
    analysis_id       TEXT PRIMARY KEY,
    document_name     TEXT,
    analyzed_at       TEXT NOT NULL,
    word_count        INTEGER NOT NULL,
    ai_probability    REAL NOT NULL,
    human_probability REAL NOT NULL,
    classification    TEXT NOT NULL,
    confidence        REAL NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_analyses_time ON analyses(analyzed_at DESC);
"""


@contextmanager
def _connect():
    path = get_settings().db_path
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    if not get_settings().history_enabled:
        return
    with _connect() as conn:
        conn.executescript(_SCHEMA)


def save_analysis(result: Dict) -> None:
    if not get_settings().history_enabled:
        return
    pred, doc = result["prediction"], result["document"]
    with _connect() as conn:
        conn.executescript(_SCHEMA)
        conn.execute(
            "INSERT OR REPLACE INTO analyses VALUES (?,?,?,?,?,?,?,?)",
            (
                result["analysis_id"], doc.get("filename"), result["analyzed_at"], doc["word_count"],
                pred["ai_probability"], pred["human_probability"], pred["classification"], pred["confidence"],
            ),
        )


def list_analyses(limit: int = 200) -> List[Dict]:
    if not get_settings().history_enabled:
        return []
    with _connect() as conn:
        conn.executescript(_SCHEMA)
        rows = conn.execute("SELECT * FROM analyses ORDER BY analyzed_at DESC LIMIT ?", (limit,)).fetchall()
    return [dict(r) for r in rows]


def get_analysis(analysis_id: str) -> Optional[Dict]:
    with _connect() as conn:
        conn.executescript(_SCHEMA)
        row = conn.execute("SELECT * FROM analyses WHERE analysis_id = ?", (analysis_id,)).fetchone()
    return dict(row) if row else None


def delete_analysis(analysis_id: str) -> bool:
    with _connect() as conn:
        conn.executescript(_SCHEMA)
        cur = conn.execute("DELETE FROM analyses WHERE analysis_id = ?", (analysis_id,))
        return cur.rowcount > 0


def clear_history() -> int:
    with _connect() as conn:
        conn.executescript(_SCHEMA)
        cur = conn.execute("DELETE FROM analyses")
        return cur.rowcount
