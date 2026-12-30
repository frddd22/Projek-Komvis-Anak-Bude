"""
SQLite persistence for Fruit Freshness Detection AI inspection history.
"""
import json
import os
import sqlite3
from datetime import datetime, timezone


def init_db(db_path):
    """Initialize SQLite schema if it does not exist yet."""
    parent = os.path.dirname(os.path.abspath(db_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS inspections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                source TEXT NOT NULL,
                filename TEXT,
                total INTEGER NOT NULL,
                fresh INTEGER NOT NULL,
                warning INTEGER NOT NULL DEFAULT 0,
                rotten INTEGER NOT NULL,
                fresh_ratio REAL NOT NULL,
                inference_ms REAL,
                mode TEXT,
                summary TEXT NOT NULL,
                detections_json TEXT NOT NULL
            )
            """
        )
        cols = {row[1] for row in conn.execute("PRAGMA table_info(inspections)").fetchall()}
        if "warning" not in cols:
            conn.execute("ALTER TABLE inspections ADD COLUMN warning INTEGER NOT NULL DEFAULT 0")
        conn.commit()


def save_inspection(
    db_path,
    *,
    source,
    total,
    fresh,
    rotten,
    fresh_ratio,
    inference_ms,
    mode,
    summary,
    detections,
    warning=0,
    filename=None,
):
    """Persist one inspection record and return its inserted row ID."""
    init_db(db_path)
    now_iso = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO inspections (
                created_at, source, filename, total, fresh, warning, rotten,
                fresh_ratio, inference_ms, mode, summary, detections_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now_iso,
                source,
                filename,
                int(total),
                int(fresh),
                int(warning),
                int(rotten),
                float(fresh_ratio),
                float(inference_ms) if inference_ms is not None else None,
                mode or "",
                summary,
                json.dumps(detections, ensure_ascii=False),
            ),
        )
        conn.commit()
        return cur.lastrowid


def list_inspections(db_path, limit=50):
    """Return recent inspection records ordered newest-first."""
    init_db(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT id, created_at, source, filename, total, fresh, warning, rotten,
                   fresh_ratio, inference_ms, mode, summary, detections_json
            FROM inspections
            ORDER BY id DESC
            LIMIT ?
            """,
            (int(limit),),
        ).fetchall()

        agg = conn.execute(
            """
            SELECT COUNT(*) AS total_inspections,
                   COALESCE(SUM(total), 0) AS total_fruits,
                   COALESCE(SUM(fresh), 0) AS total_fresh,
                   COALESCE(SUM(warning), 0) AS total_warning,
                   COALESCE(SUM(rotten), 0) AS total_rotten
            FROM inspections
            """
        ).fetchone()

    items = []
    for r in rows:
        items.append(
            {
                "id": r["id"],
                "created_at": r["created_at"],
                "source": r["source"],
                "filename": r["filename"],
                "total": r["total"],
                "fresh": r["fresh"],
                "warning": r["warning"],
                "rotten": r["rotten"],
                "fresh_ratio": r["fresh_ratio"],
                "inference_ms": r["inference_ms"],
                "mode": r["mode"],
                "summary": r["summary"],
                "detections": json.loads(r["detections_json"]),
            }
        )

    totals = {
        "total_inspections": int(agg["total_inspections"]),
        "total_fruits": int(agg["total_fruits"]),
        "total_fresh": int(agg["total_fresh"]),
        "total_warning": int(agg["total_warning"]),
        "total_rotten": int(agg["total_rotten"]),
    }
    return items, totals


def delete_inspection(db_path, item_id):
    """Delete a single inspection record and return (found, filename)."""
    init_db(db_path)
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            "SELECT filename FROM inspections WHERE id = ?",
            (int(item_id),),
        ).fetchone()
        if row is None:
            return False, None
        conn.execute("DELETE FROM inspections WHERE id = ?", (int(item_id),))
        conn.commit()
        return True, row[0]


def clear_inspections(db_path):
    """Delete all saved inspection records."""
    init_db(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.execute("DELETE FROM inspections")
        conn.commit()
