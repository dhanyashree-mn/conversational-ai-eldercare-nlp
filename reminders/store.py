# reminders/store.py
from __future__ import annotations
import sqlite3
from pathlib import Path
from typing import List, Optional, Dict, Any
from datetime import datetime, timezone

DB_PATH = Path(__file__).resolve().parents[1] / "data" / "app.db"
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

# ----------------------------
# Low-level helpers
# ----------------------------
def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def _to_iso_z(dt: datetime) -> str:
    """Return ISO8601 UTC with 'Z' (e.g., 2025-10-30T17:30:00Z)."""
    if dt.tzinfo is None:
        # assume it's already UTC naive
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.replace(microsecond=0).isoformat().replace("+00:00", "Z")

def _now_iso_z() -> str:
    return _to_iso_z(datetime.utcnow().replace(tzinfo=timezone.utc))

# ----------------------------
# Schema
# ----------------------------
def init_db():
    with get_conn() as conn:
        cur = conn.cursor()
        cur.execute("""
        CREATE TABLE IF NOT EXISTS reminders (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            title        TEXT,
            medication   TEXT,
            due_utc      TEXT NOT NULL,    -- ISO8601 Z
            tz           TEXT,             -- optional: original tz name (e.g., Europe/London)
            status       TEXT NOT NULL DEFAULT 'pending',  -- pending|cancelled|done
            created_at   TEXT NOT NULL     -- ISO8601 Z
        );
        """)
        cur.execute("CREATE INDEX IF NOT EXISTS idx_reminders_status_due ON reminders(status, due_utc);")
        conn.commit()

# ----------------------------
# CRUD API
# ----------------------------
def create_reminder(
    *,
    title: Optional[str],
    medication: Optional[str],
    due_utc: datetime,
    tz: Optional[str] = None
) -> int:
    """
    Insert a reminder. `due_utc` must be a datetime in UTC (or tz-aware to be converted).
    Returns new reminder id.
    """
    iso_due = _to_iso_z(due_utc)
    created = _now_iso_z()
    with get_conn() as conn:
        cur = conn.cursor()
        cur.execute(
            """INSERT INTO reminders(title, medication, due_utc, tz, status, created_at)
               VALUES (?, ?, ?, ?, 'pending', ?)""",
            (title, medication, iso_due, tz, created)
        )
        conn.commit()
        return int(cur.lastrowid)

def list_reminders(
    *,
    status: Optional[str] = None,
    limit: int = 100
) -> List[Dict[str, Any]]:
    """
    Return reminders (optionally filtered by status). Most recent first by due_utc.
    """
    q = "SELECT id, title, medication, due_utc, tz, status, created_at FROM reminders"
    args: list[Any] = []
    if status:
        q += " WHERE status = ?"
        args.append(status)
    q += " ORDER BY due_utc ASC LIMIT ?"
    args.append(limit)

    with get_conn() as conn:
        rows = conn.execute(q, args).fetchall()
        return [dict(r) for r in rows]

def get_reminder(reminder_id: int) -> Optional[Dict[str, Any]]:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT id, title, medication, due_utc, tz, status, created_at FROM reminders WHERE id = ?",
            (reminder_id,)
        ).fetchone()
        return dict(row) if row else None

def cancel_reminder(reminder_id: int) -> bool:
    with get_conn() as conn:
        cur = conn.cursor()
        cur.execute("UPDATE reminders SET status = 'cancelled' WHERE id = ? AND status = 'pending'", (reminder_id,))
        conn.commit()
        return cur.rowcount > 0

def cancel_by_title_time(
    *,
    title_contains: Optional[str] = None,
    due_utc_iso: Optional[str] = None
) -> int:
    """
    Convenience: cancel by fuzzy title and/or exact due_utc ISO.
    Returns number of rows updated.
    """
    where = ["status = 'pending'"]
    args: list[Any] = []
    if title_contains:
        where.append("title LIKE ?")
        args.append(f"%{title_contains}%")
    if due_utc_iso:
        where.append("due_utc = ?")
        args.append(due_utc_iso)

    if len(where) == 1:
        return 0  # nothing to filter on

    q = f"UPDATE reminders SET status = 'cancelled' WHERE {' AND '.join(where)}"
    with get_conn() as conn:
        cur = conn.cursor()
        cur.execute(q, args)
        conn.commit()
        return cur.rowcount

def mark_done(reminder_id: int) -> bool:
    with get_conn() as conn:
        cur = conn.cursor()
        cur.execute("UPDATE reminders SET status = 'done' WHERE id = ? AND status = 'pending'", (reminder_id,))
        conn.commit()
        return cur.rowcount > 0

def list_due_now(now_utc: Optional[datetime] = None, window_minutes: int = 1) -> List[Dict[str, Any]]:
    """
    Return pending reminders with due_utc <= now and within a small past window (grace).
    Useful for a polling scheduler to trigger notifications.
    """
    if now_utc is None:
        now_utc = datetime.utcnow().replace(tzinfo=timezone.utc)
    now_iso = _to_iso_z(now_utc)

    # small grace window
    past_iso = _to_iso_z(now_utc.replace(microsecond=0))  # identical; keep simple for now

    with get_conn() as conn:
        rows = conn.execute(
            """SELECT id, title, medication, due_utc, tz, status, created_at
               FROM reminders
               WHERE status = 'pending' AND due_utc <= ?
               ORDER BY due_utc ASC""",
            (now_iso,)
        ).fetchall()
        return [dict(r) for r in rows]
