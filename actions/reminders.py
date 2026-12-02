# actions/reminders.py
from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime, date, time, timedelta, timezone
from typing import Optional, Dict, Any, List
from zoneinfo import ZoneInfo

from reminders.store import (
    create_reminder,
    list_reminders,
    cancel_reminder,
    cancel_by_title_time,
    get_reminder,
)

DEFAULT_TZ = "Europe/London"

@dataclass
class CreateResult:
    id: int
    due_utc: str

def _to_utc_iso(d: date, t: time, tz_name: str) -> str:
    """Combine local date+time in tz -> UTC ISO8601 Z."""
    tz = ZoneInfo(tz_name)
    local_dt = datetime(d.year, d.month, d.day, t.hour, t.minute, t.second, tzinfo=tz)
    utc_dt = local_dt.astimezone(timezone.utc).replace(microsecond=0)
    return utc_dt.isoformat().replace("+00:00", "Z")

def create(title: Optional[str], medication: Optional[str], *, due_utc_iso: Optional[str] = None,
           due_local_hm: Optional[str] = None, on_date: Optional[date] = None, tz_name: str = DEFAULT_TZ) -> CreateResult:
    """
    Create a reminder either with exact due_utc_iso or with a local 'HH[:MM][am/pm]' on a date (defaults today).
    """
    if due_utc_iso:
        # Parse strict ISO
        due_utc = datetime.fromisoformat(due_utc_iso.replace("Z", "+00:00"))
    else:
        if not due_local_hm:
            raise ValueError("Provide due_utc_iso or due_local_hm")
        if on_date is None:
            on_date = date.today()
        s = due_local_hm.strip().lower()

        # Simple HH[:MM] [am/pm]? parser
        hh, mm, ampm = None, 0, None
        import re
        m = re.match(r"^\s*(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\s*$", s)
        if not m:
            raise ValueError(f"Unrecognised time: {due_local_hm}")
        hh = int(m.group(1))
        mm = int(m.group(2) or "0")
        ampm = m.group(3)
        if ampm:
            if hh == 12:  # 12am -> 00, 12pm -> 12
                hh = 0 if ampm == "am" else 12
            elif ampm == "pm":
                hh += 12
        if not (0 <= hh <= 23 and 0 <= mm <= 59):
            raise ValueError("Time out of range")
        due_iso = _to_utc_iso(on_date, time(hh, mm, 0), tz_name)
        due_utc = datetime.fromisoformat(due_iso.replace("Z", "+00:00"))

    rid = create_reminder(title=title, medication=medication, due_utc=due_utc, tz=tz_name)
    return CreateResult(id=rid, due_utc=due_utc.replace(tzinfo=timezone.utc).isoformat().replace("+00:00", "Z"))

def list_pending(limit: int = 100) -> List[Dict[str, Any]]:
    return list_reminders(status="pending", limit=limit)

def cancel_by_id(rid: int) -> bool:
    return cancel_reminder(rid)

def cancel_fuzzy(title_contains: Optional[str] = None, due_utc_iso: Optional[str] = None) -> int:
    return cancel_by_title_time(title_contains=title_contains, due_utc_iso=due_utc_iso)

def get_one(rid: int) -> Optional[Dict[str, Any]]:
    return get_reminder(rid)
