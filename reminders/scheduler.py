# reminders/scheduler.py
from __future__ import annotations
import time
from threading import Thread, Event
from typing import Callable, Optional
from datetime import datetime, timezone

from reminders.store import list_due_now, mark_done

class ReminderScheduler:
    def __init__(self, on_due: Callable[[dict], None], interval_seconds: int = 30):
        """
        on_due(reminder_dict) will be called for each reminder that becomes due.
        """
        self.on_due = on_due
        self.interval_seconds = interval_seconds
        self._stop = Event()
        self._thread: Optional[Thread] = None

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = Thread(target=self._run, name="ReminderScheduler", daemon=True)
        self._thread.start()

    def stop(self, timeout: Optional[float] = 2.0):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=timeout)

    def _run(self):
        while not self._stop.is_set():
            try:
                now = datetime.utcnow().replace(tzinfo=timezone.utc)
                due = list_due_now(now_utc=now)
                for r in due:
                    # notify
                    try:
                        self.on_due(r)
                    except Exception:
                        # keep going even if callback fails
                        pass
                    # mark as done so it won't fire again
                    try:
                        mark_done(r["id"])
                    except Exception:
                        pass
            except Exception:
                # swallow errors to keep the loop alive
                pass

            # sleep in small chunks so stop() is responsive
            for _ in range(self.interval_seconds):
                if self._stop.is_set():
                    break
                time.sleep(1)
