"""The practice calendar in SQLite: opening hours, 30-minute slots, bookings, plus the call log and callbacks.

Booking rules are enforced in code AND in the database:
- only inside opening hours, on the 30-minute grid, inside the bookable window (two weeks)
- never in the past
- never twice: a partial UNIQUE index on (day, time) for booked appointments makes a double booking
  impossible even if two calls try at the same moment.
"""

from __future__ import annotations

import json
import random
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path

SLOT_MINUTES = 30
# weekday -> (open, close); the last slot starts 30 minutes before closing
OPENING_HOURS = {0: ("08:00", "18:00"), 1: ("08:00", "18:00"), 2: ("08:00", "18:00"), 3: ("08:00", "18:00"),
                 4: ("08:00", "14:00")}
WINDOW_DAYS = 14

SCHEMA = """
CREATE TABLE IF NOT EXISTS appointments (
    id INTEGER PRIMARY KEY,
    day TEXT NOT NULL,
    time TEXT NOT NULL,
    patient TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'booked' CHECK (status IN ('booked', 'cancelled')),
    source TEXT NOT NULL DEFAULT 'demo',
    updated_at TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS one_booking_per_slot ON appointments(day, time) WHERE status = 'booked';
CREATE TABLE IF NOT EXISTS calls (
    id INTEGER PRIMARY KEY,
    started_at TEXT NOT NULL,
    caller_id TEXT,
    source TEXT,
    language TEXT,
    outcome TEXT,
    summary TEXT,
    transcript TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS callbacks (
    id INTEGER PRIMARY KEY,
    call_id INTEGER REFERENCES calls(id),
    name TEXT,
    caller_id TEXT,
    reason TEXT NOT NULL,
    created_at TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open'
);
"""

DEMO_PATIENTS = ["Nora Ashby", "Elias Brandt", "Hanna Coldwell", "Finn Dorsey", "Sofia Eldridge", "Oskar Fenwick",
                 "Zoe Garland", "Leon Hartwell", "Ava Ingram", "Samir Jessop", "Ines Kirby", "Tomas Lindqvist",
                 "Maya Moreland", "Felix Norbury", "Aylin Oakes", "Jakob Pryce"]
# Fixed slots the demo calls rely on: True = booked (with this patient), False = must stay free
DEMO_FIXED = {
    ("2027-01-12", "09:00"): "Clara Redfern",
    ("2027-01-14", "08:30"): "Paul Thornbury",
    ("2027-01-14", "14:00"): "Nora Ashby",
    ("2027-01-12", "10:00"): None, ("2027-01-14", "15:30"): None, ("2027-01-15", "11:00"): None,
    ("2027-01-14", "09:00"): None, ("2027-01-15", "09:00"): None, ("2027-01-18", "08:00"): None,
}
FULL_DAY = "2027-01-13"  # Wednesday: fully booked in the demo


class BookingError(ValueError):
    """A booking rule was broken. `code` is one of: past, closed, outside_hours, off_grid, outside_window, taken,
    not_found."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass
class Appointment:
    id: int
    day: str
    time: str
    patient: str
    status: str = "booked"

    @property
    def when(self) -> datetime:
        return datetime.strptime(f"{self.day} {self.time}", "%Y-%m-%d %H:%M")


def slot_times(day: date) -> list[str]:
    """All slot start times of a day, or [] when the practice is closed."""
    hours = OPENING_HOURS.get(day.weekday())
    if not hours:
        return []
    start = datetime.combine(day, time.fromisoformat(hours[0]))
    end = datetime.combine(day, time.fromisoformat(hours[1]))
    out = []
    while start + timedelta(minutes=SLOT_MINUTES) <= end:
        out.append(start.strftime("%H:%M"))
        start += timedelta(minutes=SLOT_MINUTES)
    return out


class Calendar:
    def __init__(self, db_path: str | Path, now: datetime):
        self.db_path = str(db_path)
        self.now = now
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as con:
            con.executescript(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.db_path, timeout=10)
        con.row_factory = sqlite3.Row
        return con

    @property
    def window(self) -> tuple[date, date]:
        return self.now.date(), self.now.date() + timedelta(days=WINDOW_DAYS - 1)

    # ---------- rules ----------
    def check_slot(self, day: date, at: str) -> None:
        """Raise BookingError if (day, at) can't be booked. Doesn't check whether it's taken."""
        first, last = self.window
        when = datetime.combine(day, time.fromisoformat(at))
        if when <= self.now:
            raise BookingError("past", f"{day:%A %d %B} at {at} is in the past")
        if not (first <= day <= last):
            open_days = [first + timedelta(days=i) for i in range(WINDOW_DAYS)]
            last_open = max(d for d in open_days if d.weekday() in OPENING_HOURS)
            raise BookingError("outside_window", f"bookings are possible until {last_open:%A %d %B}")
        hours = OPENING_HOURS.get(day.weekday())
        if not hours:
            raise BookingError("closed", f"the practice is closed on {day:%A}s")
        if at not in slot_times(day):
            if hours[0] <= at < hours[1]:
                raise BookingError("off_grid", f"appointments start on the hour or half hour, e.g. {at[:2]}:00")
            raise BookingError("outside_hours", f"on {day:%A}s we are open from {hours[0]} to {hours[1]}")

    def check_day(self, day: date) -> None:
        """Raise BookingError if nothing can be booked on this day at all (past, outside the window, closed)."""
        first, last = self.window
        if day < first:
            raise BookingError("past", f"{day:%A %d %B} is in the past")
        if day > last:
            open_days = [first + timedelta(days=i) for i in range(WINDOW_DAYS)]
            last_open = max(d for d in open_days if d.weekday() in OPENING_HOURS)
            raise BookingError("outside_window", f"bookings are possible until {last_open:%A %d %B}")
        if day.weekday() not in OPENING_HOURS:
            raise BookingError("closed", f"the practice is closed on {day:%A}s")

    def is_free(self, day: date, at: str) -> bool:
        with closing(self._connect()) as con:
            row = con.execute("SELECT 1 FROM appointments WHERE day = ? AND time = ? AND status = 'booked'",
                              (day.isoformat(), at)).fetchone()
        return row is None

    def free_slots(self, day: date) -> list[str]:
        if day < self.now.date():
            return []
        with closing(self._connect()) as con:
            taken = {r[0] for r in con.execute(
                "SELECT time FROM appointments WHERE day = ? AND status = 'booked'", (day.isoformat(),))}
        return [t for t in slot_times(day)
                if t not in taken and datetime.combine(day, time.fromisoformat(t)) > self.now]

    def alternatives(self, day: date | None, at: str | None = None, limit: int = 3) -> list[tuple[date, str]]:
        """Free slots closest to the wish: on the same day around the time, otherwise the next open days."""
        first, last = self.window
        start = max(day or first, first)
        if day and first <= day <= last:
            free = self.free_slots(day)
            if free:
                if at:
                    target = int(at[:2]) * 60 + int(at[3:])
                    free = sorted(free, key=lambda t: (abs(int(t[:2]) * 60 + int(t[3:]) - target), t))[:limit]
                return [(day, t) for t in sorted(free[:limit])]
            start = day + timedelta(days=1)
        out: list[tuple[date, str]] = []
        current = start
        while current <= last and len(out) < limit:
            free = self.free_slots(current)
            if at:
                free = sorted(free, key=lambda t: abs(int(t[:2]) * 60 + int(t[3:]) - int(at[:2]) * 60))
            out += [(current, t) for t in sorted(free[: limit - len(out)])]
            current += timedelta(days=1)
        return out

    # ---------- actions ----------
    def book(self, patient: str, day: date, at: str, source: str = "agent") -> Appointment:
        self.check_slot(day, at)
        try:
            with closing(self._connect()) as con, con:
                cur = con.execute("INSERT INTO appointments (day, time, patient, source, updated_at) "
                                  "VALUES (?, ?, ?, ?, ?)", (day.isoformat(), at, patient, source, self._stamp()))
                return Appointment(cur.lastrowid, day.isoformat(), at, patient)
        except sqlite3.IntegrityError as err:
            raise BookingError("taken", f"{day:%A %d %B} at {at} is already taken") from err

    def find(self, patient: str) -> list[Appointment]:
        """Upcoming booked appointments for a name (case-insensitive)."""
        with closing(self._connect()) as con:
            rows = con.execute("SELECT id, day, time, patient, status FROM appointments "
                               "WHERE lower(patient) = lower(?) AND status = 'booked' ORDER BY day, time",
                               (patient.strip(),)).fetchall()
        return [a for a in (Appointment(**dict(r)) for r in rows) if a.when > self.now]

    def get(self, appointment_id: int) -> Appointment:
        with closing(self._connect()) as con:
            row = con.execute("SELECT id, day, time, patient, status FROM appointments WHERE id = ?",
                              (appointment_id,)).fetchone()
        if not row:
            raise BookingError("not_found", f"no appointment {appointment_id}")
        return Appointment(**dict(row))

    def reschedule(self, appointment_id: int, day: date, at: str) -> Appointment:
        old = self.get(appointment_id)
        if old.status != "booked":
            raise BookingError("not_found", "this appointment is not active")
        self.check_slot(day, at)
        try:
            with closing(self._connect()) as con, con:
                con.execute("UPDATE appointments SET day = ?, time = ?, updated_at = ? WHERE id = ?",
                            (day.isoformat(), at, self._stamp(), appointment_id))
        except sqlite3.IntegrityError as err:
            raise BookingError("taken", f"{day:%A %d %B} at {at} is already taken") from err
        return Appointment(appointment_id, day.isoformat(), at, old.patient)

    def cancel(self, appointment_id: int) -> Appointment:
        old = self.get(appointment_id)
        if old.status != "booked":
            raise BookingError("not_found", "this appointment is already cancelled")
        if old.when <= self.now:
            raise BookingError("past", "past appointments can't be cancelled")
        with closing(self._connect()) as con, con:
            con.execute("UPDATE appointments SET status = 'cancelled', updated_at = ? WHERE id = ?",
                        (self._stamp(), appointment_id))
        old.status = "cancelled"
        return old

    def day_view(self, day: date) -> list[dict]:
        """Every slot of a day with its status, for the app."""
        with closing(self._connect()) as con:
            booked = {r["time"]: r["patient"] for r in con.execute(
                "SELECT time, patient FROM appointments WHERE day = ? AND status = 'booked'", (day.isoformat(),))}
        return [{"time": t, "status": "booked" if t in booked else "free", "patient": booked.get(t, "")}
                for t in slot_times(day)]

    # ---------- call log ----------
    def log_call(self, caller_id: str | None, source: str, language: str, outcome: str, summary: str,
                 transcript: list[dict]) -> int:
        with closing(self._connect()) as con, con:
            cur = con.execute("INSERT INTO calls (started_at, caller_id, source, language, outcome, summary, "
                              "transcript) VALUES (?, ?, ?, ?, ?, ?, ?)",
                              (self._stamp(), caller_id, source, language, outcome, summary,
                               json.dumps(transcript, ensure_ascii=False)))
            return cur.lastrowid

    def log_callback(self, call_id: int | None, name: str | None, caller_id: str | None, reason: str) -> int:
        with closing(self._connect()) as con, con:
            cur = con.execute("INSERT INTO callbacks (call_id, name, caller_id, reason, created_at) "
                              "VALUES (?, ?, ?, ?, ?)", (call_id, name, caller_id, reason, self._stamp()))
            return cur.lastrowid

    def attach_callback(self, callback_id: int, call_id: int) -> None:
        with closing(self._connect()) as con, con:
            con.execute("UPDATE callbacks SET call_id = ? WHERE id = ?", (call_id, callback_id))

    def calls(self, limit: int = 50) -> list[dict]:
        with closing(self._connect()) as con:
            rows = con.execute("SELECT * FROM calls ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) | {"transcript": json.loads(r["transcript"])} for r in rows]

    def callbacks(self) -> list[dict]:
        with closing(self._connect()) as con:
            return [dict(r) for r in con.execute("SELECT * FROM callbacks ORDER BY id DESC")]

    def _stamp(self) -> str:
        return self.now.strftime("%Y-%m-%d %H:%M")


def build_demo_calendar(db_path: str | Path, now: datetime, seed: int = 7) -> Calendar:
    """A fresh demo calendar: two weeks of slots, about 40% booked, Wednesday 13 January fully booked."""
    path = Path(db_path)
    if path.exists():
        path.unlink()
    calendar = Calendar(path, now)
    rng = random.Random(seed)
    rows = []
    first, last = calendar.window
    day = first
    while day <= last:
        for at in slot_times(day):
            key = (day.isoformat(), at)
            if key in DEMO_FIXED:
                patient = DEMO_FIXED[key]
            elif day.isoformat() == FULL_DAY or rng.random() < 0.4:
                patient = rng.choice(DEMO_PATIENTS)
            else:
                patient = None
            if patient:
                rows.append((day.isoformat(), at, patient))
        day += timedelta(days=1)
    with closing(calendar._connect()) as con, con:
        con.executemany("INSERT INTO appointments (day, time, patient, source) VALUES (?, ?, ?, 'demo')", rows)
    return calendar
