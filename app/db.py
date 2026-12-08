"""Storage behind one interface, two engines.

`Database` (SQLite) is the zero-setup default for local runs and tests. `PostgresDatabase`
(app/db_pg.py) is the v2 production store. Both expose the same domain methods
(get_doctor, create_appointment, ...), so the tools never contain SQL and never know which
engine they run on. `open_database(settings)` picks one from DATABASE_URL.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import date, datetime
from typing import Any, Iterator


PROFILE_FIELDS = ("full_name", "preferred_lang", "last_doctor_id")


class SlotTaken(Exception):
    """The slot was booked by someone else (the database refused the insert)."""

SCHEMA = """
CREATE TABLE IF NOT EXISTS doctors (
    id          INTEGER PRIMARY KEY,
    name_en     TEXT NOT NULL,
    name_ar     TEXT NOT NULL,
    specialty   TEXT NOT NULL,
    fee_egp     INTEGER NOT NULL
);

-- One row per working block. weekday: 0 = Monday ... 6 = Sunday (Python's convention).
CREATE TABLE IF NOT EXISTS schedules (
    doctor_id   INTEGER NOT NULL REFERENCES doctors(id),
    weekday     INTEGER NOT NULL CHECK (weekday BETWEEN 0 AND 6),
    start_time  TEXT NOT NULL,   -- HH:MM
    end_time    TEXT NOT NULL,   -- HH:MM
    slot_minutes INTEGER NOT NULL DEFAULT 30
);

CREATE TABLE IF NOT EXISTS appointments (
    id            INTEGER PRIMARY KEY,
    doctor_id     INTEGER NOT NULL REFERENCES doctors(id),
    start_at      TEXT NOT NULL,          -- ISO 8601, clinic local time with offset
    patient_phone TEXT NOT NULL,
    patient_name  TEXT NOT NULL,
    status        TEXT NOT NULL DEFAULT 'booked' CHECK (status IN ('booked', 'cancelled')),
    created_at    TEXT NOT NULL DEFAULT (datetime('now'))
);

-- The database itself refuses a second active booking for the same doctor and time,
-- even if two messages race each other.
CREATE UNIQUE INDEX IF NOT EXISTS one_booking_per_slot
    ON appointments (doctor_id, start_at) WHERE status = 'booked';

CREATE TABLE IF NOT EXISTS messages (
    id          INTEGER PRIMARY KEY,
    phone       TEXT NOT NULL,
    role        TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    text        TEXT NOT NULL,
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS messages_by_phone ON messages (phone, id);

CREATE TABLE IF NOT EXISTS handoffs (
    id          INTEGER PRIMARY KEY,
    phone       TEXT NOT NULL,
    reason      TEXT NOT NULL,
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);

-- Long-term memory about a patient, learned in code (never invented by the model).
CREATE TABLE IF NOT EXISTS patient_profiles (
    phone           TEXT PRIMARY KEY,
    full_name       TEXT,
    preferred_lang  TEXT CHECK (preferred_lang IN ('ar', 'en')),
    last_doctor_id  INTEGER REFERENCES doctors(id),
    updated_at      TEXT NOT NULL DEFAULT (datetime('now'))
);

-- Days off: one doctor's leave, or the whole clinic closed (doctor_id NULL).
CREATE TABLE IF NOT EXISTS schedule_exceptions (
    id         INTEGER PRIMARY KEY,
    doctor_id  INTEGER REFERENCES doctors(id),
    day        TEXT NOT NULL,          -- YYYY-MM-DD
    reason     TEXT NOT NULL DEFAULT ''
);

-- WhatsApp may deliver the same webhook more than once.
CREATE TABLE IF NOT EXISTS processed_messages (
    message_id  TEXT PRIMARY KEY,
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);
"""

SEED_DOCTORS = [
    (1, "Dr. Mona Hassan", "د. منى حسن", "Dentistry", 400),
    (2, "Dr. Karim Adel", "د. كريم عادل", "Physiotherapy", 350),
    (3, "Dr. Sara Fathy", "د. سارة فتحي", "Dermatology", 500),
]

# Clinic is closed on Friday (weekday 4).
SEED_SCHEDULES = [
    # Dentistry: Sat, Mon, Wed evenings
    (1, 5, "16:00", "21:00", 30), (1, 0, "16:00", "21:00", 30), (1, 2, "16:00", "21:00", 30),
    # Physiotherapy: Sun, Tue, Thu, 45-minute sessions
    (2, 6, "10:00", "16:00", 45), (2, 1, "10:00", "16:00", 45), (2, 3, "10:00", "16:00", 45),
    # Dermatology: Sat and Tue
    (3, 5, "12:00", "17:00", 20), (3, 1, "17:00", "21:00", 20),
]


class Database:
    def __init__(self, path: str) -> None:
        self.path = path
        # A single shared connection keeps ":memory:" databases alive for tests.
        self._conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            yield self._conn
        except Exception:
            self._conn.execute("ROLLBACK")
            raise
        else:
            self._conn.execute("COMMIT")

    def query(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        return self._conn.execute(sql, params).fetchall()

    def execute(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        return self._conn.execute(sql, params)

    def init(self, seed: bool = True) -> None:
        self._conn.executescript(SCHEMA)
        if seed and not self.query("SELECT 1 FROM doctors LIMIT 1"):
            with self.tx() as c:
                c.executemany("INSERT INTO doctors VALUES (?, ?, ?, ?, ?)", SEED_DOCTORS)
                c.executemany(
                    "INSERT INTO schedules (doctor_id, weekday, start_time, end_time, slot_minutes)"
                    " VALUES (?, ?, ?, ?, ?)",
                    SEED_SCHEDULES,
                )

    # ---- clinic data --------------------------------------------------
    def get_doctor(self, doctor_id: int) -> dict[str, Any] | None:
        rows = self.query("SELECT * FROM doctors WHERE id = ?", (doctor_id,))
        return dict(rows[0]) if rows else None

    def list_doctors(self) -> list[dict[str, Any]]:
        doctors = []
        for d in self.query("SELECT * FROM doctors ORDER BY id"):
            days = self.query("SELECT DISTINCT weekday FROM schedules WHERE doctor_id = ? ORDER BY weekday", (d["id"],))
            doctors.append({**dict(d), "working_days": [r["weekday"] for r in days]})
        return doctors

    def schedule_blocks(self, doctor_id: int, weekday: int) -> list[dict[str, Any]]:
        rows = self.query(
            "SELECT start_time, end_time, slot_minutes FROM schedules WHERE doctor_id = ? AND weekday = ?",
            (doctor_id, weekday),
        )
        return [dict(r) for r in rows]

    def is_day_off(self, doctor_id: int, day: date) -> bool:
        rows = self.query(
            "SELECT 1 FROM schedule_exceptions WHERE day = ? AND (doctor_id IS NULL OR doctor_id = ?) LIMIT 1",
            (day.isoformat(), doctor_id),
        )
        return bool(rows)

    def booked_starts(self, doctor_id: int, day: date) -> set[datetime]:
        rows = self.query(
            "SELECT start_at FROM appointments WHERE doctor_id = ? AND status = 'booked' AND start_at LIKE ?",
            (doctor_id, f"{day.isoformat()}%"),
        )
        return {datetime.fromisoformat(r["start_at"]) for r in rows}

    def upcoming_for_patient(self, phone: str, now: datetime) -> list[dict[str, Any]]:
        rows = self.query(
            "SELECT a.id, a.doctor_id, a.start_at, a.patient_name, d.name_en, d.name_ar, d.specialty"
            " FROM appointments a JOIN doctors d ON d.id = a.doctor_id"
            " WHERE a.patient_phone = ? AND a.status = 'booked' ORDER BY a.start_at",
            (phone,),
        )
        out = [{**dict(r), "start_at": datetime.fromisoformat(r["start_at"])} for r in rows]
        return [r for r in out if r["start_at"] > now]

    def _insert_appointment(self, c, doctor_id: int, phone: str, name: str, start: datetime) -> int:
        try:
            cur = c.execute(
                "INSERT INTO appointments (doctor_id, start_at, patient_phone, patient_name) VALUES (?, ?, ?, ?)",
                (doctor_id, start.isoformat(), phone, name),
            )
        except sqlite3.IntegrityError as exc:
            raise SlotTaken from exc
        return int(cur.lastrowid)

    def create_appointment(self, doctor_id: int, phone: str, name: str, start: datetime, end: datetime) -> int:
        # SQLite keeps v1's one-booking-per-start rule; Postgres also checks end times.
        with self.tx() as c:
            return self._insert_appointment(c, doctor_id, phone, name, start)

    def cancel_appointment(self, appointment_id: int, phone: str) -> bool:
        cur = self.execute(
            "UPDATE appointments SET status = 'cancelled' WHERE id = ? AND patient_phone = ? AND status = 'booked'",
            (appointment_id, phone),
        )
        return cur.rowcount == 1

    def reschedule_appointment(self, appointment_id: int, phone: str, start: datetime, end: datetime) -> int:
        """Cancel the old booking and create the new one in one transaction: never both, never neither."""
        with self.tx() as c:
            old = c.execute(
                "SELECT doctor_id, patient_name FROM appointments WHERE id = ? AND patient_phone = ? AND status = 'booked'",
                (appointment_id, phone),
            ).fetchone()
            if old is None:
                raise LookupError("appointment not found")
            c.execute("UPDATE appointments SET status = 'cancelled' WHERE id = ?", (appointment_id,))
            return self._insert_appointment(c, old["doctor_id"], phone, old["patient_name"], start)

    def add_handoff(self, phone: str, reason: str) -> None:
        self.execute("INSERT INTO handoffs (phone, reason) VALUES (?, ?)", (phone, reason[:300]))

    # ---- patient memory ------------------------------------------------
    def get_profile(self, phone: str) -> dict[str, Any]:
        rows = self.query(
            "SELECT full_name, preferred_lang, last_doctor_id FROM patient_profiles WHERE phone = ?", (phone,)
        )
        return {k: v for k, v in dict(rows[0]).items() if v is not None} if rows else {}

    def save_profile(self, phone: str, **fields: Any) -> None:
        """Upsert only the given fields (full_name, preferred_lang, last_doctor_id); None = leave as is."""
        fields = {k: v for k, v in fields.items() if v is not None and k in PROFILE_FIELDS}
        if not fields:
            return
        cols = ", ".join(fields)
        updates = ", ".join(f"{k} = excluded.{k}" for k in fields)
        self.execute(
            f"INSERT INTO patient_profiles (phone, {cols}) VALUES (?, {', '.join('?' for _ in fields)})"
            f" ON CONFLICT(phone) DO UPDATE SET {updates}, updated_at = datetime('now')",
            (phone, *fields.values()),
        )

    def forget_patient(self, phone: str) -> None:
        """Erase what we remember (profile, chat history). Appointments stay: they are the clinic's records."""
        with self.tx() as c:
            c.execute("DELETE FROM patient_profiles WHERE phone = ?", (phone,))
            c.execute("DELETE FROM messages WHERE phone = ?", (phone,))

    # ---- chat history -------------------------------------------------
    def add_message(self, phone: str, role: str, text: str) -> None:
        self.execute("INSERT INTO messages (phone, role, text) VALUES (?, ?, ?)", (phone, role, text[:4096]))

    def recent_messages(self, phone: str, limit: int = 12) -> list[dict]:
        rows = self.query(
            "SELECT role, text FROM messages WHERE phone = ? ORDER BY id DESC LIMIT ?", (phone, limit)
        )
        return [{"role": r["role"], "text": r["text"]} for r in reversed(rows)]

    def user_messages_last_hour(self, phone: str) -> int:
        row = self.query(
            "SELECT COUNT(*) AS n FROM messages WHERE phone = ? AND role = 'user'"
            " AND created_at >= datetime('now', '-1 hour')",
            (phone,),
        )[0]
        return int(row["n"])

    def mark_processed(self, message_id: str) -> bool:
        """Return True the first time a WhatsApp message id is seen, False on a retry."""
        try:
            self.execute("INSERT INTO processed_messages (message_id) VALUES (?)", (message_id,))
            return True
        except sqlite3.IntegrityError:
            return False


def open_database(settings) -> Any:
    """DATABASE_URL set → PostgreSQL (v2); otherwise the SQLite file at DB_PATH."""
    url = getattr(settings, "database_url", "")
    if url:
        from .db_pg import PostgresDatabase

        return PostgresDatabase(url)
    return Database(settings.db_path)
