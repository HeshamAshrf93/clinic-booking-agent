"""PostgreSQL storage for v2, with the same domain methods as the SQLite `Database`.

The schema lives in db/01-schema.sql (docker compose loads it on first start; `init()` also
applies it, idempotently). Overlapping bookings are refused by the database itself through an
EXCLUDE constraint, so a race between two patients can never produce a double booking.
"""

from __future__ import annotations

import threading
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import psycopg
from psycopg.rows import dict_row

from .db import PROFILE_FIELDS, SlotTaken

DB_DIR = Path(__file__).resolve().parent.parent / "db"


class PostgresDatabase:
    def __init__(self, url: str) -> None:
        self.url = url
        # One connection guarded by a lock is plenty for one clinic; swap in a pool to scale out.
        self._conn = psycopg.connect(url, autocommit=True, row_factory=dict_row)
        self._lock = threading.Lock()

    def close(self) -> None:
        self._conn.close()

    def _all(self, sql: str, params: tuple = ()) -> list[dict[str, Any]]:
        with self._lock, self._conn.cursor() as cur:
            cur.execute(sql, params)
            return cur.fetchall() if cur.description else []

    def init(self, seed: bool = True) -> None:
        with self._lock:
            self._conn.execute((DB_DIR / "01-schema.sql").read_text(encoding="utf-8"))
            if seed:
                self._conn.execute((DB_DIR / "02-seed.sql").read_text(encoding="utf-8"))

    # ---- helpers ----------------------------------------------------------
    @staticmethod
    def _patient_id(cur, phone: str) -> int:
        cur.execute(
            "INSERT INTO patients (phone) VALUES (%s) ON CONFLICT (phone) DO UPDATE SET phone = EXCLUDED.phone RETURNING id",
            (phone,),
        )
        return cur.fetchone()["id"]

    @staticmethod
    def _insert_appointment(cur, doctor_id: int, patient_id: int, name: str, start: datetime, end: datetime) -> int:
        try:
            with cur.connection.transaction():  # savepoint: a refused insert doesn't poison the outer tx
                cur.execute(
                    "INSERT INTO appointments (doctor_id, patient_id, patient_name, start_at, end_at)"
                    " VALUES (%s, %s, %s, %s, %s) RETURNING id",
                    (doctor_id, patient_id, name, start, end),
                )
                return cur.fetchone()["id"]
        except (psycopg.errors.ExclusionViolation, psycopg.errors.UniqueViolation) as exc:
            raise SlotTaken from exc

    # ---- clinic data --------------------------------------------------------
    def get_doctor(self, doctor_id: int) -> dict[str, Any] | None:
        rows = self._all("SELECT * FROM doctors WHERE id = %s AND active", (doctor_id,))
        return rows[0] if rows else None

    def list_doctors(self) -> list[dict[str, Any]]:
        return self._all(
            "SELECT d.*, COALESCE(array_agg(DISTINCT s.weekday ORDER BY s.weekday)"
            "   FILTER (WHERE s.weekday IS NOT NULL), '{}') AS working_days"
            " FROM doctors d LEFT JOIN schedules s ON s.doctor_id = d.id"
            " WHERE d.active GROUP BY d.id ORDER BY d.id"
        )

    def schedule_blocks(self, doctor_id: int, weekday: int) -> list[dict[str, Any]]:
        rows = self._all(
            "SELECT start_time, end_time, slot_minutes FROM schedules WHERE doctor_id = %s AND weekday = %s"
            " ORDER BY start_time",
            (doctor_id, weekday),
        )
        return [{**r, "start_time": r["start_time"].strftime("%H:%M"), "end_time": r["end_time"].strftime("%H:%M")}
                for r in rows]

    def is_day_off(self, doctor_id: int, day: date) -> bool:
        return bool(self._all(
            "SELECT 1 FROM schedule_exceptions WHERE day = %s AND (doctor_id IS NULL OR doctor_id = %s) LIMIT 1",
            (day, doctor_id),
        ))

    def booked_starts(self, doctor_id: int, day: date) -> set[datetime]:
        # The caller's day is clinic-local; fetch a day either side and let the caller compare
        # exact datetimes, so no time-zone arithmetic depends on the server's zone.
        rows = self._all(
            "SELECT start_at FROM appointments WHERE doctor_id = %s AND status = 'booked'"
            " AND start_at >= %s::date AND start_at < %s::date",
            (doctor_id, day - timedelta(days=1), day + timedelta(days=2)),
        )
        return {r["start_at"] for r in rows}

    def upcoming_for_patient(self, phone: str, now: datetime) -> list[dict[str, Any]]:
        return self._all(
            "SELECT a.id, a.doctor_id, a.start_at, a.patient_name, d.name_en, d.name_ar, d.specialty"
            " FROM appointments a JOIN doctors d ON d.id = a.doctor_id JOIN patients p ON p.id = a.patient_id"
            " WHERE p.phone = %s AND a.status = 'booked' AND a.start_at > %s ORDER BY a.start_at",
            (phone, now),
        )

    def create_appointment(self, doctor_id: int, phone: str, name: str, start: datetime, end: datetime) -> int:
        with self._lock, self._conn.transaction(), self._conn.cursor() as cur:
            return self._insert_appointment(cur, doctor_id, self._patient_id(cur, phone), name, start, end)

    def cancel_appointment(self, appointment_id: int, phone: str) -> bool:
        with self._lock, self._conn.cursor() as cur:
            cur.execute(
                "UPDATE appointments a SET status = 'cancelled', cancelled_at = now() FROM patients p"
                " WHERE a.id = %s AND a.patient_id = p.id AND p.phone = %s AND a.status = 'booked'",
                (appointment_id, phone),
            )
            return cur.rowcount == 1

    def reschedule_appointment(self, appointment_id: int, phone: str, start: datetime, end: datetime) -> int:
        """Cancel the old booking and create the new one in one transaction: never both, never neither."""
        with self._lock, self._conn.transaction(), self._conn.cursor() as cur:
            cur.execute(
                "SELECT a.doctor_id, a.patient_id, a.patient_name FROM appointments a JOIN patients p ON p.id = a.patient_id"
                " WHERE a.id = %s AND p.phone = %s AND a.status = 'booked' FOR UPDATE OF a",
                (appointment_id, phone),
            )
            old = cur.fetchone()
            if old is None:
                raise LookupError("appointment not found")
            cur.execute(
                "UPDATE appointments SET status = 'cancelled', cancelled_at = now() WHERE id = %s", (appointment_id,)
            )
            return self._insert_appointment(cur, old["doctor_id"], old["patient_id"], old["patient_name"], start, end)

    def add_handoff(self, phone: str, reason: str) -> None:
        with self._lock, self._conn.transaction(), self._conn.cursor() as cur:
            cur.execute("INSERT INTO handoffs (patient_id, reason) VALUES (%s, %s)",
                        (self._patient_id(cur, phone), reason[:300]))

    # ---- patient memory -----------------------------------------------------
    def get_profile(self, phone: str) -> dict[str, Any]:
        rows = self._all("SELECT full_name, preferred_lang, last_doctor_id FROM patients WHERE phone = %s", (phone,))
        return {k: v for k, v in rows[0].items() if v is not None} if rows else {}

    def save_profile(self, phone: str, **fields: Any) -> None:
        fields = {k: v for k, v in fields.items() if v is not None and k in PROFILE_FIELDS}
        if not fields:
            return
        sets = ", ".join(f"{k} = %s" for k in fields)
        with self._lock, self._conn.transaction(), self._conn.cursor() as cur:
            pid = self._patient_id(cur, phone)
            cur.execute(f"UPDATE patients SET {sets}, updated_at = now() WHERE id = %s", (*fields.values(), pid))

    def forget_patient(self, phone: str) -> None:
        """Erase what we remember (profile, chat history). Appointments stay: they are the clinic's records."""
        with self._lock, self._conn.transaction(), self._conn.cursor() as cur:
            cur.execute(
                "UPDATE patients SET full_name = NULL, preferred_lang = NULL, last_doctor_id = NULL, updated_at = now()"
                " WHERE phone = %s RETURNING id",
                (phone,),
            )
            row = cur.fetchone()
            if row:
                cur.execute("DELETE FROM messages WHERE patient_id = %s", (row["id"],))

    # ---- chat history -------------------------------------------------------
    def add_message(self, phone: str, role: str, text: str) -> None:
        with self._lock, self._conn.transaction(), self._conn.cursor() as cur:
            cur.execute("INSERT INTO messages (patient_id, role, text) VALUES (%s, %s, %s)",
                        (self._patient_id(cur, phone), role, text[:4096]))

    def recent_messages(self, phone: str, limit: int = 12) -> list[dict]:
        rows = self._all(
            "SELECT m.role, m.text FROM messages m JOIN patients p ON p.id = m.patient_id"
            " WHERE p.phone = %s ORDER BY m.id DESC LIMIT %s",
            (phone, limit),
        )
        return [{"role": r["role"], "text": r["text"]} for r in reversed(rows)]

    def user_messages_last_hour(self, phone: str) -> int:
        rows = self._all(
            "SELECT count(*) AS n FROM messages m JOIN patients p ON p.id = m.patient_id"
            " WHERE p.phone = %s AND m.role = 'user' AND m.created_at >= now() - interval '1 hour'",
            (phone,),
        )
        return int(rows[0]["n"])

    def mark_processed(self, message_id: str) -> bool:
        """Return True the first time a WhatsApp message id is seen, False on a retry."""
        rows = self._all(
            "INSERT INTO processed_messages (message_id) VALUES (%s) ON CONFLICT DO NOTHING RETURNING message_id",
            (message_id,),
        )
        return bool(rows)
