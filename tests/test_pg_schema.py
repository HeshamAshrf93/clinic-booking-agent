"""Checks the v2 PostgreSQL schema enforces the booking rules on its own.

Runs only when TEST_DATABASE_URL points at a throwaway Postgres database, e.g. the one from
`docker compose up db`:  TEST_DATABASE_URL=postgresql://clinic:<password>@localhost:5432/clinic
Each test runs inside a transaction that is rolled back, so the database is left unchanged.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

DSN = os.getenv("TEST_DATABASE_URL")
psycopg = pytest.importorskip("psycopg") if DSN else None
pytestmark = pytest.mark.skipif(not DSN, reason="TEST_DATABASE_URL not set")

DB_DIR = Path(__file__).resolve().parent.parent / "db"


@pytest.fixture()
def cur():
    with psycopg.connect(DSN, autocommit=True) as setup:
        setup.execute((DB_DIR / "01-schema.sql").read_text(encoding="utf-8"))
        setup.execute((DB_DIR / "02-seed.sql").read_text(encoding="utf-8"))
    conn = psycopg.connect(DSN)
    try:
        with conn.cursor() as c:
            yield c
    finally:
        conn.rollback()
        conn.close()


def _patient(cur, phone: str) -> int:
    cur.execute("INSERT INTO patients (phone) VALUES (%s) RETURNING id", (phone,))
    return cur.fetchone()[0]


def _book(cur, patient_id: int, start: str, end: str, doctor_id: int = 1) -> int:
    cur.execute(
        "INSERT INTO appointments (doctor_id, patient_id, patient_name, start_at, end_at)"
        " VALUES (%s, %s, 'Test Patient', %s, %s) RETURNING id",
        (doctor_id, patient_id, start, end),
    )
    return cur.fetchone()[0]


def test_seed_data_loaded(cur):
    cur.execute("SELECT count(*) FROM doctors")
    assert cur.fetchone()[0] == 3
    cur.execute("SELECT count(*) FROM schedules")
    assert cur.fetchone()[0] == 8


def test_same_slot_cannot_be_booked_twice(cur):
    a, b = _patient(cur, "201000000001"), _patient(cur, "201000000002")
    _book(cur, a, "2030-01-07 16:00+02", "2030-01-07 16:30+02")
    cur.execute("SAVEPOINT s")
    with pytest.raises(psycopg.errors.ExclusionViolation):
        _book(cur, b, "2030-01-07 16:00+02", "2030-01-07 16:30+02")
    cur.execute("ROLLBACK TO SAVEPOINT s")


def test_overlapping_times_are_refused(cur):
    a, b = _patient(cur, "201000000001"), _patient(cur, "201000000002")
    _book(cur, a, "2030-01-07 16:00+02", "2030-01-07 16:45+02")
    cur.execute("SAVEPOINT s")
    with pytest.raises(psycopg.errors.ExclusionViolation):
        _book(cur, b, "2030-01-07 16:30+02", "2030-01-07 17:00+02")
    cur.execute("ROLLBACK TO SAVEPOINT s")


def test_back_to_back_and_other_doctors_are_fine(cur):
    a = _patient(cur, "201000000001")
    _book(cur, a, "2030-01-07 16:00+02", "2030-01-07 16:30+02")
    _book(cur, a, "2030-01-07 16:30+02", "2030-01-07 17:00+02")  # ranges are [start, end)
    _book(cur, a, "2030-01-07 16:00+02", "2030-01-07 16:20+02", doctor_id=3)


def test_cancelled_slot_can_be_rebooked(cur):
    a, b = _patient(cur, "201000000001"), _patient(cur, "201000000002")
    first = _book(cur, a, "2030-01-07 16:00+02", "2030-01-07 16:30+02")
    cur.execute("UPDATE appointments SET status = 'cancelled', cancelled_at = now() WHERE id = %s", (first,))
    _book(cur, b, "2030-01-07 16:00+02", "2030-01-07 16:30+02")


@pytest.mark.parametrize(
    "sql, params",
    [
        ("INSERT INTO patients (phone) VALUES (%s)", ("not-a-phone",)),
        ("INSERT INTO appointments (doctor_id, patient_id, patient_name, start_at, end_at)"
         " VALUES (1, %s, 'X', '2030-01-07 16:00+02', '2030-01-07 16:30+02')", None),
        ("INSERT INTO schedules (doctor_id, weekday, start_time, end_time) VALUES (1, 7, '10:00', '12:00')", ()),
        ("INSERT INTO schedules (doctor_id, weekday, start_time, end_time) VALUES (1, 2, '12:00', '10:00')", ()),
    ],
    ids=["bad-phone", "name-too-short", "weekday-out-of-range", "end-before-start"],
)
def test_invalid_rows_are_rejected(cur, sql, params):
    if params is None:
        params = (_patient(cur, "201000000003"),)
    cur.execute("SAVEPOINT s")
    with pytest.raises(psycopg.errors.CheckViolation):
        cur.execute(sql, params)
    cur.execute("ROLLBACK TO SAVEPOINT s")
