"""Business rules live in code. These tests prove the model can't talk its way around them."""

import pytest

from app.tools import ClinicTools

from .conftest import CAIRO

ALICE = "201000000001"
BOB = "201000000002"
MONDAY_4PM = "2026-11-02T16:00:00+02:00"


@pytest.fixture
def db(any_db):
    """Every test in this file runs on SQLite and, when TEST_DATABASE_URL is set, on PostgreSQL."""
    return any_db


def tools_for(db, phone, now):
    return ClinicTools(db, phone, CAIRO, now=now)


def test_slots_follow_the_doctors_schedule(db, now):
    result = tools_for(db, ALICE, now).find_available_slots(1, "2026-11-02")
    assert result["ok"]
    assert result["slots"][0] == {"start_at": MONDAY_4PM, "time": "16:00"}
    assert len(result["slots"]) == 8 and result["more_available"]


def test_day_off_returns_no_slots(db, now):
    result = tools_for(db, ALICE, now).find_available_slots(1, "2026-11-06")  # Friday
    assert result["ok"] and result["slots"] == []


def test_past_and_far_dates_rejected(db, now):
    t = tools_for(db, ALICE, now)
    assert not t.find_available_slots(1, "2026-10-01")["ok"]
    assert not t.find_available_slots(1, "2027-06-01")["ok"]
    assert not t.find_available_slots(1, "next monday")["ok"]


def test_booking_removes_slot_and_blocks_double_booking(db, now):
    alice, bob = tools_for(db, ALICE, now), tools_for(db, BOB, now)
    booked = alice.book_appointment(1, MONDAY_4PM, "Alice Samir")
    assert booked["ok"]

    starts = [s["start_at"] for s in bob.find_available_slots(1, "2026-11-02")["slots"]]
    assert MONDAY_4PM not in starts

    again = bob.book_appointment(1, MONDAY_4PM, "Bob Nabil")
    assert not again["ok"] and "taken" in again["error"]


def test_cannot_book_invented_or_past_times(db, now):
    t = tools_for(db, ALICE, now)
    assert not t.book_appointment(1, "2026-11-02T16:10:00+02:00", "Alice Samir")["ok"]  # not a slot
    assert not t.book_appointment(1, "2026-11-02T03:00:00+02:00", "Alice Samir")["ok"]  # clinic closed
    assert not t.book_appointment(1, "2026-10-26T16:00:00+02:00", "Alice Samir")["ok"]  # past
    assert not t.book_appointment(99, MONDAY_4PM, "Alice Samir")["ok"]  # no such doctor
    assert not t.book_appointment(1, MONDAY_4PM, "")["ok"]  # no name


def test_limit_of_active_bookings_per_patient(db, now):
    t = tools_for(db, ALICE, now)
    assert t.book_appointment(1, "2026-11-02T16:00:00+02:00", "Alice Samir")["ok"]
    assert t.book_appointment(1, "2026-11-02T16:30:00+02:00", "Alice Samir")["ok"]
    third = t.book_appointment(1, "2026-11-02T17:00:00+02:00", "Alice Samir")
    assert not third["ok"]


def test_patient_cannot_see_or_cancel_someone_elses_booking(db, now):
    alice, bob = tools_for(db, ALICE, now), tools_for(db, BOB, now)
    appt_id = alice.book_appointment(1, MONDAY_4PM, "Alice Samir")["appointment"]["appointment_id"]

    assert bob.list_my_appointments()["appointments"] == []
    attempt = bob.cancel_appointment(appt_id)
    assert not attempt["ok"]
    assert len(alice.list_my_appointments()["appointments"]) == 1

    assert alice.cancel_appointment(appt_id)["ok"]
    assert alice.list_my_appointments()["appointments"] == []
    # The slot is free again
    starts = [s["start_at"] for s in bob.find_available_slots(1, "2026-11-02")["slots"]]
    assert MONDAY_4PM in starts


def test_unknown_tool_and_bad_args_fail_safely(db, now):
    t = tools_for(db, ALICE, now)
    assert not t.call("drop_database", {})["ok"]
    assert not t.call("book_appointment", {"doctor_id": 1})["ok"]
    assert not t.call("cancel_appointment", {"appointment_id": "abc"})["ok"]


def test_find_next_available_skips_days_off_in_one_call(db, now):
    t = tools_for(db, ALICE, now)  # now = Sunday 1 Nov 09:00; dentist works Sat, Mon, Wed
    result = t.find_next_available(1)
    assert result["ok"]
    assert [d["date"] for d in result["next_days"]] == ["2026-11-02", "2026-11-04", "2026-11-07"]
    assert result["next_days"][0]["slots"][0]["start_at"] == MONDAY_4PM
    # A slot it returns can be booked as is
    assert t.book_appointment(1, result["next_days"][0]["slots"][0]["start_at"], "Alice Samir")["ok"]
    assert t.call("find_next_available", {"doctor_id": 1, "from_date": "nope"})["ok"] is False


# ---- reschedule ------------------------------------------------------------------

def test_reschedule_moves_the_booking_and_frees_the_old_slot(db, now):
    alice, bob = tools_for(db, ALICE, now), tools_for(db, BOB, now)
    appt = alice.book_appointment(1, MONDAY_4PM, "Alice Samir")["appointment"]["appointment_id"]

    moved = alice.reschedule_appointment(appt, "2026-11-04T17:00:00+02:00")  # Wednesday
    assert moved["ok"]
    assert moved["appointment"]["old_start_at"] == MONDAY_4PM
    assert moved["appointment"]["patient_name"] == "Alice Samir"

    mine = alice.list_my_appointments()["appointments"]
    assert [a["start_at"] for a in mine] == ["2026-11-04T17:00:00+02:00"]
    assert MONDAY_4PM in [s["start_at"] for s in bob.find_available_slots(1, "2026-11-02")["slots"]]


def test_reschedule_into_a_taken_slot_keeps_the_original(db, now):
    alice, bob = tools_for(db, ALICE, now), tools_for(db, BOB, now)
    appt = alice.book_appointment(1, MONDAY_4PM, "Alice Samir")["appointment"]["appointment_id"]
    assert bob.book_appointment(1, "2026-11-02T16:30:00+02:00", "Bob Nabil")["ok"]

    attempt = alice.reschedule_appointment(appt, "2026-11-02T16:30:00+02:00")
    assert not attempt["ok"] and "unchanged" in attempt["error"]
    assert [a["start_at"] for a in alice.list_my_appointments()["appointments"]] == [MONDAY_4PM]


def test_reschedule_rules(db, now):
    alice, bob = tools_for(db, ALICE, now), tools_for(db, BOB, now)
    appt = alice.book_appointment(1, MONDAY_4PM, "Alice Samir")["appointment"]["appointment_id"]

    assert not bob.reschedule_appointment(appt, "2026-11-04T17:00:00+02:00")["ok"]   # not Bob's
    assert not alice.reschedule_appointment(appt, "2026-11-02T16:10:00+02:00")["ok"]  # not a slot
    assert not alice.reschedule_appointment(appt, "2026-11-02T12:00:00+02:00")["ok"]  # other doctor's hours only
    assert not alice.reschedule_appointment(appt, "2026-10-26T16:00:00+02:00")["ok"]  # past
    assert not alice.reschedule_appointment(appt, MONDAY_4PM)["ok"]                   # same time
    assert not alice.reschedule_appointment(appt, "soon")["ok"]
    assert not alice.call("reschedule_appointment", {"appointment_id": "x", "new_start_at": MONDAY_4PM})["ok"]
    assert [a["start_at"] for a in alice.list_my_appointments()["appointments"]] == [MONDAY_4PM]


def test_cancelled_booking_cannot_be_rescheduled(db, now):
    alice = tools_for(db, ALICE, now)
    appt = alice.book_appointment(1, MONDAY_4PM, "Alice Samir")["appointment"]["appointment_id"]
    assert alice.cancel_appointment(appt)["ok"]
    assert not alice.reschedule_appointment(appt, "2026-11-04T17:00:00+02:00")["ok"]
    assert not alice.cancel_appointment(appt)["ok"]  # and not cancelled twice


# ---- days off -------------------------------------------------------------------

def _day_off(db, day, doctor_id=None):
    if hasattr(db, "_conn") and db.__class__.__name__ == "PostgresDatabase":
        db._all("INSERT INTO schedule_exceptions (doctor_id, day, reason) VALUES (%s, %s, 'test')", (doctor_id, day))
    else:
        db.execute("INSERT INTO schedule_exceptions (doctor_id, day, reason) VALUES (?, ?, 'test')", (doctor_id, day))


def test_doctor_leave_and_clinic_holidays_remove_slots(db, now):
    t = tools_for(db, ALICE, now)
    _day_off(db, "2026-11-02", doctor_id=1)          # dentist on leave Monday
    _day_off(db, "2026-11-03")                        # whole clinic closed Tuesday
    assert t.find_available_slots(1, "2026-11-02")["slots"] == []
    assert not t.book_appointment(1, MONDAY_4PM, "Alice Samir")["ok"]
    assert t.find_available_slots(2, "2026-11-03")["slots"] == []
    assert t.find_available_slots(2, "2026-11-05")["slots"]       # Thursday still open
    assert [d["date"] for d in t.find_next_available(1)["next_days"]][0] == "2026-11-04"


def test_two_app_instances_cannot_double_book(db, now):
    """Two servers (separate connections) racing for one slot: the database refuses the second."""
    if db.__class__.__name__ != "PostgresDatabase":
        pytest.skip("cross-process guarantee is a Postgres feature")
    from app.db_pg import PostgresDatabase

    other_server = PostgresDatabase(db.url)
    try:
        alice, bob = tools_for(db, ALICE, now), tools_for(other_server, BOB, now)
        assert alice.book_appointment(1, MONDAY_4PM, "Alice Samir")["ok"]
        assert "taken" in bob.book_appointment(1, MONDAY_4PM, "Bob Nabil")["error"]
    finally:
        other_server.close()
