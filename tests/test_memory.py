"""v2 memory: patient profile (long-term) + LangGraph checkpoints (state between turns) + forget-me."""

import sqlite3
from dataclasses import replace

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver

from app.agent import memory_block
from app.db import Database
from app.graph import FORGET_REPLY, ClinicGraph, make_checkpointer
from app.llm import LLMResult, ScriptedLLM, ToolCall
from app.router import is_forget_request
from app.tools import ClinicTools

PHONE = "201000000001"
MONDAY_4PM = "2026-11-02T16:00:00+02:00"


def routed(intent):
    return LLMResult(tool_calls=[ToolCall("route", {"intent": intent}, id="r")])


@pytest.fixture
def db(any_db):
    return any_db


# ---- profile (long-term memory) -------------------------------------------------------

def test_profile_is_written_by_code_after_a_confirmed_booking(db, now, settings):
    assert db.get_profile(PHONE) == {}
    tools = ClinicTools(db, PHONE, settings.timezone, now=now)
    assert tools.book_appointment(1, MONDAY_4PM, "Hesham Ashraf")["ok"]
    assert db.get_profile(PHONE) == {"full_name": "Hesham Ashraf", "last_doctor_id": 1}


def test_failed_booking_remembers_nothing(db, now, settings):
    tools = ClinicTools(db, PHONE, settings.timezone, now=now)
    assert not tools.book_appointment(1, "2026-11-02T16:10:00+02:00", "Hesham Ashraf")["ok"]
    assert db.get_profile(PHONE) == {}


def test_save_profile_updates_only_given_fields(db):
    db.save_profile(PHONE, full_name="Hesham Ashraf", preferred_lang="ar")
    db.save_profile(PHONE, preferred_lang="en", unknown_field="x", full_name=None)
    assert db.get_profile(PHONE) == {"full_name": "Hesham Ashraf", "preferred_lang": "en"}


def test_memory_block_says_confirm_before_using():
    doctors = {1: {"id": 1, "name_en": "Dr. Mona Hassan", "name_ar": "د. منى حسن", "specialty": "Dentistry"}}
    block = memory_block({"full_name": "Hesham Ashraf", "last_doctor_id": 1}, doctors)
    assert "Hesham Ashraf" in block and "Dr. Mona Hassan" in block and "confirm" in block
    assert memory_block({}, doctors) == "" and memory_block({"preferred_lang": "ar"}, doctors) == ""


def test_returning_patient_memory_reaches_the_booking_prompt(settings, now, any_db):
    any_db.save_profile(PHONE, full_name="Hesham Ashraf", last_doctor_id=2)
    llm = ScriptedLLM([routed("booking"), LLMResult(text="أهلاً يا هشام، تحب نحجز مع د. كريم تاني؟")])
    ClinicGraph(settings, any_db, llm, now=now).handle(PHONE, "عايز أحجز معاد تاني الأسبوع الجاي")
    system = llm.systems[1]
    assert "Hesham Ashraf" in system and "Dr. Karim Adel" in system


def test_language_is_remembered_for_short_messages(settings, now, any_db):
    graph = ClinicGraph(settings, any_db, ScriptedLLM([routed("booking"), LLMResult(text="ok")]), now=now)
    graph.handle(PHONE, "I would like to book a dentist appointment please")
    assert any_db.get_profile(PHONE)["preferred_lang"] == "en"
    any_db.forget_patient(PHONE)  # drop the chat history, keep nothing...
    any_db.save_profile(PHONE, preferred_lang="en")  # ...except the saved language
    llm = ScriptedLLM([routed("booking"), LLMResult(text="Which day?")])
    state = ClinicGraph(settings, any_db, llm, now=now).run(PHONE, "ok")
    assert state["lang"] == "en"


# ---- checkpoints (state between turns) ---------------------------------------------------

def test_router_sees_the_previous_turn_intent(settings, db, now):
    llm = ScriptedLLM([routed("booking"), LLMResult(text="يوم إيه؟"), routed("booking"), LLMResult(text="تمام")])
    graph = ClinicGraph(settings, db, llm, now=now, checkpointer=InMemorySaver())
    graph.handle(PHONE, "عايز أحجز عند الأسنان")
    state = graph.run(PHONE, "الاتنين الجاي")
    assert "previous message was handled as: booking" in llm.seen[2][0]["text"]
    assert state["turns"] == 2 and state["last_intent"] == "booking"


def test_each_patient_has_their_own_thread(settings, db, now):
    graph = ClinicGraph(settings, db, ScriptedLLM([routed("booking"), LLMResult(text="x")]), now=now,
                        checkpointer=InMemorySaver())
    graph.handle(PHONE, "عايز أحجز عند الأسنان")
    other = graph.run("201000000002", "السلام عليكم")
    assert other["turns"] == 1 and other["last_intent"] == "smalltalk"


def test_state_survives_a_restart(settings, now, tmp_path):
    path = str(tmp_path / "clinic.db")
    s = replace(settings, db_path=path, database_url="")
    db = Database(path)
    db.init()
    first = ClinicGraph(s, db, ScriptedLLM([routed("faq"), LLMResult(text="بنفتح ١٠ الصبح")]), now=now,
                        checkpointer=make_checkpointer(s))
    first.handle(PHONE, "بتفتحوا الساعة كام؟")

    # "Restart": new process objects, same database file.
    restarted = ClinicGraph(s, Database(path), ScriptedLLM([routed("booking"), LLMResult(text="يوم إيه؟")]),
                            now=now, checkpointer=SqliteSaver(sqlite3.connect(path, check_same_thread=False)))
    state = restarted.run(PHONE, "طب عايز أحجز")
    assert state["turns"] == 2 and state["last_intent"] == "booking"


def test_one_checkpoint_per_turn_not_per_node(settings, db, now):
    saver = InMemorySaver()
    graph = ClinicGraph(settings, db, ScriptedLLM([]), now=now, checkpointer=saver)
    graph.handle(PHONE, "السلام عليكم")
    assert len(list(saver.list({"configurable": {"thread_id": PHONE}}))) == 1


# ---- forget me ---------------------------------------------------------------------

@pytest.mark.parametrize("text", ["امسح بياناتي", "احذفوا كل بياناتي لو سمحت", "انساني خالص", "please forget me",
                                  "Delete my data"])
def test_forget_requests_are_recognised(text):
    assert is_forget_request(text)


@pytest.mark.parametrize("text", ["امسح الحجز", "عايز ألغي", "forget it, book Monday instead"])
def test_similar_messages_are_not_forget_requests(text):
    assert not is_forget_request(text)


def test_forget_me_erases_memory_but_keeps_appointments(settings, db, now):
    saver = InMemorySaver()
    tools = ClinicTools(db, PHONE, settings.timezone, now=now)
    assert tools.book_appointment(1, MONDAY_4PM, "Hesham Ashraf")["ok"]
    llm = ScriptedLLM([routed("booking"), LLMResult(text="عندك حجز يوم الاتنين.")])
    graph = ClinicGraph(settings, db, llm, now=now, checkpointer=saver)
    graph.handle(PHONE, "عندي حجوزات إيه؟")

    reply = graph.handle(PHONE, "امسح بياناتي")
    assert reply == FORGET_REPLY["ar"]
    assert db.get_profile(PHONE) == {}
    assert db.recent_messages(PHONE) == []
    assert list(saver.list({"configurable": {"thread_id": PHONE}})) == []
    assert len(db.upcoming_for_patient(PHONE, now())) == 1  # the clinic's record stays
    assert llm.seen and len(llm.seen) == 2  # no model call for the forget request
