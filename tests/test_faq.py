"""v2 FAQ agent: retrieval over the knowledge base (Qdrant in-memory, local embedder) + grounding."""

from dataclasses import replace

import pytest
from qdrant_client import QdrantClient

from app.faq import NO_ANSWER, answer
from app.graph import ClinicGraph
from app.llm import LLMResult, ScriptedLLM, ToolCall
from app.rag import HashingEmbedder, chunk_markdown, load_chunks, normalize, open_knowledge_base, ROOT

PHONE = "201000000001"


@pytest.fixture
def kb(settings):
    s = replace(settings, embeddings="local", rag_min_score=-1)
    return open_knowledge_base(s, client=QdrantClient(":memory:"), embedder=HashingEmbedder())


def routed(intent):
    return LLMResult(tool_calls=[ToolCall("route", {"intent": intent}, id="r")])


# ---- chunking & normalisation ----------------------------------------------------

def test_one_chunk_per_section_and_notes_skipped():
    md = "# Title\n> notes for editors\n\n## A — أ\nfirst\n\n## B\nsecond\nline\n\n## Empty\n"
    chunks = chunk_markdown(md, "x.md")
    assert [c.heading for c in chunks] == ["A — أ", "B"]
    assert chunks[1].text == "B\nsecond\nline" and chunks[1].source == "x.md"


def test_real_knowledge_base_loads():
    chunks = load_chunks(ROOT / "knowledge")
    assert len(chunks) >= 10
    assert len({c.id for c in chunks}) == len(chunks)
    assert not any("fee" in c.text.lower() and "EGP" in c.text for c in chunks), "fees must come from the DB"


def test_arabic_normalisation():
    assert normalize("إستشارةٌ ٢٣") == normalize("استشاره 23")
    assert normalize("مستشفى") == normalize("مستشفي")


# ---- retrieval -----------------------------------------------------------------------

@pytest.mark.parametrize(
    "question, expected",
    [
        ("بتقبلوا تأمين AXA؟", "Insurance"),
        ("do you take insurance", "Insurance"),
        ("ينفع أدفع فيزا", "Payment"),
        ("الاستشارة ببلاش؟", "Re-visit"),
        ("بتكشفوا على الأطفال", "Children"),
        ("where is the clinic", "Address"),
        ("what should I wear for physio", "Preparing for physiotherapy"),
        ("ممكن ألغي الحجز", "Cancellation"),
    ],
)
def test_question_retrieves_the_right_section_in_top_3(kb, question, expected):
    assert any(h.heading.startswith(expected) for h in kb.search(question, k=3))


def test_index_is_rebuilt_when_knowledge_changes(settings, tmp_path):
    client = QdrantClient(":memory:")
    (tmp_path / "a.md").write_text("## Hours\nOpen 10 to 9", encoding="utf-8")
    s = replace(settings, embeddings="local", kb_dir=str(tmp_path))
    first = open_knowledge_base(s, client=client, embedder=HashingEmbedder())
    again = open_knowledge_base(s, client=client, embedder=HashingEmbedder())
    assert first.collection == again.collection  # unchanged content: index reused

    (tmp_path / "a.md").write_text("## Hours\nOpen 9 to 5", encoding="utf-8")
    changed = open_knowledge_base(s, client=client, embedder=HashingEmbedder())
    assert changed.collection != first.collection
    names = [c.name for c in client.get_collections().collections]
    assert names == [changed.collection]  # the stale index was dropped


def test_no_knowledge_files_disables_faq(settings, tmp_path):
    assert open_knowledge_base(replace(settings, kb_dir=str(tmp_path)), client=QdrantClient(":memory:")) is None


# ---- grounding ---------------------------------------------------------------------

def test_answer_uses_retrieved_text_and_live_doctor_fees(kb, db, settings):
    llm = ScriptedLLM([LLMResult(text="أيوه، بنقبل AXA. هات الكارنيه والبطاقة معاك.")])
    result = answer(llm, kb, db, settings.clinic_name, "بتقبلوا تأمين AXA؟", "ar")
    assert result.reply.startswith("أيوه") and "Insurance — التأمين" in result.sources
    system = llm.systems[0]
    assert "AXA" in system                      # retrieved chunk is in the context
    assert "fee 500 EGP" in system              # live fees from the database
    assert "NO_ANSWER" in system and "Egyptian Arabic" in system


def test_no_answer_returns_none(kb, db, settings):
    result = answer(ScriptedLLM([LLMResult(text=NO_ANSWER)]), kb, db, settings.clinic_name, "عندكم كافيتريا؟", "ar")
    assert result.reply is None


def test_model_or_search_failure_returns_none(kb, db, settings):
    class Broken:
        def complete(self, *a, **k):
            raise RuntimeError("down")

        def search(self, *a, **k):
            raise RuntimeError("qdrant down")

    assert answer(Broken(), kb, db, settings.clinic_name, "العيادة فين؟", "ar").reply is None
    assert answer(ScriptedLLM([]), Broken(), db, settings.clinic_name, "العيادة فين؟", "ar").reply is None


# ---- inside the graph ----------------------------------------------------------

def test_graph_answers_faq_without_the_booking_agent(settings, db, now, kb):
    llm = ScriptedLLM([routed("faq"), LLMResult(text="بنفتح من السبت للخميس من ١٠ الصبح لـ ٩ بالليل.")])
    state = ClinicGraph(settings, db, llm, now=now, kb=kb).run(PHONE, "بتفتحوا امتى؟")
    assert state["intent"] == "faq" and state["reply"].startswith("بنفتح")
    assert state["faq_sources"] and len(llm.seen) == 2  # router + FAQ, no booking-agent call


def test_graph_falls_back_to_booking_agent_on_no_answer(settings, db, now, kb):
    llm = ScriptedLLM([
        routed("faq"),
        LLMResult(text=NO_ANSWER),
        LLMResult(tool_calls=[ToolCall("list_doctors", {}, id="d")]),
        LLMResult(text="عندنا د. منى للأسنان، د. كريم للعلاج الطبيعي، ود. سارة للجلدية."),
    ])
    state = ClinicGraph(settings, db, llm, now=now, kb=kb).run(PHONE, "مين الدكاترة اللي عندكم؟")
    assert state["reply"].startswith("عندنا")
    assert llm.seen[3][-1]["name"] == "list_doctors"


def test_graph_without_kb_sends_faq_to_booking(settings, db, now):
    llm = ScriptedLLM([routed("faq"), LLMResult(text="الكشف عند د. سارة بـ 500 جنيه.")])
    assert "500" in ClinicGraph(settings, db, llm, now=now, kb=None).handle(PHONE, "الكشف بكام؟")
