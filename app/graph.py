"""v2: the conversation as a LangGraph state graph.

    START → intake ─(empty / rate limited)→ END
               └→ router ─┬→ booking ─────────────┐
                          ├→ faq ─(answered)──────┤
                          │     └─(NO_ANSWER)→ booking
                          ├→ handoff ─────────────┤
                          └→ smalltalk ───────────┴→ finalize → END

The FAQ node answers from the knowledge base (RAG over Qdrant). When it can't, the question
falls through to the booking agent, which has tools, instead of getting a guessed answer.

Each node does one job and writes it to the shared state, so every step is visible in traces
and testable on its own. The rules that matter (identity from WhatsApp, validated tools, rate
limits) are still enforced in code, exactly as in v1.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Callable, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from .agent import RATE_LIMIT_REPLY, BookingAgent, clean_input
from .config import Settings
from .db import Database
from .faq import answer as faq_answer
from .language import reply_language
from .llm import LLM
from .rag import KnowledgeBase
from .router import BOOKING, FAQ, FORGET, HANDOFF, SMALLTALK, route
from .tools import ClinicTools
from .whatsapp import mask_phone

log = logging.getLogger(__name__)

HANDOFF_REPLY = {
    "ar": "تمام، هحوّل رسالتك لحد من فريق العيادة وهيرد عليك في أقرب وقت.",
    "en": "Got it. I've passed your message to the clinic team, and someone will reply soon.",
}
EMERGENCY_REPLY = {
    "ar": "لو دي حالة طارئة، كلّم الإسعاف فوراً على 123. وأنا بلّغت فريق العيادة دلوقتي.",
    "en": "If this is an emergency, call an ambulance now on 123. I've also alerted the clinic team.",
}
GREETING_REPLY = {
    "ar": "أهلاً بيك! أقدر أساعدك تحجز معاد، أو تعرف مواعيد الدكاترة، أو تلغي حجز. تحب تعمل إيه؟",
    "en": "Hi! I can help you book an appointment, check doctors' times, or cancel a booking. What would you like to do?",
}
FORGET_REPLY = {
    "ar": "تمام، مسحت اسمك واللغة وتاريخ المحادثة اللي كنت فاكرهم. مواعيدك المحجوزة لسه موجودة؛ لو عايز تلغيها قولّي.",
    "en": "Done. I've erased your saved name, language and chat history. Your booked appointments are kept; tell me if you want to cancel any.",
}
THANKS_REPLY = {
    "ar": "العفو! لو احتجت أي حاجة تانية أنا موجود.",
    "en": "You're welcome! Message me anytime you need something.",
}
_THANKS_OR_BYE = ("شكر", "متشكر", "تسلم", "ميرسي", "مرسي", "thank", "thx", "bye", "باي", "السلامة")


class ClinicState(TypedDict, total=False):
    # per turn (reset by intake)
    phone: str
    text: str
    lang: str | None
    history: list[dict]
    profile: dict
    intent: str
    route_reason: str
    route_source: str
    emergency: bool
    reply: str
    faq_sources: list[str]
    stop: bool  # True when the turn ends before routing (empty message, rate limit)
    # carried between turns by the checkpointer (thread = the patient's WhatsApp number)
    last_intent: str
    turns: int


def _pick(replies: dict[str, str], lang: str | None) -> str:
    return replies["en"] if lang == "en" else replies["ar"]


class ClinicGraph:
    """Same interface as v1's BookingAgent: `handle(phone, text) -> reply`."""

    def __init__(
        self,
        settings: Settings,
        db: Database,
        llm: LLM,
        now: Callable[[], datetime] | None = None,
        kb: KnowledgeBase | None = None,
        checkpointer=None,
    ) -> None:
        self.settings = settings
        self.checkpointer = checkpointer  # None: no state between turns beyond the messages table
        self.db = db
        self.llm = llm
        self.kb = kb  # None: FAQ questions go straight to the booking agent
        self._now = now
        self.booking_agent = BookingAgent(settings, db, llm, now=now)
        self.graph = self._build()

    # ---- nodes ------------------------------------------------------------
    def _intake(self, state: ClinicState) -> ClinicState:
        phone, text = state["phone"], clean_input(state.get("text"))
        fresh = {"reply": "", "intent": "", "route_reason": "", "route_source": "", "emergency": False,
                 "faq_sources": [], "history": [], "profile": {}, "lang": None}
        if not text:
            return {**fresh, "text": "", "stop": True}
        if self.db.user_messages_last_hour(phone) >= self.settings.max_messages_per_hour:
            return {**fresh, "text": text, "reply": RATE_LIMIT_REPLY, "stop": True}
        history = self.db.recent_messages(phone, limit=8)
        self.db.add_message(phone, "user", text)
        profile = self.db.get_profile(phone)
        detected = reply_language(text, [m["text"] for m in history if m["role"] == "user"])
        if detected and detected != profile.get("preferred_lang"):
            self.db.save_profile(phone, preferred_lang=detected)
            profile = {**profile, "preferred_lang": detected}
        lang = detected or profile.get("preferred_lang")
        return {**fresh, "text": text, "history": history, "profile": profile, "lang": lang, "stop": False}

    def _router(self, state: ClinicState) -> ClinicState:
        r = route(self.llm, state["text"], state.get("history"), state.get("last_intent"))
        log.info("route %s -> %s (%s)", mask_phone(state["phone"]), r.intent, r.source)
        return {"intent": r.intent, "route_reason": r.reason, "route_source": r.source, "emergency": r.emergency}

    def _booking(self, state: ClinicState) -> ClinicState:
        reply = self.booking_agent.run_turn(
            state["phone"], state["text"], state.get("history", []), state.get("lang"), state.get("profile")
        )
        return {"reply": reply}

    def _faq(self, state: ClinicState) -> ClinicState:
        result = faq_answer(self.llm, self.kb, self.db, self.settings.clinic_name, state["text"], state.get("lang"))
        log.info("faq %s -> %s from %s", mask_phone(state["phone"]), "answered" if result.reply else "no answer",
                 result.sources)
        return {"reply": result.reply or "", "faq_sources": result.sources}

    def _handoff(self, state: ClinicState) -> ClinicState:
        tools = ClinicTools(self.db, state["phone"], self.settings.timezone, now=self._now)
        reason = "EMERGENCY: " + state["text"] if state.get("emergency") else state.get("route_reason") or "router handoff"
        tools.request_human(reason)
        return {"reply": _pick(EMERGENCY_REPLY if state.get("emergency") else HANDOFF_REPLY, state.get("lang"))}

    def _smalltalk(self, state: ClinicState) -> ClinicState:
        text = state["text"].lower()
        is_thanks = any(w in text for w in _THANKS_OR_BYE)
        return {"reply": _pick(THANKS_REPLY if is_thanks else GREETING_REPLY, state.get("lang"))}

    def _forget(self, state: ClinicState) -> ClinicState:
        self.db.forget_patient(state["phone"])
        return {"reply": _pick(FORGET_REPLY, state.get("lang")), "profile": {}}

    def _finalize(self, state: ClinicState) -> ClinicState:
        if state.get("intent") == FORGET:  # nothing of this exchange is kept
            return {"last_intent": "", "turns": 0}
        if state.get("reply"):
            self.db.add_message(state["phone"], "assistant", state["reply"])
        return {"last_intent": state.get("intent", ""), "turns": state.get("turns", 0) + 1}

    # ---- edges ------------------------------------------------------------
    @staticmethod
    def _after_intake(state: ClinicState) -> Literal["router", "__end__"]:
        return END if state.get("stop") else "router"

    def _after_router(self, state: ClinicState) -> str:
        faq_node = "faq" if self.kb is not None else "booking"
        return {BOOKING: "booking", FAQ: faq_node, HANDOFF: "handoff", SMALLTALK: "smalltalk", FORGET: "forget"}.get(
            state.get("intent", BOOKING), "booking"
        )

    @staticmethod
    def _after_faq(state: ClinicState) -> str:
        return "finalize" if state.get("reply") else "booking"

    def _build(self):
        g = StateGraph(ClinicState)
        g.add_node("intake", self._intake)
        g.add_node("router", self._router)
        g.add_node("booking", self._booking)
        g.add_node("faq", self._faq)
        g.add_node("handoff", self._handoff)
        g.add_node("smalltalk", self._smalltalk)
        g.add_node("forget", self._forget)
        g.add_node("finalize", self._finalize)

        g.add_edge(START, "intake")
        g.add_conditional_edges("intake", self._after_intake, ["router", END])
        g.add_conditional_edges("router", self._after_router, ["booking", "faq", "handoff", "smalltalk", "forget"])
        g.add_conditional_edges("faq", self._after_faq, ["finalize", "booking"])
        for node in ("booking", "handoff", "smalltalk", "forget"):
            g.add_edge(node, "finalize")
        g.add_edge("finalize", END)
        return g.compile(checkpointer=self.checkpointer)

    # ---- public API -------------------------------------------------------
    def run(self, phone: str, text: str) -> ClinicState:
        """Run one turn and return the final state (reply, intent, route source...)."""
        inputs = {"phone": phone, "text": text}
        if self.checkpointer is None:
            state = self.graph.invoke(inputs)
        else:
            # durability="exit": one checkpoint per turn, not one per node.
            state = self.graph.invoke(inputs, {"configurable": {"thread_id": phone}}, durability="exit")
        if state.get("intent") == FORGET and self.checkpointer is not None:
            self.checkpointer.delete_thread(phone)
        return state

    def handle(self, phone: str, text: str) -> str:
        return self.run(phone, text).get("reply", "")


def build_engine(
    settings: Settings,
    db: Database,
    llm: LLM,
    now: Callable[[], datetime] | None = None,
    kb: KnowledgeBase | None = None,
    checkpointer=None,
):
    """AGENT_ENGINE=graph (default, v2) or loop (v1 single agent)."""
    if settings.agent_engine == "loop":
        return BookingAgent(settings, db, llm, now=now)
    return ClinicGraph(settings, db, llm, now=now, kb=kb, checkpointer=checkpointer)


def make_checkpointer(settings: Settings):
    """Where LangGraph keeps per-patient state between turns: Postgres when DATABASE_URL is set,
    otherwise the same SQLite file as the app. Survives restarts either way."""
    if settings.database_url:
        from langgraph.checkpoint.postgres import PostgresSaver
        from psycopg import Connection
        from psycopg.rows import dict_row

        conn = Connection.connect(settings.database_url, autocommit=True, prepare_threshold=0, row_factory=dict_row)
        saver = PostgresSaver(conn)
    else:
        import sqlite3

        from langgraph.checkpoint.sqlite import SqliteSaver

        saver = SqliteSaver(sqlite3.connect(settings.db_path, check_same_thread=False))
    saver.setup()
    return saver
