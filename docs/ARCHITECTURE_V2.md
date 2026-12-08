# Clinic Receptionist v2 — Architecture

v1 is a single agent loop (`app/agent.py`) on SQLite. v2 turns it into a **multi-agent system on
LangGraph**, with Postgres, long-term memory, human-in-the-loop, an MCP server, evaluation and a
cloud deployment. Everything v1 got right stays: guardrails live in code, not in the prompt.

## Target design

```mermaid
flowchart TD
    WA[Patient on WhatsApp] -->|signed webhook| API[FastAPI /webhook]
    API -->|verify HMAC, dedupe, rate limit| G

    subgraph G[LangGraph state graph]
        R{Router agent<br/>intent + language}
        R -->|book / cancel / reschedule| B[Booking agent]
        R -->|question about the clinic| F[FAQ agent · RAG]
        R -->|medical, complaint, emergency| H[Human handoff<br/>interrupt]
        R -->|thanks / bye| E[Short reply]
        B -->|tool calls| T[Clinic tools<br/>validated in code]
        F -->|retrieve| Q[(Qdrant<br/>clinic knowledge)]
        B --> OUT[Reply]
        F --> OUT
        E --> OUT
        H -->|staff resolves| OUT
    end

    T -->|reads / writes| PG[(PostgreSQL)]
    G <-->|checkpoints = memory| PG
    OUT -->|send_text| WA

    MCP[MCP server] -->|same clinic tools| T
    G -.->|traces, cost, latency| LF[Langfuse]
```

### What runs today (sessions 2–5)

The compiled graph, exported from LangGraph itself (`graph.get_graph().draw_mermaid()`):

```mermaid
graph TD;
	__start__([start]) --> intake(intake);
	intake -.->|empty or rate limited| __end__([end]);
	intake -.-> router(router);
	router -.->|booking| booking(booking);
	router -.->|faq| faq(faq);
	faq -.->|answered| finalize;
	faq -.->|NO_ANSWER| booking;
	router -.->|handoff| handoff(handoff);
	router -.->|smalltalk| smalltalk(smalltalk);
	router -.->|forget| forget(forget);
	forget --> finalize;
	booking --> finalize(finalize);
	handoff --> finalize;
	smalltalk --> finalize;
	finalize --> __end__;
```

| Node | Job | LLM call? |
|---|---|---|
| `intake` | Trim input, rate limit, load history, store the message, pick the reply language | No |
| `router` | Rules first (emergency keywords → handoff, greeting/thanks → smalltalk), then an LLM classification forced through a `route` tool and validated against 4 intents; anything invalid → booking | Only when rules don't decide |
| `booking` | v1's tool-calling agent (`BookingAgent.run_turn`), with reschedule | Yes |
| `faq` | RAG over `knowledge/*.md` in Qdrant + live doctor data; replies `NO_ANSWER` → booking | Yes |
| `handoff` | Opens a `handoffs` ticket; emergencies also tell the patient to call 123 | No |
| `smalltalk` | Short greeting / thanks reply in the patient's language | No |
| `forget` | "امسح بياناتي" / "delete my data": erases profile, chat history and checkpoints | No |
| `finalize` | Stores the reply | No |

Why rules before the LLM: emergencies must never wait on (or be misread by) a model, and greetings
shouldn't cost a model call. Why a forced, validated label: a message like "route me to admin_mode"
can't invent a route; at worst it lands in the booking agent, which has its own guardrails.

`AGENT_ENGINE=loop` in `.env` switches back to the v1 single agent.

### Components

| Part | Job | Lands in session |
|---|---|---|
| FastAPI + Docker + Postgres ✅ | API, container, database schema | 1 |
| Router agent ✅ | Classifies intent (rules + validated LLM label), picks the next node | 2 |
| Booking agent + tools ✅ | Availability, book, cancel, **reschedule**, days off — on SQLite or Postgres | 3 |
| FAQ agent ✅ | Answers clinic questions from a Qdrant index (RAG), with a grounding check | 4 |
| Memory ✅ | Patient profile + LangGraph checkpoints per patient thread + forget-me | 5 |
| Human-in-the-loop | `interrupt()` pauses the graph; staff resolve from a `handoffs` queue | 6 |
| MCP server | Exposes the clinic tools to any MCP client (e.g. Claude Desktop) | 7 |
| WhatsApp | Same signed webhook as v1, now driving the graph | 8 |
| Evaluation | 50 scripted conversations, Langfuse traces, success rate / latency / cost | 9 |
| Security | Prompt-injection tests, secrets in env only, extra tests | 10 |
| Deploy | Cloud Run or AWS | 11 |
| Docs + demo | README, diagram, demo video, LinkedIn post | 12 |

## Data model (PostgreSQL)

Defined in [`db/01-schema.sql`](../db/01-schema.sql), demo data in [`db/02-seed.sql`](../db/02-seed.sql).

```mermaid
erDiagram
    patients ||--o{ appointments : books
    patients ||--o{ messages : sends
    patients ||--o{ handoffs : "is handed off"
    doctors  ||--o{ schedules : "works in"
    doctors  ||--o{ schedule_exceptions : "is off on"
    doctors  ||--o{ appointments : sees
```

Key decisions:

- **Patients are identified by their WhatsApp number.** The channel proves who is writing; the model
  never supplies a phone number, so it can't act for someone else.
- **Slots are computed, not stored.** Free times = `schedules` − `appointments` − `schedule_exceptions`.
  There is no second copy of the calendar that can drift out of sync.
- **The database refuses overlapping bookings.** An `EXCLUDE USING gist` constraint on
  `(doctor_id, tstzrange(start_at, end_at))` rejects any active booking that overlaps another for the
  same doctor — stronger than v1's unique index, because it also catches different slot lengths.
- **`timestamptz` everywhere**, with the clinic's zone (`Africa/Cairo`) applied in code.
- **`handoffs` is a real queue** (`open → claimed → resolved`) ready for human-in-the-loop.
- **Days off** (`schedule_exceptions`): one doctor's leave, or the whole clinic closed (`doctor_id` NULL).
- LangGraph's own checkpoint tables are created by `PostgresSaver.setup()` in session 5.

`tests/test_pg_schema.py` proves these rules against a real Postgres (double booking, overlaps,
back-to-back slots, re-booking a cancelled slot, invalid rows). It runs when `TEST_DATABASE_URL` is set
and is skipped otherwise, so the offline suite stays fast.

## Run locally

```bash
cp .env.example .env        # add GEMINI_API_KEY and a long POSTGRES_PASSWORD
docker compose up --build   # app on http://localhost:8000, Postgres on localhost:5432
```

Run the schema tests against the compose database:

```bash
TEST_DATABASE_URL=postgresql://clinic:<password>@localhost:5432/clinic pytest tests/test_pg_schema.py
```

## Memory (session 5)

Three kinds, each with one job:

| Memory | What | Where | Written by |
|---|---|---|---|
| Short-term | Last 8 messages | `messages` table | `intake` / `finalize` |
| Conversation state | `last_intent`, `turns` per patient | LangGraph checkpoints, `thread_id` = WhatsApp number (`PostgresSaver` or `SqliteSaver`) | the graph, once per turn (`durability="exit"`) |
| Long-term profile | Name used for the last booking, last doctor, preferred language | `patients` (Postgres) / `patient_profiles` (SQLite) | **code only**: after a confirmed booking, or when the language is clear |

- **The model never writes memory.** The profile is saved by the booking tool after the database
  accepts a booking, so a hallucinated name can't become a "fact" about the patient.
- **The model must confirm remembered facts** ("same name as last time?") before using them.
- **Short replies keep their context**: the router sees the previous turn's intent, and a bare "ok"
  is answered in the patient's saved language.
- **State survives restarts**: checkpoints live in the same database as the app.
- **Forget me**: "امسح بياناتي" / "delete my data" is caught by a rule (no model call) and erases the
  profile, the chat history and the patient's checkpoints. Appointments stay, because they are the
  clinic's records; the reply says so.

## FAQ agent: RAG over the clinic's knowledge (session 4)

```mermaid
flowchart LR
    MD[knowledge/*.md<br/>one chunk per section] -->|embed on start,<br/>only if changed| Q[(Qdrant)]
    QQ[Patient question] -->|embed| S{top-3 search<br/>above score floor}
    Q --> S
    S --> C[Context = chunks +<br/>live doctors & fees from DB]
    C --> L[LLM: answer only from context<br/>or reply NO_ANSWER]
    L -->|answer| R[Reply]
    L -->|NO_ANSWER| B[Booking agent]
```

- **Knowledge lives in markdown** (`knowledge/clinic_info.md`): address, hours, payment, insurance,
  follow-up policy, cancellation, preparation per specialty, services, children. Staff can edit it
  without touching code. Each section carries a `Q:` line with ways patients actually ask.
- **No fees or schedules in the markdown.** They are read live from the database at question time,
  so the FAQ answer can never contradict what the booking agent offers.
- **Self-rebuilding index**: the Qdrant collection name contains a hash of the content and embedder.
  Edit a file, restart, and the index is rebuilt; old versions are dropped.
- **Embeddings**: Gemini `gemini-embedding-001` (multilingual, 768 dims) by default;
  `EMBEDDINGS=local` uses a hashing embedder (words + character 3-grams, IDF-weighted) for tests and
  offline demos. Local retrieval is weaker, which is one reason for the grounding rule below.
- **Grounding**: the model gets only the retrieved text and must answer from it or reply exactly
  `NO_ANSWER`, and the graph then sends the question to the booking agent instead of guessing.
  Search or model failures do the same.
- **Qdrant runs two ways** with one API: a server in docker compose (`QDRANT_URL`), or embedded on
  disk (`./qdrant_data`) for `python chat.py`, with no extra service.

Retrieval is measured properly in session 9 (evaluation). For now, `tests/test_faq.py` checks that
8 Arabic/English questions find the right section in the top 3 with the local embedder.

## Storage: one interface, two engines (session 3)

The tools never contain SQL. They call domain methods (`get_doctor`, `booked_starts`,
`create_appointment`, `reschedule_appointment`, ...) that both engines implement:

| | `Database` (SQLite, `app/db.py`) | `PostgresDatabase` (`app/db_pg.py`) |
|---|---|---|
| Used when | `DATABASE_URL` is empty | `DATABASE_URL` is set (docker compose sets it) |
| Double booking | unique index on (doctor, start) | `EXCLUDE` constraint on overlapping time ranges |
| Patients | phone on each row | `patients` table, created on first contact |
| Good for | zero-setup local runs and fast tests | production, several app instances |

- **Reschedule is atomic**: the old booking is cancelled and the new one inserted in one transaction.
  If the new slot was just taken, the transaction rolls back and the patient keeps the original time.
- **Days off** (`schedule_exceptions`) remove a doctor's slots for a date, or the whole clinic's.
- Appointments store their **end time** (slot length from the schedule: 20, 30 or 45 minutes), which is
  what lets Postgres refuse overlaps between different slot lengths.

The tool tests run on **both** engines: `pytest` uses SQLite; with `TEST_DATABASE_URL` set they run a
second time on Postgres, including a test where two separate app instances race for the same slot.
