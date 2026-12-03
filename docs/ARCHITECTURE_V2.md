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

### Components

| Part | Job | Lands in session |
|---|---|---|
| FastAPI + Docker + Postgres | API, container, database (this session) | 1 |
| Router agent | Classifies intent and language, picks the next node | 2 |
| Booking agent + tools | Availability, book, cancel, reschedule (the v1 tools, ported to Postgres) | 3 |
| FAQ agent | Answers clinic questions (prices, address, prep) from a Qdrant index | 4 |
| Memory | LangGraph `PostgresSaver` checkpoints per patient thread; patient profile | 5 |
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

During the migration the app still reads `DB_PATH` (SQLite); the booking code moves to `DATABASE_URL`
in session 3, together with the tools.
