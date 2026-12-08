-- Clinic Receptionist v2: PostgreSQL schema.
--
-- Design rules
--   * Patients are identified by their WhatsApp number (the channel proves it, not the model).
--   * Times are stored as timestamptz; the clinic's local time zone is applied in code.
--   * Free slots are generated from `schedules` minus `appointments` and `schedule_exceptions`.
--     They are not stored, so there is no second copy of the calendar to keep in sync.
--   * The database itself refuses overlapping bookings for the same doctor, even when two
--     messages race each other or two sessions use different slot lengths.
--   * LangGraph's checkpoint tables (conversation state / memory) are created separately
--     by PostgresSaver.setup() in a later session; they are not defined here.

CREATE EXTENSION IF NOT EXISTS btree_gist;  -- lets the EXCLUDE constraint mix "=" and "&&"

CREATE TABLE IF NOT EXISTS patients (
    id              BIGSERIAL PRIMARY KEY,
    phone           TEXT NOT NULL UNIQUE CHECK (phone ~ '^\+?[0-9]{6,20}$'),
    full_name       TEXT CHECK (char_length(full_name) BETWEEN 2 AND 60),
    preferred_lang  TEXT CHECK (preferred_lang IN ('ar', 'en')),
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS doctors (
    id          INTEGER PRIMARY KEY,
    name_en     TEXT NOT NULL,
    name_ar     TEXT NOT NULL,
    specialty   TEXT NOT NULL,
    fee_egp     INTEGER NOT NULL CHECK (fee_egp >= 0),
    active      BOOLEAN NOT NULL DEFAULT TRUE
);

-- One row per working block. weekday: 0 = Monday ... 6 = Sunday (Python's convention,
-- so the booking code needs no translation).
-- Long-term memory: the last doctor a patient booked with (name and language live on patients).
ALTER TABLE patients ADD COLUMN IF NOT EXISTS last_doctor_id INTEGER REFERENCES doctors(id);
ALTER TABLE patients ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ NOT NULL DEFAULT now();

CREATE TABLE IF NOT EXISTS schedules (
    id            SERIAL PRIMARY KEY,
    doctor_id     INTEGER NOT NULL REFERENCES doctors(id) ON DELETE CASCADE,
    weekday       SMALLINT NOT NULL CHECK (weekday BETWEEN 0 AND 6),
    start_time    TIME NOT NULL,
    end_time      TIME NOT NULL,
    slot_minutes  SMALLINT NOT NULL DEFAULT 30 CHECK (slot_minutes BETWEEN 5 AND 240),
    CHECK (end_time > start_time)
);
CREATE INDEX IF NOT EXISTS schedules_by_doctor_day ON schedules (doctor_id, weekday);

-- Days off: a doctor's leave, or the whole clinic closed (doctor_id NULL), e.g. Eid.
CREATE TABLE IF NOT EXISTS schedule_exceptions (
    id         SERIAL PRIMARY KEY,
    doctor_id  INTEGER REFERENCES doctors(id) ON DELETE CASCADE,
    day        DATE NOT NULL,
    reason     TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS schedule_exceptions_by_day ON schedule_exceptions (day);

CREATE TABLE IF NOT EXISTS appointments (
    id            BIGSERIAL PRIMARY KEY,
    doctor_id     INTEGER NOT NULL REFERENCES doctors(id),
    patient_id    BIGINT  NOT NULL REFERENCES patients(id),
    patient_name  TEXT    NOT NULL CHECK (char_length(patient_name) BETWEEN 2 AND 60),
    start_at      TIMESTAMPTZ NOT NULL,
    end_at        TIMESTAMPTZ NOT NULL,
    status        TEXT NOT NULL DEFAULT 'booked'
                  CHECK (status IN ('booked', 'cancelled', 'completed', 'no_show')),
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    cancelled_at  TIMESTAMPTZ,
    CHECK (end_at > start_at),
    -- No two active bookings for one doctor may overlap in time.
    CONSTRAINT no_overlapping_bookings EXCLUDE USING gist (
        doctor_id WITH =,
        tstzrange(start_at, end_at) WITH &&
    ) WHERE (status = 'booked')
);
CREATE INDEX IF NOT EXISTS appointments_by_patient ON appointments (patient_id, start_at)
    WHERE status = 'booked';
CREATE INDEX IF NOT EXISTS appointments_by_doctor_time ON appointments (doctor_id, start_at);

-- Chat history (short-term context). Long-term agent state moves to LangGraph checkpoints.
CREATE TABLE IF NOT EXISTS messages (
    id          BIGSERIAL PRIMARY KEY,
    patient_id  BIGINT NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    role        TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    text        TEXT NOT NULL CHECK (char_length(text) <= 4096),
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS messages_by_patient ON messages (patient_id, id);

-- Human-in-the-loop queue: the agent hands a conversation to staff, staff claim and resolve it.
CREATE TABLE IF NOT EXISTS handoffs (
    id           BIGSERIAL PRIMARY KEY,
    patient_id   BIGINT NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    reason       TEXT NOT NULL CHECK (char_length(reason) <= 300),
    status       TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'claimed', 'resolved')),
    assigned_to  TEXT,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    resolved_at  TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS handoffs_open ON handoffs (created_at) WHERE status <> 'resolved';

-- WhatsApp may deliver the same webhook more than once.
CREATE TABLE IF NOT EXISTS processed_messages (
    message_id  TEXT PRIMARY KEY,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
