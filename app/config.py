"""Settings, read once from environment variables (see .env.example)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from zoneinfo import ZoneInfo


def _env_bool(name: str, default: bool = False) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes"}


@dataclass(frozen=True)
class Settings:
    # LLM
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))
    gemini_model: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-3.8-flash"))
    # Tried in order when the main model is overloaded (HTTP 429/5xx). Comma-separated.
    gemini_fallback_models: list[str] = field(
        default_factory=lambda: [
            m.strip() for m in os.getenv("GEMINI_FALLBACK_MODELS", "gemini-flash-latest").split(",") if m.strip()
        ]
    )

    # Backup provider: any OpenAI-compatible API. Defaults to Groq (free tier).
    # Used when every Gemini model is busy or down. Leave the key empty to disable.
    backup_api_key: str = field(default_factory=lambda: os.getenv("BACKUP_API_KEY", ""))
    backup_base_url: str = field(
        default_factory=lambda: os.getenv("BACKUP_BASE_URL", "https://api.groq.com/openai/v1")
    )
    backup_model: str = field(default_factory=lambda: os.getenv("BACKUP_MODEL", "openai/gpt-oss-120b"))

    # Which provider answers first: "gemini,backup" (default) or "backup,gemini" to put Groq first.
    provider_order: list[str] = field(
        default_factory=lambda: [
            p.strip().lower() for p in os.getenv("PROVIDER_ORDER", "gemini,backup").split(",") if p.strip()
        ]
    )
    # Gemini "thinking" effort: minimal / low / medium / high. Lower is faster. Empty = model default.
    gemini_thinking: str = field(default_factory=lambda: os.getenv("GEMINI_THINKING", "low").strip().lower())

    # Speech-to-text for voice messages (Whisper). Reuses the backup provider's key by default.
    stt_api_key: str = field(default_factory=lambda: os.getenv("STT_API_KEY") or os.getenv("BACKUP_API_KEY", ""))
    stt_base_url: str = field(
        default_factory=lambda: os.getenv("STT_BASE_URL") or os.getenv("BACKUP_BASE_URL", "https://api.groq.com/openai/v1")
    )
    stt_model: str = field(default_factory=lambda: os.getenv("STT_MODEL", "whisper-large-v3-turbo"))

    # Storage
    db_path: str = field(default_factory=lambda: os.getenv("DB_PATH", "clinic.db"))
    # v2 FAQ agent (RAG). Knowledge files live in KB_DIR; the index lives in Qdrant:
    # a server when QDRANT_URL is set (docker compose), otherwise embedded on disk at QDRANT_PATH.
    kb_dir: str = field(default_factory=lambda: os.getenv("KB_DIR", "knowledge"))
    qdrant_url: str = field(default_factory=lambda: os.getenv("QDRANT_URL", "").strip())
    qdrant_path: str = field(default_factory=lambda: os.getenv("QDRANT_PATH", "qdrant_data"))
    # "gemini" (multilingual, needs GEMINI_API_KEY) or "local" (hashing, no API calls).
    embeddings: str = field(default_factory=lambda: os.getenv("EMBEDDINGS", "gemini").strip().lower())
    embedding_model: str = field(default_factory=lambda: os.getenv("EMBEDDING_MODEL", "gemini-embedding-001"))
    # Minimum similarity for a knowledge chunk to count; -1 = a sensible default per embedder.
    rag_min_score: float = field(default_factory=lambda: float(os.getenv("RAG_MIN_SCORE", "-1")))

    # v2: when set, PostgreSQL is used instead of the SQLite file above.
    database_url: str = field(default_factory=lambda: os.getenv("DATABASE_URL", "").strip())

    # Clinic
    clinic_name: str = field(default_factory=lambda: os.getenv("CLINIC_NAME", "Nile Care Clinic"))
    timezone: ZoneInfo = field(default_factory=lambda: ZoneInfo(os.getenv("CLINIC_TZ", "Africa/Cairo")))

    # WhatsApp Cloud API
    wa_access_token: str = field(default_factory=lambda: os.getenv("WA_ACCESS_TOKEN", ""))
    wa_phone_number_id: str = field(default_factory=lambda: os.getenv("WA_PHONE_NUMBER_ID", ""))
    wa_verify_token: str = field(default_factory=lambda: os.getenv("WA_VERIFY_TOKEN", ""))
    wa_app_secret: str = field(default_factory=lambda: os.getenv("WA_APP_SECRET", ""))
    graph_api_version: str = field(default_factory=lambda: os.getenv("GRAPH_API_VERSION", "v21.0"))

    # Safety limits
    max_agent_steps: int = field(default_factory=lambda: int(os.getenv("MAX_AGENT_STEPS", "6")))
    max_messages_per_hour: int = field(default_factory=lambda: int(os.getenv("MAX_MESSAGES_PER_HOUR", "30")))

    # Conversation engine: "graph" = v2 LangGraph multi-agent (default), "loop" = v1 single agent.
    agent_engine: str = field(default_factory=lambda: os.getenv("AGENT_ENGINE", "graph").strip().lower())

    # Local demo endpoint (/chat). Off by default: it lets the caller pick any phone number.
    demo_mode: bool = field(default_factory=lambda: _env_bool("DEMO_MODE"))


def load_settings() -> Settings:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    return Settings()
