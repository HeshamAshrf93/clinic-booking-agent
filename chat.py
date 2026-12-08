"""Chat with the agent in your terminal, no WhatsApp needed.

    python chat.py               # Gemini first, Groq backup (keys in .env)
    python chat.py --phone 2010...  # pretend to be a different patient
    python chat.py --verbose        # also show retries and provider switches
"""

from __future__ import annotations

import argparse
import logging

from app.config import load_settings
from app.db import open_database
from app.graph import build_engine, make_checkpointer
from app.rag import open_knowledge_base
from app.llm import build_llm


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phone", default="201000000001", help="Patient phone number for this session")
    parser.add_argument("--verbose", action="store_true", help="Show retries and provider fallbacks")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING if args.verbose else logging.CRITICAL)
    settings = load_settings()
    db = open_database(settings)
    db.init()
    agent = build_engine(
        settings, db, build_llm(settings), kb=open_knowledge_base(settings), checkpointer=make_checkpointer(settings)
    )

    print(f"{settings.clinic_name} booking agent. Type 'exit' to quit.\n")
    while True:
        try:
            text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text.lower() in {"exit", "quit"}:
            break
        if text:
            print(f"Agent: {agent.handle(args.phone, text)}\n")


if __name__ == "__main__":
    main()
