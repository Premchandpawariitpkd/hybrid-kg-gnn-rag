"""
v4/db.py
========
Memgraph connection and LLM client.
"""
from __future__ import annotations

import logging
import warnings

import neo4j

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("neo4j").setLevel(logging.WARNING)

# ── Memgraph ──────────────────────────────────────────────────────────────────
MEMGRAPH_URI = "bolt://localhost:7687"
_driver: neo4j.Driver | None = None


def get_driver() -> neo4j.Driver:
    global _driver
    if _driver is None:
        _driver = neo4j.GraphDatabase.driver(MEMGRAPH_URI)
    return _driver


def run_query(query: str, params: dict | None = None) -> list[dict]:
    """Execute a Cypher query and return a list of row dicts."""
    with get_driver().session() as session:
        return [dict(r) for r in session.run(query, params or {})]


def run_write(query: str, params: dict | None = None) -> None:
    """Execute a write Cypher query (CREATE / MERGE / DELETE)."""
    with get_driver().session() as session:
        session.run(query, params or {})


# ── LLM (OpenAI-compatible) ───────────────────────────────────────────────────
import os
from pathlib import Path

# Load .env from the project root (one level above v4/)
_env_path = Path(__file__).resolve().parent.parent / ".env"
if _env_path.exists():
    try:
        from dotenv import load_dotenv
        load_dotenv(dotenv_path=_env_path, override=False)
    except ImportError:
        pass  # dotenv optional; set env vars manually if not installed

_llm = None


def get_llm():
    """Return a LangChain ChatOpenAI client configured from environment variables.

    Required env var: OPENAI_API_KEY
    Optional env vars:
        OPENAI_BASE_URL  — override for self-hosted / proxy endpoints
        LLM_MODEL        — model name (default: gpt-4o-mini)
    """
    global _llm
    if _llm is None:
        from langchain_openai import ChatOpenAI
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "OPENAI_API_KEY is not set. Copy .env.example to .env and add your key."
            )
        kwargs = dict(
            api_key=api_key,
            model=os.environ.get("LLM_MODEL", "gpt-4o-mini"),
            temperature=0,
            max_tokens=4096,
        )
        base_url = os.environ.get("OPENAI_BASE_URL")
        if base_url:
            kwargs["base_url"] = base_url
        _llm = ChatOpenAI(**kwargs)
    return _llm
