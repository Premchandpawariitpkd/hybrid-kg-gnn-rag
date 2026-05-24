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


# ── LLM (Infineon gateway) ────────────────────────────────────────────────────
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

_llm = None


def get_llm():
    global _llm
    if _llm is None:
        from API import initialize_infineon_llm_client
        _llm = initialize_infineon_llm_client(model="gpt-5")
    return _llm
