"""
v4 — KG-RAG v4 package.

Key improvements over v3:
  - NLI-based complexity classifier (no hardcoded keywords)
  - GNN-first retrieval for all sub-questions in analytical chain
  - LLM only used as retrieval fallback (not for classification)

Public API:
    from v4 import ask
    result = ask("What functions does AirbagController call?")
    print(result.answer)
"""
from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .pipeline import PipelineResult


def ask(question: str, verbose: bool = False) -> "PipelineResult":
    from .pipeline import ask as _ask
    return _ask(question, verbose=verbose)


__all__ = ["ask", "PipelineResult"]
