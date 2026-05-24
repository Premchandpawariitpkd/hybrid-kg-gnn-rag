"""
v4/pipeline.py
==============
Main orchestrator: Phase 1 (NLI classifier) → Phase 2 → Router → Synthesizer.

GNN is the primary retrieval backend for all questions. No LLM retrieval.

Public API
----------
    from v4.pipeline import ask

    answer = ask("What is the expression for ImpactThreshold?")
    answer = ask("What functions does AirbagController call?", verbose=True)
"""
from __future__ import annotations

import time
from dataclasses import dataclass

from .phase1 import classify_no_llm, Phase1Result
from .phase2 import link as phase2_link, link_question, Phase2Result
from .retrieval import route_and_retrieve
from .synthesizer import synthesize


@dataclass
class PipelineResult:
    question: str
    answer: str
    question_type: str
    backend: str
    needs_decomposition: bool
    entity_guids: list[str]
    raw_results: list[str]
    latency_ms: float
    phase1: Phase1Result
    phase2: Phase2Result
    # Decomposed sub-questions and their per-sub-Q routing (always "gnn")
    sub_questions: list[dict] = None          # from p1.sub_questions
    sub_question_routing: dict = None         # {sq_id: "gnn"}
    sub_question_answers: dict = None         # {sq_id: [result lines]}


def ask(question: str, verbose: bool = False, use_synth: bool = True) -> PipelineResult:
    """
    Run the full KG-RAG v4 pipeline on a question.

    GNN is the primary retrieval backend.
    use_synth=True  : synthesizer formats the answer via LLM.
    use_synth=False : raw retrieval lines joined (eval mode, no LLM call).
    """
    t0 = time.perf_counter()

    if verbose:
        print(f"\n{'='*60}")
        print(f"Question: {question}")
        print(f"{'='*60}")

    # ── Phase 1: Classify ──────────────────────────────────────────────────────
    p1 = classify_no_llm(question, verbose=verbose)

    if verbose:
        print(f"\n[Phase 1 Result]")
        print(f"  type={p1.question_type}, backend={p1.backend}, "
              f"decompose={p1.needs_decomposition}, confidence={p1.confidence}")

    # ── Phase 2: Entity Linking ────────────────────────────────────────────────
    if p1.question_type == "direct_lookup":
        p2_direct = link_question(question, verbose=verbose)
        if p2_direct.gnn_seed_guids:
            p2 = p2_direct
        else:
            p2 = phase2_link(p1.entity_matches, verbose=verbose)
    else:
        p2 = phase2_link(p1.entity_matches, verbose=verbose)

    if not p2.gnn_seed_guids:
        if verbose:
            print("  [Phase 2] No GUIDs from entity_matches — scanning full question")
        p2 = link_question(question, verbose=verbose)

    if verbose:
        print(f"\n[Phase 2 Result]")
        print(f"  Resolved: {[(e.name, e.guid, e.strategy) for e in p2.resolved]}")
        print(f"  GNN seeds: {p2.gnn_seed_guids}")

    # ── Router + Retrieval ─────────────────────────────────────────────────────
    raw_results, extra_info = route_and_retrieve(question, p1, p2, verbose=verbose)
    sub_routing  = extra_info.get("sub_routing", {})
    sub_answers  = extra_info.get("sub_answers", {})

    if verbose:
        print(f"\n[Retrieval] {len(raw_results)} evidence lines")
        for line in raw_results[:5]:
            print(f"  {line}")
        if sub_routing:
            for sq_id, backend_used in sub_routing.items():
                sq_text = next((s["question"] for s in (p1.sub_questions or []) if s["id"] == sq_id), f"sub-Q {sq_id}")
                n_lines = len(sub_answers.get(sq_id, []))
                print(f"  [sub-Q {sq_id}] backend={backend_used}  evidence={n_lines}  q=\"{sq_text[:60]}\"")

    # ── Synthesizer ────────────────────────────────────────────────────────────
    if use_synth:
        answer = synthesize(question, p1, p2, raw_results, extra_info)
    else:
        # Eval mode: skip LLM synthesis, join raw retrieval lines directly.
        # Hit@1 checks substring match — entity names in raw_results are sufficient.
        answer = " | ".join(raw_results[:20]) if raw_results else "No results found."

    latency_ms = (time.perf_counter() - t0) * 1000

    if verbose:
        print(f"\n[Answer]\n  {answer}")
        print(f"\n[Latency] {latency_ms:.1f} ms")

    return PipelineResult(
        question=question,
        answer=answer,
        question_type=p1.question_type,
        backend=p1.backend,
        needs_decomposition=p1.needs_decomposition,
        entity_guids=p2.gnn_seed_guids,
        raw_results=raw_results,
        latency_ms=latency_ms,
        phase1=p1,
        phase2=p2,
        sub_questions=p1.sub_questions or [],
        sub_question_routing=sub_routing,
        sub_question_answers=sub_answers,
    )
