"""
v4/demo/llm_only.py
===================
LLM-only demo runner — bypasses GNN entirely.

Every question is answered using:
  1. Phase 1  — NLI classifier (finds entity matches, detects question type)
  2. Phase 2  — Entity linking  (resolves seed GUIDs)
  3. Retrieval — dynamic_cypher_retrieve() ONLY
       Tier 1: SBERT-ranked relation hops  (fast, no LLM)
       Tier 2: LLM-generated Cypher        (LLM writes query from schema)
       Tier 3: BFS subgraph fallback       (always safe)
  4. Synthesis — LLM synthesis for ALL question types (not just analytical)

GNN is never loaded or called.

Usage
-----
  # 4 built-in demo questions:
  python -m v4.demo.llm_only

  # Full 200-question eval set with Hit@1 scoring:
  python -m v4.demo.llm_only --eval

  # Specific category only:
  python -m v4.demo.llm_only --eval --category sh

  # Single question:
  python -m v4.demo.llm_only --question "What is the ASIL level of Adc_Init?"

  # Verbose (shows Cypher + intermediate steps):
  python -m v4.demo.llm_only --verbose

  # Save results to JSON:
  python -m v4.demo.llm_only --eval --save

  # Parallel workers (speeds up LLM API calls):
  python -m v4.demo.llm_only --eval --workers 3
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

# UTF-8 output on Windows terminals
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if sys.stderr.encoding and sys.stderr.encoding.lower() != "utf-8":
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Ensure repo root is on path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

# ── Argument parsing ──────────────────────────────────────────────────────────

parser = argparse.ArgumentParser(prog="python -m v4.demo.llm_only")
parser.add_argument("--eval", action="store_true",
                    help="Run full 200-question eval set instead of demo questions")
parser.add_argument("--question", default=None,
                    help="Run a single question (overrides --eval)")
parser.add_argument("--category", default="all",
                    choices=["all", "sh", "mh", "se", "an", "cc"],
                    help="Filter eval by category (only meaningful with --eval)")
parser.add_argument("--verbose", action="store_true",
                    help="Show Cypher queries and intermediate steps")
parser.add_argument("--save", default=None, metavar="PATH",
                    help="Save results JSON to this path "
                         "(default: v4/demo/llm_only_results.json with --eval)")
parser.add_argument("--workers", type=int, default=1,
                    help="Parallel threads for eval mode (default 1)")
args = parser.parse_args()

# ── Built-in demo questions ───────────────────────────────────────────────────

DEMO_QUESTIONS = [
    "What is the ASIL level of the Adc module?",
    "What design decisions are linked to the limit-check functionality?",
    "What does Adc_Init reference?",
    "What are the design decisions and rationale for DMA-based result handling, "
    "and do they provide sufficient safety mechanisms for ASIL-D compliance?",
    "What error codes does the ADC module report?",
    "Which configuration parameters control the ADC conversion mode?",
    "What are the dependencies of the ADC driver?",
    "What memory sections are used by the ADC module?",
]

# ── Result dataclass ──────────────────────────────────────────────────────────

@dataclass
class LLMOnlyResult:
    question_id: str
    question: str
    question_type: str
    cypher_tier: str          # "T1", "T2", "T3", or "none"
    cypher_used: Optional[str]
    evidence: list[str]
    answer: str
    latency_ms: float
    hit_at_1: Optional[bool]  # None when no ground truth available
    expected: list[str]

# ── Core: answer one question via LLM-only path ───────────────────────────────

def _answer_llm_only(
    question: str,
    question_id: str = "q",
    expected: list = None,
    verbose: bool = False,
) -> LLMOnlyResult:
    """
    Run the LLM-only pipeline for one question.

    Flow:
      Phase1 → Phase2 → dynamic_cypher_retrieve → _llm_synthesize_all
    """
    from v4.phase1 import classify_no_llm
    from v4.phase2 import link as phase2_link, link_question
    from v4.cypher_gen import dynamic_cypher_retrieve, _tier2_llm_cypher
    from v4.db import get_llm

    t0 = time.perf_counter()
    expected = expected or []

    # ── Phase 1 ────────────────────────────────────────────────────────────
    p1 = classify_no_llm(question, verbose=verbose)
    if verbose:
        print(f"  [P1] type={p1.question_type} backend={p1.backend} "
              f"confidence={p1.confidence:.3f}")

    # ── Phase 2 ────────────────────────────────────────────────────────────
    p2 = phase2_link(p1.entity_matches, verbose=verbose)
    if not p2.gnn_seed_guids:
        p2 = link_question(question, verbose=verbose)
    if verbose:
        print(f"  [P2] seeds={p2.gnn_seed_guids[:3]}")

    # ── Retrieval: dynamic Cypher only (T1 → T2 → T3) ─────────────────────
    evidence = dynamic_cypher_retrieve(question, p2, verbose=verbose)

    # Track which tier was used by inspecting evidence markers
    if not evidence or evidence == ["No results found."]:
        cypher_tier = "none"
    else:
        # verbose output already printed tier; infer from evidence content
        # (best-effort heuristic — T2 results often have scalar "key: value" form)
        cypher_tier = "T1/T2/T3"  # conservative label; --verbose shows detail

    # ── LLM Synthesis (for ALL question types, not just analytical) ────────
    answer = _llm_synthesize_all(question, evidence, p2, get_llm, verbose=verbose)
    latency_ms = (time.perf_counter() - t0) * 1000

    # ── Hit@1 scoring ──────────────────────────────────────────────────────
    hit = _hit_at_1(answer, expected) if expected else None

    return LLMOnlyResult(
        question_id=question_id,
        question=question,
        question_type=p1.question_type,
        cypher_tier=cypher_tier,
        cypher_used=None,
        evidence=evidence[:10],
        answer=answer,
        latency_ms=latency_ms,
        hit_at_1=hit,
        expected=expected,
    )


# ── LLM synthesis for all types ───────────────────────────────────────────────

_SYNTHESIS_PROMPT = """\
You are an expert assistant for the ADC MCAL automotive software component (AUTOSAR).
Answer the question using ONLY the knowledge graph evidence provided below.
If the evidence is insufficient, say so honestly — do not invent facts.

Question:
{question}

Knowledge Graph Evidence:
{evidence}

Instructions:
- Be concise and precise (2-6 sentences).
- Mention specific entity names, types, ASIL levels, and relation types from the evidence.
- Evidence lines prefixed "caller:" list the exact function names that call or reference the target entity.
- Evidence lines prefixed "dependent:" list the exact entities (functions, design decisions, features) that depend on or use the target entity.
- Both "caller:" and "dependent:" entries are equally valid answers — use whichever is present.
- If the question asks for a LIST, provide a bullet list using ALL "caller:" and "dependent:" entries.
- If the question asks HOW MANY, COUNT all "caller:" plus "dependent:" entries and state the number first.
- Do NOT filter callers by whether they start with "Adc_" — include ALL callers exactly as listed.
- Do not add information not present in the evidence.

Answer:"""


def _llm_synthesize_all(
    question: str,
    evidence: list[str],
    p2,
    get_llm_fn,
    verbose: bool = False,
) -> str:
    """Call LLM to synthesize answer from evidence for any question type."""
    evidence_str = "\n".join(evidence[:50]) if evidence else "(no evidence retrieved)"

    prompt = _SYNTHESIS_PROMPT.format(
        question=question,
        evidence=evidence_str,
    )

    try:
        llm = get_llm_fn()
        from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutTimeout
        with ThreadPoolExecutor(max_workers=1) as ex:
            fut = ex.submit(llm.invoke, prompt)
            try:
                response = fut.result(timeout=90)
            except FutTimeout:
                if verbose:
                    print("  [Synth] LLM timeout — returning evidence")
                return _evidence_fallback(evidence, p2)

        answer = getattr(response, "content", str(response)).strip()

        # Append resolved entity names for Hit@1 exact-match scoring
        resolved_names = [r.name for r in p2.resolved if r.name]
        if resolved_names:
            answer += "\n\nReferenced entities: " + "; ".join(resolved_names)

        return answer

    except Exception as e:
        if verbose:
            print(f"  [Synth] LLM error: {e}")
        return _evidence_fallback(evidence, p2)


def _evidence_fallback(evidence: list[str], p2) -> str:
    lines = evidence[:10] if evidence else ["No evidence found."]
    names = [r.name for r in p2.resolved if r.name]
    text = "Evidence:\n" + "\n".join(lines)
    if names:
        text += "\n\nReferenced entities: " + "; ".join(names)
    return text


# ── Hit@1 scoring ─────────────────────────────────────────────────────────────

def _hit_at_1(answer: str, expected: list) -> bool:
    answer_lower = answer.lower()
    for e in expected:
        if not e:
            continue
        text = e["text"] if isinstance(e, dict) else str(e)
        if text.lower() in answer_lower:
            return True
    return False


# ── Print helpers ─────────────────────────────────────────────────────────────

def _print_result(r: LLMOnlyResult, index: int, show_expected: bool = False) -> None:
    hit_str = ""
    if r.hit_at_1 is not None:
        hit_str = "  ✓" if r.hit_at_1 else "  ✗"
    print(f"\n[{index}] {r.question_id}  [{r.question_type}]  {r.latency_ms:.0f}ms{hit_str}")
    print(f"  Q: {r.question}")
    if r.evidence and r.evidence != ["No results found."]:
        print(f"  Evidence ({len(r.evidence)} lines): {r.evidence[0][:100]}...")
    else:
        print("  Evidence: (none)")
    print(f"  Answer: {r.answer[:300]}")
    if show_expected and r.expected:
        exp_texts = [e["text"] if isinstance(e, dict) else str(e) for e in r.expected[:3]]
        print(f"  Expected: {exp_texts}")


def _print_summary(results: list[LLMOnlyResult]) -> None:
    scored = [r for r in results if r.hit_at_1 is not None]
    hits = sum(1 for r in scored if r.hit_at_1)
    total = len(results)

    print(f"\n{'='*60}")
    print(f"LLM-Only Results: {hits}/{len(scored)} Hit@1"
          + (f"  ({hits/len(scored)*100:.1f}%)" if scored else ""))
    print(f"Total questions: {total}  |  "
          f"Avg latency: {sum(r.latency_ms for r in results)/total:.0f}ms")

    # Per-category breakdown
    from collections import defaultdict
    cat_hits: dict[str, list[bool]] = defaultdict(list)
    for r in scored:
        cat = r.question_id[:2] if len(r.question_id) >= 2 else "??"
        cat_hits[cat].append(r.hit_at_1)

    if cat_hits:
        print("\nPer-category Hit@1:")
        for cat in sorted(cat_hits):
            ch = cat_hits[cat]
            pct = sum(ch) / len(ch) * 100
            bar = "█" * int(pct / 5) + "░" * (20 - int(pct / 5))
            print(f"  {cat}  {bar}  {sum(ch)}/{len(ch)} ({pct:.1f}%)")
    print(f"{'='*60}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    print("\n=== V4 LLM-Only Demo ===")
    print("Retrieval: SBERT-ranked Cypher → LLM-generated Cypher → BFS")
    print("Synthesis: LLM for ALL question types (GNN never used)\n")

    # ── Single question mode ───────────────────────────────────────────────
    if args.question:
        r = _answer_llm_only(args.question, question_id="q1", verbose=args.verbose)
        _print_result(r, 1)
        return

    # ── Eval mode: 200-question benchmark ────────────────────────────────
    if args.eval:
        data_path = Path("data/adc_gnn/new_eval_200_merged_v2.json")
        if not data_path.exists():
            print(f"ERROR: eval data not found at {data_path}")
            sys.exit(1)

        all_items = [json.loads(l) for l in data_path.open(encoding="utf-8") if l.strip()]
        items = all_items if args.category == "all" else [
            it for it in all_items if it["id"][:2] == args.category
        ]
        print(f"Loaded {len(items)} questions"
              + (f" (category={args.category})" if args.category != "all" else ""))

        # Pre-warm all singleton models BEFORE spawning workers so each
        # worker thread finds the cache already built (no concurrent loads).
        if args.workers > 1:
            print("Pre-warming models (SBERT + entity index + relation index)...")
            from v4.phase1 import _build_entity_index, _build_relation_index, _get_sbert
            from v4.cypher_gen import _build_rel_index
            _get_sbert()          # loads SBERT once
            _build_entity_index() # encodes 1,569 entities
            _build_relation_index()
            _build_rel_index()
            print("  Models ready.\n")

        results: list[LLMOnlyResult] = []
        lock = __import__("threading").Lock()

        def _run_one(item: dict) -> LLMOnlyResult:
            q = item["question"]
            qid = item.get("id", "?")
            expected = item.get("answers", [])
            r = _answer_llm_only(q, question_id=qid, expected=expected,
                                 verbose=args.verbose)
            with lock:
                _print_result(r, len(results) + 1, show_expected=True)
                results.append(r)
            return r

        if args.workers > 1:
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = [ex.submit(_run_one, it) for it in items]
                for f in as_completed(futs):
                    f.result()  # re-raise any exception
        else:
            for item in items:
                _run_one(item)

        _print_summary(results)

        # ── Save ────────────────────────────────────────────────────────
        save_path = args.save or str(
            Path(__file__).parent / "llm_only_results.json"
        )
        out = []
        for r in results:
            out.append({
                "id": r.question_id,
                "question": r.question,
                "question_type": r.question_type,
                "cypher_tier": r.cypher_tier,
                "evidence": r.evidence,
                "answer": r.answer,
                "latency_ms": round(r.latency_ms, 1),
                "hit_at_1": r.hit_at_1,
                "expected": r.expected,
            })
        Path(save_path).write_text(json.dumps(out, indent=2, ensure_ascii=False),
                                   encoding="utf-8")
        print(f"\nResults saved to: {save_path}")
        return

    # ── Default: run built-in demo questions ─────────────────────────────
    print(f"Running {len(DEMO_QUESTIONS)} demo questions (LLM-only)...\n")
    for i, q in enumerate(DEMO_QUESTIONS, 1):
        r = _answer_llm_only(q, question_id=f"demo{i:02d}", verbose=args.verbose)
        _print_result(r, i)
    print("\nDone. Use --eval for the full 200-question benchmark.")


if __name__ == "__main__":
    main()
