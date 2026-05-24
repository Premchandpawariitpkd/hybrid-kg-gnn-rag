"""
v4/retrieval.py
===============
Retrieval backends: Cypher, GNN (ReaRev via v2), Hybrid, Analytical chain.

Backend dispatch (Router):
  direct_lookup → cypher_retrieve()
  hop + gnn     → gnn_retrieve()
  hop + hybrid  → hybrid_retrieve()
  analytical    → analytical_chain()  (sequential sub-question execution)

GNN is the primary backend for all questions. No LLM retrieval.
"""
from __future__ import annotations

import re
from typing import Optional

from .db import run_query
from .ontology import ENTITIES, RELATIONS, CYPHER_TEMPLATES
from .phase1 import Phase1Result, classify_no_llm
from .phase2 import Phase2Result, link as phase2_link


# ── Helper: format a KG node as a readable string ─────────────────────────────

# ADC node property priority list — shown first in formatted output
_ADC_PRIORITY_KEYS = ["_name", "display", "ASIL", "Type", "_description", "_fqn"]
# Keys to always skip (internal metadata, source tracking)
_SKIP_KEYS = {"guid", "v3_airbag", "visual_group", "jsonDirPath", "pyDump",
              "read", "write", "mode", "option", "isPublished", "label"}


def _fmt_node(node_dict: dict) -> str:
    """Convert raw ADC KG node to a readable summary string."""
    import re as _re
    parts = []

    def _clean(v: object) -> str:
        s = str(v)
        # Strip HTML tags
        s = _re.sub(r"<[^>]+>", " ", s)
        s = _re.sub(r"\s+", " ", s).strip()
        return s[:200] if len(s) > 200 else s

    # Priority keys first
    for k in _ADC_PRIORITY_KEYS:
        v = node_dict.get(k)
        if v is not None and str(v).strip():
            parts.append(f"{k}: {_clean(v)}")

    # Remaining non-internal keys (skip _sources, __private, skip list)
    for k, v in node_dict.items():
        if k in _SKIP_KEYS or k in _ADC_PRIORITY_KEYS:
            continue
        if k.endswith("_sources") or k.startswith("_Component__") or k.startswith("_"):
            continue
        if v is not None and str(v).strip() and str(v) not in ("False", "[]", "{}"):
            parts.append(f"{k}: {_clean(v)}")
        if len(parts) >= 8:
            break

    return " | ".join(parts)


def _node_rows(rows: list[dict]) -> list[str]:
    """Format a list of Cypher result rows."""
    lines = []
    for row in rows:
        # If row has a node object key, flatten it
        flat: dict = {}
        for k, v in row.items():
            if hasattr(v, "items"):  # neo4j Node object
                flat.update(dict(v))
            else:
                flat[k] = v
        lines.append(_fmt_node(flat))
    return [l for l in lines if l]


# ── 1. Cypher Retrieval ────────────────────────────────────────────────────────

def cypher_retrieve(
    p1: Phase1Result,
    p2: Phase2Result,
    verbose: bool = False,
) -> list[str]:
    """
    Direct property lookup using Phase 2 GUIDs.
    Tries the best matching relation's cypher_template, falls back to full node fetch.
    """
    results: list[str] = []

    if not p2.gnn_seed_guids:
        return ["No entities resolved -- cannot execute Cypher lookup."]

    # For direct_lookup, only fetch the top-ranked entity (most relevant)
    guids_to_fetch = (
        [p2.gnn_seed_guids[0]]
        if p1.question_type == "direct_lookup"
        else p2.gnn_seed_guids
    )

    for guid in guids_to_fetch:
        # Fetch the full node
        rows = run_query(
            "MATCH (e {guid: $guid}) RETURN e",
            {"guid": guid},
        )
        if rows:
            lines = _node_rows(rows)
            results.extend(lines)
            if verbose:
                print(f"  [Cypher] GUID {guid} -> {lines[:1]}")

        # Also traverse top structural relation if detected
        for rel_match in p1.relation_matches[:2]:
            rel = rel_match["relation"]
            if rel not in RELATIONS or not RELATIONS[rel]["structural"]:
                continue
            hop_q = CYPHER_TEMPLATES["hop_by_guid"].format(relation=rel)
            hop_rows = run_query(hop_q, {"guid": guid})
            if hop_rows:
                for r in hop_rows:
                    tgt_name = r.get("name") or "(unnamed)"
                    line = f"{r.get('relation', rel)}: {tgt_name}"
                    results.append(line)
                    if verbose:
                        print(f"  [Cypher hop] {line}")

    return results if results else ["No results found."]


# ── 2. GNN Retrieval (via v2 gnn_pipeline) ────────────────────────────────────

def gnn_retrieve(
    question: str,
    p2: Phase2Result,
    verbose: bool = False,
) -> list[str]:
    """ReaRev GNN retrieval with dynamic Cypher fallback.

    Flow:
      1. Try ReaRev GNN (pre-seeded).
      2. If GNN fails or returns empty → dynamic_cypher_retrieve (3-tier).
    """
    seed_guids = p2.gnn_seed_guids
    gnn_ok = False

    # ── AN bypass: aggregation questions → skip GNN, go straight to Tier 0 ───
    from .cypher_gen import _AGGREGATION_RE, dynamic_cypher_retrieve as _dcr
    if _AGGREGATION_RE.search(question):
        if verbose:
            print("  [GNN] AN question detected — bypassing GNN → Tier 0 Cypher")
        return _dcr(question, p2, verbose=verbose)

    try:
        import sys
        from pathlib import Path
        _root = Path(__file__).resolve().parent.parent
        for _p in [str(_root), str(_root / "archive")]:
            if _p not in sys.path:
                sys.path.insert(0, _p)
        from kg_gnn_rag_v2.gnn_pipeline import online_gnn_rag_preseeded
        result = online_gnn_rag_preseeded(question, seed_guids=seed_guids, verbose=verbose)
        candidates = result.get("candidates", []) if isinstance(result, dict) else []
        reasoning_paths = result.get("reasoning_paths", []) if isinstance(result, dict) else []
        if candidates:
            # ── Signal 2: candidate name relevance check ──────────────────────
            # If none of the top-5 candidate names have any semantic overlap with
            # the question, the GNN picked irrelevant entities → skip to fallback.
            try:
                from .phase1 import _get_sbert
                import numpy as np
                _sbert = _get_sbert()
                _q_emb = _sbert.encode(question, normalize_embeddings=True)
                _names = [c["name"] for c in candidates[:5] if c.get("name")]
                if _names:
                    _c_embs = _sbert.encode(_names, normalize_embeddings=True)
                    _max_sim = float(np.max(_c_embs @ _q_emb))
                    if _max_sim < 0.10:
                        if verbose:
                            print(f"  [GNN] S2 fail — max name sim={_max_sim:.3f} < 0.10 → fallback")
                        candidates = []  # force fallback below
            except Exception:
                pass  # if SBERT unavailable, trust the candidates

        if candidates:
            lines: list[str] = []
            for c in candidates[:20]:
                guid = c.get("guid", "")
                if guid:
                    rows = run_query("MATCH (n {guid: $guid}) RETURN n", {"guid": guid})
                    lines.extend(_node_rows(rows))
            lines.extend(reasoning_paths[:10])
            if lines:
                if verbose:
                    print(f"  [GNN] {len(candidates)} candidates → {len(lines)} evidence lines")
                return lines
        if verbose:
            print("  [GNN] returned empty — falling back to dynamic Cypher")
        gnn_ok = True   # reached GNN, just got no results
    except Exception as e:
        if verbose:
            print(f"  [GNN] unavailable ({e}) — falling back to dynamic Cypher")

    # ── Fallback: dynamic Cypher generation (SBERT → LLM → BFS) ──────────────
    return _dcr(question, p2, verbose=verbose)


# ── 3. Hybrid Retrieval (GNN + Cypher concurrent) ─────────────────────────────

def hybrid_retrieve(
    question: str,
    p1: Phase1Result,
    p2: Phase2Result,
    verbose: bool = False,
) -> list[str]:
    """Run GNN and Cypher in parallel (sequential in Python), merge results."""
    gnn_results = gnn_retrieve(question, p2, verbose=verbose)
    cypher_results = cypher_retrieve(p1, p2, verbose=verbose)

    # Deduplicate while preserving order
    seen: set[str] = set()
    merged: list[str] = []
    for line in gnn_results + cypher_results:
        if line not in seen and line != "No results found.":
            seen.add(line)
            merged.append(line)

    if verbose:
        print(f"  [Hybrid] Merged {len(merged)} unique results "
              f"({len(gnn_results)} GNN + {len(cypher_results)} Cypher)")

    return merged if merged else ["No results found."]


# ── 4. Analytical Chain (sequential sub-question execution) ─────────────────

def analytical_chain(
    question: str,
    p1: Phase1Result,
    p2: Phase2Result,
    verbose: bool = False,
) -> tuple[list[str], dict[int, list[str]], dict[int, str]]:
    """
    ELECTRA clean-split → each sub-question runs GNN retrieval.

    For each sub-question in dependency order:
      1. Resolve {output_from_N} placeholder with top-1 entity name from prior step
      2. classify_no_llm(sub_q) — re-enter Phase 1
      3. phase2_link(entity_matches) — entity link for this sub-question
      4. gnn_retrieve() — GNN only
      5. Extract top-1 entity name for next placeholder resolution

    Returns:
        all_evidence:  merged results from all sub-questions
        sub_answers:   {sub_q_id: [result lines]}
        sub_routing:   {sub_q_id: "gnn"}
    """
    import re as _re
    from .phase2 import link_question

    sub_qs = p1.sub_questions

    # No decomposition — fall through to gnn_retrieve directly
    if not sub_qs:
        results = gnn_retrieve(question, p2, verbose=verbose)
        return results, {}, {0: "gnn"}

    all_evidence: list[str] = []
    sub_answers: dict[int, list[str]] = {}
    sub_routing: dict[int, str] = {}  # always "gnn"
    context_name: dict[int, str] = {}   # {id: top-1 entity name from that step}

    for sq in sub_qs:
        sq_id   = sq["id"]
        sq_text = sq["question"]

        # Resolve {output_from_N} with top-1 name from prior step
        for dep_id in sq.get("depends_on", []):
            placeholder = "{output_from_" + str(dep_id) + "}"
            replacement = context_name.get(dep_id, f"sub-question {dep_id} answer")
            sq_text = sq_text.replace(placeholder, replacement)

        if verbose:
            print(f"\n  [analytical_chain] sub-Q {sq_id}: {sq_text}")

        # Phase 1: re-classify this sub-question
        sq_p1 = classify_no_llm(sq_text, verbose=False)

        # Phase 2: entity linking for this sub-question
        sq_p2 = phase2_link(sq_p1.entity_matches, verbose=False)
        if not sq_p2.gnn_seed_guids:
            sq_p2 = link_question(sq_text, verbose=False)
        # Also merge parent p2 seeds as fallback
        if not sq_p2.gnn_seed_guids and p2.gnn_seed_guids:
            sq_p2 = p2  # inherit parent seeds

        if verbose:
            print(f"    seeds={sq_p2.gnn_seed_guids[:2]}")

        step_results = gnn_retrieve(sq_text, sq_p2, verbose=verbose)
        sub_routing[sq_id]  = "gnn"
        sub_answers[sq_id]  = step_results
        all_evidence.extend(step_results)
        if verbose:
            print(f"    [✓] sub-Q {sq_id} backend=gnn, {len(step_results)} lines")

        # Extract top-1 entity name for next placeholder
        if sq_p2.resolved:
            context_name[sq_id] = sq_p2.resolved[0].name
        elif step_results:
            m = _re.match(r"^([^->|:]+)", step_results[0])
            if m:
                context_name[sq_id] = m.group(1).strip()

    # Deduplicate while preserving order
    seen: set[str] = set()
    final: list[str] = []
    for line in all_evidence:
        if line not in seen and not line.startswith("No "):
            seen.add(line)
            final.append(line)

    return final if final else ["No results found."], sub_answers, sub_routing



# ── Router ─────────────────────────────────────────────────────────────────────

def route_and_retrieve(
    question: str,
    p1: Phase1Result,
    p2: Phase2Result,
    verbose: bool = False,
) -> tuple[list[str], dict]:
    """
    Deterministic dispatch based on p1.backend.
    Returns (raw_results, extra_info).
    """
    backend = p1.backend
    qtype = p1.question_type

    if verbose:
        print(f"\n[Router] type={qtype}, backend={backend}, "
              f"decompose={p1.needs_decomposition}, seeds={p2.gnn_seed_guids}")

    if qtype == "analytical":
        results, sub_answers, sub_routing = analytical_chain(question, p1, p2, verbose=verbose)
        return results, {"sub_answers": sub_answers, "sub_routing": sub_routing}

    if backend == "cypher":
        return cypher_retrieve(p1, p2, verbose=verbose), {}

    if backend == "hybrid":
        return hybrid_retrieve(question, p1, p2, verbose=verbose), {}

    # gnn (default)
    return gnn_retrieve(question, p2, verbose=verbose), {}
