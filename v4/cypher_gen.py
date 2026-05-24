"""
v4/cypher_gen.py
================
Dynamic Cypher query generation — fallback when GNN returns empty or fails.

Strategy (three tiers, executed in order until results are found):

  Tier 1 — SBERT + Ontology (no LLM)
    • Encode question with SBERT.
    • Cosine-rank all 31 ADC relations against the question.
    • For each top-k seed GUID × top-k relation:
        - structural relation  → hop_by_guid / reverse_hop_by_guid
        - property relation    → property_by_guid (fetch full node, extract property)
    • Also runs BFS subgraph (1..2 hops) on each seed GUID as a catch-all.

  Tier 2 — LLM-generated Cypher (if Tier 1 returns nothing useful)
    • Prompt the LLM with:
        - question
        - resolved entity names + GUIDs
        - full ADC relation registry (names + descriptions)
        - 5 example Cypher templates
    • Parse and SANITIZE the response (READ-only guard: reject MERGE/CREATE/DELETE/SET).
    • Execute validated query.

  Tier 3 — BFS fallback (always safe)
    • Run bfs_subgraph on every seed GUID, return raw neighbours.

Public API
----------
    from v4.cypher_gen import dynamic_cypher_retrieve
    results = dynamic_cypher_retrieve(question, p1, p2, verbose=False)
"""
from __future__ import annotations

import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError
from typing import TYPE_CHECKING

import numpy as np

from .db import run_query
from .ontology import RELATIONS, CYPHER_TEMPLATES

if TYPE_CHECKING:
    from .phase2 import Phase2Result


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_ADC_PRIORITY_KEYS = ["_name", "display", "ASIL", "Type", "_description", "_fqn"]
_SKIP_KEYS = {"guid", "v3_airbag", "visual_group", "jsonDirPath", "pyDump",
              "read", "write", "mode", "option", "isPublished", "label"}

# Regex to detect aggregation/caller-type questions (triggers Tier 0)
_AGGREGATION_RE = re.compile(
    r'\b(how many|enumerate all|list all|'
    r'which .{0,30}(?:function|routine)[s]? (?:call|invoke|reference|use)[s]?|'
    r'what .{0,30}(?:function|routine)[s]? (?:call|invoke|reference|use)[s]?)\b',
    re.IGNORECASE,
)

# Extract function/macro/API names embedded in questions
_FUNC_NAME_RE = re.compile(
    r'\b(Adc_[A-Za-z_]+|Dma_[A-Za-z_]+|Cdsp_[A-Za-z_]+|Dem_[A-Za-z_]+|'
    r'MCAL(?:UTIL)?_[A-Za-z_]+)\b'
)
# Extract "ADC: ..." concept names from questions
_ADC_CONCEPT_RE = re.compile(r'ADC:\s+[A-Za-z][^?.\n,]{3,}')

# READ-only Cypher guard: these clauses must not appear in LLM-generated queries
_WRITE_PATTERN = re.compile(
    r'\b(CREATE|MERGE|DELETE|DETACH\s+DELETE|SET|REMOVE|DROP|CALL\s+apoc\.)\b',
    re.IGNORECASE,
)


def _fmt_node(node_dict: dict) -> str:
    """Convert a raw Memgraph node dict to a readable summary string."""
    parts: list[str] = []

    def _clean(v: object) -> str:
        s = re.sub(r"<[^>]+>", " ", str(v))
        s = re.sub(r"\s+", " ", s).strip()
        return s[:200]

    for k in _ADC_PRIORITY_KEYS:
        v = node_dict.get(k)
        if v is not None and str(v).strip():
            parts.append(f"{k}: {_clean(v)}")

    for k, v in node_dict.items():
        if k in _SKIP_KEYS or k in _ADC_PRIORITY_KEYS:
            continue
        if k.endswith("_sources") or k.startswith("_"):
            continue
        if v is not None and str(v).strip() and str(v) not in ("False", "[]", "{}"):
            parts.append(f"{k}: {_clean(v)}")
        if len(parts) >= 8:
            break

    return " | ".join(parts)


def _node_rows(rows: list[dict]) -> list[str]:
    lines: list[str] = []
    for row in rows:
        flat: dict = {}
        for k, v in row.items():
            if hasattr(v, "items"):
                flat.update(dict(v))
            else:
                flat[k] = v
        line = _fmt_node(flat)
        if line:
            lines.append(line)
    return lines


def _is_safe_cypher(query: str) -> bool:
    """Return True if the Cypher contains no write clauses."""
    return not _WRITE_PATTERN.search(query)


# ---------------------------------------------------------------------------
# SBERT relation ranking (lazy singleton)
# ---------------------------------------------------------------------------

_sbert = None
_rel_index: list[tuple[str, bool, np.ndarray]] | None = None   # (rel_name, structural, emb)
_model_lock = threading.Lock()


def _get_sbert():
    global _sbert
    if _sbert is None:
        with _model_lock:
            if _sbert is None:  # double-checked locking
                from sentence_transformers import SentenceTransformer
                _sbert = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    return _sbert


def _build_rel_index() -> None:
    global _rel_index
    if _rel_index is not None:
        return
    sbert = _get_sbert()
    rels = list(RELATIONS.keys())
    descs = [RELATIONS[r]["description"] for r in rels]
    embs = sbert.encode(descs, normalize_embeddings=True)
    with _model_lock:
        if _rel_index is None:
            _rel_index = [(rels[i], RELATIONS[rels[i]]["structural"], embs[i]) for i in range(len(rels))]


def _rank_relations(question: str, top_k: int = 5) -> list[tuple[str, bool, float]]:
    """
    Return top-k (relation_name, is_structural, cosine_score) sorted by score desc.
    """
    _build_rel_index()
    sbert = _get_sbert()
    q_emb = sbert.encode([question], normalize_embeddings=True)[0]
    scored = [(name, struct, float(np.dot(q_emb, emb))) for name, struct, emb in _rel_index]
    scored.sort(key=lambda x: x[2], reverse=True)
    return scored[:top_k]


# ---------------------------------------------------------------------------
# Tier 0 — Aggregation reverse-lookup (for AN questions)
# ---------------------------------------------------------------------------

def _tier0_aggregation(
    question: str,
    seed_guids: list[str],
    resolved_names: list[str],
    verbose: bool,
) -> list[str]:
    """
    Targeted Cypher for aggregation (AN) questions.

    Step 1: Collect all candidate GUIDs:
      - seed_guids from Phase1 entity resolution
      - Direct KG lookup by _name for function/entity names extracted from question
        (fixes cases where Phase1 resolves to an artifact/file node instead of the
        actual function node)

    Step 2: For each GUID run two reverse-lookup patterns:
      A. Reverse caller lookup (references_via_*): which functions call/use this entity?
      B. Reverse dependency (has_decisions): which design decisions depend on this entity?

    Returns combined list, or [] if nothing found.
    """
    results: list[str] = []
    seen: set[str] = set()

    # ── Collect all candidate GUIDs ────────────────────────────────────────
    all_guids: list[str] = list(seed_guids[:3])
    seen_guids: set[str] = set(all_guids)

    # Extract entity names from question + Phase1 resolved names
    candidate_names: set[str] = set(n for n in resolved_names if n)
    for m in _FUNC_NAME_RE.finditer(question):
        candidate_names.add(m.group(0))
    for m in _ADC_CONCEPT_RE.finditer(question):
        candidate_names.add(m.group(0).strip())

    # Look up GUIDs by _name directly — bypasses wrong-entity resolution
    for name in candidate_names:
        rows = run_query(
            'MATCH (e) WHERE e._name = $name OR e.name = $name '
            'RETURN e.guid AS guid LIMIT 3',
            {'name': name}
        )
        for r in rows:
            g = r.get('guid')
            if g and g not in seen_guids:
                seen_guids.add(g)
                all_guids.append(g)

    if not all_guids:
        return []

    if verbose:
        print(f"  [CypherGen T0] checking {len(all_guids)} GUIDs "
              f"({len(seed_guids)} seed + {len(all_guids)-len(seed_guids)} by name)")

    # ── Reverse lookups for each GUID ──────────────────────────────────────
    for guid in all_guids[:8]:
        # Pattern A: reverse caller lookup (functions that call/reference this entity)
        rows_callers = run_query(
            CYPHER_TEMPLATES["reverse_callers_by_guid"], {"guid": guid}
        )
        if rows_callers:
            for r in rows_callers:
                name = r.get("name")
                if name and name not in seen:
                    seen.add(name)
                    results.append(f"caller: {name}")
            if verbose:
                print(f"  [CypherGen T0] reverse_callers GUID {guid[:8]} → {len(rows_callers)} callers")

        # Pattern B: reverse dependency lookup (design decisions that depend on this entity)
        rows_deps = run_query(
            CYPHER_TEMPLATES["reverse_dependents_by_guid"], {"guid": guid}
        )
        if rows_deps:
            for r in rows_deps:
                name = r.get("name")
                if name and name not in seen:
                    seen.add(name)
                    results.append(f"dependent: {name}")
            if verbose:
                print(f"  [CypherGen T0] reverse_dependents GUID {guid[:8]} → {len(rows_deps)} dependents")

    return results


# ---------------------------------------------------------------------------
# Tier 1 — SBERT + Ontology, no LLM
# ---------------------------------------------------------------------------

def _tier1_sbert_ontology(
    question: str,
    seed_guids: list[str],
    verbose: bool,
) -> list[str]:
    """
    For each seed GUID × top-5 relations:
      - structural → hop forward + reverse
      - property   → full node fetch

    Also runs all_hops_from_guid as a broad sweep.
    """
    if not seed_guids:
        return []

    top_rels = _rank_relations(question, top_k=5)
    results: list[str] = []
    seen: set[str] = set()

    def _add(lines: list[str]) -> None:
        for l in lines:
            if l not in seen:
                seen.add(l)
                results.append(l)

    for guid in seed_guids[:3]:
        # Broad sweep: every outgoing edge from this node
        rows = run_query(CYPHER_TEMPLATES["all_hops_from_guid"], {"guid": guid})
        if rows:
            for r in rows:
                tgt = r.get("name") or "(unnamed)"
                rel = r.get("relation", "edge")
                desc = r.get("desc") or ""
                line = f"{rel}: {tgt}" + (f" | {desc[:120]}" if desc.strip() else "")
                if line not in seen:
                    seen.add(line)
                    results.append(line)
            if verbose:
                print(f"  [CypherGen T1] all_hops GUID {guid[:8]} → {len(rows)} rows")

        # Targeted hops for top-ranked relations
        for rel_name, is_structural, score in top_rels:
            if score < 0.30:
                continue
            if is_structural:
                # Forward hop
                tmpl = CYPHER_TEMPLATES["hop_by_guid"].format(relation=rel_name)
                rows_fwd = run_query(tmpl, {"guid": guid})
                if rows_fwd:
                    for r in rows_fwd:
                        name = r.get("name") or "(unnamed)"
                        _add([f"{rel_name}: {name}"])

                # Reverse hop (who points TO this node via this relation?)
                tmpl_rev = CYPHER_TEMPLATES["reverse_hop_by_guid"].format(relation=rel_name)
                rows_rev = run_query(tmpl_rev, {"guid": guid})
                if rows_rev:
                    for r in rows_rev:
                        name = r.get("name") or "(unnamed)"
                        _add([f"(reverse) {rel_name}: {name}"])
            else:
                # Property relation → fetch full node
                rows_prop = run_query(CYPHER_TEMPLATES["property_by_guid"].format(), {"guid": guid})
                _add(_node_rows(rows_prop))

    return results


# ---------------------------------------------------------------------------
# Tier 2 — LLM-generated Cypher
# ---------------------------------------------------------------------------

_SCHEMA_SUMMARY = None


def _build_schema_summary() -> str:
    global _SCHEMA_SUMMARY
    if _SCHEMA_SUMMARY is not None:
        return _SCHEMA_SUMMARY

    lines = ["ADC Knowledge Graph Schema", "==========================",
             "", "Node labels: Entity", "Key properties: guid, _name, display, _description, _fqn, ASIL, Type",
             "", "Edge types (relation_name — description):"]
    for rel, meta in RELATIONS.items():
        kind = "structural" if meta["structural"] else "property-lookup"
        lines.append(f"  {rel}  [{kind}]  —  {meta['description']}")

    lines += [
        "",
        "Cypher template examples:",
        "  -- Fetch full node by GUID:",
        "     MATCH (e {guid: $guid}) RETURN e",
        "  -- One-hop forward:",
        "     MATCH (src {guid: $guid})-[r:has_er]->(tgt) RETURN tgt._name AS name, type(r) AS relation",
        "  -- One-hop reverse (who calls this node?):",
        "     MATCH (src)-[r:references_via_function]->(tgt {guid: $guid}) RETURN src._name AS name",
        "  -- BFS 2-hop neighbourhood:",
        "     MATCH path=(seed {guid: $guid})-[*1..2]-(n) RETURN DISTINCT n._name AS name, n.guid AS guid",
        "  -- Multi-seed hop (use WHERE IN list):",
        "     MATCH (src)-[r:has_cfgParam]->(tgt) WHERE src.guid IN $guids RETURN src._name, tgt._name",
    ]
    _SCHEMA_SUMMARY = "\n".join(lines)
    return _SCHEMA_SUMMARY


_LLM_PROMPT = """\
You are an expert in Memgraph (Neo4j-compatible) Cypher and the ADC automotive knowledge graph.

TASK
----
Write a READ-ONLY Cypher query to answer the following question.
Use ONLY MATCH, RETURN, WHERE, WITH, OPTIONAL MATCH, ORDER BY, LIMIT.
Do NOT use CREATE, MERGE, DELETE, SET, REMOVE, or any write clause.
Output ONLY the Cypher query — no explanation, no markdown fences.

RESOLVED SEED ENTITIES
-----------------------
{entities}

SCHEMA
------
{schema}

QUESTION
--------
{question}

CYPHER QUERY:"""


def _tier2_llm_cypher(
    question: str,
    seed_guids: list[str],
    resolved_names: list[str],
    verbose: bool,
) -> list[str]:
    """
    Ask the LLM to write a Cypher query given the schema + seed entities.
    Validates READ-only constraint before executing.
    """
    try:
        from .db import get_llm
        llm = get_llm()
    except Exception as e:
        if verbose:
            print(f"  [CypherGen T2] LLM unavailable: {e}")
        return []

    # Build entity context string
    entity_lines = [f"  {name}  (guid: {guid})"
                    for name, guid in zip(resolved_names, seed_guids)]
    entity_str = "\n".join(entity_lines) if entity_lines else "  (none resolved)"

    prompt = _LLM_PROMPT.format(
        entities=entity_str,
        schema=_build_schema_summary(),
        question=question,
    )

    try:
        # Use plain invoke (string input) with 60 s timeout via ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=1) as ex:
            fut = ex.submit(llm.invoke, prompt)
            try:
                response = fut.result(timeout=60)
            except TimeoutError:
                if verbose:
                    print("  [CypherGen T2] LLM timeout")
                return []

        # Extract text — LLM may return AIMessage or str
        cypher_raw = getattr(response, "content", str(response)).strip()

        # Strip markdown code fences if present
        cypher_raw = re.sub(r"^```[a-zA-Z]*\n?", "", cypher_raw, flags=re.MULTILINE)
        cypher_raw = re.sub(r"\n?```$", "", cypher_raw, flags=re.MULTILINE).strip()

        if verbose:
            print(f"  [CypherGen T2] LLM Cypher:\n    {cypher_raw}")

        # Safety: reject if any write clause detected
        if not _is_safe_cypher(cypher_raw):
            if verbose:
                print("  [CypherGen T2] REJECTED — write clause detected")
            return []

        # Must contain MATCH and RETURN at minimum
        if not re.search(r'\bMATCH\b', cypher_raw, re.IGNORECASE):
            if verbose:
                print("  [CypherGen T2] REJECTED — no MATCH clause")
            return []

        # Inject seed guids as $guids param if query references it
        params: dict = {}
        if "$guid" in cypher_raw and seed_guids:
            params["guid"] = seed_guids[0]
        if "$guids" in cypher_raw and seed_guids:
            params["guids"] = seed_guids

        rows = run_query(cypher_raw, params)
        lines = _node_rows(rows)

        # Also grab any plain scalar values the LLM query may have returned
        for row in rows:
            for k, v in row.items():
                if not hasattr(v, "items") and v is not None:
                    line = f"{k}: {str(v)[:200]}"
                    if line not in lines:
                        lines.append(line)

        if verbose:
            print(f"  [CypherGen T2] executed → {len(lines)} lines")
        return lines

    except Exception as e:
        if verbose:
            print(f"  [CypherGen T2] error: {e}")
        return []


# ---------------------------------------------------------------------------
# Tier 3 — BFS subgraph fallback (always safe, always has results if seed exists)
# ---------------------------------------------------------------------------

def _tier3_bfs(seed_guids: list[str], verbose: bool) -> list[str]:
    results: list[str] = []
    seen: set[str] = set()
    for guid in seed_guids[:2]:
        rows = run_query(CYPHER_TEMPLATES["bfs_subgraph"].format(), {"guid": guid})
        for r in rows:
            name = r.get("name") or r.get("guid", "?")
            line = f"neighbour: {name}"
            if line not in seen:
                seen.add(line)
                results.append(line)
        if verbose:
            print(f"  [CypherGen T3] BFS GUID {guid[:8]} → {len(rows)} neighbours")
    return results


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def dynamic_cypher_retrieve(
    question: str,
    p2: "Phase2Result",
    verbose: bool = False,
) -> list[str]:
    """
    Three-tier dynamic Cypher fallback.

    Tier 1: SBERT-ranked relation hops (fast, no LLM)
    Tier 2: LLM writes the Cypher given schema + seed entities (if T1 empty)
    Tier 3: BFS subgraph on seed GUIDs (always runs if T1+T2 empty)

    Returns a non-empty list of evidence strings, or ['No results found.']
    if nothing is in the KG for these seeds.
    """
    seed_guids = p2.gnn_seed_guids if p2 else []
    resolved_names = [r.name for r in (p2.resolved if p2 else [])]

    if verbose:
        print(f"\n[CypherGen] fallback for: {question!r}")
        print(f"  seeds={seed_guids}, resolved={resolved_names}")

    # ── Tier 0 — aggregation reverse-lookup ────────────────────────────────
    if _AGGREGATION_RE.search(question):
        t0 = _tier0_aggregation(question, seed_guids, resolved_names, verbose)
        if t0:
            if verbose:
                print(f"  [CypherGen] T0 succeeded → {len(t0)} lines")
            return t0

    # ── Tier 1 ─────────────────────────────────────────────────────────────
    t1 = _tier1_sbert_ontology(question, seed_guids, verbose)
    if t1:
        if verbose:
            print(f"  [CypherGen] T1 succeeded → {len(t1)} lines")
        return t1

    # ── Tier 2 ─────────────────────────────────────────────────────────────
    if verbose:
        print("  [CypherGen] T1 empty — trying LLM Cypher (T2)")
    t2 = _tier2_llm_cypher(question, seed_guids, resolved_names, verbose)
    if t2:
        if verbose:
            print(f"  [CypherGen] T2 succeeded → {len(t2)} lines")
        return t2

    # ── Tier 3 ─────────────────────────────────────────────────────────────
    if verbose:
        print("  [CypherGen] T2 empty — BFS fallback (T3)")
    t3 = _tier3_bfs(seed_guids, verbose)
    if t3:
        return t3

    return ["No results found."]
