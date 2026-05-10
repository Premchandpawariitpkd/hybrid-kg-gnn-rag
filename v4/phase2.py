"""
v4/phase2.py
============
Phase 2: Entity Linking — 4-priority GUID resolution.

Priority order (same as documented in the HTML demo):
  1. SBERT semantic match — cosine similarity > 0.6 against entity embedding index
  2. Ontology pattern matching — CamelCase / AUTOSAR-style name exact/partial match
  3. Token-Jaccard similarity — token overlap ≥ 0.7
  4. Case-insensitive CONTAINS fallback — substring match

Input:  entity candidate names from Phase 1 (entity_matches[*]["name"])
        OR raw question text for full entity scan
Output: {entity_name: {guid, name, score, strategy}}
        gnn_seed_guids: [guid, ...]
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .ontology import ENTITIES

# ── Pre-built name index ───────────────────────────────────────────────────────
# entity name (lower) → guid
_NAME_INDEX: dict[str, str] = {
    meta["name"].lower(): guid for guid, meta in ENTITIES.items()
}
# All entity name tokens for Jaccard
_ENTITY_TOKENS: dict[str, set[str]] = {
    guid: set(re.split(r"[_\s]+", meta["name"].lower()))
    for guid, meta in ENTITIES.items()
}

_SBERT_THRESHOLD = 0.60
_JACCARD_THRESHOLD = 0.70

# GUID pattern: 8-character hex strings used as entity identifiers in questions
_HEX_GUID_RE = re.compile(r'\b[0-9A-Fa-f]{8}\b')
# Build a lowercase-guid → canonical-guid map for fast GUID lookup
_GUID_MAP: dict[str, str] = {g.lower(): g for g in ENTITIES}  # also upper
_GUID_MAP.update({g.upper(): g for g in ENTITIES})
_GUID_MAP.update({g: g for g in ENTITIES})

# Longest-first name lists for link_question (built lazily on first call)
_IDENT_NAMES_SORTED: list[str] = []   # identifier names (no spaces), longest first
_SPACE_NAMES_SORTED: list[str] = []   # multi-word names, longest first
_LQ_INDEX_BUILT = False


def _build_lq_index() -> None:
    global _LQ_INDEX_BUILT
    if _LQ_INDEX_BUILT:
        return
    _LQ_INDEX_BUILT = True
    for guid, meta in ENTITIES.items():
        name = meta["name"]
        if " " not in name and len(name) > 3:
            _IDENT_NAMES_SORTED.append(name)
        elif " " in name and len(name) > 10:
            _SPACE_NAMES_SORTED.append(name)
    _IDENT_NAMES_SORTED.sort(key=len, reverse=True)
    _SPACE_NAMES_SORTED.sort(key=len, reverse=True)

_sbert_embs: dict[str, np.ndarray] | None = None  # {guid: embedding}
_sbert_model = None


def _get_sbert():
    global _sbert_model
    if _sbert_model is None:
        from sentence_transformers import SentenceTransformer
        _sbert_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    return _sbert_model


def _build_embeddings():
    global _sbert_embs
    if _sbert_embs is not None:
        return
    sbert = _get_sbert()
    guids = list(ENTITIES.keys())
    texts = [f"{ENTITIES[g]['name']} {ENTITIES[g]['description']}" for g in guids]
    embs = sbert.encode(texts, normalize_embeddings=True)
    _sbert_embs = dict(zip(guids, embs))


# ── Strategy 1: SBERT semantic match ──────────────────────────────────────────

def _sbert_match(mention: str) -> Optional[tuple[str, float]]:
    """Return (guid, score) if best SBERT match ≥ threshold, else None."""
    _build_embeddings()
    sbert = _get_sbert()
    emb = sbert.encode([mention], normalize_embeddings=True)[0]
    best_guid, best_score = None, 0.0
    for guid, entity_emb in _sbert_embs.items():
        score = float(np.dot(emb, entity_emb))
        if score > best_score:
            best_score = score
            best_guid = guid
    if best_score >= _SBERT_THRESHOLD:
        return best_guid, round(best_score, 4)
    return None


# ── Strategy 2: Ontology pattern matching ─────────────────────────────────────

def _pattern_match(mention: str) -> Optional[tuple[str, float]]:
    """
    Exact or partial CamelCase / AUTOSAR name match.
    Returns (guid, 1.0) for exact, (guid, 0.85) for partial.
    """
    lower = mention.lower().strip()
    # Exact match
    if lower in _NAME_INDEX:
        return _NAME_INDEX[lower], 1.0
    # Partial: entity name contains the mention or vice versa
    for name_lower, guid in _NAME_INDEX.items():
        if lower in name_lower or name_lower in lower:
            return guid, 0.85
    # CamelCase expansion: split CamelCase and try again
    expanded = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", mention).lower()
    for name_lower, guid in _NAME_INDEX.items():
        name_expanded = re.sub(r"(?<=[a-z])(?=[A-Z])", " ",
                               ENTITIES[guid]["name"]).lower()
        if expanded == name_expanded:
            return guid, 0.95
    return None


# ── Strategy 3: Token-Jaccard ──────────────────────────────────────────────────

def _jaccard_match(mention: str) -> Optional[tuple[str, float]]:
    """Token-level Jaccard similarity ≥ threshold."""
    tokens = set(re.split(r"[_\s]+", mention.lower()))
    best_guid, best_j = None, 0.0
    for guid, entity_tokens in _ENTITY_TOKENS.items():
        if not tokens or not entity_tokens:
            continue
        j = len(tokens & entity_tokens) / len(tokens | entity_tokens)
        if j > best_j:
            best_j = j
            best_guid = guid
    if best_j >= _JACCARD_THRESHOLD:
        return best_guid, round(best_j, 4)
    return None


# ── Strategy 4: CONTAINS fallback ─────────────────────────────────────────────

def _contains_match(mention: str) -> Optional[tuple[str, float]]:
    """Case-insensitive substring match."""
    lower = mention.lower()
    for name_lower, guid in _NAME_INDEX.items():
        if lower in name_lower or name_lower in lower:
            return guid, 0.60
    return None


# ── Resolve one mention ────────────────────────────────────────────────────────

@dataclass
class ResolvedEntity:
    mention: str
    guid: str
    name: str
    score: float
    strategy: str   # sbert | pattern | jaccard | contains | failed


def _guid_direct_match(mention: str) -> Optional[tuple[str, float]]:
    """Return (guid, 1.0) if mention is an 8-char hex GUID present in the KG."""
    mention = mention.strip()
    if len(mention) == 8 and _HEX_GUID_RE.match(mention):
        canonical = _GUID_MAP.get(mention) or _GUID_MAP.get(mention.upper()) or _GUID_MAP.get(mention.lower())
        if canonical:
            return canonical, 1.0
    return None


def resolve_mention(mention: str) -> ResolvedEntity:
    """Apply 4-priority resolution to a single mention string."""

    # Priority 0: Direct GUID lookup (8-char hex strings used as entity refs in questions)
    result = _guid_direct_match(mention)
    if result:
        guid, score = result
        return ResolvedEntity(mention, guid, ENTITIES[guid]["name"], score, "guid_direct")

    # Priority 1a: Exact/CamelCase pattern match (score ≥ 0.95) — prefer over SBERT
    result = _pattern_match(mention)
    if result and result[1] >= 0.95:
        guid, score = result
        return ResolvedEntity(mention, guid, ENTITIES[guid]["name"], score, "pattern")

    # Priority 1b: SBERT semantic match
    result = _sbert_match(mention)
    if result:
        guid, score = result
        return ResolvedEntity(mention, guid, ENTITIES[guid]["name"], score, "sbert")

    # Priority 2: Ontology pattern (partial, score < 0.95)
    result = _pattern_match(mention)
    if result:
        guid, score = result
        return ResolvedEntity(mention, guid, ENTITIES[guid]["name"], score, "pattern")

    # Priority 3: Token-Jaccard
    result = _jaccard_match(mention)
    if result:
        guid, score = result
        return ResolvedEntity(mention, guid, ENTITIES[guid]["name"], score, "jaccard")

    # Priority 4: CONTAINS fallback
    result = _contains_match(mention)
    if result:
        guid, score = result
        return ResolvedEntity(mention, guid, ENTITIES[guid]["name"], score, "contains")

    return ResolvedEntity(mention, "", mention, 0.0, "failed")


# ── Phase 2 main entry ─────────────────────────────────────────────────────────

@dataclass
class Phase2Result:
    resolved: list[ResolvedEntity] = field(default_factory=list)
    gnn_seed_guids: list[str] = field(default_factory=list)


def link(phase1_entity_matches: list[dict], verbose: bool = False) -> Phase2Result:
    """
    Resolve all entity matches from Phase 1 to KG GUIDs.

    phase1_entity_matches: [{guid (tentative SBERT match), name, similarity}]
    """
    resolved: list[ResolvedEntity] = []
    seen_guids: set[str] = set()

    for match in phase1_entity_matches:
        mention = match["name"]
        entity = resolve_mention(mention)
        if entity.guid and entity.guid not in seen_guids:
            resolved.append(entity)
            seen_guids.add(entity.guid)
            if verbose:
                print(f"  [Phase 2] '{mention}' -> {entity.name} ({entity.guid}) "
                      f"via {entity.strategy} (score={entity.score})")
        elif not entity.guid and verbose:
            print(f"  [Phase 2] '{mention}' -> FAILED to resolve")

    # Sort by score descending so highest-confidence match (e.g. exact pattern) is first
    resolved.sort(key=lambda e: e.score, reverse=True)
    gnn_seed_guids = [e.guid for e in resolved if e.guid]
    return Phase2Result(resolved=resolved, gnn_seed_guids=gnn_seed_guids)


def link_question(question: str, verbose: bool = False) -> Phase2Result:
    """
    Scan question text for entity mentions using longest-first matching
    (same strategy as v2 entity_linker: longer names win over short prefixes
    like 'Adc' vs 'Adc_kHwUnitGrpConfig').
    Returns up to 3 best entities as seeds.
    """
    _build_lq_index()
    found: list[dict] = []
    seen_guids: set[str] = set()
    q_text = question
    q_lower = question.lower()

    # Priority 0: scan for 8-char hex GUIDs in the question text
    for hex_match in _HEX_GUID_RE.finditer(q_text):
        token = hex_match.group(0)
        result = _guid_direct_match(token)
        if result:
            guid, score = result
            if guid not in seen_guids:
                found.append({"name": ENTITIES[guid]["name"], "guid": guid, "similarity": 1.0})
                seen_guids.add(guid)
                if verbose:
                    print(f"  [Phase 2 GUID] '{token}' -> {ENTITIES[guid]['name']} ({guid})")
                if len(found) >= 3:
                    break

    # Priority 1: identifier-style names (no spaces), longest first — word-boundary match
    for name in _IDENT_NAMES_SORTED:
        if re.search(r"\b" + re.escape(name) + r"\b", q_text, re.IGNORECASE):
            guid = _NAME_INDEX.get(name.lower())
            if guid and guid not in seen_guids:
                found.append({"name": name, "guid": guid, "similarity": 1.0})
                seen_guids.add(guid)
                if len(found) >= 3:
                    break

    # Priority 2: multi-word names, longest first — substring match
    if len(found) < 3:
        for name in _SPACE_NAMES_SORTED:
            # Skip very long rationale/answer nodes unless they start with "ADC: "
            if len(name) >= 50 and not name.startswith("ADC: "):
                continue
            if name.lower() in q_lower:
                guid = _NAME_INDEX.get(name.lower())
                if guid and guid not in seen_guids:
                    found.append({"name": name, "guid": guid, "similarity": 0.95})
                    seen_guids.add(guid)
                    # Also add the "ADC: {name}" prefixed variant if it exists
                    adc_name = f"ADC: {name}"
                    adc_guid = _NAME_INDEX.get(adc_name.lower())
                    if adc_guid and adc_guid not in seen_guids and len(found) < 3:
                        found.append({"name": adc_name, "guid": adc_guid, "similarity": 0.95})
                        seen_guids.add(adc_guid)
                    if len(found) >= 3:
                        break

    # Fallback: SBERT on the whole question
    if not found:
        result = _sbert_match(question)
        if result:
            guid, score = result
            found.append({"name": ENTITIES[guid]["name"], "guid": guid, "similarity": score})

    return link(found, verbose=verbose)
