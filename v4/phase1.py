"""
v4/phase1.py
============
Phase 1: Classification & Conditional Decomposition

Pipeline:
  1. SBERT Discovery  — encode question, cosine-sim against entity + relation index
  2. Complexity check — ComplexityAnalyzer (NLI + spaCy + ontology) decides hop vs analytical
  3. ELECTRA Decomposition — analytical only; splits clauses, builds {output_from_N} chain

All questions route to GNN. No LLM retrieval.

Output dataclass: Phase1Result
"""
from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .ontology import ENTITIES, RELATIONS


# ── Lazy model imports ─────────────────────────────────────────────────────────
_sbert = None
_electra_tokenizer = None
_electra_model = None
_st_model = None
_complexity_analyzer = None   # ComplexityAnalyzer singleton
_model_lock = threading.Lock()


def _get_sbert():
    global _sbert
    if _sbert is None:
        with _model_lock:
            if _sbert is None:  # double-checked locking
                from sentence_transformers import SentenceTransformer
                _sbert = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    return _sbert


def _get_electra():
    global _electra_tokenizer, _electra_model
    if _electra_tokenizer is None:
        with _model_lock:
            if _electra_tokenizer is None:
                from transformers import ElectraTokenizer, ElectraModel
                _electra_tokenizer = ElectraTokenizer.from_pretrained(
                    "google/electra-base-discriminator"
                )
                _electra_model = ElectraModel.from_pretrained(
                    "google/electra-base-discriminator"
                )
                _electra_model.eval()
    return _electra_tokenizer, _electra_model


def _get_st():
    global _st_model
    if _st_model is None:
        with _model_lock:
            if _st_model is None:
                from sentence_transformers import SentenceTransformer
                _st_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    return _st_model


def _get_complexity_analyzer():
    """Return the module-level ComplexityAnalyzer singleton (lazy init)."""
    global _complexity_analyzer
    if _complexity_analyzer is None:
        with _model_lock:
            if _complexity_analyzer is None:
                from .complexity import ComplexityAnalyzer
                _complexity_analyzer = ComplexityAnalyzer(
                    entities=ENTITIES,
                    relations=RELATIONS,
                    threshold=0.40,
                    weights=(0.25, 0.15, 0.60),
                )
    return _complexity_analyzer


# ── Pre-build ontology embedding index ────────────────────────────────────────
_entity_index: list[tuple[str, str, np.ndarray]] | None = None
_relation_index: list[tuple[str, str, np.ndarray]] | None = None

_SBERT_THRESHOLD = 0.45
_DECOMP_SIM_THRESHOLD = 0.8


def _build_entity_index():
    global _entity_index
    if _entity_index is not None:
        return
    sbert = _get_sbert()
    # Encode outside any lock — this is the slow step (1569 entities, ~10s)
    texts = [f"{m['name']} {m['description']}" for m in ENTITIES.values()]
    guids = list(ENTITIES.keys())
    embs = sbert.encode(texts, normalize_embeddings=True)
    with _model_lock:
        if _entity_index is None:  # double-checked: only write if still unset
            _entity_index = list(zip(guids, [ENTITIES[g]["name"] for g in guids], embs))


def _build_relation_index():
    global _relation_index
    if _relation_index is not None:
        return
    sbert = _get_sbert()
    rels = list(RELATIONS.keys())
    descs = [RELATIONS[r]["description"] for r in rels]
    embs = sbert.encode(descs, normalize_embeddings=True)
    with _model_lock:
        if _relation_index is None:
            _relation_index = list(zip(rels, descs, embs))


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))


# ── SBERT Discovery ────────────────────────────────────────────────────────────

def sbert_discover(question: str, top_k: int = 5) -> tuple[list[dict], list[dict]]:
    """
    Encode question and return top-k entity and relation matches.
    Returns:
        entity_matches: [{guid, name, similarity}]
        relation_matches: [{relation, description, structural, similarity}]
    """
    _build_entity_index()
    _build_relation_index()
    sbert = _get_sbert()
    q_emb = sbert.encode([question], normalize_embeddings=True)[0]

    ent_scores = [(guid, name, _cosine(q_emb, emb))
                  for guid, name, emb in _entity_index]
    ent_scores.sort(key=lambda x: x[2], reverse=True)
    entity_matches = [
        {"guid": g, "name": n, "similarity": round(s, 4)}
        for g, n, s in ent_scores[:top_k]
        if s >= _SBERT_THRESHOLD
    ]

    rel_scores = [(rel, desc, _cosine(q_emb, emb))
                  for rel, desc, emb in _relation_index]
    rel_scores.sort(key=lambda x: x[2], reverse=True)
    relation_matches = [
        {
            "relation": r,
            "description": d,
            "structural": RELATIONS[r]["structural"],
            "similarity": round(s, 4),
        }
        for r, d, s in rel_scores[:top_k]
        if s >= _SBERT_THRESHOLD
    ]

    return entity_matches, relation_matches


# ── ELECTRA Clause Splitter ────────────────────────────────────────────────────

def _split_clauses_spacy(text: str) -> list[str]:
    """
    Split question into clauses using comma/conjunction boundaries.
    Fallback when spaCy is not available.
    """
    pattern = r",\s*(?:and|or)\s+|;\s*|\s+and\s+(?:which|is\s+there|what|how|why|whether)\b"
    parts = re.split(pattern, text, flags=re.IGNORECASE)
    return [p.strip() for p in parts if len(p.strip()) > 10]


def _split_clauses_electra(text: str) -> list[str]:
    """
    Use ELECTRA token embeddings to detect clause boundaries.
    Falls back to regex splitter on model unavailability.
    """
    try:
        import torch
        tokenizer, model = _get_electra()
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
        with torch.no_grad():
            outputs = model(**inputs)
        hidden = outputs.last_hidden_state[0]
        tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])

        boundaries = [0]
        for i in range(1, len(tokens) - 1):
            cos = float(
                torch.nn.functional.cosine_similarity(
                    hidden[i - 1].unsqueeze(0), hidden[i].unsqueeze(0)
                )
            )
            if cos < 0.75 and tokens[i] in (",", "and", "or", ";", "but"):
                boundaries.append(i)
        boundaries.append(len(tokens) - 1)

        word_ids = inputs.word_ids()
        clauses = []
        words = text.split()
        prev_w = 0
        for b in boundaries[1:]:
            w_idx = word_ids[b] if word_ids[b] is not None else len(words)
            clause_words = words[prev_w:w_idx]
            if clause_words:
                clauses.append(" ".join(clause_words).strip(" ,;"))
            prev_w = w_idx
        return [c for c in clauses if len(c) > 10] or [text]
    except Exception:
        return _split_clauses_spacy(text)


def _clause_similarity(c1: str, c2: str) -> float:
    """Sentence Transformers cosine similarity between two clause strings."""
    st = _get_st()
    embs = st.encode([c1, c2], normalize_embeddings=True)
    return float(np.dot(embs[0], embs[1]))


def _has_dependency(clause: str, prev_clauses: list[str]) -> bool:
    dep_tokens = {"them", "those", "these", "it", "they", "such", "these functions",
                  "those functions", "that function"}
    lower = clause.lower()
    return any(tok in lower for tok in dep_tokens)


_TRAILING_CONJUNCTION = re.compile(
    r',?\s+and\s+(what|how|why|which|where|is|are|does|do|can)\s*$',
    re.IGNORECASE,
)
_LEADING_CONJUNCTION = re.compile(
    r'^(and|or|but)\s+',
    re.IGNORECASE,
)


def _clean_split(sub_questions: list[dict]) -> list[dict]:
    if not sub_questions:
        return sub_questions
    cleaned = []
    leaked_qword = ""
    for i, sq in enumerate(sub_questions):
        text = sq["question"]
        if i == 0:
            m = _TRAILING_CONJUNCTION.search(text)
            if m:
                leaked_qword = m.group(1)
                text = _TRAILING_CONJUNCTION.sub("", text).rstrip(" ,")
        else:
            text = _LEADING_CONJUNCTION.sub("", text).strip()
            if leaked_qword and not re.match(
                r'^(what|how|why|which|where|is|are|does|do|can)\b', text, re.IGNORECASE
            ):
                text = leaked_qword.capitalize() + " " + text
            leaked_qword = ""
        cleaned.append({**sq, "question": text})
    return cleaned


def decompose(question: str) -> list[dict]:
    """
    Decompose an analytical question into sub-questions.
    Returns list of {id, question, depends_on}
    """
    clauses = _split_clauses_electra(question)

    if len(clauses) <= 1:
        return []

    sub_questions = []
    for i, clause in enumerate(clauses):
        depends_on = []
        for j in range(i):
            sim = _clause_similarity(clause, clauses[j])
            if sim < _DECOMP_SIM_THRESHOLD:
                if _has_dependency(clause, clauses[:i]):
                    depends_on.append(j)
            else:
                depends_on.append(j)

        resolved_q = clause
        if depends_on:
            dep_id = depends_on[-1]
            resolved_q = re.sub(
                r"\b(them|those|these|it|they|that function|those functions|these functions)\b",
                "{output_from_" + str(dep_id) + "}",
                clause,
                flags=re.IGNORECASE,
                count=1,
            )
            if resolved_q == clause:
                resolved_q = clause.rstrip("?") + f" (referring to {{output_from_{dep_id}}})?"

        sub_questions.append({
            "id": i,
            "question": resolved_q,
            "depends_on": depends_on,
        })

    return _clean_split(sub_questions)


# ── Phase1Result ───────────────────────────────────────────────────────────────

@dataclass
class Phase1Result:
    question_type: str                # direct_lookup | hop | analytical
    backend: str                      # cypher | gnn | hybrid
    needs_decomposition: bool
    entity_matches: list[dict] = field(default_factory=list)
    relation_matches: list[dict] = field(default_factory=list)
    sub_questions: list[dict] = field(default_factory=list)
    dependencies: dict = field(default_factory=dict)
    original_question: str = ""
    confidence: float = 0.9
    used_llm: bool = False


# ── Classifier ────────────────────────────────────────────────────────────────

def classify_no_llm(question: str, verbose: bool = False) -> Phase1Result:
    """
    Phase 1 classifier using ComplexityAnalyzer (NLI + spaCy + ontology signals).

    Routing:
      is_complex=True  → analytical + ELECTRA decompose
      is_complex=False → hop + gnn

    All questions route to GNN. No LLM retrieval.
    """
    entity_matches, relation_matches = sbert_discover(question)

    analyzer = _get_complexity_analyzer()
    result = analyzer.analyze(question, verbose=verbose)
    is_complex = result.is_complex

    qtype   = "analytical" if is_complex else "hop"
    backend = "gnn"
    needs_decomp = is_complex

    sub_questions: list[dict] = []
    dependencies: dict = {}

    if needs_decomp:
        sub_questions = decompose(question)
        if not sub_questions:
            needs_decomp = False
            qtype = "hop"
        else:
            dependencies = {str(sq["id"]): sq["depends_on"] for sq in sub_questions}

    if verbose:
        print(f"  [classify_no_llm v4] NLI score={result.complexity_score:.3f} "
              f"is_complex={is_complex} → type={qtype} decomp={needs_decomp}")

    return Phase1Result(
        question_type=qtype,
        backend=backend,
        needs_decomposition=needs_decomp,
        entity_matches=entity_matches,
        relation_matches=relation_matches,
        sub_questions=sub_questions,
        dependencies=dependencies,
        original_question=question,
        confidence=round(result.complexity_score, 2),
        used_llm=False,
    )
