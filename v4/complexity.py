"""
v4/complexity.py
================
Question complexity analyzer — three runtime signals, no hardcoded domain terms.

  Signal A — spaCy Dependency Parse  (syntactic structure)
  Signal B — Ontology Activation     (SBERT vs KG entity/relation index)
  Signal C — Zero-Shot NLI           (DeBERTa hypotheses built from ontology)

Used by phase1.classify_no_llm() to decide hop vs analytical routing.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field

import numpy as np


@dataclass
class ComplexityFeatures:
    # Signal A
    dependency_tree_depth: int = 0
    clause_count: int = 0
    subordinate_clause_count: int = 0
    conjunction_count: int = 0
    syntactic_score: float = 0.0
    # Signal B
    entity_breadth: int = 0
    structural_ratio: float = 0.0
    hop_estimate: float = 0.0
    ontology_score: float = 0.0
    # Signal C
    nli_traversal_score: float = 0.0
    nli_lookup_score: float = 0.0
    nli_score: float = 0.0
    # Final
    complexity_score: float = 0.0


@dataclass
class ComplexityResult:
    question: str
    complexity_score: float
    is_complex: bool
    features: ComplexityFeatures = field(default_factory=ComplexityFeatures)

    def __str__(self) -> str:
        label = "COMPLEX (analytical)" if self.is_complex else "SIMPLE  (hop/lookup)"
        f = self.features
        return (
            f"[{label}]  score={self.complexity_score:.3f}\n"
            f"  [Syntactic]  depth={f.dependency_tree_depth}  clauses={f.clause_count}"
            f"  sub={f.subordinate_clause_count}  conj={f.conjunction_count}"
            f"  → syn={f.syntactic_score:.3f}\n"
            f"  [Ontology]   entities={f.entity_breadth}  structural_ratio={f.structural_ratio:.2f}"
            f"  hop_est={f.hop_estimate:.2f}  → ont={f.ontology_score:.3f}\n"
            f"  [NLI]        traversal={f.nli_traversal_score:.3f}"
            f"  lookup={f.nli_lookup_score:.3f}  → nli={f.nli_score:.3f}"
        )


class ComplexityAnalyzer:
    """
    Analyze question complexity using three runtime signals.
    No hardcoded domain keywords. Ontology is passed in — works for any KG domain.

    Parameters
    ----------
    entities  : dict — {guid: {name, description, ...}}
    relations : dict — {rel: {description, structural}}
    threshold : float — score >= threshold → complex/analytical  (default 0.45)
    weights   : tuple — (w_syntactic, w_ontology, w_nli), must sum to 1.0
    """

    def __init__(
        self,
        entities: dict,
        relations: dict,
        threshold: float = 0.45,
        weights: tuple[float, float, float] = (0.25, 0.15, 0.60),
        spacy_model: str = "en_core_web_sm",
        nli_model: str = "cross-encoder/nli-deberta-v3-small",
    ) -> None:
        self.entities = entities
        self.relations = relations
        self.threshold = threshold
        self.w_syn, self.w_ont, self.w_nli = weights
        self._spacy_model_name = spacy_model
        self._nli_model_name = nli_model

        self._nlp = None
        self._sbert = None
        self._nli = None

        self._entity_index: list[tuple[str, str, np.ndarray]] | None = None
        self._relation_index: list[tuple[str, str, bool, np.ndarray]] | None = None

        self._lock = threading.Lock()

        self._traversal_hypothesis: str = ""
        self._lookup_hypothesis: str = ""
        self._build_nli_hypotheses()

    # ── Public API ─────────────────────────────────────────────────────────────

    def analyze(self, question: str, verbose: bool = False) -> ComplexityResult:
        f = ComplexityFeatures()

        # Signal A: spaCy
        f.dependency_tree_depth, f.clause_count, \
            f.subordinate_clause_count, f.conjunction_count = self._spacy_features(question)
        f.syntactic_score = self._normalise_syntactic(f)

        # Signal B: ontology activation
        f.entity_breadth, f.structural_ratio, f.hop_estimate = \
            self._ontology_signals(question)
        f.ontology_score = self._normalise_ontology(f)

        # Signal C: NLI
        f.nli_traversal_score, f.nli_lookup_score = self._nli_score(question)
        f.nli_score = float(np.clip(
            (f.nli_traversal_score - f.nli_lookup_score + 1.0) / 2.0, 0.0, 1.0
        ))

        f.complexity_score = round(
            self.w_syn * f.syntactic_score
            + self.w_ont * f.ontology_score
            + self.w_nli * f.nli_score,
            4
        )

        result = ComplexityResult(
            question=question,
            complexity_score=f.complexity_score,
            is_complex=f.complexity_score >= self.threshold,
            features=f,
        )
        if verbose:
            print(result)
        return result

    # ── Signal A: spaCy ────────────────────────────────────────────────────────

    def _spacy_features(self, question: str) -> tuple[int, int, int, int]:
        nlp = self._get_spacy()
        doc = nlp(question)
        depth = self._tree_depth(doc)
        clauses = self._count_finite_verbs(doc)
        sub = sum(1 for t in doc if t.dep_ in {"advcl", "relcl", "ccomp", "xcomp", "acl"})
        conj = sum(1 for t in doc if t.dep_ in ("cc", "mark") or t.pos_ == "SCONJ")
        return depth, clauses, sub, conj

    @staticmethod
    def _tree_depth(doc) -> int:
        def depth(token) -> int:
            children = list(token.children)
            return 1 + max((depth(c) for c in children), default=0)
        roots = [t for t in doc if t.dep_ == "ROOT"]
        return max((depth(r) for r in roots), default=1)

    @staticmethod
    def _count_finite_verbs(doc) -> int:
        count = sum(
            1 for t in doc
            if t.pos_ == "VERB"
            and t.dep_ not in ("aux", "auxpass")
            and ("Tense" in str(t.morph) or t.tag_ in ("VBZ", "VBP", "VBD", "VBN"))
        )
        return max(count, 1)

    @staticmethod
    def _normalise_syntactic(f: ComplexityFeatures) -> float:
        def soft(v: float, scale: float) -> float:
            return float(np.clip(v / scale, 0.0, 1.0) ** 0.6)
        score = (
            soft(f.dependency_tree_depth - 1, 5.0) * 0.30 +
            soft(f.clause_count - 1,          3.0) * 0.30 +
            soft(f.subordinate_clause_count,   2.0) * 0.25 +
            soft(f.conjunction_count,          3.0) * 0.15
        )
        return round(float(np.clip(score, 0.0, 1.0)), 4)

    # ── Signal B: ontology activation ─────────────────────────────────────────

    def _ontology_signals(self, question: str) -> tuple[int, float, float]:
        self._build_indexes()
        sbert = self._get_sbert()
        q_emb = sbert.encode([question], normalize_embeddings=True)[0]

        _SBERT_THRESHOLD = 0.45

        ent_scores = [float(np.dot(q_emb, emb)) for _, _, emb in self._entity_index]
        n_entities = sum(1 for s in ent_scores if s >= _SBERT_THRESHOLD)

        rel_hits = [
            (structural, float(np.dot(q_emb, emb)))
            for _, _, structural, emb in self._relation_index
            if float(np.dot(q_emb, emb)) >= _SBERT_THRESHOLD
        ]

        if rel_hits:
            n_structural = sum(1 for structural, _ in rel_hits if structural)
            structural_ratio = n_structural / len(rel_hits)
        else:
            structural_ratio = 0.5

        hop_raw = structural_ratio * 0.7 + min(n_entities / 4.0, 1.0) * 0.3
        hop_estimate = float(np.clip(hop_raw, 0.0, 1.0))

        return n_entities, structural_ratio, hop_estimate

    @staticmethod
    def _normalise_ontology(f: ComplexityFeatures) -> float:
        def soft(v: float, scale: float) -> float:
            return float(np.clip(v / scale, 0.0, 1.0) ** 0.6)
        score = (
            soft(f.entity_breadth, 3.0) * 0.30 +
            f.structural_ratio           * 0.40 +
            f.hop_estimate               * 0.30
        )
        return round(float(np.clip(score, 0.0, 1.0)), 4)

    # ── Signal C: NLI ─────────────────────────────────────────────────────────

    def _build_nli_hypotheses(self) -> None:
        """
        Build NLI hypotheses from the ontology's structural/property ratio.
        No domain vocabulary is embedded — works for any KG.
        """
        n_structural = sum(1 for m in self.relations.values() if m.get("structural", False))
        n_property = len(self.relations) - n_structural

        if n_structural >= n_property:
            # Traversal-dominant KG (design/architecture)
            self._traversal_hypothesis = (
                "This question asks for an explanation of why something was designed "
                "a certain way, or what the significance of a design decision is."
            )
            self._lookup_hypothesis = (
                "This question asks for a specific value, name, or attribute "
                "of a component."
            )
        else:
            # Property-dominant KG (data records)
            self._traversal_hypothesis = (
                "This question requires combining information from multiple related "
                "parts of the system to produce an answer."
            )
            self._lookup_hypothesis = (
                "This question can be answered by reading a single property "
                "of one component."
            )

    def _nli_score(self, question: str) -> tuple[float, float]:
        nli = self._get_nli()
        result = nli(
            question,
            candidate_labels=[self._traversal_hypothesis, self._lookup_hypothesis],
            hypothesis_template="{}",
        )
        scores: dict[str, float] = dict(zip(result["labels"], result["scores"]))
        traversal = scores.get(self._traversal_hypothesis, 0.5)
        lookup = scores.get(self._lookup_hypothesis, 0.5)
        return float(traversal), float(lookup)

    # ── Index builders ─────────────────────────────────────────────────────────

    def _build_indexes(self) -> None:
        if self._entity_index is not None:
            return
        # Load SBERT outside the lock (slow step)
        sbert = self._get_sbert()
        with self._lock:
            if self._entity_index is not None:
                return  # another thread already built it

            guids = list(self.entities.keys())
            texts = [
                f"{self.entities[g].get('name', '')} "
                f"{self.entities[g].get('description', '') or self.entities[g].get('_description', '')}"
                for g in guids
            ]
            embs = sbert.encode(texts, normalize_embeddings=True, show_progress_bar=False)
            self._entity_index = [
                (g, self.entities[g].get("name", g), embs[i])
                for i, g in enumerate(guids)
            ]

            rels = list(self.relations.keys())
            rel_texts = [self.relations[r]["description"] for r in rels]
            rel_embs = sbert.encode(rel_texts, normalize_embeddings=True, show_progress_bar=False)
            self._relation_index = [
                (r, self.relations[r]["description"],
                 self.relations[r].get("structural", False), rel_embs[i])
                for i, r in enumerate(rels)
            ]

    # ── Lazy model loading ─────────────────────────────────────────────────────

    def _get_spacy(self):
        if self._nlp is None:
            with self._lock:
                if self._nlp is None:
                    import spacy
                    try:
                        self._nlp = spacy.load(self._spacy_model_name)
                    except OSError:
                        raise OSError(
                            f"spaCy model '{self._spacy_model_name}' not found. "
                            f"Run: python -m spacy download {self._spacy_model_name}"
                        )
        return self._nlp

    def _get_sbert(self):
        if self._sbert is None:
            with self._lock:
                if self._sbert is None:
                    from sentence_transformers import SentenceTransformer
                    self._sbert = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        return self._sbert

    def _get_nli(self):
        if self._nli is None:
            with self._lock:
                if self._nli is None:
                    from transformers import pipeline
                    self._nli = pipeline(
                        "zero-shot-classification",
                        model=self._nli_model_name,
                        device=-1,
                    )
        return self._nli
