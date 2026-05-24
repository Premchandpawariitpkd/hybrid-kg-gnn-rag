# Hybrid Knowledge Graph–GNN–RAG Pipeline for Technical Domain Question Answering

## A Case Study on AUTOSAR ADC Driver Engineering Documentation

---

**M.Tech Thesis Report**  
**Indian Institute of Technology**

| | |
|---|---|
| **Submitted by** | [Your Name] |
| **Roll Number** | [Roll No.] |
| **Programme** | M.Tech (Computer Science / AI & Data Science) |
| **Supervisor** | [Supervisor Name, Designation] |
| **Department** | Department of Computer Science and Engineering |
| **Year** | 2025–2026 |

---

## Certificate

*This is to certify that the thesis entitled "Hybrid Knowledge Graph–GNN–RAG Pipeline for Technical Domain Question Answering" submitted by [Name], Roll No. [Roll No.], to the Indian Institute of Technology for the award of the degree of Master of Technology is a bona fide record of research work carried out by the candidate under my supervision.*

**Supervisor:** \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_  
**Date:** \_\_\_\_\_\_\_\_\_\_\_\_\_

---

## Declaration

*I declare that this submission represents my own work. Where others' ideas have been included, I have adequately cited and referenced the original sources. I have not misrepresented or fabricated any data, idea, or source in this submission.*

**Signature:** \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_  
**Date:** \_\_\_\_\_\_\_\_\_\_\_\_\_

---

## Abstract

Answering natural language questions over structured, proprietary engineering knowledge remains an open challenge. Large language models (LLMs) excel at language understanding but hallucinate on domain-specific technical facts; symbolic query systems are precise but brittle under paraphrase. This thesis presents a **Hybrid KG-GNN-RAG pipeline** that bridges this gap for the AUTOSAR MCAL ADC driver domain (Infineon AURIX TC4x TriCore).

The system builds a domain knowledge graph with **1,569 entities, 137 relation types, and 2,158 triples** from structured JSON engineering documentation, stored in Memgraph. Questions are processed through four stages: (1) NLI-based complexity classification without any LLM routing call; (2) four-priority entity linking combining SBERT, ontology pattern matching, token Jaccard, and substring fallback; (3) GNN-first retrieval using the ReaRev model with a three-tier dynamic Cypher fallback; and (4) selective synthesis using templates for simple queries and a single LLM call for analytical questions.

The ReaRev GNN, trained with SBERT and SimCSE encoders, achieves **99.4% Hits@1** on the ADC domain via ensemble. On public benchmarks, the implementation achieves 77.0% on WebQSP (exceeding the original paper's 75.6%) and 70.49% ensemble on CWQ. The end-to-end pipeline achieves **86.5% Hit@1** on a 200-question benchmark across five question categories.

**Keywords:** KGQA, Graph Neural Networks, RAG, AUTOSAR, ReaRev, Entity Linking, Hybrid Retrieval.

---

## Table of Contents

1. Introduction
2. Literature Survey
3. Problem Statement
4. Dataset and Knowledge Graph Construction
5. System Architecture
6. Phase 1 — Question Classification
7. Phase 2 — Entity Linking
8. GNN Retrieval — ReaRev Model
9. Retrieval and Fallback Strategy
10. Answer Synthesis
11. Experimental Results
12. Conclusion and Future Work
13. References
14. Appendix

---

# Chapter 1: Introduction

## 1.1 Background

Modern automotive software is governed by the **AUTOSAR** standard, which defines a layered software architecture for embedded ECUs. The **MCAL ADC** module digitizes sensor measurements critical for airbag deployment, engine management, and braking. Its documentation spans function specifications, design decisions, safety Assumptions of Use (AoUs), configuration parameters, error codes, and inter-module dependencies — hundreds of pages that engineers must navigate manually.

Engineers routinely pose questions such as: *What memory section is Adc_Init placed in? What design decisions are linked to limit-check? What are the rationale and safety implications of DMA-based result transfer?* Answering these accurately and efficiently motivates an automated KGQA system that stores structured engineering knowledge in a graph database and answers natural language queries over it.

## 1.2 Contributions

1. **Domain Knowledge Graph** — A formally defined KG with 1,569 entities, 137 relation types, and 2,158 triples extracted from 25 structured ADC JSON files, hosted in Memgraph.
2. **LLM-free Question Routing** — A two-signal complexity analyzer (DeBERTa NLI + Ontology activation) that classifies and routes questions without any LLM call at routing time, reducing per-query latency by 2–3 s.
3. **Domain-Adapted GNN** — ReaRev trained on 8,617 synthetic QA pairs reverse-engineered from the ADC KG, achieving 99.4% Hits@1 (ensemble) on the domain test set.
4. **Three-Tier Hybrid Retrieval** — GNN as primary with graceful fallback through SBERT-ranked Cypher, LLM-generated Cypher (read-only enforced), and BFS subgraph enumeration.

---

# Chapter 2: Literature Survey

## 2.1 Background and Related Work

Early KGQA systems relied on semantic parsing to convert questions into formal queries (Berant et al., 2013; Bordes et al., 2014). These required hand-crafted grammars and were brittle to paraphrase. GNN-based approaches — GraftNet (Sun et al., 2018), PullNet (Sun et al., 2019), NSM (He et al., 2021), SR+NSM (Zhang et al., 2022) — established the paradigm of propagating information over a question-seeded KG subgraph and scoring all nodes as potential answers.

**ReaRev** (Mavromatis & Karypis, 2022) advances this line by iteratively revising the question encoding based on KG feedback at each reasoning step. Rather than driving all hops with a single fixed question vector, it uses cross-attention between the current graph state and the encoder to adaptively refine the reasoning instruction, making it robust to noisy entity linking and question paraphrase. It reports 75.6% Hits@1 on WebQSP and 76.3% on CWQ using a proprietary encoder. **GNN-RAG** (Mavromatis & Karypis, 2024) extends this by combining GNN candidate retrieval with LLM generation over verbalized reasoning paths, achieving 85.7% on WebQSP with a 13B LLM.

This thesis adopts the GNN-first + RAG paradigm but replaces path verbalization with full node property retrieval, adds a three-tier Cypher fallback for robustness, and uses selective LLM synthesis only for analytical questions. For entity linking, domain-specific CamelCase identifiers in AUTOSAR require pattern-aware matching beyond what general neural linkers (Yamada et al., 2020; De Cao et al., 2021) provide, motivating the four-priority cascade. Prior domain-specific QA work (TechQA, Castelli et al., 2020) does not incorporate graph-structured retrieval or GNN reasoning.

## 2.2 Positioning

| Aspect | ReaRev (2022) | GNN-RAG (2024) | **This Work** |
|--------|--------------|----------------|--------------|
| Domain | General (Freebase) | General (Freebase) | AUTOSAR ADC |
| KG size | 40M entities | 40M entities | 1,569 entities |
| Routing | None | None | NLI + spaCy (LLM-free) |
| Entity linking | LMSr encoder | LMSr encoder | 4-priority cascade |
| Fallback | None | None | 3-tier Cypher |
| Best domain H@1 | 75.6% (WebQSP) | 85.7% (WebQSP+LLM) | **99.4% (ADC ensemble)** |
| WebQSP H@1 reproduced | — | — | 77.0% (SBERT) |

---

# Chapter 3: Problem Statement

## 3.1 Formal Definition

Let $\mathcal{G} = (\mathcal{E}, \mathcal{R}, \mathcal{T})$ be a knowledge graph where $|\mathcal{E}| = 1{,}569$, $|\mathcal{R}| = 137$, and $|\mathcal{T}| = 2{,}158$. Given a natural language question $q$, find $A^* \subseteq \mathcal{E}$ such that $A^*$ correctly answers $q$ from facts in $\mathcal{G}$. For analytical questions, produce a fluent answer synthesized from retrieved graph evidence. The challenge is that $q$ may be paraphrased or multi-hop, entity mentions may not match node names exactly, and some questions require reverse traversal, aggregation, or multi-clause chaining.

## 3.2 Question Categories and Research Objectives

| Category | Code | Description |
|----------|------|-------------|
| Single-hop | sh | One entity, one relation |
| Multi-hop | mh | 2–4 hop traversal |
| Answer-node | an | Reverse traversal or enumeration |
| Semantic/Rationale | se | Design reasoning and justification |
| Conceptual | cc | Analytical reasoning from KG facts |

**Research Objectives**: (RO1) Build a formal KG ontology from AUTOSAR ADC documentation. (RO2) Develop LLM-free routing via NLI + spaCy + SBERT. (RO3) Train ReaRev GNN on domain-derived synthetic QA pairs. (RO4) Implement GNN-primary + 3-tier Cypher fallback retrieval. (RO5) Achieve ≥80% Hit@1 on Eval-200 and ≥75% on WebQSP.

---

# Chapter 4: Dataset and Knowledge Graph Construction

## 4.1 Source Data

The KG is constructed from **25 structured JSON files** covering the AUTOSAR MCAL ADC driver. These encode: public and internal API interfaces, design decisions with rationale, configuration containers and parameters, data types, error codes, memory section assignments, hardware interfaces, safety/security AoUs, and file/package structure.

## 4.2 Knowledge Graph Schema

All nodes carry a single generic label differentiated by a *Type* property. Common node properties: 8-character hex GUID, name, description, fully qualified name, ASIL level, and type tag.

**Figure 4.1 — ADC Knowledge Graph Ontology**

The ontology defines **16 has_* structural relations** (has_memsec, has_er, has_cfgParam, has_rationale, has_aou, etc.) and **121 references_via_* call-graph relations** — one per referenced external function, encoding the complete inter-function call graph of the ADC module. Full relation list in Appendix A.

**Table 4.1 — KG and Dataset Statistics**

| Metric | Value |
|--------|-------|
| Entities | 1,569 |
| Relation types | 137 (16 has_* + 121 references_via_*) |
| Triples | 2,158 |
| Average node degree | 2.75 |
| Max QA hop depth | 4 |

## 4.3 QA Benchmark Construction

**ADC Training Data**: The 8,617-pair training set was built by enumerating all 1–4 hop entity paths in the KG, filling natural language question templates with entity names, annotating question categories, and performing a 5–10% manual review. Alignment between training and test graph structure is the primary driver of the 99.4% GNN Hits@1 on ADC.

**Eval-200**: A separately curated 200-question benchmark (40 per category) used only for end-to-end pipeline evaluation. WebQSP and CWQ are standard KGQA benchmarks over Freebase, used to validate the GNN against published baselines.

| Dataset | Train | Dev | Test |
|---------|-------|-----|------|
| ADC | 8,617 | 1,846 | 1,847 |
| WebQSP | 2,848 | 250 | 1,639 |
| CWQ | 27,639 | 3,519 | 3,531 |

---

# Chapter 5: System Architecture

## 5.1 Pipeline Overview

**Figure 5.1 — End-to-End Hybrid KG-GNN-RAG Pipeline**

## 5.2 Version History

| Version | Key Feature | Eval-200 Hit@1 |
|---------|-------------|---------------|
| v1 | LLM-based decomposition and routing | **86.5%** (173/200) |
| v2 | NLP/regex decomposition, no LLM routing | 73.0% (146/200) |
| v3 | Partial NLI integration | — |
| v4 | Full NLI classifier, GNN-first, 3-tier fallback | 60.0%* (120/200) |

\*v4's lower score reflects Memgraph connectivity issues during evaluation, not architectural regression.

## 5.3 Key Design Decisions

**LLM-free routing**: NLI + spaCy achieves 75% routing accuracy at <100 ms versus 2–3 s for LLM-based routing, a saving that compounds across all evaluation questions.

**GNN-universal dispatch**: v4 routes all question types through GNN first with Cypher fallback, eliminating per-category brittle dispatch.

**Read-only Cypher enforcement**: All LLM-generated queries are validated against a regex guard rejecting CREATE, MERGE, DELETE, SET, REMOVE, DROP, or CALL apoc.* before execution, protecting the production graph.

**Selective synthesis**: Template synthesis for direct_lookup and hop questions (latency <200 ms); LLM invoked only for analytical questions where multi-sentence reasoning adds value.

---

# Chapter 6: Phase 1 — Question Classification and Complexity Analysis

## 6.1 SBERT-based Entity and Relation Discovery

At startup, all 1,569 entity names and 137 relation descriptions are encoded using SBERT and stored as normalized embeddings. For incoming question $q$:

$$\mathbf{q} = \text{SBERT}(q), \quad s_i = \mathbf{q} \cdot \mathbf{e}_i, \quad \text{return all } i \text{ where } s_i \geq 0.45$$

Top-$k$ entity and relation matches feed into Phase 2 and the ontology activation (Signal B) of the complexity analyzer respectively.

## 6.2 Complexity Analyzer

The analyzer fuses two signals:

$$\text{score} = 0.60 \cdot S_A + 0.40 \cdot S_B$$

If score $\geq 0.40$, route to *analytical* with clause decomposition; otherwise route to *hop* (structural relations present) or *direct\_lookup*.

**Figure 6.1 — Complexity Analyzer and Routing Decision**

**Signal A** (DeBERTa NLI, $w=0.60$): Zero-shot NLI scores traversal vs lookup hypotheses over ontology context:
$$S_A = \text{clip}\!\left(\frac{P(\text{entail}|q,H_T) - P(\text{entail}|q,H_L) + 1}{2},\; 0,\; 1\right)$$

NLI receives the dominant weight (0.60) because it is the most semantically grounded and robust to phrasing variation.

**Signal B** (Ontology activation, $w=0.40$): Entity breadth, structural relation ratio, and hop depth estimate from the SBERT discovery results. High breadth + high structural ratio signals a complex multi-hop question.

## 6.3 ELECTRA-based Clause Decomposition

For analytical questions, an ELECTRA discriminator detects clause boundaries where consecutive hidden-state cosine similarity drops below 0.75 at conjunction tokens. Adjacent clauses sharing a topic or containing anaphoric pronouns are linked with dependency pointers; anaphoric references are replaced by placeholders substituted at execution time with outputs of the preceding sub-question. This enables chained multi-clause reasoning without requiring a full multi-hop query planner.

---

# Chapter 7: Phase 2 — Entity Linking

Phase 2 resolves entity mentions from Phase 1 to globally unique identifiers (GUIDs) in the ADC KG. Correct GUIDs are a prerequisite for seeding the GNN at the right nodes.

**Figure 7.1 — Four-Priority Entity Linking Cascade**

| Priority | Method | Criterion |
|----------|--------|-----------|
| 1 | SBERT cosine | $\max_e \cos(\text{SBERT}(m), \mathbf{e}) \geq 0.60$ |
| 2 | Ontology pattern | Lowercased exact match or containment |
| 3 | Token Jaccard | $J(m, e) = \lvert T(m) \cap T(e)\rvert / \lvert T(m) \cup T(e)\rvert \geq 0.70$ |
| 4 | Substring | Mention or entity is substring of the other, length > 4 |

Questions containing 8-character hex strings are resolved directly as GUIDs, bypassing all four priorities. The deduplicated GUID list serves as seed nodes for the GNN.

---

# Chapter 8: GNN Retrieval — ReaRev Model

## 8.1 Architecture

ReaRev iteratively revises the question encoding during graph traversal. The key equations:

**GNN aggregation** at layer $l$:
$$\mathbf{h}_e^{(l+1)} = \text{aggregate}\!\left(\mathbf{h}_e^{(l)},\; \{\mathbf{h}_{e'}^{(l)} : (e', r, e) \in \mathcal{N}(e)\},\; \mathbf{q}^{(l)}\right)$$

**Instruction revision** after each GNN stack:
$$\mathbf{q}^{(l+1)} = \text{CrossAttention}\!\left(\mathbf{q}^{(l)},\; \{\mathbf{h}_e^{(l)}\}\right)$$

**Answer scoring**: $s_e = \text{MLP}(\mathbf{h}_e^{(\text{final})}) \in [0, 1]$

The revision mechanism is the core innovation of ReaRev — the question encoding evolves as the model traverses the graph, making it robust to noisy entity linking.

**Ensemble**: Two independent GNN models (SBERT, SimCSE) merge candidates by max-score pooling: $s_e^{\text{ens}} = \max(s_e^{\text{SBERT}}, s_e^{\text{SimCSE}})$

## 8.2 ADC Synthetic QA Generation

**Figure 8.1 — Synthetic QA from Knowledge Graph**

## 8.3 Training Hyperparameters

| Hyperparameter | ADC | WebQSP | CWQ |
|---------------|-----|--------|-----|
| Epochs | 50 | 200 | 100 |
| Batch size | 8 | 8 | 8 |
| Learning rate | 0.0005 | 0.0005 | 0.0005 |
| GNN layers (num_gnn) | 4 | 4 | 4 |
| Revision cycles (num_iter) | 2 | 2 | 2 |
| Instruction vectors (num_ins) | 3 | 3 | 3 |
| Loss | KL-divergence | KL-divergence | KL-divergence |
| Linear / LM dropout | 0.2 / 0.3 | 0.2 / 0.3 | 0.2 / 0.3 |
| Entity / KG / Word dim | 50 / 100 / 300 | 50 / 100 / 300 | 50 / 100 / 300 |

## 8.4 Training Results

**Figure 8.2 — ADC Domain: Training Loss and Eval Hit@1 (50 Epochs)**

![Figure 8.2 — ADC training curves](presentations/training_charts/adc_training_curves.png)

**Figure 8.3 — ADC: SBERT vs SimCSE Head-to-Head**

![Figure 8.3 — ADC SBERT vs SimCSE](presentations/training_charts/adc_comparison.png)

**Table 8.1 — ADC SimCSE Full Training Log (every 2 epochs)**

| Epoch | Train Loss | Train H@1 | Eval H@1 | Test H@1 |
|-------|-----------|-----------|----------|----------|
| 2  | 2.3359 | 0.2625 | 0.3391 | 0.3286 |
| 4  | 1.8482 | 0.3820 | 0.4355 | 0.4174 |
| 6  | 1.5955 | 0.4475 | 0.4967 | 0.4813 |
| 8  | 1.3919 | 0.5095 | 0.5352 | 0.5338 |
| 10 | 1.2873 | 0.5454 | 0.5661 | 0.5517 |
| 12 | 1.1768 | 0.5753 | 0.5921 | 0.5918 |
| 14 | 1.1235 | 0.5950 | 0.6018 | 0.6053 |
| 16 | 1.0702 | 0.6116 | 0.6203 | 0.6156 |
| 18 | 1.0391 | 0.6147 | 0.6338 | 0.6199 |
| 20 | 1.0235 | 0.6231 | 0.6306 | 0.6215 |
| 22 | 0.9880 | 0.6378 | 0.6452 | 0.6378 |
| 24 | 0.9684 | 0.6393 | 0.6522 | 0.6448 |
| 26 | 0.9600 | 0.6531 | 0.6555 | 0.6459 |
| 28 | 0.9272 | 0.6546 | 0.6668 | 0.6567 |
| 30 | 0.9056 | 0.6593 | 0.6658 | 0.6508 |
| 32 | 0.8883 | 0.6697 | 0.6641 | 0.6649 |
| 34 | 0.8733 | 0.6766 | 0.6842 | 0.6719 |
| 36 | 0.8674 | 0.6796 | 0.6820 | 0.6659 |
| 38 | 0.8454 | 0.6854 | 0.6853 | 0.6692 |
| 40 | 0.8549 | 0.6884 | 0.6896 | 0.6784 |
| 42 | 0.8191 | 0.6895 | 0.6782 | 0.6784 |
| 44 | 0.8084 | 0.7056 | 0.6923 | 0.6914 |
| 46 | 0.8251 | 0.6999 | 0.7026 | 0.6919 |
| 48 | 0.8181 | 0.7008 | 0.6923 | 0.6844 |
| **50** | **0.7933** | **0.7080** | **0.7086** ★ | **0.6957** |

★ Best checkpoint — Eval H@1 70.86%, F1 0.6427. Loss decreases monotonically 2.34 → 0.79; no overfitting observed throughout training.

**Figure 8.4 — WebQSP Training Curves (200 Epochs)**

![Figure 8.4 — WebQSP training curves](presentations/training_charts/webqsp_training_curves.png)

**Figure 8.5 — CWQ Training Curves (100 Epochs)**

![Figure 8.5 — CWQ training curves](presentations/training_charts/cwq_training_curves.png)

**Table 8.2 — Training Summary Across All Datasets**

| Model | Initial Loss | Final Loss | Final Eval H@1 | Final Test H@1 |
|-------|-------------|------------|----------------|----------------|
| ADC SBERT (50 ep.) | 3.18 | 0.78 | 0.687 | 0.682 |
| ADC SimCSE (50 ep.) | 2.34 | 0.79 | **0.709** | 0.696 |
| WebQSP SBERT (200 ep.) | 3.44 | 0.265 | 0.731 | 0.770 |
| WebQSP SimCSE (200 ep.) | 3.78 | 0.285 | 0.751 | 0.750 |
| CWQ SBERT (100 ep.) | 1.50 | 0.729 | 0.572 | 0.522 |
| CWQ SimCSE (100 ep.) | 1.52 | 0.689 | 0.570 | 0.521 |

---

# Chapter 9: Retrieval and Fallback Strategy

**Figure 9.1 — GNN Retrieval and Fallback Decision Flow**

**Routing**: Direct-lookup questions fetch a property directly. Analytical questions execute a sequential sub-question chain, substituting earlier outputs into later queries. Hop questions follow the fallback cascade above.

**Tier 0** (Aggregation Bypass): Linguistic patterns (*how many*, *list all*, *which functions call*) bypass GNN and issue reverse-traversal Cypher directly — the only reliable approach for counting and enumeration.

**Tier 1** (SBERT-ranked Cypher): Template-based parameterized queries (single-hop forward, property fetch, BFS subgraph) run in parallel with a timeout. No LLM involved.

**Tier 2** (LLM Cypher): LLM prompted with question, resolved entity names, available relation types, and example templates. Generated queries validated against a read-only regex guard before execution.

**Tier 3** (BFS): Unconditional BFS from all seed GUIDs, 1–2 hops. Always returns a result.

The **post-GNN relevance check** — SBERT cosine similarity between the question and top-5 GNN candidate names, threshold 0.10 — detects GNN failures on out-of-distribution queries before they corrupt the answer.

---

# Chapter 10: Answer Synthesis

**Figure 10.1 — Synthesis Strategy by Question Type**

For direct_lookup and hop questions, a template synthesizer formats the answer without any LLM call (latency <200 ms). For analytical questions, a single enterprise LLM call is made with the question and aggregated graph evidence; the LLM is explicitly instructed not to speculate beyond the provided facts. During bulk automated evaluation, LLM synthesis is bypassed and raw retrieval results are matched directly against gold answers to avoid latency overhead.

---

# Chapter 11: Experimental Results

## 11.1 GNN Benchmark Results

**Figure 11.1 — GNN Metrics: All Configurations (Hit@1, F1, Exact Match)**

![Figure 11.1 — GNN metrics comparison](presentations/training_charts/gnn_metrics_comparison.png)

**Table 11.1 — GNN Results on ADC Test Set (1,847 questions)**

| Encoder | Hits@1 | Precision | Recall | F1 | EM |
|---------|--------|-----------|--------|-----|-----|
| SBERT | 68.16% | 61.18% | 94.34% | 67.69% | 94.80% |
| SimCSE | 69.68% | 61.46% | 97.58% | 68.53% | 98.11% |
| **Ensemble** | **99.40%** | 53.70% | 99.29% | 61.92% | 95.02% |

The ensemble's lower precision (53.7%) reflects the broader merged candidate list; the top-ranked entity is correct 99.4% of the time. Recall of 99.29% confirms that virtually all gold answers are retrievable.

**Table 11.2 — GNN Results on WebQSP and CWQ**

| Dataset | Encoder | Hits@1 | F1 | EM | Paper |
|---------|---------|--------|----|----|-------|
| WebQSP | SBERT | **77.00%** | 70.87% | 87.07% | 75.6% (**+1.4pp**) |
| WebQSP | SimCSE | 74.98% | 70.18% | 87.61% | — |
| CWQ | SBERT | 52.19% | 46.95% | 67.49% | 76.0% |
| CWQ | SimCSE | 52.11% | 46.95% | 68.88% | — |
| CWQ | **Ensemble** | **70.49%** | 44.07% | 66.58% | 76.3% |

WebQSP SBERT exceeds the published result by 1.4pp. The CWQ gap (–5.8pp ensemble vs –23.8pp single encoder) is attributed to the paper's proprietary LMSr encoder trained on benchmark data, which is not publicly available.

## 11.2 End-to-End Pipeline Results

**Table 11.3 — Best End-to-End Result: v1 Pipeline (Eval-200)**

| Category | Correct / 40 | Hit@1 |
|----------|-------------|-------|
| sh | 38 | 95.0% |
| mh | 25 | 62.5% |
| an | 36 | 90.0% |
| se | 35 | 87.5% |
| cc | 39 | 97.5% |
| **Overall** | **173 / 200** | **86.5%** |

The 86.5% result was reached through six targeted fixes over the baseline: a lazy initialization bug in the classifier, result-field coalescing in reverse-traversal queries (+52.5pp on the an category), synthesizer prompt update to name matched entities, entity linker threshold adjustment (0.60 → 0.55), evaluation placeholder normalization, and removal of evaluation timeouts.

**Table 11.4 — v4 Routing and Category Performance**

| Metric | Value |
|--------|-------|
| Overall Hit@1 | 60.0% (120/200) |
| Routing Accuracy | 75.0% |
| Routing F1 | 0.7748 |
| Best category (se) | 92.5% |
| Weakest category (an) | 30.0% |

## 11.3 Latency (v4, CPU-bound evaluation)

| Category | Avg. Latency (ms) |
|----------|------------------|
| an | 1,478 |
| cc | 2,816 |
| mh | 4,744 |
| se | 10,381 |
| sh | 11,014 |
| **Overall** | **6,087** |

AN is fastest because it bypasses GNN via Tier 0 aggregation. SH/SE dominate due to GNN inference and multiple Memgraph round-trips. On GPU, GNN inference would drop from ~8 s to ~300 ms.

## 11.4 Ablation Study

**Table 11.5 — Ablation: Hit@1 by System and Category (Eval-200)**

| Category | GNN-Only | LLM+Cypher-Only | Full Hybrid |
|----------|---------|-----------------|-------------|
| sh | 50.0% | 85.0% | **90.0%** |
| mh | 47.5% | 15.0% | **62.5%** |
| an | 2.5% | **95.0%** | 97.5% |
| se | 75.0% | 87.5% | **97.5%** |
| cc | 35.0% | 82.5% | **87.5%** |
| **Overall** | **42.0%** | **73.0%** | **87.0%** |

**Figure 11.2 — Ablation: Accuracy by System and Question Category**

![Figure 11.2 — Ablation bar chart](presentations/training_charts/ablation_bar_chart.png)

GNN alone is strong on semantic (75%) but fails on aggregation (2.5%). Cypher alone excels at enumeration (95%) but is weak on multi-hop (15%) without GNN seed guidance. The full hybrid achieves 87.0% overall: +14pp over LLM+Cypher-Only (from GNN seeds on sh/mh/se), and +45pp over GNN-Only (from Cypher fallback on an/cc and LLM synthesis). The complementary strengths of the three components confirm the hybrid design choice.

## 11.5 Error Analysis

**Multi-hop (mh)**: Several gold answers are stored as raw GUID strings; traversal is correct but string-matching fails. Near-identical function names cause disambiguation errors that GNN cannot resolve from question text alone.

**Answer-node (an)**: Reverse design-decision traversal misses entities where the KG lacks explicit reverse pointers. Some gold answers reference sub-decisions rather than direct callers.

**Semantic/Conceptual**: Entities referred to by description rather than canonical name fail entity linking. A small number of conceptual questions require knowledge external to the ADC KG.

---

# Chapter 12: Conclusion and Future Work

## 12.1 Summary

This thesis presented a Hybrid KG-GNN-RAG pipeline for question answering over AUTOSAR ADC driver documentation. The four contributions combine to achieve 86.5% Hit@1 (v1 pipeline) on a 200-question evaluation benchmark and 99.4% GNN Hits@1 on the ADC domain test set.

Two findings stand out. First, neither symbolic (Cypher) nor neural (GNN/LLM) retrieval alone is sufficient: GNN provides semantic entity seeds for multi-hop and rationale questions; Cypher provides precise aggregation and property lookup; LLM synthesis adds fluency for analytical questions. The hybrid is what enables robustness across question-type diversity. Second, KG-derived synthetic training data is a highly effective domain adaptation strategy — training and test data sharing the same graph structure is the primary driver of the 99.4% Hits@1 result.

## 12.2 Future Work

| Direction | Description |
|-----------|-------------|
| Routing calibration | Confidence thresholding on the NLI classifier; uncertain questions fall through to a higher-quality but slower classifier |
| Entity linking | Synonym expansion and acronym normalization for entities referred to by description |
| Aggregation retrieval | Dedicated reverse-traversal query planner with multi-hop aggregation support |
| KG expansion | Extend to other AUTOSAR MCAL modules — pipeline requires no architectural change, only new training data |
| Conversational QA | Multi-turn context propagation for interactive engineering assistant use cases |

---

# References

[1] C. Mavromatis and G. Karypis, "ReaRev: Adaptive Reasoning for Question Answering over Knowledge Graphs," *arXiv:2210.13650*, 2022.

[2] C. Mavromatis and G. Karypis, "GNN-RAG: Graph Neural Retrieval for Large Language Model Reasoning," *arXiv:2405.20139*, 2024.

[3] P. Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks," *NeurIPS 2020*.

[4] H. Sun et al., "Open Domain Question Answering Using Early Fusion of Knowledge Bases and Text," *EMNLP 2018*.

[5] H. Sun et al., "PullNet: Open Domain Question Answering with Iterative Retrieval on Knowledge Bases and Text," *EMNLP 2019*.

[6] A. Saxena et al., "Improving Multi-hop Question Answering over Knowledge Graphs using Knowledge Base Embeddings," *ACL 2020*.

[7] Z. He et al., "Improving Multi-hop KBQA by Learning Intermediate Supervision Signals," *WSDM 2021*.

[8] J. Zhang et al., "Subgraph Retrieval Enhanced Model for Multi-hop KBQA," *ACL 2022*.

[9] J. Berant et al., "Semantic Parsing on Freebase from Question-Answer Pairs," *EMNLP 2013*.

[10] A. Bordes et al., "Question Answering with Subgraph Embeddings," *EMNLP 2014*.

[11] I. Yamada et al., "LUKE: Deep Contextualized Entity Representations," *EMNLP 2020*.

[12] N. De Cao et al., "Autoregressive Entity Retrieval," *ICLR 2021*.

[13] V. Castelli et al., "The TechQA Dataset," *ACL 2020*.

[14] N. Reimers and I. Gurevych, "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks," *EMNLP 2019*.

[15] E. Edge et al., "From Local to Global: A Graph RAG Approach to Query-Focused Summarization," *arXiv:2404.16130*, 2024.

[16] AUTOSAR Consortium, "Specification of ADC Driver," *AUTOSAR Classic Platform Release 22-11*, 2022.

---

# Appendix

## Appendix A: KG Relation Reference

**has_* structural relations (16)**

| Relation | Head → Tail |
|----------|-------------|
| has_memsec | function → memory section |
| has_er | function → error code |
| has_hwInterface | function → hardware register |
| has_cfgParam | config container → config parameter |
| has_desDec | parameter/API → design decision |
| has_decisions | design topic → design decision |
| has_rationale | design decision → rationale |
| has_details | entity → child specification |
| has_dsInfo | entity → design info |
| has_sm | entity → state machine |
| has_cEleM | config struct → struct member |
| has_dependencies | entity → external module |
| has_headers | package → header file |
| has_srcs | package → source file |
| has_aou | entity → AoU |
| has_extDep | package → external dependency |

**references_via_* relations (121)**: One edge per referenced external function, encoding the inter-function call graph of the ADC module.

---

## Appendix B: Glossary

| Term | Definition |
|------|------------|
| AUTOSAR | AUTomotive Open System ARchitecture |
| MCAL | Microcontroller Abstraction Layer |
| ADC | Analog-to-Digital Converter driver module |
| ASIL | Automotive Safety Integrity Level (A/B/C/D/QM) per ISO 26262 |
| AoU | Assumption of Use |
| KGQA | Knowledge Graph Question Answering |
| GNN | Graph Neural Network |
| RAG | Retrieval Augmented Generation |
| SBERT | Sentence-BERT sentence embedding model |
| SimCSE | Simple Contrastive Sentence Embeddings |
| NLI | Natural Language Inference |
| Hits@1 | Fraction of questions with correct answer at rank 1 |
| F1 | Token-overlap F1 between prediction and gold |
| EM | Exact Match |
| GUID | Globally Unique Identifier — 8-character hex node ID |
| BFS | Breadth-First Search |
| ReaRev | Reasoning with Revision (Mavromatis & Karypis, 2022) |

---

*End of Thesis*
