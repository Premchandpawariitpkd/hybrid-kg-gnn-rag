# Literature Survey: GNN-RAG and ReaRev

## 1. Objective of the Survey

This literature survey reviews two key works used as inspiration for this project:
- GNN-RAG: Graph Neural Retrieval for Large Language Model Reasoning
- ReaRev: Adaptive Reasoning for Question Answering over Knowledge Graphs

The survey goal is to explain how these methods solve Knowledge Graph Question Answering (KGQA), compare their design choices, and identify what ideas were adopted in this project.

## 2. Paper Details

### 2.1 Paper A: GNN-RAG
- Authors: Costas Mavromatis, George Karypis
- Year: 2024
- Venue/source: arXiv (2405.20139v1)
- Link: https://arxiv.org/abs/2405.20139v1

### 2.2 Paper B: ReaRev
- Authors: Costas Mavromatis, George Karypis
- Year: 2022
- Venue/source: arXiv (2210.13650v1)
- Link: https://arxiv.org/abs/2210.13650v1

## 3. Problem Statement (What each paper tries to solve)

### 3.1 ReaRev
- Core problem: Multi-hop reasoning over KG is hard when question instructions are noisy or not perfectly aligned with graph structure.
- Target: Improve reasoning robustness and answer quality for complex KGQA.

### 3.2 GNN-RAG
- Core problem: LLMs are strong in language, but not always grounded in KG reasoning paths.
- Target: Combine GNN-based graph reasoning with LLM generation in a retrieval-augmented pipeline.

## 4. Methodology Summary

### 4.1 ReaRev Method
Include these points:
- Adaptive instruction refinement (iteratively updates reasoning signals using KG context).
- BFS-style graph traversal with GNN execution.
- Focus on robust reasoning for incomplete KGs and complex questions.

### 4.2 GNN-RAG Method
Include these points:
- Stage 1: GNN retrieves answer candidates from dense subgraphs.
- Stage 2: Shortest KG reasoning paths are extracted and verbalized.
- Stage 3: Verbalized paths are fed to LLM as RAG context.
- Retrieval augmentation (RA) is used to improve final performance.

## 5. Datasets and Evaluation

In this section, mention:
- Benchmark datasets used in the papers (WebQSP, CWQ and other KGQA benchmarks where applicable).
- Main metrics: Hit@1, F1, Exact Match (if reported), and category-wise difficulty effects.
- What type of questions show largest gain (multi-hop, multi-entity, complex reasoning).

## 6. Key Contributions (Paper-wise)

### 6.1 ReaRev Contributions
- Introduces adaptive reasoning with KG-aware instruction updates.
- Improves execution strategy through BFS-inspired multi-instruction processing.
- Demonstrates better robustness under KG incompleteness.

### 6.2 GNN-RAG Contributions
- Unifies GNN retrieval and LLM reasoning in a single KGQA pipeline.
- Uses explicit reasoning path verbalization to ground generation.
- Reaches strong state-of-the-art performance with smaller LLM setups.

## 7. Comparative Analysis (Most important section)

Add a comparison table with these columns:
- Aspect
- ReaRev
- GNN-RAG

Recommended aspects:
- Base paradigm (pure GNN reasoning vs GNN + LLM RAG)
- Reasoning control (adaptive instruction refinement vs path-grounded generation)
- Explainability (graph traversal signals vs explicit textual reasoning paths)
- Dependency on LLM
- Performance trend on complex questions
- Compute/runtime characteristics

## 8. Relevance to Your Project

Write this section clearly in first person (or project voice):
- Which idea came from ReaRev:
  - Adaptive/iterative reasoning behavior
  - Multi-hop KG traversal style
- Which idea came from GNN-RAG:
  - GNN-first retrieval and then language generation
  - Evidence/path-based grounding for final answer synthesis
- How your implementation extends/adapts them for ADC domain KGQA.

## 9. Limitations and Research Gaps

Mention realistic limitations from both papers:
- Sensitivity to retrieval quality and entity linking errors.
- Runtime cost for large subgraphs or long reasoning chains.
- Difficulty on aggregation or compositional query types.
- Domain transfer challenges from open benchmarks to specialized engineering KG.

Then state open research opportunities for your future work:
- Better routing for complex query classes.
- More robust dynamic retrieval fallback.
- Improved calibration between symbolic and neural reasoning.

## 10. Conclusion

Conclude in 1 short paragraph:
- ReaRev provides strong adaptive graph reasoning foundations.
- GNN-RAG extends this to a practical GNN+LLM pipeline with grounded generation.
- Together, they form the technical basis for your project architecture.

## 11. References (use this format)

[1] C. Mavromatis and G. Karypis, "ReaRev: Adaptive Reasoning for Question Answering over Knowledge Graphs," arXiv:2210.13650v1, 2022.

[2] C. Mavromatis and G. Karypis, "GNN-RAG: Graph Neural Retrieval for Large Language Model Reasoning," arXiv:2405.20139v1, 2024.

---

## What to include in your literature survey (quick checklist)

- Clear motivation for KGQA and why these two papers matter.
- Method explanation for each paper in your own words.
- Dataset and metric comparison.
- One direct comparison table (mandatory).
- Explicit mapping from paper ideas to your implemented system.
- Limitations + future scope.
- Proper citations and references.

## End Summary (4 Points Each)

### GNN-RAG (4 points)
- Combines GNN retrieval and LLM generation in a single KGQA pipeline.
- Uses KG shortest-path verbalization to provide grounded evidence to the LLM.
- Improves performance on complex multi-hop and multi-entity reasoning tasks.
- Demonstrates strong benchmark results with efficient tuned LLM settings.

### ReaRev (4 points)
- Introduces adaptive instruction refinement using KG-aware feedback.
- Executes reasoning with BFS-inspired multi-instruction GNN traversal.
- Improves robustness when KG information is incomplete or noisy.
- Achieves strong results on complex KGQA by better reasoning control.

## Final Project Conclusion, Insights, and Future Work

### Project Insights
- A GNN-first retrieval design is effective for domain-specific KGQA because it preserves graph structure and improves answer grounding.
- ReaRev-style adaptive reasoning helps in multi-hop and noisy settings, especially when direct path matching is weak.
- GNN-RAG-style path verbalization improves explainability and makes final answers easier to justify to users.
- End-to-end quality depends heavily on routing and entity linking; retrieval mistakes early in the pipeline propagate to final answers.

### Final Conclusion
This project confirms that combining ReaRev-inspired adaptive graph reasoning with GNN-RAG-inspired grounded generation is a strong approach for technical KGQA. The resulting pipeline is practical, explainable, and performs well on structured engineering queries. At the same time, difficult query categories such as aggregation and complex multi-hop composition still expose limits in routing and retrieval depth, which define the next optimization targets.

### Future Work
- Improve complexity-aware routing so analytical and multi-hop questions are directed to the most suitable retrieval strategy.
- Strengthen entity linking with better synonym expansion, acronym handling, and domain-specific normalization.
- Add richer retrieval fallback logic (dynamic path expansion and controlled query generation) for hard queries.
- Introduce confidence calibration and answer validation layers before final response synthesis.
- Expand benchmark coverage with more domain-hard examples and category-balanced stress tests.
- Optimize runtime/latency through caching, batch retrieval, and selective synthesis for fast interactive use.
