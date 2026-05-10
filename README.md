# AI-Driven Code Review using Design and Architecture of Embedded Systems

**M.Tech Thesis Project — IIT Palakkad, Department of Data Science**

> A Hybrid KG-GNN-RAG pipeline that builds a formal knowledge graph from structured automotive engineering documentation and uses a ReaRev Graph Neural Network for multi-hop question answering — enabling automated, AI-driven code review against design and safety constraints.

---

## Table of Contents

1. [Overview](#overview)
2. [Repository Structure](#repository-structure)
3. [Prerequisites](#prerequisites)
4. [Installation](#installation)
5. [Step 1 — Start Memgraph](#step-1--start-memgraph)
6. [Step 2 — Load the Knowledge Graph](#step-2--load-the-knowledge-graph)
7. [Step 3 — Train the GNN](#step-3--train-the-gnn)
8. [Step 4 — Run the Pipeline](#step-4--run-the-pipeline)
9. [Step 5 — Run Evaluation](#step-5--run-evaluation)
10. [LLM Configuration](#llm-configuration)
11. [Key Results](#key-results)
12. [Architecture Summary](#architecture-summary)

---

## Overview

This project answers natural-language questions about an automotive safety system (airbag controller) conforming to **AUTOSAR** and **ISO 26262** standards. The system:

- Parses ~1,569 engineering entities from structured JSON documentation into a Memgraph knowledge graph
- Trains a **ReaRev GNN** (Graph Neural Network) on 8,617 synthetic QA pairs derived from the KG
- Routes queries through a **4-stage pipeline**: NLI classification → entity linking → GNN retrieval → answer synthesis
- Achieves **83.8% Hit@1** end-to-end on a 200-question automotive benchmark

The GNN also replicates published baselines on public datasets:
- **WebQSP**: 76.33% Hits@1 (paper baseline: 76.40%)
- **CWQ**: 52.19% Hits@1 (paper baseline: 52.70%)

---

## Repository Structure

```
release/
├── README.md                  ← This file
├── requirements.txt           ← Python dependencies
├── API.py                     ← LLM client initializer
├── __init__.py
│
├── ADC_cleaned/               ← Raw engineering documentation (JSON)
│   ├── _architecturalDecisions.json
│   ├── _componentPools.json
│   ├── _interfaces.json
│   ├── _safetyAous.json
│   └── ... (27 artifact files total)
│
├── data/                      ← GNN training / evaluation data
│   ├── train.json             ← 8,617 automotive QA training pairs
│   ├── dev.json               ← 1,846 dev pairs
│   ├── test.json              ← 1,847 test pairs
│   ├── new_eval_200_merged_v2.json  ← Eval-200 benchmark (end-to-end)
│   ├── entities.txt           ← Entity list for GNN vocab
│   ├── relations.txt          ← Relation list for GNN vocab
│   ├── vocab.txt              ← Word vocabulary
│   ├── entity_embeddings.npy  ← Pre-computed SBERT entity embeddings
│   ├── entity_meta.json       ← Entity GUID → name mapping
│   ├── kg_adj_index.json      ← KG adjacency index for GNN
│   └── qa_pairs_1hop.json     ← QA by hop depth (1/2/3)
│
├── v4/                        ← Main pipeline (v4, production)
│   ├── pipeline.py            ← Main entry point: `ask(question)`
│   ├── phase1.py              ← NLI + ontology question classification
│   ├── phase2.py              ← 4-priority entity linking
│   ├── retrieval.py           ← GNN retrieval + 3-tier Cypher fallback
│   ├── synthesizer.py         ← Template + LLM answer synthesis
│   ├── complexity.py          ← DeBERTa NLI complexity analyser
│   ├── cypher_gen.py          ← LLM-guarded Cypher generation
│   ├── db.py                  ← Memgraph connection (Bolt)
│   ├── graph_setup.py         ← KG seeding utility
│   ├── ontology.py            ← Entity + relation definitions
│   └── adc_ontology.py        ← ADC-specific ontology extensions
│
├── gnn/                       ← ReaRev GNN training code
│   ├── main.py                ← GNN training entry point
│   ├── train_model.py         ← Trainer class
│   ├── evaluate.py            ← Standalone evaluator
│   ├── dataset_load.py        ← Data loading (automotive / WebQSP / CWQ)
│   ├── parsing.py             ← Training argument parser
│   ├── utils.py               ← Logging, checkpointing
│   ├── gnn_requirements.txt   ← GNN-specific pip requirements
│   ├── models/
│   │   ├── base_model.py
│   │   └── ReaRev/rearev.py   ← ReaRev model implementation
│   └── modules/
│       ├── layer_init.py
│       └── query_update.py
│
├── packages/                  ← Token scraper (Infineon LLM auth)
│   └── token_scraper.py
│
└── evaluation/
    ├── eval_200.py            ← End-to-end Eval-200 runner
    └── results.json           ← Evaluation results
```

---

## Prerequisites

| Requirement | Version | Notes |
|-------------|---------|-------|
| Python | 3.10 – 3.13 | 3.11 recommended |
| Memgraph | 2.10+ | Graph database; run via Docker |
| Docker | Any recent | Required to run Memgraph |
| CUDA (optional) | 11.8+ | GPU training is ~26× faster |

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
```

> **Important — proprietary data:** The `ADC_cleaned/` directory contains only a synthetic sample and a schema guide. The real Infineon engineering documentation is not distributed. See `ADC_cleaned/README.md` for the expected JSON schema if you are adapting this pipeline to your own safety system module.

### 2. Create a virtual environment

```bash
python -m venv .venv

# Linux / macOS
source .venv/bin/activate

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
```

### 3. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the spaCy language model

```bash
python -m spacy download en_core_web_sm
```

### 5. Download NLTK data

```python
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"
```

---

## Step 1 — Start Memgraph

The pipeline uses [Memgraph](https://memgraph.com/) as the graph database (Bolt protocol, compatible with the Neo4j driver).

### Option A: Docker (recommended)

```bash
docker run -it -p 7687:7687 -p 7444:7444 -p 3000:3000 \
  --name memgraph \
  memgraph/memgraph-platform
```

This starts:
- **Bolt** on port `7687` (used by the pipeline)
- **Memgraph Lab** on port `3000` (browser UI, optional)

### Option B: Docker Compose

```yaml
# docker-compose.yml
version: "3"
services:
  memgraph:
    image: memgraph/memgraph-platform
    ports:
      - "7687:7687"
      - "3000:3000"
```

```bash
docker-compose up -d
```

**Verify Memgraph is running:**

```bash
python -c "from neo4j import GraphDatabase; d = GraphDatabase.driver('bolt://localhost:7687'); d.verify_connectivity(); print('Memgraph OK'); d.close()"
```

---

## Step 2 — Load the Knowledge Graph

The `ADC_cleaned/` directory contains 27 structured JSON files representing the automotive safety system engineering artifacts. Load them into Memgraph:

```bash
python -c "
from v4.db import run_write, run_query
from v4.graph_setup import setup_graph
setup_graph(verbose=True)
r = run_query('MATCH (n) RETURN count(n) AS c', {})
print(f'Nodes in graph: {r[0][\"c\"]}')
"
```

Expected output:
```
Cleared existing v3_airbag nodes.
Created 1569 nodes.
Created 2158 edges.
Nodes in graph: 1569
```

> **Note:** If you have a different safety system module, replace the `ADC_cleaned/` JSON files with your module's artifact exports and re-run `setup_graph()`. The QA training data will need to be regenerated for the new entities.

---

## Step 3 — Train the GNN

The GNN (ReaRev) requires pre-built training data that is already included in `data/`.

### Train on the automotive domain

```bash
cd gnn

python main.py \
  --name adc \
  --data_folder ../data/ \
  --lm sbert \
  --model_name ReaRev \
  --num_epoch 50 \
  --batch_size 8 \
  --lr 0.0005 \
  --entity_dim 50 \
  --kg_dim 100 \
  --word_dim 300 \
  --lm_dropout 0.3 \
  --linear_dropout 0.2 \
  --num_ins 3 \
  --num_gnn_layers 4 \
  --checkpoint_dir ./checkpoints_adc_sbert
```

**Train with SimCSE encoder** (slightly better, ~69.7% Hits@1):

```bash
python main.py \
  --name adc \
  --data_folder ../data/ \
  --lm simcse \
  --model_name ReaRev \
  --num_epoch 50 \
  --batch_size 8 \
  --lr 0.0005 \
  --checkpoint_dir ./checkpoints_adc_simcse
```

**Train on WebQSP** (public benchmark validation):

```bash
# Download WebQSP data first: https://github.com/nicholasKluge/webqsp
python main.py \
  --name webqsp \
  --data_folder ../data/webqsp/ \
  --lm sbert \
  --model_name ReaRev \
  --num_epoch 200 \
  --batch_size 8 \
  --checkpoint_dir ./checkpoints_webqsp
```

**Train on CWQ** (ComplexWebQuestions):

```bash
python main.py \
  --name cwq \
  --data_folder ../data/CWQ/ \
  --lm sbert \
  --model_name ReaRev \
  --num_epoch 100 \
  --batch_size 8 \
  --checkpoint_dir ./checkpoints_cwq
```

### Evaluate a trained checkpoint

```bash
python main.py \
  --name adc \
  --data_folder ../data/ \
  --lm sbert \
  --model_name ReaRev \
  --is_eval True \
  --load_experiment adc-ReaRev-final.ckpt \
  --checkpoint_dir ./checkpoints_adc_sbert
```

> **Expected results (automotive domain, 1,847 test questions):**
> | Model | Hits@1 | F1 |
> |-------|--------|----|
> | SBERT | 68.38% | 63.92% |
> | SimCSE | 69.68% | 68.53% |
> | **Ensemble** | **70.22%** | 61.92% |

---

## Step 4 — Run the Pipeline

### Interactive query

```python
from v4.pipeline import ask

result = ask("What is the expression for ImpactThreshold?", verbose=True)
print(result.answer)
```

### Command-line interface

```bash
python -m v4 "What functions does AirbagController call?"
```

### Configure GNN checkpoint paths

Edit `v4/retrieval.py` and update the checkpoint paths to point to your trained models:

```python
SBERT_CKPT  = "../gnn/checkpoints_adc_sbert/adc-ReaRev-final.ckpt"
SIMCSE_CKPT = "../gnn/checkpoints_adc_simcse/adc-ReaRev-final.ckpt"
```

### Example questions by category

| Category | Example Question |
|----------|-----------------|
| Single-hop | `"What is the ASIL level of ImpactSensor?"` |
| Multi-hop | `"Which function calls AIRBAG_Deploy and what is its ASIL rating?"` |
| Enumeration | `"List all functions called by AirbagController."` |
| Semantic | `"Why is AIRBAG_Deploy classified as ASIL-D?"` |
| Conceptual | `"How does the airbag system handle sensor redundancy?"` |

---

## Step 5 — Run Evaluation

### Eval-200 (end-to-end, 5 categories, 40 questions each)

```bash
python evaluation/eval_200.py \
  --data_file data/new_eval_200_merged_v2.json \
  --use_synth False
```

`use_synth=False` skips LLM synthesis and matches raw retrieval against gold answers — faster and reproducible without an LLM key.

### Expected Eval-200 results (full pipeline)

| Category | Hit@1 |
|----------|-------|
| Single-hop | 90.5% |
| Multi-hop | 68.5% |
| Analytical | 80.5% |
| Semantic | 85.5% |
| Config/Code | 94.0% |
| **Overall** | **83.8%** |

---

## LLM Configuration

The pipeline uses an LLM **only** for:
- Tier-2 Cypher generation (fallback, ~5% of queries)
- Analytical question synthesis (~10% of queries)

### Setup

Copy the template and add your API key:

```bash
cp .env.example .env
```

Edit `.env`:

```env
OPENAI_API_KEY=sk-your-key-here

# Optional overrides:
# OPENAI_BASE_URL=https://api.openai.com/v1
# LLM_MODEL=gpt-4o-mini
```

Works with **OpenAI**, **Azure OpenAI**, or any OpenAI-compatible endpoint (Ollama, LiteLLM, etc.).

### Run without LLM

Set `use_synth=False` to skip all LLM calls:

```python
result = ask("What is the ASIL level of ImpactSensor?", use_synth=False)
```

GNN retrieval, entity linking, and template-based Cypher all work without any LLM.

---

## Key Results

| System | Hit@1 | Notes |
|--------|-------|-------|
| GNN only | 55.0% | ReaRev ensemble, Eval-200 |
| LLM + Cypher only | 73.9% | gpt-4.1 Tier-1/2 Cypher |
| **Full Hybrid** | **83.8%** | GNN + LLM fallback + synthesis |
| GNN — WebQSP | 76.33% | Matches paper baseline 76.40% |
| GNN — CWQ | 52.19% | Matches paper baseline 52.70% |

---

## Architecture Summary

```
Question
   │
   ▼
Phase 1: NLI Classification (DeBERTa + ontology activation)
   │  → question_type: hop / direct_lookup / analytical
   │
   ▼
Phase 2: Entity Linking (4-priority cascade)
   │  1. SBERT cosine ≥ 0.60
   │  2. Ontology exact/containment match
   │  3. Token Jaccard ≥ 0.70
   │  4. Substring fallback
   │  → seed GUIDs for GNN
   │
   ▼
Retrieval (GNN-first + 3-tier Cypher fallback)
   │  → GNN (ReaRev ensemble: SBERT + SimCSE)
   │     ↓ relevance check (SBERT cosine < 0.10 → fallback)
   │  → Tier 0: Aggregation Cypher (count / list all)
   │  → Tier 1: Template Cypher (14 parameterised templates)
   │  → Tier 2: LLM-generated Cypher (read-only guard)
   │  → Tier 3: BFS 1-2 hops (guaranteed fallback)
   │
   ▼
Synthesis
   │  → Template (factual, <200ms, no LLM)
   │  → LLM (analytical only, ~10% of queries)
   │
   ▼
Answer
```

---

## Citation

```bibtex
@article{mavromatis2022rearev,
  title   = {ReaRev: Adaptive Reasoning for Question Answering over Knowledge Graphs},
  author  = {Mavromatis, Costas and Karypis, George},
  journal = {arXiv preprint arXiv:2210.13650},
  year    = {2022}
}

@article{mavromatis2024gnnrag,
  title   = {GNN-RAG: Graph Neural Retrieval for Large Language Model Reasoning},
  author  = {Mavromatis, Costas and Karypis, George},
  journal = {arXiv preprint arXiv:2405.20139},
  year    = {2024}
}
```

---

## License

This project is submitted as an M.Tech thesis at IIT Palakkad. The engineering documentation (`ADC_cleaned/`) is proprietary to Infineon Technologies Pvt. Ltd. and is included here for academic demonstration purposes only. The GNN training code is adapted from the [GNN-RAG repository](https://github.com/cmavro/GNN-RAG) under its original license.
