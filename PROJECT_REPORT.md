# Project Report (Code and Artifact Grounded)

## 1. Use Case and Problem Definition

This project builds a knowledge-graph question answering system for AUTOSAR ADC engineering content.

Primary goal:
- Answer technical questions over design decisions, implementation symbols, memory sections, interfaces, and safety behavior.

Question styles handled:
- Single-hop lookup
- Multi-hop reasoning
- Semantic explanation
- Aggregation
- Complex configuration reasoning

## 2. Datasets

Dataset split sizes (from live files):

- ADC: train 8617, dev 1846, test 1847
- WebQSP: train 2848, dev 250, test 1639
- CWQ: train 27639, dev 3519, test 3531

ADC KG stats:
- Entities: 1569
- Relations: 137
- Triples: 2158
- Total QA pairs: 12310

Eval-200 composition:
- Total: 200 questions
- Category balance: sh=40, mh=40, se=40, an=40, cc=40
- Hop balance: 1-hop=160, 2-hop=40

## 3. Architecture and Pipeline

Runtime pipeline (v4):

1. Phase 1 classification/routing signal extraction
2. Phase 2 entity linking
3. Retrieval orchestration (GNN-first)
4. Dynamic Cypher fallback tiers
5. Optional answer synthesis

Core behavior:
- GNN retrieval is primary
- Cypher fallback is used when needed
- Routing categories include sh, mh, se, an, cc

## 4. GNN Training Parameters

Canonical defaults:
- lr: 0.0005
- batch_size: 20
- test_batch_size: 20
- num_epoch: 100 (run-specific overrides exist)
- eval_every: 2
- label_smooth: 0.1
- gradient_clip: 1.0
- ReaRev: num_iter=2, num_ins=3, num_gnn=3

## 5. Training Curve Findings

From real training logs:

- ADC SBERT: 50 epochs, loss 3.1818 -> 0.7797, best H1/F1/EM 69.23/65.48/99.08
- ADC SimCSE: 50 epochs, loss 3.1292 -> 0.7933, best 70.86/68.61/99.24
- WebQSP SBERT: 200 epochs, loss 5.1903 -> 0.2650, best 78.71/72.53/93.57
- WebQSP SimCSE: 200 epochs, loss 5.5628 -> 0.2845, best 77.91/70.94/93.17
- CWQ SBERT: 100 epochs, loss 2.6581 -> 0.7294, best 57.18/52.39/79.17
- CWQ SimCSE: 100 epochs, loss 2.8126 -> 0.6885, best 57.18/52.39/79.17

## 6. Final Results

### 6.1 GNN Test Metrics (.info artifacts)

ADC:
- SBERT: Precision 68.38, Recall 63.92, F1 96.59
- SimCSE: Precision 69.68, Recall 68.53, F1 98.11
- Ensemble: Precision 99.40, Recall 61.92, F1 95.02

WebQSP:
- SBERT: Precision 77.00, Recall 70.87, F1 87.07
- SimCSE: Precision 74.98, Recall 70.18, F1 87.61

CWQ:
- SBERT: Precision 52.19, Recall 46.95, F1 67.49
- SimCSE: Precision 52.11, Recall 46.95, F1 68.88
- Ensemble: Precision 70.49, Recall 44.07, F1 66.58

### 6.2 End-to-End v4 Eval-200

- Hit@1: 60.00%
- Hit@3: 64.00%
- Recovered by top-3: 8 questions
- Routing accuracy: 75.00%
- Routing confusion: TP 86, FP 21, TN 64, FN 29
- Routing precision/recall/F1: 0.8037 / 0.7478 / 0.7748

Per-category Hit@1:
- sh: 70.00
- mh: 45.00
- an: 30.00
- se: 92.50
- cc: 62.50

Latency (ms):
- overall avg: 6086.5
- sh avg: 11014.0
- mh avg: 4743.8
- an avg: 1478.3
- se avg: 10380.7
- cc avg: 2815.7

## 7. Current Runtime Note

The current session previously showed Memgraph unavailable on localhost:7687.
This affects live DB-backed querying, but not the saved training/evaluation artifacts summarized above.

## 8. Conclusion

- The system is strong on domain-specific KGQA and especially strong EM on ADC.
- CWQ and aggregation/multi-hop remain the primary challenge areas.
- Next improvement levers are routing calibration and stronger deep retrieval for complex cases.
