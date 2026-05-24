import json
from collections import defaultdict

data = json.load(open("evaluation/v4/results.json", encoding="utf-8"))
pq = data["per_question"]

# ── Backend breakdown ─────────────────────────────────────────────────────────
backends = defaultdict(lambda: {"hit": 0, "total": 0})
for q in pq:
    b = q.get("backend", "?")
    backends[b]["total"] += 1
    if q.get("hit_at_1"):
        backends[b]["hit"] += 1

print("=== BACKEND BREAKDOWN ===")
for b, v in sorted(backends.items()):
    pct = v["hit"] / v["total"]
    print(f"  {b:<22} {v['hit']:>3}/{v['total']:<3}  {pct:.1%}")

# ── Question type / routing ───────────────────────────────────────────────────
qtypes = defaultdict(lambda: {"hit": 0, "total": 0})
for q in pq:
    t = q.get("question_type", "?")
    qtypes[t]["total"] += 1
    if q.get("hit_at_1"):
        qtypes[t]["hit"] += 1

print()
print("=== QUESTION TYPE (routing) ===")
for t, v in sorted(qtypes.items()):
    pct = v["hit"] / v["total"]
    print(f"  {t:<22} {v['hit']:>3}/{v['total']:<3}  {pct:.1%}")

# ── Routing accuracy per category ─────────────────────────────────────────────
print()
print("=== ROUTING ACCURACY per category ===")
cat_route = defaultdict(lambda: {"correct": 0, "total": 0})
for q in pq:
    cat = q["id"][:2]
    cat_route[cat]["total"] += 1
    if q.get("routing_correct"):
        cat_route[cat]["correct"] += 1

for cat in ["sh", "mh", "se", "an", "cc"]:
    v = cat_route[cat]
    pct = v["correct"] / v["total"]
    print(f"  {cat}   {v['correct']:>3}/{v['total']:<3}  {pct:.1%}")

total_correct = sum(v["correct"] for v in cat_route.values())
print(f"  ALL  {total_correct:>3}/200  {data['routing_accuracy']:.1%}")

# ── Classification: predicted vs GT ──────────────────────────────────────────
print()
print("=== CLASSIFICATION CONFUSION (simple vs complex) ===")
tp = fp = tn = fn = 0
for q in pq:
    pred = q.get("routing_pred", 0)
    gt   = q.get("routing_gt", 0)
    if pred == 1 and gt == 1: tp += 1
    elif pred == 1 and gt == 0: fp += 1
    elif pred == 0 and gt == 0: tn += 1
    else: fn += 1

precision = tp / (tp + fp) if (tp + fp) else 0
recall    = tp / (tp + fn) if (tp + fn) else 0
f1        = 2 * precision * recall / (precision + recall) if (precision + recall) else 0
print(f"  TP={tp}  FP={fp}  TN={tn}  FN={fn}")
print(f"  Precision={precision:.1%}  Recall={recall:.1%}  F1={f1:.1%}")

# ── Decomposition ─────────────────────────────────────────────────────────────
print()
print("=== DECOMPOSITION (analytical sub-questions) ===")
# question_type == 'analytical' means it was decomposed
analytical = [q for q in pq if q.get("question_type") == "analytical"]
print(f"  Decomposed questions : {len(analytical)}")
if analytical:
    hits = sum(1 for q in analytical if q.get("hit_at_1"))
    print(f"  Hit@1 on decomposed  : {hits}/{len(analytical)}  {hits/len(analytical):.1%}")
    cats = defaultdict(int)
    for q in analytical:
        cats[q["id"][:2]] += 1
    print(f"  By category: {dict(cats)}")

# ── Evidence lines per backend ────────────────────────────────────────────────
print()
print("=== EVIDENCE LINES per backend ===")
ev = defaultdict(list)
for q in pq:
    ev[q.get("backend", "?")].append(q.get("n_evidence", 0))
for b, vs in sorted(ev.items()):
    avg = sum(vs) / len(vs)
    print(f"  {b:<22} avg={avg:.1f}  min={min(vs)}  max={max(vs)}")

# ── Note on GNN-only / LLM-only / hybrid separate runs ───────────────────────
print()
print("=== NOTE ===")
print("  No separate GNN-only or LLM-only run results are stored.")
print("  Available comparison points:")
print("  - llm_only v2 (Cypher-only, no GNN): an=82.5% sh=82.5% mh=22.5% se=92.5% cc=77.5% total=71.5%")
print("  - full pipeline v4 (GNN+Cypher):     an=30.0% sh=70.0% mh=45.0% se=92.5% cc=62.5% total=60.0%")
