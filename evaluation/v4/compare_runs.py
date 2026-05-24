import json
from collections import defaultdict

files = [
    ("v4/demo/llm_only_results.json",    "llm_only v1"),
    ("v4/demo/llm_only_results_v2.json", "llm_only v2"),
    ("evaluation/v4/results.json",       "full pipeline v4 (GNN+Cypher)"),
]

for fname, label in files:
    try:
        raw = json.load(open(fname, encoding="utf-8"))
        pq = raw.get("per_question", raw) if isinstance(raw, dict) else raw
        if not isinstance(pq, list):
            print(f"--- {label}: unexpected format {type(pq)}")
            continue
        cats = defaultdict(lambda: {"hit": 0, "total": 0})
        for q in pq:
            cat = q["id"][:2]
            cats[cat]["total"] += 1
            if q.get("hit_at_1"):
                cats[cat]["hit"] += 1
        total_hit = sum(v["hit"] for v in cats.values())
        total_q   = sum(v["total"] for v in cats.values())
        print(f"--- {label} ---")
        for cat in ["sh", "mh", "se", "an", "cc"]:
            v = cats[cat]
            if v["total"]:
                pct = v["hit"] / v["total"]
                print(f"  {cat}  {v['hit']:>3}/{v['total']}  {pct:.1%}")
        print(f"  ALL {total_hit}/{total_q}  {total_hit/total_q:.1%}")
        print()
    except Exception as e:
        print(f"{fname}: ERROR — {e}")
