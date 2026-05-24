"""
evaluation/v4/hit_at_3.py
=========================
For the 80 questions that MISSED in results.json, re-run retrieval
(no LLM synthesis) and check Hit@3 — does any of the top-3 raw
evidence lines contain the expected answer?

Usage:
    python -m evaluation.v4.hit_at_3
    python -m evaluation.v4.hit_at_3 --workers 3
    python -m evaluation.v4.hit_at_3 --top-k 5
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if sys.stderr.encoding and sys.stderr.encoding.lower() != "utf-8":
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

parser = argparse.ArgumentParser(prog="python -m evaluation.v4.hit_at_3")
parser.add_argument("--workers", type=int, default=2)
parser.add_argument("--top-k", type=int, default=3,
                    help="Check top-K evidence lines (default 3)")
parser.add_argument("--results", default="evaluation/v4/results.json",
                    help="Path to previous Hit@1 results.json")
parser.add_argument("--save", default="evaluation/v4/hit_at_3_results.json",
                    help="Save Hit@3 breakdown to this file")
args = parser.parse_args()

from v4.pipeline import ask as pipeline_ask

# ── Load prior results ────────────────────────────────────────────────────────
prior = json.load(open(args.results, encoding="utf-8"))
all_questions = prior["per_question"]
misses = [q for q in all_questions if not q.get("hit_at_1")]
hits_already = [q for q in all_questions if q.get("hit_at_1")]

print(f"Prior Hit@1 : {len(hits_already)}/{len(all_questions)} = "
      f"{len(hits_already)/len(all_questions):.1%}")
print(f"Misses to re-check at Hit@{args.top_k}: {len(misses)}")
print()


def contains_expected(lines: list[str], expected: list) -> bool:
    combined = " ".join(lines).lower()
    for e in expected:
        if not e:
            continue
        text = (e["text"] if isinstance(e, dict) else str(e)).lower()
        if text and text in combined:
            return True
    return False


_print_lock = threading.Lock()
_done = [0]

def check_one(item: dict) -> dict:
    question   = item["question"]
    expected   = item.get("expected_answers", [])
    qid        = item["id"]
    t0 = time.perf_counter()
    try:
        result = pipeline_ask(question, use_synth=False)
        top_k_lines = result.raw_results[:args.top_k]
        hit3 = contains_expected(top_k_lines, expected)
        latency_ms = (time.perf_counter() - t0) * 1000
    except Exception as exc:
        top_k_lines = []
        hit3 = False
        latency_ms = (time.perf_counter() - t0) * 1000
        with _print_lock:
            print(f"  ERROR {qid}: {exc}")

    with _print_lock:
        _done[0] += 1
        mark = "HIT" if hit3 else "MISS"
        print(f"[{_done[0]:>2}/{len(misses)}] {qid}  {mark}  ({latency_ms:.0f}ms)")
        if hit3:
            print(f"  Evidence (top {args.top_k} lines excerpt): "
                  f"{top_k_lines[0][:100] if top_k_lines else '—'}")

    return {
        "id": qid,
        "question": question,
        "expected_answers": expected,
        "top_k_evidence": top_k_lines,
        "hit_at_k": hit3,
        "backend": item.get("backend", "?"),
        "latency_ms": round(latency_ms, 1),
    }


# ── Run ───────────────────────────────────────────────────────────────────────
t_start = time.perf_counter()
hit3_results: list[dict] = []

if args.workers <= 1:
    for item in misses:
        hit3_results.append(check_one(item))
else:
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(check_one, item): item for item in misses}
        for f in as_completed(futures):
            hit3_results.append(f.result())

elapsed = time.perf_counter() - t_start

# ── Summary ───────────────────────────────────────────────────────────────────
cat_total: dict[str, int]   = defaultdict(int)
cat_hit3:  dict[str, int]   = defaultdict(int)

for row in hit3_results:
    cat = row["id"][:2]
    cat_total[cat] += 1
    if row["hit_at_k"]:
        cat_hit3[cat] += 1

recovered    = sum(1 for r in hit3_results if r["hit_at_k"])
new_hit1     = len(hits_already)
new_hit3     = new_hit1 + recovered
total        = len(all_questions)

print()
print("=" * 60)
print(f"  Hit@1 (previous)  : {new_hit1}/{total} = {new_hit1/total:.1%}")
print(f"  Hit@{args.top_k} (recovered) : +{recovered}/{len(misses)} misses recovered")
print(f"  Effective Hit@{args.top_k}   : {new_hit3}/{total} = {new_hit3/total:.1%}")
print("=" * 60)
print(f"\nPer-category recovery from {len(misses)} misses:")
print(f"  {'Cat':<8} {'Missed':>6}  {'Recovered':>10}  {'Recovery%':>10}")
for cat in sorted(cat_total):
    n = cat_total[cat]
    h = cat_hit3[cat]
    print(f"  {cat:<8} {n:>6}  {h:>10}  {h/n:>9.1%}")

print(f"\nTotal time: {elapsed:.1f}s")

# ── Save ──────────────────────────────────────────────────────────────────────
out = {
    "top_k": args.top_k,
    "hit_at_1": round(new_hit1 / total, 4),
    "hit_at_k": round(new_hit3 / total, 4),
    "hit_at_1_n": new_hit1,
    "hit_at_k_n": new_hit3,
    "total": total,
    "recovered": recovered,
    "per_category": {
        cat: {
            "missed": cat_total[cat],
            "recovered": cat_hit3[cat],
            "recovery_rate": round(cat_hit3[cat] / cat_total[cat], 4) if cat_total[cat] else 0,
        }
        for cat in sorted(cat_total)
    },
    "miss_details": hit3_results,
}
save_path = Path(args.save)
save_path.parent.mkdir(parents=True, exist_ok=True)
save_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"\nSaved to {save_path}")
