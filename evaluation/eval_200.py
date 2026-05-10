"""
evaluation/v4/eval_200.py
=========================
Full 200-question evaluation of the v4 pipeline.

Runs the FULL pipeline (entity linking + retrieval + synthesis) for every
question, printing per-question classification, routing and retrieval info,
plus summary tables for routing accuracy and Hit@1 answer quality.

Ground truth:
  Routing GT  — derived from relation_path (same logic as demo/eval_classifier.py)
  Answer GT   — `answers` field in eval data (list of acceptable strings)

Usage:
    python -m evaluation.v4.eval_200                          # full pipeline, all 200 q
    python -m evaluation.v4.eval_200 --threshold 0.45
    python -m evaluation.v4.eval_200 --routing-only           # skip retrieval, fast
    python -m evaluation.v4.eval_200 --save                   # save results.json
    python -m evaluation.v4.eval_200 --category se            # single category
    python -m evaluation.v4.eval_200 --resume                 # skip already-done questions
    python -m evaluation.v4.eval_200 --resume --workers 3     # resume + parallel
    python -m evaluation.v4.eval_200 --clear-cache            # wipe cache, start fresh

Cache:
    Results are written to evaluation/v4/cache.jsonl one line per question.
    --resume skips any question whose ID already appears in the cache.
    --clear-cache deletes the cache file before starting.

Parallelism:
    --workers N  runs N questions concurrently (default 1 = serial).
    PyTorch releases the GIL for tensor ops so threads genuinely overlap.
    Recommended: --workers 2 for GNN-only, --workers 3-4 if analytical (LLM API).
    Output order may differ from question order with workers > 1.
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

# Force UTF-8 output on Windows (cp1252 terminals crash on non-ASCII chars)
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if sys.stderr.encoding and sys.stderr.encoding.lower() != "utf-8":
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# ── Args ──────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(prog="python -m evaluation.v4.eval_200")
parser.add_argument("--threshold", type=float, default=0.45,
                    help="NLI complexity threshold (default 0.45)")
parser.add_argument("--routing-only", action="store_true",
                    help="Only evaluate routing/classification, skip full pipeline retrieval")
parser.add_argument("--save", action="store_true",
                    help="Save per-question results to evaluation/v4/results.json")
parser.add_argument("--category", default="all",
                    choices=["all", "sh", "mh", "se", "an", "cc"],
                    help="Evaluate a specific category only")
parser.add_argument("--resume", action="store_true",
                    help="Resume: skip questions already in cache.jsonl")
parser.add_argument("--clear-cache", action="store_true",
                    help="Delete cache.jsonl before starting (fresh run)")
parser.add_argument("--workers", type=int, default=1,
                    help="Parallel worker threads (default 1). Try 2-4 for speedup.")
parser.add_argument("--no-synth", action="store_true",
                    help="Skip LLM synthesizer — use raw retrieval text for Hit@1 (much faster)")
args = parser.parse_args()

# ── Ground truth helpers ──────────────────────────────────────────────────────
_COMPLEX_RELATIONS = {"has_rationale", "has_desDec", "has_decisions", "has_dsInfo"}
_CATEGORY_FALLBACK = {"sh": 0, "mh": 0, "se": 1, "an": 0, "cc": 1}
CATEGORY_NAME = {
    "sh": "single-hop   ",
    "mh": "multi-hop    ",
    "se": "semantic-expl",
    "an": "aggregation  ",
    "cc": "complex-cfg  ",
}

# ── Cache paths ───────────────────────────────────────────────────────────────
_out_dir = Path(__file__).parent
_cache_path = _out_dir / "cache.jsonl"

if args.clear_cache and _cache_path.exists():
    _cache_path.unlink()
    print("Cache cleared.")


def routing_gt(item: dict) -> int:
    """0=simple/hop, 1=complex/analytical"""
    cat = item["id"][:2]
    path = item.get("relation_path") or []
    if any(r in _COMPLEX_RELATIONS for r in path):
        return 1
    if cat in ("an", "sh"):
        return 0
    return _CATEGORY_FALLBACK.get(cat, 0)


def hit_at_1(answer: str, expected: list) -> bool:
    """Case-insensitive substring check: does answer contain any expected string?
    Handles both plain strings and dicts with a 'text' key."""
    answer_lower = answer.lower()
    for e in expected:
        if not e:
            continue
        text = e["text"] if isinstance(e, dict) else str(e)
        if text.lower() in answer_lower:
            return True
    return False


# ── Load eval data ────────────────────────────────────────────────────────────
data_path = Path("data/adc_gnn/new_eval_200_merged_v2.json")
all_items = [json.loads(l) for l in data_path.open() if l.strip()]
items = all_items if args.category == "all" else [
    it for it in all_items if it["id"][:2] == args.category
]
print(f"Loaded {len(items)} questions"
      + (f" (category={args.category})" if args.category != "all" else ""))

# ── Load cache ────────────────────────────────────────────────────────────────
cache: dict[str, dict] = {}
if args.resume and _cache_path.exists():
    for line in _cache_path.open(encoding="utf-8"):
        if line.strip():
            row = json.loads(line)
            cache[row["id"]] = row
    print(f"  Resumed: {len(cache)} questions already cached, "
          f"{len(items) - len(cache)} remaining")

items_todo = [it for it in items if it["id"] not in cache]
items_done = [cache[it["id"]] for it in items if it["id"] in cache]

# ── Load v4 components ────────────────────────────────────────────────────────
print("\nLoading v4 components...")
from v4.ontology import ENTITIES, RELATIONS
from v4.complexity import ComplexityAnalyzer

analyzer = ComplexityAnalyzer(ENTITIES, RELATIONS, threshold=args.threshold)
print(f"  Entities: {len(ENTITIES)}  Relations: {len(RELATIONS)}")
print(f"  Threshold: {args.threshold}")
print(f"  Traversal hypothesis: \"{analyzer._traversal_hypothesis}\"")
print(f"  Lookup    hypothesis: \"{analyzer._lookup_hypothesis}\"")

# Warm up models
print("  Warming up models (one-time)...")
analyzer._get_spacy()
analyzer._get_sbert()
analyzer._build_indexes()
analyzer._get_nli()
print("  Models ready.\n")

if not args.routing_only:
    from v4.pipeline import ask as pipeline_ask
    print("  Pipeline loaded.\n")

# ── Parallel locks ────────────────────────────────────────────────────────────
# GNN model runs under torch.no_grad() with no mutable globals during inference
# — concurrent forward passes are safe. No lock needed.
_print_lock = threading.Lock()
_cache_lock = threading.Lock()

# Track total questions across all threads for progress display
_total_q   = len(items)
_done_count = threading.local()
_done_counter = [len(items_done)]   # mutable list so threads can increment

# ── Per-question worker ───────────────────────────────────────────────────────
def evaluate_one(seq_idx: int, item: dict) -> dict:
    """Run classification + pipeline for one question. Thread-safe."""
    cat      = item["id"][:2]
    question = item["question"]
    expected = item.get("answers", [])
    r_gt     = routing_gt(item)

    # --- Signal A/B/C classification (NLI + spaCy + SBERT) ---
    # ComplexityAnalyzer is safe to call concurrently: models are read-only.
    complexity_result = analyzer.analyze(question)
    r_pred = 1 if complexity_result.is_complex else 0

    hit        = None
    answer_text = ""
    latency_ms  = 0.0
    qtype      = "—"
    backend    = "—"
    n_evidence = 0
    entity_guids: list[str] = []

    if not args.routing_only:
        try:
            t0 = time.perf_counter()
            # Serialise GNN calls: the ReaRev model is a global singleton.
            # PyTorch releases GIL for tensor ops so other threads can run
            # their own classification / Memgraph queries while GNN is busy.
            result = pipeline_ask(question, use_synth=not args.no_synth)
            latency_ms   = (time.perf_counter() - t0) * 1000
            answer_text  = result.answer
            qtype        = result.question_type
            backend      = result.backend
            n_evidence   = len(result.raw_results)
            entity_guids = result.entity_guids
            hit = hit_at_1(answer_text, expected)
        except Exception as e:
            answer_text = f"ERROR: {e}"
            hit = False

    # --- Build result row ---
    gt_label   = "complex" if r_gt   == 1 else "simple"
    pred_label = "complex" if r_pred == 1 else "simple"
    route_mark = "OK" if r_pred == r_gt else "XX"
    hit_mark   = ("HIT" if hit else "MISS") if hit is not None else "--"

    row = {
        "id": item["id"],
        "question": question,
        "routing_gt": r_gt,
        "routing_pred": r_pred,
        "routing_correct": r_pred == r_gt,
        "complexity_score": round(complexity_result.complexity_score, 4),
        "syn_score": round(complexity_result.features.syntactic_score, 4),
        "ont_score": round(complexity_result.features.ontology_score, 4),
        "nli_score": round(complexity_result.features.nli_score, 4),
        "question_type": qtype,
        "backend": backend,
        "entity_guids": entity_guids,
        "n_evidence": n_evidence,
        "expected_answers": expected,
        "answer": answer_text,
        "hit_at_1": hit,
        "latency_ms": round(latency_ms, 1),
    }

    # --- Write to cache immediately (thread-safe) ---
    with _cache_lock:
        _done_counter[0] += 1
        progress = _done_counter[0]
        with _cache_path.open("a", encoding="utf-8") as cf:
            cf.write(json.dumps(row) + "\n")

    # --- Print (serialised so lines don't interleave) ---
    with _print_lock:
        print(f"\n[{progress:>3}/{_total_q}] {item['id']}  {question}")
        print(f"  Classification : score={complexity_result.complexity_score:.3f}"
              f"  (syn={complexity_result.features.syntactic_score:.3f}"
              f"  ont={complexity_result.features.ontology_score:.3f}"
              f"  nli={complexity_result.features.nli_score:.3f})"
              f"  => {pred_label}  (GT: {gt_label})  {route_mark}")
        if not args.routing_only:
            print(f"  Routing        : type={qtype}  backend={backend}  "
                  f"guids={entity_guids[:3]}{'...' if len(entity_guids) > 3 else ''}"
                  f"  evidence={n_evidence}")
            print(f"  Answer         : {answer_text[:120]}")
            print(f"  Hit@1          : {hit_mark}  ({latency_ms:.0f}ms)")

    return row


# ── Evaluation loop (serial or parallel) ─────────────────────────────────────
t_start = time.perf_counter()

per_question_results: list[dict] = list(items_done)   # seed with cached results

if not items_todo:
    print("All questions already in cache. Use --clear-cache to re-run.")
elif args.workers <= 1:
    # Serial — simple, predictable output order
    for seq_idx, item in enumerate(items_todo, 1):
        row = evaluate_one(seq_idx, item)
        per_question_results.append(row)
else:
    # Parallel
    print(f"Running {len(items_todo)} questions with {args.workers} workers...\n")
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(evaluate_one, i, item): item
            for i, item in enumerate(items_todo, 1)
        }
        for fut in as_completed(futures):
            try:
                per_question_results.append(fut.result())
            except Exception as exc:
                item = futures[fut]
                with _print_lock:
                    print(f"  FATAL ERROR on {item['id']}: {exc}")

total_time = time.perf_counter() - t_start

# ── Aggregate stats from all results (cached + new) ──────────────────────────
routing_stats: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0])
answer_stats:  dict[str, list[int]] = defaultdict(lambda: [0, 0])

for row in per_question_results:
    cat    = row["id"][:2]
    r_gt   = row["routing_gt"]
    r_pred = row["routing_pred"]
    hit    = row.get("hit_at_1")

    if   r_gt == 1 and r_pred == 1: routing_stats[cat][0] += 1  # TP
    elif r_gt == 0 and r_pred == 1: routing_stats[cat][1] += 1  # FP
    elif r_gt == 0 and r_pred == 0: routing_stats[cat][2] += 1  # TN
    else:                           routing_stats[cat][3] += 1  # FN

    if not args.routing_only and hit is not None:
        if hit: answer_stats[cat][0] += 1
        else:   answer_stats[cat][1] += 1

cats_to_show = ["sh", "mh", "se", "an", "cc"] if args.category == "all" else [args.category]

# ── Routing report ────────────────────────────────────────────────────────────
print("\n" + "=" * 76)
print("ROUTING ACCURACY (NLI Complexity Classifier)")
print("=" * 76)
print(f"{'Category':<16} {'GT':<8} {'N':>4}  {'TP':>4} {'FP':>4} {'TN':>4} {'FN':>4}  "
      f"{'Prec':>6} {'Rec':>6} {'F1':>6}  {'Acc':>6}")
print("-" * 76)

total_tp = total_fp = total_tn = total_fn = 0

for cat in cats_to_show:
    tp, fp, tn, fn = routing_stats[cat]
    total_tp += tp; total_fp += fp; total_tn += tn; total_fn += fn
    n = tp + fp + tn + fn
    if n == 0:
        continue
    gt_label = "complex" if _CATEGORY_FALLBACK.get(cat, 0) == 1 else "simple "
    prec = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    rec  = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    f1   = 2*prec*rec / (prec+rec) if (prec+rec) > 0 else float("nan")
    acc  = (tp + tn) / n
    print(f"{CATEGORY_NAME[cat]:<16} {gt_label:<8} {n:>4}  "
          f"{tp:>4} {fp:>4} {tn:>4} {fn:>4}  "
          f"{prec:>6.3f} {rec:>6.3f} {f1:>6.3f}  {acc:>6.1%}")

print("-" * 76)
n_total = total_tp + total_fp + total_tn + total_fn
overall_routing_acc = (total_tp + total_tn) / n_total if n_total else 0.0
print(f"\nOverall routing accuracy : {overall_routing_acc:.1%}  "
      f"({total_tp+total_tn}/{n_total} correct)")

print("\nPer-category routing accuracy:")
for cat in cats_to_show:
    tp, fp, tn, fn = routing_stats[cat]
    n = tp + fp + tn + fn
    if n == 0:
        continue
    acc = (tp + tn) / n
    bar = "#" * int(acc * 20)
    print(f"  {CATEGORY_NAME[cat]}  [{bar:<20}] {acc:.0%}  ({tp+tn}/{n})")

# ── Answer quality report ─────────────────────────────────────────────────────
if not args.routing_only:
    print("\n" + "=" * 76)
    print("ANSWER QUALITY (Hit@1 — answer contains expected string)")
    print("=" * 76)
    print(f"{'Category':<16} {'Hit':>5} {'Miss':>5} {'Total':>6}  {'Hit@1':>7}")
    print("-" * 46)

    total_hit = total_miss = 0
    for cat in cats_to_show:
        hit, miss = answer_stats[cat]
        total_hit += hit; total_miss += miss
        n = hit + miss
        if n == 0:
            continue
        rate = hit / n
        bar = "#" * int(rate * 20)
        print(f"  {CATEGORY_NAME[cat]} {hit:>5} {miss:>5} {n:>6}  "
              f"[{bar:<20}] {rate:.1%}")

    print("-" * 46)
    n_ans = total_hit + total_miss
    overall_hit = total_hit / n_ans if n_ans else 0.0
    print(f"\nOverall Hit@1 : {overall_hit:.1%}  ({total_hit}/{n_ans})")

# ── Timing ────────────────────────────────────────────────────────────────────
print(f"\nTotal evaluation time : {total_time:.1f}s  "
      f"({total_time/len(items)*1000:.0f}ms/question)")

# ── Save results ──────────────────────────────────────────────────────────────
if args.save:
    out_path = _out_dir / "results.json"
    overall_hit_save = round(overall_hit, 4) if not args.routing_only else None
    summary = {
        "threshold": args.threshold,
        "n_questions": len(items),
        "category_filter": args.category,
        "routing_accuracy": round(overall_routing_acc, 4),
        "hit_at_1": overall_hit_save,
        "routing_stats": {
            cat: {
                "tp": routing_stats[cat][0], "fp": routing_stats[cat][1],
                "tn": routing_stats[cat][2], "fn": routing_stats[cat][3],
            }
            for cat in cats_to_show
        },
        "per_question": per_question_results,
    }
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nResults saved to {out_path}")
