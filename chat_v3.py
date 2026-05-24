"""
chat_v3.py — Interactive CLI for KG-GNN-RAG v3
================================================
Run once, ask as many questions as you like.

    python chat_v3.py
    python chat_v3.py --no-llm      # use scoring-gate classifier (no API calls)
    python chat_v3.py --verbose     # print phase-by-phase debug output

Commands:
    /quit  or  /exit   — exit
    /verbose           — toggle verbose phase output on/off
    /mode              — show current routing mode (llm / no-llm)
    /mode llm          — switch to LLM classifier
    /mode nollm        — switch to scoring-gate classifier (no API calls)
    /score <question>  — show decomposition score without running full pipeline
    /help              — show this help
"""
from __future__ import annotations

import argparse
import sys

# ── args ──────────────────────────────────────────────────────────────────────
from v3 import ask
parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--no-llm", action="store_true")
parser.add_argument("--verbose", action="store_true")
args, _ = parser.parse_known_args()

# ── startup ───────────────────────────────────────────────────────────────────
print("`Load`ing KG-GNN-RAG v3… (one-time model load, ~15s)")
from v3.pipeline import ask
from v3.phase1 import _decomp_score

print("\nReady. Type a question or /help\n")

# ── state ─────────────────────────────────────────────────────────────────────
_verbose: bool = args.verbose
_use_llm: bool = not args.no_llm

HELP = """
Commands:
  /quit   /exit          — exit the session
  /verbose               — toggle verbose phase output
  /mode                  — show current routing mode
  /mode llm              — switch to LLM classifier (default)
  /mode nollm            — switch to scoring-gate classifier (no API calls)
  /score <question>      — show keyword+ELECTRA decomposition score breakdown
  /help                  — show this message

Otherwise type any question and press Enter.
"""


def _show_score(question: str) -> None:
    score, boundaries = _decomp_score(question)
    route = "analytical → analytical_chain" if score >= 4 else "hop → gnn_retrieve (BFS)"
    print(f"  score={score}  electra_boundaries={boundaries}  → {route}")


def _print_result(result) -> None:
    print(f"\n  backend  : {result.backend}  ({result.question_type})")
    print(f"  used_llm : {result.phase1.used_llm}")
    if result.needs_decomposition and result.phase1.sub_questions:
        print(f"  sub-Qs   : {len(result.phase1.sub_questions)}")
    print(f"\n{result.answer}\n")


# ── main loop ─────────────────────────────────────────────────────────────────
while True:
    try:
        line = input("you> ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\nBye!")
        break

    if not line:
        continue

    low = line.lower()

    if low in ("/quit", "/exit"):
        print("Bye!")
        break

    elif low == "/help":
        print(HELP)

    elif low == "/verbose":
        _verbose = not _verbose
        print(f"Verbose mode {'ON' if _verbose else 'OFF'}")

    elif low == "/mode":
        print(f"  current mode: {'llm' if _use_llm else 'no-llm (scoring gate)'}")

    elif low == "/mode llm":
        _use_llm = True
        print("  switched to LLM classifier")

    elif low in ("/mode nollm", "/mode no-llm"):
        _use_llm = False
        print("  switched to scoring-gate classifier (no LLM calls)")

    elif low.startswith("/score"):
        q = line[6:].strip()
        if not q:
            print("Usage: /score <your question>")
        else:
            _show_score(q)

    else:
        try:
            result = ask(line, verbose=_verbose, use_llm=_use_llm)
            _print_result(result)
        except KeyboardInterrupt:
            print("\n[interrupted]")
        except Exception as e:
            print(f"Error: {e}")
