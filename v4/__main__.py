"""
v4/__main__.py
==============
Interactive CLI for the KG-RAG v4 pipeline.

Usage:
    python -m v4                    # interactive REPL
    python -m v4 --verbose          # verbose output
    python -m v4 --setup            # seed Memgraph then enter REPL
    python -m v4 --demo             # run built-in demo questions
    python -m v4 "your question"    # single-shot mode
"""
from __future__ import annotations

import argparse
import sys


DEMO_QUESTIONS = [
    # direct_lookup: single entity property
    "What is the ASIL level of the Adc module?",
    # hop: structural graph traversal
    "What design decisions are linked to the limit-check functionality?",
    # hop: function-call reference traversal
    "What does Adc_Init reference?",
    # analytical: multi-entity reasoning — routed via NLI classifier
    "What are the design decisions and rationale for DMA-based result handling, "
    "and do they provide sufficient safety mechanisms for ASIL-D compliance?",
]


def run_demo(verbose: bool = False) -> None:
    from .pipeline import ask
    print("\n=== V4 KG-RAG Demo --- ADC MCAL Driver (AURIX 3G) ===\n")
    for i, q in enumerate(DEMO_QUESTIONS, 1):
        print(f"[{i}] {q}")
        result = ask(q, verbose=verbose)
        print(f"    Type: {result.question_type}  Backend: {result.backend}  "
              f"Latency: {result.latency_ms:.0f}ms")
        print(f"    Answer: {result.answer}\n")


def run_repl(verbose: bool = False) -> None:
    from .pipeline import ask
    print("V4 KG-RAG --- ADC MCAL Driver (AURIX 3G)")
    print("NLI-based classifier — no LLM for routing, GNN-first retrieval.")
    print("Type a question and press Enter. Type 'exit' or Ctrl-C to quit.")
    print("Type 'verbose on/off' to toggle verbose mode.\n")
    while True:
        try:
            raw = input("Question> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nBye.")
            break
        if not raw:
            continue
        if raw.lower() in ("exit", "quit", "q"):
            print("Bye.")
            break
        if raw.lower() == "verbose on":
            verbose = True
            print("Verbose mode ON")
            continue
        if raw.lower() == "verbose off":
            verbose = False
            print("Verbose mode OFF")
            continue
        if raw.lower() == "help":
            print("Commands: exit | verbose on | verbose off | help")
            print("Or just type any question about the ADC MCAL driver KG.")
            continue

        result = ask(raw, verbose=verbose)
        if not verbose:
            print(f"\n[{result.question_type} / {result.backend}] "
                  f"{result.latency_ms:.0f}ms")
            print(f"Answer: {result.answer}\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m v4",
        description="KG-RAG v4 --- ADC MCAL Driver interactive pipeline",
    )
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Show Phase 1/2/retrieval details")
    parser.add_argument("--setup", action="store_true",
                        help="Seed Memgraph with airbag demo graph before starting REPL")
    parser.add_argument("--demo", action="store_true",
                        help="Run built-in demo questions and exit")
    parser.add_argument("question", nargs="?", default=None,
                        help="Single question to answer (non-interactive mode)")
    args = parser.parse_args()

    if args.setup:
        print("Seeding airbag demo graph ...")
        from .graph_setup import setup_graph
        setup_graph(verbose=True)

    if args.demo:
        run_demo(verbose=args.verbose)
        return

    if args.question:
        from .pipeline import ask
        result = ask(args.question, verbose=args.verbose)
        if not args.verbose:
            print(result.answer)
        sys.exit(0)

    run_repl(verbose=args.verbose)


if __name__ == "__main__":
    main()
