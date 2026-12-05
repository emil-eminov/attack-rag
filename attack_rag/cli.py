"""Command line:  python -m attack_rag build | ask | eval"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

from .corpus import ATTACK_URL, ATTACK_VERSION, chunk, download, load
from .evaluate import evaluate, sample, to_markdown
from .generate import AnthropicLLM, Answerer
from .retrieve import BM25, Dense, Hybrid

DEFAULT_DATA = Path("data") / f"enterprise-attack-{ATTACK_VERSION}.json"


def _corpus(args):
    path = download(args.data) if not Path(args.data).exists() else Path(args.data)
    techniques, procedures = load(path)
    return techniques, procedures, chunk(techniques)


def make_retriever(kind: str, chunks, cache_dir: str = "data"):
    if kind == "bm25":
        return BM25(chunks)
    if kind == "dense":
        return Dense(chunks, cache_dir=cache_dir)
    if kind == "hybrid":
        return Hybrid([BM25(chunks), Dense(chunks, cache_dir=cache_dir)])
    raise ValueError(kind)


def cmd_build(args) -> int:
    path = download(args.data)
    techniques, procedures = load(path)
    print(f"ATT&CK {ATTACK_VERSION}: {len(techniques)} techniques, {len(chunk(techniques))} chunks, "
          f"{len(procedures):,} procedure examples (held out for eval). Saved to {path}")
    return 0


def cmd_ask(args) -> int:
    techniques, _, chunks = _corpus(args)
    llm = None
    if not args.no_llm and os.environ.get("ANTHROPIC_API_KEY"):
        llm = AnthropicLLM()
    answer = Answerer(make_retriever(args.retriever, chunks), techniques, llm, k=args.k).ask(args.question)

    print(answer.text, "\n")
    print("Retrieved:")
    names = {t.tid: t for t in techniques}
    for h in answer.hits:
        print(f"  {h.tid:<10} {names[h.tid].name}  {names[h.tid].url}")
    if answer.unsupported:
        print(f"\nWARNING: cited IDs not in the retrieved context: {', '.join(answer.unsupported)}")
        return 2
    if not answer.cited:
        print("\nWARNING: answer cites no technique IDs")
        return 2
    return 0


def cmd_eval(args) -> int:
    _, procedures, chunks = _corpus(args)
    queries = sample(procedures, args.n, args.seed)
    results = []
    for kind in args.retrievers:
        t0 = time.time()
        retriever = make_retriever(kind, chunks)
        results.append(evaluate(retriever, queries))
        print(f"{kind}: done in {time.time() - t0:.1f} s", file=sys.stderr)
    print(to_markdown(results))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="attack_rag", description="RAG over MITRE ATT&CK for alert triage.")
    p.add_argument("--data", default=str(DEFAULT_DATA), help=f"STIX bundle path (downloaded from {ATTACK_URL})")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("build", help="download ATT&CK and report corpus size").set_defaults(func=cmd_build)

    a = sub.add_parser("ask", help="answer a question or triage an alert description")
    a.add_argument("question")
    a.add_argument("--retriever", choices=["bm25", "dense", "hybrid"], default="bm25")
    a.add_argument("-k", type=int, default=5, help="techniques passed to the model")
    a.add_argument("--no-llm", action="store_true", help="extractive answer even if an API key is set")
    a.set_defaults(func=cmd_ask)

    e = sub.add_parser("eval", help="measure retrieval on held-out procedure examples")
    e.add_argument("--retrievers", nargs="+", choices=["bm25", "dense", "hybrid"], default=["bm25"])
    e.add_argument("-n", type=int, default=1000)
    e.add_argument("--seed", type=int, default=0)
    e.set_defaults(func=cmd_eval)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
