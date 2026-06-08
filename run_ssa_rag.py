"""
SSA FAQ RAG — entry point.

Usage
-----
Interactive mode (default):
    python run_ssa_rag.py

Single query via command line:
    python run_ssa_rag.py "What is full retirement age?"

Rebuild scrape cache (force re-scrape even if cache exists):
    python run_ssa_rag.py --rebuild-cache

Rebuild embeddings cache (force re-embed even if cache exists):
    python run_ssa_rag.py --rebuild-embeddings

Environment
-----------
Set OPENAI_API_KEY in a .env file or as an environment variable before running.
"""

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

from ssa_faq_rag.scraper import CACHE_FILE, build_faq_corpus
from ssa_faq_rag.rag import EMBEDDINGS_CACHE, SSAFaqRAG

# ---------------------------------------------------------------------------
load_dotenv()
# ---------------------------------------------------------------------------


def _print_result(result: dict) -> None:
    """Pretty-print a query result."""
    print()
    print("=" * 70)

    if result["status"] == "no_content":
        print("  Result  : No Content")
        print("=" * 70)
        return

    print("  ANSWER")
    print("=" * 70)
    print(result["answer"])
    print()
    print("-" * 70)
    print("  SOURCES")
    print("-" * 70)

    for src in result["sources"]:
        print(
            f"  [{src['rank']}] Match: {src['match_percentage']}%\n"
            f"       Question : {src['question']}\n"
            f"       URL      : {src['url']}\n"
        )

    print("=" * 70)


def run_interactive(rag: SSAFaqRAG) -> None:
    """Run the interactive question-answering loop."""
    print("\nSSA FAQ RAG is ready.  Type your question and press Enter.")
    print("Type 'quit' or 'exit' to stop.\n")

    while True:
        try:
            query = input("Your question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if not query:
            continue

        if query.lower() in {"quit", "exit", "q"}:
            print("Goodbye.")
            break

        print("\nSearching ...")
        result = rag.query(query)
        _print_result(result)
        print()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Query SSA FAQ pages using RAG + OpenAI.",
    )
    parser.add_argument(
        "question",
        nargs="?",
        help="Optional: ask a single question directly from the CLI.",
    )
    parser.add_argument(
        "--rebuild-cache",
        action="store_true",
        help="Delete the local scrape cache and re-scrape the SSA website.",
    )
    parser.add_argument(
        "--rebuild-embeddings",
        action="store_true",
        help="Delete the local embeddings cache and re-create all embeddings.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        metavar="K",
        help="Number of top FAQ entries to include as context (default: 3).",
    )
    args = parser.parse_args()

    # Handle cache rebuilds
    if args.rebuild_cache:
        if CACHE_FILE.exists():
            CACHE_FILE.unlink()
            print(f"Deleted scrape cache '{CACHE_FILE}'.")
        # If scrape cache is gone, embeddings are stale too
        if EMBEDDINGS_CACHE.exists():
            EMBEDDINGS_CACHE.unlink()
            print(f"Deleted embeddings cache '{EMBEDDINGS_CACHE}'.")

    if args.rebuild_embeddings:
        if EMBEDDINGS_CACHE.exists():
            EMBEDDINGS_CACHE.unlink()
            print(f"Deleted embeddings cache '{EMBEDDINGS_CACHE}'.")

    # -----------------------------------------------------------------------
    print("\n=== SSA FAQ RAG System ===\n")

    # Step 1 — load / scrape the corpus
    corpus = build_faq_corpus()
    if not corpus:
        print("ERROR: FAQ corpus is empty. Cannot continue.", file=sys.stderr)
        sys.exit(1)

    # Step 2 — build (or load) embeddings
    rag = SSAFaqRAG(corpus)
    rag.build_embeddings()

    # Step 3 — answer
    if args.question:
        # Single-shot mode
        print(f"\nSearching for: {args.question}\n")
        result = rag.query(args.question, top_k=args.top_k)
        _print_result(result)
    else:
        # Interactive loop
        run_interactive(rag)


if __name__ == "__main__":
    main()
