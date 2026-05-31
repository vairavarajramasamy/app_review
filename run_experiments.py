from __future__ import annotations

import argparse
from pathlib import Path

from dotenv import load_dotenv

from src.semantic_search_app_review.config import ExperimentConfig
from src.semantic_search_app_review.experiment import run_all_experiments


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run semantic search experiments on Hugging Face app_review dataset."
    )
    parser.add_argument("--dataset", default="app_review", help="Hugging Face dataset name")
    parser.add_argument("--split", default="train", help="Dataset split")
    parser.add_argument("--max-docs", type=int, default=5000)
    parser.add_argument("--num-queries", type=int, default=200)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--candidate-k", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--oss-model",
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="Open-source bi-encoder model",
    )
    parser.add_argument(
        "--openai-model",
        default="text-embedding-3-small",
        help="OpenAI embedding model",
    )
    parser.add_argument(
        "--cross-model",
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        help="Cross-encoder model for reranking",
    )
    parser.add_argument("--output-dir", default="results")
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()

    config = ExperimentConfig(
        dataset_name=args.dataset,
        split=args.split,
        max_docs=args.max_docs,
        num_queries=args.num_queries,
        top_k=args.top_k,
        candidate_k=args.candidate_k,
        seed=args.seed,
        oss_encoder_model=args.oss_model,
        openai_embedding_model=args.openai_model,
        cross_encoder_model=args.cross_model,
        output_dir=Path(args.output_dir),
    )

    result_df = run_all_experiments(config)
    print("\nSemantic search accuracy comparison completed.\n")
    print(result_df.to_markdown(index=False))


if __name__ == "__main__":
    main()
