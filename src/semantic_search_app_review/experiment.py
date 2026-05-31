from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from .config import ExperimentConfig
from .data import build_queries, load_app_reviews
from .evaluation import evaluate_run
from .retrieval import OSSBiEncoder, OpenAIEmbeddingEncoder, run_retrieval


def run_all_experiments(config: ExperimentConfig) -> pd.DataFrame:
    docs = load_app_reviews(
        dataset_name=config.dataset_name,
        split=config.split,
        max_docs=config.max_docs,
    )
    queries = build_queries(docs=docs, num_queries=config.num_queries, seed=config.seed)
    relevance_map = {q.query_id: q.relevant_doc_ids for q in queries}

    rows: list[dict[str, object]] = []

    oss_encoder = OSSBiEncoder(config.oss_encoder_model)
    oss_no_cross = run_retrieval(
        docs=docs,
        queries=queries,
        encoder=oss_encoder,
        top_k=config.top_k,
        candidate_k=config.candidate_k,
        cross_encoder_model=None,
    )
    m1 = evaluate_run(oss_no_cross, relevance_map, config.top_k)
    rows.append({"model_type": "opensource_encoder_no_cross", **asdict(m1)})

    oss_with_cross = run_retrieval(
        docs=docs,
        queries=queries,
        encoder=oss_encoder,
        top_k=config.top_k,
        candidate_k=config.candidate_k,
        cross_encoder_model=config.cross_encoder_model,
    )
    m2 = evaluate_run(oss_with_cross, relevance_map, config.top_k)
    rows.append({"model_type": "opensource_encoder_with_cross", **asdict(m2)})

    if os.getenv("OPENAI_API_KEY"):
        openai_encoder = OpenAIEmbeddingEncoder(config.openai_embedding_model)

        openai_no_cross = run_retrieval(
            docs=docs,
            queries=queries,
            encoder=openai_encoder,
            top_k=config.top_k,
            candidate_k=config.candidate_k,
            cross_encoder_model=None,
        )
        m3 = evaluate_run(openai_no_cross, relevance_map, config.top_k)
        rows.append({"model_type": "openai_no_cross", **asdict(m3)})

        openai_with_cross = run_retrieval(
            docs=docs,
            queries=queries,
            encoder=openai_encoder,
            top_k=config.top_k,
            candidate_k=config.candidate_k,
            cross_encoder_model=config.cross_encoder_model,
        )
        m4 = evaluate_run(openai_with_cross, relevance_map, config.top_k)
        rows.append({"model_type": "openai_with_cross", **asdict(m4)})
    else:
        rows.append(
            {
                "model_type": "openai_no_cross",
                "recall_at_k": None,
                "precision_at_k": None,
                "mrr_at_k": None,
                "ndcg_at_k": None,
            }
        )
        rows.append(
            {
                "model_type": "openai_with_cross",
                "recall_at_k": None,
                "precision_at_k": None,
                "mrr_at_k": None,
                "ndcg_at_k": None,
            }
        )

    result_df = pd.DataFrame(rows)
    _write_outputs(result_df, config.output_dir)
    return result_df


def _write_outputs(df: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "experiment_results.csv"
    md_path = output_dir / "experiment_results.md"

    df.to_csv(csv_path, index=False)

    with md_path.open("w", encoding="utf-8") as f:
        f.write("# Semantic Search Accuracy Comparison\n\n")
        f.write(df.to_markdown(index=False))
        f.write("\n")
