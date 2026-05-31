from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ExperimentConfig:
    dataset_name: str = "app_review"
    split: str = "train"
    max_docs: int = 5000
    num_queries: int = 200
    top_k: int = 10
    candidate_k: int = 100
    seed: int = 42
    oss_encoder_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    openai_embedding_model: str = "text-embedding-3-small"
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    output_dir: Path = Path("results")
