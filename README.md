# Semantic Search Comparison on app_review Dataset

This project benchmarks semantic search on the Hugging Face `app_review` dataset across 4 setups:

1. Open-source encoder without cross-encoder
2. Open-source encoder with cross-encoder reranking
3. OpenAI embeddings without cross-encoder
4. OpenAI embeddings with cross-encoder reranking

It then reports accuracy differences using:

- Recall@K
- Precision@K
- MRR@K
- NDCG@K

## Project Structure

- `run_experiments.py`: CLI entrypoint to run all experiments
- `src/semantic_search_app_review/data.py`: dataset loading + query/relevance construction
- `src/semantic_search_app_review/retrieval.py`: embedding retriever + cross-encoder reranker
- `src/semantic_search_app_review/evaluation.py`: metrics
- `src/semantic_search_app_review/experiment.py`: orchestrates 4 experiment variants
- `results/`: output folder for comparison tables

## Setup

```bash
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
```

For OpenAI experiments, set API key:

```bash
copy .env.example .env
# then edit .env and set OPENAI_API_KEY
```

## Run

```bash
python run_experiments.py --dataset app_review --split train --max-docs 5000 --num-queries 200 --top-k 10 --candidate-k 100
```

If `app_review` is unavailable in your environment, code automatically tries `app_reviews`.

## Output

After run:

- `results/experiment_results.csv`
- `results/experiment_results.md`

The markdown file gives a side-by-side accuracy comparison for all 4 model types.

## Notes

- If `OPENAI_API_KEY` is missing, OpenAI rows are included with empty metric values.
- Cross-encoder reranking uses `cross-encoder/ms-marco-MiniLM-L-6-v2` by default.
- Open-source bi-encoder uses `sentence-transformers/all-MiniLM-L6-v2` by default.
