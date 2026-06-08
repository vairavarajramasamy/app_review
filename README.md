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

## SSA FAQ RAG (OpenAI)

This repository now also includes a Retrieval-Augmented Generation (RAG) program
that uses U.S. SSA FAQ pages as the knowledge source:

- FAQ index: `https://www.ssa.gov/faqs/en/questions/`
- Script: `run_ssa_rag.py`

### What it does

- Scrapes SSA FAQ question pages and caches them locally.
- Builds OpenAI embeddings for each FAQ question/answer pair.
- Retrieves the most relevant FAQ entries for a user query.
- Generates an answer using OpenAI chat completion from retrieved context.
- Displays:
	- Answer text
	- Source URLs where answers were picked
	- Matching percentage for each source
	- `No Content` when no match is above threshold

### Run

```bash
python run_ssa_rag.py
```

Or single query mode:

```bash
python run_ssa_rag.py "What is full retirement age?"
```

Optional flags:

```bash
python run_ssa_rag.py --rebuild-cache
python run_ssa_rag.py --rebuild-embeddings
```

## Visual Question Answering (OpenAI Vision)

This project also includes a program that answers image-based questions using a
pretrained OpenAI vision model (no local training needed).

- Script: `run_visual_qa.py`

### Expected outcomes supported

- Load an image and answer questions such as:
	- How many bikes are visible?
	- How many people are in the auditorium?
	- Describe the environment.
	- Is there visible smoke?

### Run

Default question set:

```bash
python run_visual_qa.py --image "path/to/your/image.jpg"
```

Custom question(s):

```bash
python run_visual_qa.py --image "path/to/your/image.jpg" --question "How many bikes are visible?"
python run_visual_qa.py --image "path/to/your/image.jpg" --question "Describe the environment." --question "Is there visible smoke?"
```

Custom model:

```bash
python run_visual_qa.py --image "path/to/your/image.jpg" --model "gpt-4o-mini"
```

### Output format

The script prints each question with:

- Answer
- Confidence (`high`, `medium`, or `low`)
