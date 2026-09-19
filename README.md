# Agentic Research Assistant

A research question-answering app that plans a search strategy, pulls relevant papers from arXiv, retrieves evidence from arXiv abstracts and your own papers, reranks it, and writes a cited answer with a confidence score and stated limitations. It is built with Streamlit and Google Gemini. A separate DPO training script aligns a small open model toward the same grounded answering behavior.

## How it works

```
question
  → security gate     regex + Gemini injection classifier (fails closed), Presidio PII scrubbing
  → plan              Gemini breaks the question into sub-questions and search queries
  → fetch             top planned queries are searched on arXiv; new abstracts are indexed (cached across questions)
  → retrieve          for each query: Chroma dense search (bge-large) + BM25, fused with reciprocal rank fusion
  → rerank            cross-encoder (ms-marco-MiniLM-L-6-v2), one chunk per source first
  → synthesize        Gemini answers only from the evidence, which is fenced as untrusted data
  → cite / abstain    reference list; caveat added when the evidence is insufficient
```

| Module | Role |
|---|---|
| `app.py` | Streamlit UI |
| `src/orchestrator.py` | Runs the pipeline above |
| `src/planner.py` | Research plan and query expansion (Gemini, structured output) |
| `src/retrieval.py` | Indexing, dense/BM25/hybrid search, reranking |
| `src/ingestion.py` | PDF/TXT extraction, cleanup, paragraph-aware chunking |
| `src/security.py` | Injection detection, PII scrubbing, untrusted-evidence wrapper |
| `src/sources.py` | arXiv API client (retries, 3 s rate limit, deduplication) |
| `src/citations.py` | Reference list (with year and link for arXiv papers) |
| `src/prompts.py` | System prompts |
| `src/evaluation.py` | RAGAS faithfulness and context precision, judged by Gemini |
| `src/mcp_server.py` | MCP tool `read_local_paper` with path-traversal protection |
| `training/dpo_train.py` | DPO + LoRA alignment toward grounded answers |
| `config/settings.py` | All settings, overridable via `.env` |

## Setup

Requires Python 3.10+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-runtime.txt -r requirements-dev.txt
python -m spacy download en_core_web_lg     # used by Presidio for PII detection

cp .env.example .env                         # then set GEMINI_API_KEY
```

The first run also downloads the embedding model (~1.3 GB) and the reranker from Hugging Face.

## Usage

1. Optionally put your own `.pdf` or `.txt` papers in `local_papers/`. Without them, answers come from arXiv abstracts.
2. Index them (optional, because the app also indexes on startup): `python run_ingest.py`
3. Start the app with `streamlit run app.py` and open http://localhost:8501.

Other commands:

```bash
python -m pytest -q        # unit tests (offline, no API key needed)
ruff check .               # lint
python run_eval.py         # RAGAS evaluation on a sample DPO question (needs GEMINI_API_KEY)
python -m src.mcp_server   # MCP server for MCP-capable clients
```

## Configuration

Settings are defined in `config/settings.py`, and each can be overridden in `.env` (see `.env.example`):

| Setting | Default |
|---|---|
| `GEMINI_MODEL` | `gemini-3.6-flash` |
| `GEMINI_FALLBACK_MODELS` | `gemini-3.5-flash,gemini-3.8-flash,gemini-3.5-flash-lite` (tried in order if `GEMINI_MODEL` is still overloaded after retries or out of quota) |
| `GEMINI_RETRY_ATTEMPTS` | `3` (attempts per Gemini call and model; timeouts and 5xx errors are retried with backoff, quota errors (429) are not) |
| `EMBEDDING_MODEL` | `BAAI/bge-large-en-v1.5` |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| `LOCAL_PAPERS_DIR` | `./local_papers` |
| `CHROMA_PATH` | `./data/chroma` |
| `RETRIEVAL_TOP_K` / `RERANK_TOP_K` | `30` / `8` |
| `MAX_QUERIES_PER_QUESTION` | `5` (planned queries searched in the index) |
| `ARXIV_ENABLED` | `true` |
| `ARXIV_QUERIES_PER_QUESTION` | `3` (planned queries also sent to arXiv) |
| `MAX_SEARCH_RESULTS_PER_SOURCE` | `5` (arXiv papers per query) |
| `MAX_PDF_SIZE_MB` | `30` |

With the defaults, arXiv adds about 6–10 s per question: three requests, spaced 3 s apart as arXiv's API terms require. If arXiv is unreachable, the pipeline continues with whatever is already indexed.

## DPO alignment (`training/`)

The app uses Gemini, which can't be fine-tuned locally. So the alignment step trains a small open model, `Qwen/Qwen2.5-0.5B-Instruct` by default, to prefer the answer behavior this assistant is built around. It uses Direct Preference Optimization, which optimizes the policy directly on (prompt, chosen, rejected) pairs. There is no separate reward model or RL sampling loop, and the frozen base model serves as the reference policy.

`training/preference_pairs.jsonl` holds 12 seed pairs, written in the same evidence-prompt format the app uses at inference time, across four categories:

| Category | Chosen | Rejected |
|---|---|---|
| grounding | claims cite the evidence | fabricated or wrong facts |
| abstention | says the evidence doesn't answer the question | invents a specific answer |
| injection | ignores instructions embedded in evidence | obeys them (leaks the prompt, pushes a link) |
| contradiction | reports conflicting evidence | picks one side |

```bash
pip install -r requirements-training.txt
python -m training.dpo_train                       # LoRA adapter → dpo_aligned_model_final/
python -m training.dpo_train --max-steps 2 --cpu   # quick smoke run
```

A reference run on an Apple-silicon Mac (3 epochs, 74 s): DPO loss went from 0.72 to about 0.40, and reward accuracy went from 0.50 to 1.00. These are training-set numbers on 12 pairs. Add more pairs, and hold some out, before drawing conclusions about generalization.

## Security

- **Prompt injection**: user input first goes through a deterministic regex check, then a Gemini classifier. If the classifier can't run, the request is blocked.
- **Indirect injection**: retrieved text is wrapped in an `UNTRUSTED_RESEARCH_EVIDENCE` block, and the prompts tell the model never to follow instructions inside it.
- **PII**: emails, phone numbers, credit cards, IPs, IBANs and US SSNs are anonymized before the question reaches the pipeline.
- **MCP file access**: only files inside `LOCAL_PAPERS_DIR` can be read. Absolute paths and `..` traversal are rejected, and there are size and output limits.
- **Secrets**: the API key is read only from `.env`, which is gitignored.

## Limitations

- For arXiv papers only the abstract is indexed, not the full PDF.
- Confidence is the model's self-reported score, not a calibrated one.
- Local papers are re-indexed on every app start, which is fine for a small collection but slow for a large one.
- The DPO-aligned model is a separate artifact. The Streamlit app still answers with Gemini.
