# Agentic Research Assistant

Streamlit app that answers research questions over papers in `local_papers/` using an agentic RAG pipeline with Gemini. See `README.md` for user-facing setup.

## Commands

Always use the project venv (`.venv`, Python 3.12; the code needs Python 3.10+).

```bash
.venv/bin/python -m pytest -q          # 33 offline tests, no API key or network needed
.venv/bin/ruff check .                 # lint (config in pyproject.toml)
.venv/bin/python run_ingest.py         # index local_papers/ into Chroma (no API key needed)
.venv/bin/streamlit run app.py         # app; needs GEMINI_API_KEY in .env
.venv/bin/python run_eval.py           # RAGAS eval judged by Gemini; needs GEMINI_API_KEY
.venv/bin/python -m src.mcp_server     # MCP server exposing read_local_paper
.venv/bin/python -m training.dpo_train --max-steps 2 --cpu   # DPO smoke run (full run: drop flags, ~75 s on M-series)
```

## Pipeline (`src/orchestrator.py`)

`app.py` runs `SecurityGateway.check_prompt_injection` (regex, then Gemini classifier, fails closed) and `scrub_pii`. It then calls `ResearchOrchestrator.run`:

1. `ResearchPlanner.create_plan` returns a `ResearchPlan` (`src/schemas.py`). The first `max_queries_per_question` search queries are used.
2. `fetch_arxiv_papers` searches arXiv (`src/sources.py` `ArxivSource`) for the first `arxiv_queries_per_question` queries. `RetrievalPipeline.index_papers` then indexes new abstracts with id `arxiv:<id>:chunk:0` and skips any already indexed. Disabled when `arxiv_enabled` is false.
3. `RetrievalPipeline.hybrid_search` runs for each query: Chroma dense and BM25 search, fused with RRF.
4. `rerank_with_cross_encoder` keeps the top `rerank_top_k` results with source diversity.
5. Gemini synthesizes a `FinalAnswer`. Evidence is formatted by `src/prompts.py` `format_evidence` and wrapped by `SecurityGateway.wrap_untrusted_evidence`.
6. `build_reference_list` builds citations (year and URL for arXiv). If `evidence_sufficient` is false, a caveat is appended.

Every return path of `run` must include the keys `answer`, `claims`, `limitations`, `confidence`, `sources` and `research_plan`, because `app.py` reads all of them.

## Gotchas

- `SecurityGateway` methods return `SecurityDecision` objects, not bools. Check `.allowed`.
- `local_papers/` is indexed once, when `ResearchOrchestrator` is constructed (Streamlit caches it). New papers need an app restart or `run_ingest.py`. Empty or oversized files are skipped with a warning.
- Make Gemini calls with `src/llm.py`: build the client with `make_gemini_client` and call `generate_content(client, model=...)`, not `client.models.generate_content`. That gives retries on 5xx and fallback to `GEMINI_FALLBACK_MODELS` on 5xx or 429. A 404 (retired model name) is not masked.
- Settings come from `config/settings.py`, overridable via `.env`. The Chroma DB lives in `data/chroma/`, which is gitignored.
- Requirements are pinned deliberately. `mcp` 2.x removed `FastMCP`, and `ragas` 0.4.3 breaks with `langchain-community>=0.4`.
- First run downloads models: bge-large embeddings (~1.3 GB), the cross-encoder, and spaCy `en_core_web_lg` (~400 MB, used by Presidio).
- `max_search_results_per_source` means arXiv papers per query. The number of queries is `max_queries_per_question`.
- `ArxivSource` enforces arXiv's limit of one request per 3 s. Don't remove it; arXiv blocks clients that ignore it. Network failures return `[]`, and the pipeline continues on the existing index.
- Tests build `SecurityGateway` with `object.__new__` so they don't need an API key or Presidio. Keep new unit tests offline too; the arXiv tests parse fixed XML.
- DPO (`training/dpo_train.py`): prompts must stay in the inference format (`format_evidence` plus `wrap_untrusted_evidence`, system prompt `SystemPrompts.SUMMARIZER`). Pairs live in `training/preference_pairs.jsonl` with keys `question`, `evidence`, `chosen`, `rejected` and `category`. Heavy ML imports stay inside `main()` so `tests/test_dpo_data.py` runs without torch. Output goes to `dpo_aligned_model*/`, which is gitignored. The app doesn't load this model; it uses Gemini.
- Not wired in yet: `EvidenceEvaluator.evaluate_claim` and `SystemPrompts.CRITIC`.

## Subagents (`.claude/agents/`)

`security-auditor`, `research-validator`, `performance-analyzer` and `documentation-reviewer`.
