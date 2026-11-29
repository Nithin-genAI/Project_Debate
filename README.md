# RepoDebate AI

Lightweight two-agent + neutral-judge GitHub repository evaluator built with **Python**, **LangGraph**, **Tree-sitter**, **SQLite**, **ReportLab**, and **NVIDIA Nemotron 3.5 Lightning 30B A3B**.

## Pipeline

1. **Ingest (`src/ingestor.py`)** — Downloads GitHub zips via `curl` (`main` → `master` fallback), safely extracts, skips vendor/lock/binary files, caps size & file count.
2. **AST Parse (`src/parser.py`)** — Multi-language `tree-sitter` extractor (imports, classes, functions, calls, rough complexity, entrypoints) stored in SQLite (`src/db.py`).
3. **Summarize (`src/summarizer.py`)** — Batched top-K file summaries (`enable_thinking=False`) + repo rollup (`enable_thinking=True`), cached in SQLite to protect free-tier credits.
4. **Factual Debate (`src/graph.py`)** — LangGraph state machine with asymmetric round topics, live streaming terminal logs, deterministic `file:symbol` citation verification against SQLite, and a neutral Judge agent.
5. **PDF Report (`src/report.py`)** — Pure-Python ReportLab PDF containing executive verdict, technical profiles, verified debate transcript, judge scores, Nemotron telemetry, and honest limitations.

## Quickstart

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# Add your NVIDIA_API_KEY in .env

# Run a live factual debate between two GitHub repos:
python main.py https://github.com/fastapi/fastapi https://github.com/pallets/flask --rounds 4

# Optional flags:
python main.py owner/repoA owner/repoB --show-thinking --refresh --output reports/custom.pdf

# Test local pipeline (ingest + AST + SQLite + mock debate + PDF) with 0 API calls:
python main.py owner/repoA owner/repoB --dry-run
```

## Nemotron 3.5 Lightning Notes

- Model ID: `nvidia/nemotron-3.5-lightning-30b-a3b` via `https://integrate.api.nvidia.com/v1`.
- Summarization sets `enable_thinking=False` for speed and token savings; debate & judge set `enable_thinking=True` with explicit `reasoning_budget` budgeted inside `max_tokens`.
- Free-tier call budget per uncached run: ~24–30 calls (6 summary batches + 1 rollup per repo = 14, plus 8 debate turns + 1 judge = 23). Re-running against cached repos uses only ~9 calls.
