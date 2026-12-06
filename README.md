# RepoDebate AI

RepoDebate AI compares two public GitHub repositories in a structured, evidence-oriented engineering debate. It ingests source archives, extracts lightweight static-analysis facts, builds cached repository summaries, runs two LLM debaters and a neutral LLM judge, checks cited paths and symbols against the parsed source index, and creates a PDF report.

The application is written in Python and uses LangGraph, Tree-sitter, SQLite, the OpenAI-compatible NVIDIA NIM API, Rich, and ReportLab.

## What makes this approach different

This is not just one prompt asking a language model which repository is better. The application separates source collection, static analysis, summarization, debate, citation checking, judging, and reporting into explicit stages:

- **Repository code is the evidence source.** The app downloads GitHub source ZIPs and analyzes source files and selected project metadata. It does not execute the repositories or run their test suites.
- **Static facts are indexed before generation.** The parser records file paths, symbols, imports, approximate complexity, entrypoint hints, and lines of code. A deterministic ranking selects files to summarize.
- **The LLM is asked to reason from a bounded dossier.** File summaries and repository rollups give the debaters and judge a compact view of the indexed code instead of submitting an entire repository in every prompt.
- **Two advocates and a judge have separate roles.** Agent A and Agent B argue from opposite repository perspectives across topic-based rounds. A third model call evaluates the resulting debate record and returns a structured verdict.
- **Citation existence is checked in application code.** Backticked file paths and `file:symbol` references are checked against the SQLite index, and valid and invalid citations are recorded with each turn and included in the judge's input.
- **Repeated comparisons reuse local work.** Parsed repository data and LLM summaries are cached in SQLite, so an unchanged second comparison generally avoids repeating ingestion analysis and summary calls.
- **The final result is inspectable.** The PDF includes repository profiles, scores, rationale, the debate transcript, citation checks, model telemetry, and analysis caveats.

Citation checking is deliberately narrower than proving a claim is true: it establishes that a cited path or symbol exists in the index. It does not prove that the argument correctly describes that code. The judge remains an LLM, and the result is an informed static comparison—not a benchmark, security audit, or substitute for running and reviewing either project.

## How a run works

1. **Ingest — `src/ingestor.py`**
   - Accepts `owner/repo` or a GitHub repository URL.
   - Downloads the `main` branch archive, falling back to `master`, using the system `curl` executable.
   - Checks archive member paths before extraction and filters common generated, vendor, lock, and non-source files.
   - Normalizes Jupyter notebooks by removing outputs and execution counts before size checks, extracting Markdown headings, and commenting out IPython magics.
   - Routes oversized source through AST-only skeletonization instead of silently dropping it; empty, binary, minified, and invalid notebook files are counted as skipped.
   - Collects test, dependency, and infrastructure signals from repository manifests and configuration files.
2. **Parse and persist — `src/parser.py`, `src/db.py`**
   - Uses Tree-sitter where a parser is available; Python and normalized notebooks use the standard-library AST, and unsupported languages use a regex fallback.
   - Records imports, signatures, approximate complexity, notebook headings and ML/data-library calls, plus lightweight internal import in-degree in SQLite.
   - Keeps oversized-file paths, LOC, imports, top-level signatures, and complexity while omitting function bodies from LLM prompts.
3. **Summarize — `src/summarizer.py`**
   - Selects high-priority files using entrypoint hints, import-based centrality, complexity, and file size.
   - Summarizes selected files in batches, then creates a repository-level rollup using source summaries and available README/config excerpts.
   - Stores these summaries in SQLite so later runs can reuse them.
4. **Build the evidence dossier and debate — `src/graph.py`**
   - Supplies both repository dossiers and indexed evidence catalogs to a LangGraph workflow.
   - Runs Agent A and Agent B in sequence for each round, using progressively different debate topics (the fourth and later rounds use the closing topic).
   - Verifies cited paths and symbols against the parsed evidence index, then sends the transcript and citation results to the judge.
   - Tracks symbols cited by each debater and prompts later rounds to introduce fresh evidence rather than repeat earlier arguments.
   - Recomputes totals and winners from numeric judge scores in Python, marking equal scores as ties.
5. **Save and report — `src/db.py`, `src/report.py`**
   - Saves the verdict, telemetry, and turns for the run in SQLite.
   - Writes a PDF with the verdict, repository profiles, scores, transcript, citations, and caveats.

### Project layout

```text
repo_debate_ai/
├── main.py                 # CLI and end-to-end pipeline orchestration
├── src/
│   ├── config.py           # Environment-backed settings and local paths
│   ├── ingestor.py         # GitHub ZIP download, extraction, and source selection
│   ├── parser.py           # Static source parsing and metrics
│   ├── db.py               # SQLite schema, cache, evidence index, and run storage
│   ├── summarizer.py       # File summaries, repository rollups, and dossiers
│   ├── llm_client.py       # NVIDIA NIM client, streaming, pacing, retries, and dry-run mocks
│   ├── graph.py            # Debate state machine, citation checks, and judge
│   └── report.py           # PDF report generation
├── .env.example            # Safe-to-share configuration template
├── requirements.txt        # Python dependencies
├── data/                   # Downloaded sources and SQLite database (generated)
└── reports/                # Generated PDF reports (generated)
```

## Requirements

- Python 3.11 recommended.
- `curl` available on `PATH` to download GitHub ZIP archives.
- Internet access to GitHub for repositories not already present in the local data directory.
- An NVIDIA API key for live LLM calls. Dry-run mode does not require the key.

## Getting started

Run these commands from the `repo_debate_ai` project directory.

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` and set `NVIDIA_API_KEY` to your own NVIDIA NIM API key. Do not commit `.env` or share your key.

### macOS / Linux

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and set `NVIDIA_API_KEY`. Keep the key private.

## Usage

Compare two public GitHub repositories:

```bash
python main.py https://github.com/fastapi/fastapi https://github.com/pallets/flask --rounds 2
```

The short form `owner/repo` is also accepted:

```bash
python main.py fastapi/fastapi pallets/flask --rounds 2
```

Try the complete pipeline without LLM API calls:

```bash
python main.py fastapi/fastapi pallets/flask --rounds 2 --dry-run
```

Dry-run substitutes deterministic mock responses for model calls, but it may still need internet access to download repository archives that are not already cached. It exercises ingestion, parsing, SQLite, the debate graph, and PDF generation; its synthetic debate and verdict are not an evaluation of the repositories.

Useful options:

| Option | Description |
| --- | --- |
| `--rounds N` | Number of debate rounds. Each round has one turn per repository, followed by one judge call. Defaults to `DEBATE_ROUNDS` (4). |
| `--top-k N` | Number of ranked files per repository to summarize. Defaults to `TOP_K_SUMMARIZE` (18). |
| `--refresh` | Re-download archives, re-parse repositories, and regenerate summaries rather than reusing the local cache. |
| `--show-thinking` | Display model reasoning-content tokens when the API returns them. |
| `--dry-run` | Use mock model responses and make zero NVIDIA API calls. |
| `--output PATH` | Write the PDF to this path instead of the default `reports/` location. |

Show all CLI arguments:

```bash
python main.py --help
```

## Telegram bot and Render deployment

The optional Telegram bot is implemented in `ui/bot.py`. It accepts a message only when it contains exactly two GitHub repository URLs and no other text. It runs the CLI with the same Python interpreter and project-root working directory, then sends the generated PDF. Incoming Telegram updates use a webhook protected by Telegram's secret-token header and the official webhook source networks.

1. Copy `.env.example` to `.env` and set `NVIDIA_API_KEY`, `TELEGRAM_BOT_TOKEN`, `TELEGRAM_ADMIN_USER_ID`, and `TELEGRAM_WEBHOOK_SECRET`.
2. Install the project dependencies with `python -m pip install -r requirements.txt` (this includes aiogram).
3. Start the bot from the project directory with:

   ```bash
   python ui/bot.py
   ```

For Render, create a **Web Service** with `python -m pip install -r requirements.txt` as the build command and `python ui/bot.py` as the start command. The bot serves `/` and `/healthz` on `0.0.0.0:$PORT` (Render supplies `PORT`, defaulting to `10000`) and receives Telegram updates at `/telegram/webhook`. Render supplies `RENDER_EXTERNAL_URL`; for local/custom-host deployments, set `WEBHOOK_BASE_URL`. Set the four required values above in Render's environment settings and do not commit credentials. Set the Render health check path to `/healthz`. The aiohttp runner handles process shutdown and the bot session is closed by the webhook handler.

The webhook IP filter allows Telegram's documented webhook networks (`149.154.160.0/20` and `91.108.4.0/22`) and validates the `X-Telegram-Bot-Api-Secret-Token` header. When behind a reverse proxy such as Render, it checks the original client address at the left of `X-Forwarded-For`, not the proxy address appended to the right. Telegram may change these networks, so keep the allowlist current. The audit middleware writes one JSON line per incoming message to stdout with the user ID, input text, and textual bot responses; Render logs may therefore contain repository URLs and bot replies. The in-memory non-admin limit is two non-`/start` messages per process lifetime and resets on restart. Configure `TELEGRAM_ADMIN_USER_ID` with the numeric ID that bypasses this limit.

Render Free Web Services sleep after 15 minutes without inbound traffic and have an ephemeral filesystem. Telegram webhook traffic can wake the service, but a cold start may delay processing. Free instances can restart at any time, and local SQLite data, repository caches, and saved PDFs do not persist across restarts or spin-downs.

## Configuration

Settings are loaded from `.env` (or the process environment). Paths are relative to the current working directory unless absolute paths are provided.

| Variable | Default | Purpose |
| --- | --- | --- |
| `NVIDIA_API_KEY` | *(empty)* | Required for live API calls; not required for `--dry-run`. |
| `NVIDIA_BASE_URL` | `https://integrate.api.nvidia.com/v1` | OpenAI-compatible NVIDIA NIM endpoint. |
| `MODEL_ID` | `nvidia/nemotron-3.5-lightning-30b-a3b` | Model used for summaries, debate turns, and judging. |
| `RATE_LIMIT_RPM` | `35` | Minimum-call pacing based on the configured requests-per-minute limit. |
| `NIM_MAX_TOKENS` | `8192` | Response token budget; reasoning calls reserve room for reasoning and answer content. |
| `GITHUB_DOWNLOAD_TIMEOUT_SECONDS` | `300` | Maximum time allowed for each GitHub archive download attempt. |
| `MAX_FILE_BYTES` | `100000` | Size threshold above which source bodies are replaced with AST-only skeleton evidence. |
| `MAX_FILES_PER_REPO` | `200` | Maximum number of source files selected for parsing. |
| `TOP_K_SUMMARIZE` | `18` | Ranked source files to summarize per repository. |
| `SUMMARY_BATCH_SIZE` | `3` | Files included in each file-summary call. |
| `DEBATE_ROUNDS` | `4` | Default number of debate rounds (two turns per round). |
| `DATA_DIR` | `data` | Root for downloaded repositories and `repo_debate.sqlite`. |
| `OUTPUT_DIR` | `reports` | Default output directory for generated PDFs. |

The default summary settings imply up to six file-summary calls plus one rollup call for each uncached repository. At the defaults, the nominal total is about 23 successful model calls for an uncached four-round run (14 summary calls, 8 debate turns, and 1 judge call). A fully cached four-round run needs about 9 calls (8 turns and 1 judge). Retries may increase actual calls; changing `--rounds`, `--top-k`, or `SUMMARY_BATCH_SIZE` changes the estimate.

## Local data and cache behavior

- `data/repos/` contains downloaded and extracted GitHub archives.
- `data/repo_debate.sqlite` stores parsed repository data, file summaries, rollups, debate runs, and turns.
- `reports/` contains generated PDFs.
- `--refresh` deliberately bypasses the repository and summary caches by downloading, parsing, and summarizing again.

These are local/generated artifacts and are ignored by Git. Removing them will require repository downloads and analysis again; live summary calls may also be repeated.

## Dependencies and implementation notes

- **LangGraph** orchestrates the debate as explicit state transitions: Agent A → Agent B → next round or Judge → end.
- **Tree-sitter** provides multi-language structural parsing when supported by the installed language pack; the parser has simpler fallbacks for Python and other unsupported grammars.
- **SQLite** makes parsed evidence and LLM summaries reusable across runs without a separate database service.
- **NVIDIA NIM** is accessed through the OpenAI Python client. The client supports streaming, separates reasoning content from answer content where available, spaces requests, and retries selected transient API errors.
- **ReportLab** creates the PDF locally.

The analyzer is intentionally lightweight: complexity and import centrality are heuristics, a capped selection of source files is analyzed, and GitHub ZIPs do not include commit history or submodule contents. A verdict should therefore be treated as a starting point for code review, not as ground truth.
