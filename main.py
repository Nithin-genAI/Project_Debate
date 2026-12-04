from __future__ import annotations
import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys
import uuid

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src.config import get_settings
from src.db import LocalDB
from src.graph import build_debate_graph
from src.ingestor import RepoIngestor
from src.llm_client import NemotronClient
from src.parser import CodeParser
from src.report import generate_pdf_report
from src.summarizer import RepoSummarizer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Factual two-agent GitHub repo debate powered by Nemotron 3.5 Lightning.")
    p.add_argument("repo_a", help="First GitHub repo (owner/repo or https://github.com/owner/repo)")
    p.add_argument("repo_b", help="Second GitHub repo (owner/repo or https://github.com/owner/repo)")
    p.add_argument("--rounds", type=int, default=None, help="Debate rounds (default from .env, 4 rounds = 8 turns)")
    p.add_argument("--top-k", type=int, default=None, help="Top-K files summarized per repo")
    p.add_argument("--refresh", action="store_true", help="Re-download, re-parse, and re-summarize ignoring SQLite cache")
    p.add_argument("--show-thinking", action="store_true", help="Stream Nemotron reasoning_content in dim grey")
    p.add_argument("--dry-run", action="store_true", help="Run full pipeline with mock LLM (0 API calls)")
    p.add_argument("--output", type=Path, default=None, help="Output PDF path")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    console = Console()
    cfg = get_settings()

    if not args.dry_run and not cfg.nvidia_api_key:
        console.print("[bold red]Missing NVIDIA_API_KEY.[/bold red] Copy .env.example to .env and add your key (or pass --dry-run).")
        return 1

    rounds = args.rounds or cfg.debate_rounds
    top_k = args.top_k or cfg.top_k_summarize
    db = LocalDB(cfg.db_path)
    ingestor = RepoIngestor(
        cfg.repos_dir,
        cfg.max_file_bytes,
        cfg.max_files_per_repo,
        cfg.github_download_timeout_seconds,
    )
    parser = CodeParser()
    llm = NemotronClient(
        api_key=cfg.nvidia_api_key,
        base_url=cfg.nvidia_base_url,
        model_id=cfg.model_id,
        rate_limit_rpm=cfg.rate_limit_rpm,
        max_tokens=cfg.nim_max_tokens,
        dry_run=args.dry_run,
    )
    summarizer = RepoSummarizer(db, llm, top_k=top_k, batch_size=cfg.summary_batch_size)

    try:
        console.print(Panel.fit(
            f"[bold cyan]RepoDebate AI[/bold cyan]\n"
            f"Repo A: [bold]{args.repo_a}[/bold]  vs  Repo B: [bold]{args.repo_b}[/bold]\n"
            f"Model: [green]{cfg.model_id}[/green] | Rounds: {rounds} ({rounds * 2} turns) | Mode: {'DRY-RUN' if args.dry_run else 'LIVE'}",
            border_style="cyan",
        ))

        repo_ids: list[str] = []
        file_telemetry = {"skeletonized": 0, "skipped": 0}
        for label, ref in [("Repo A", args.repo_a), ("Repo B", args.repo_b)]:
            console.rule(f"[bold blue]Phase 1–2: Ingest & Lightweight AST — {label}")
            ing = ingestor.ingest(ref, refresh=args.refresh)
            file_telemetry["skeletonized"] += len(ing.skeletonized_paths)
            file_telemetry["skipped"] += ing.skipped_count
            cached = db.get_repo(ing.repo_id)

            if args.refresh or not cached:
                if args.refresh and cached:
                    db.clear_repo(ing.repo_id)
                file_recs, symbols, lang_loc, parse_telemetry = parser.parse_repo(
                    ing.selected_files,
                    source_texts=ing.normalized_sources,
                    markdown_headers=ing.markdown_headers,
                    skeletonized_paths=ing.skeletonized_paths,
                )
                file_telemetry["skipped"] += parse_telemetry["skipped"]
                total_loc = sum(f["loc"] for f in file_recs)
                db.upsert_repo(
                    repo_id=ing.repo_id,
                    url=ing.url,
                    owner=ing.owner,
                    name=ing.name,
                    branch=ing.branch,
                    total_files_found=ing.total_files_found,
                    analyzed_files=len(file_recs),
                    total_loc=total_loc,
                    languages=lang_loc,
                    caveats=ing.caveats,
                )
                db.save_parsed_files(ing.repo_id, file_recs, symbols)
                console.print(
                    f"[green]OK[/green] {ing.repo_id} ({ing.branch}): parsed [bold]{len(file_recs)}[/bold] files, "
                    f"[bold]{len(symbols)}[/bold] AST symbols, [bold]{total_loc:,}[/bold] LOC"
                )
                console.print(
                    f"  [dim]File telemetry: {parse_telemetry['skeletonized']} skeletonized, "
                    f"{parse_telemetry['skipped']} skipped during parsing[/dim]"
                )
            else:
                console.print(f"[yellow]CACHE[/yellow] Using cached AST for {ing.repo_id} ({cached['analyzed_files']} files)")

            summarizer.summarize_repo(
                ing.repo_id,
                ing.root_dir,
                ing.meta_files,
                refresh=args.refresh,
                on_status=lambda msg: console.print(f"  [dim]{msg}[/dim]"),
                source_texts=ing.normalized_sources,
                production_signals=ing.production_signals,
                markdown_headers=ing.markdown_headers,
            )
            repo_ids.append(ing.repo_id)

        repo_a_id, repo_b_id = repo_ids
        dossier_a = summarizer.build_evidence_dossier(repo_a_id)
        dossier_b = summarizer.build_evidence_dossier(repo_b_id)
        evidence_a = db.get_evidence_index(repo_a_id)
        evidence_b = db.get_evidence_index(repo_b_id)

        console.rule("[bold magenta]Phase 3: Live Factual Debate (LangGraph)")

        def on_turn_start(r_num: int, t_num: int, speaker: str, topic: str) -> None:
            color = "cyan" if "Agent A" in speaker else "green"
            console.print(f"\n[bold {color}]> Round {r_num} (Turn {t_num}) — {speaker}[/bold {color}] [dim]| {topic}[/dim]")

        def on_token(tok: str) -> None:
            sys.stdout.write(tok)
            sys.stdout.flush()

        def on_thought(tok: str) -> None:
            if args.show_thinking:
                console.print(tok, end="", style="dim italic", highlight=False)

        def on_turn_end(turn: dict) -> None:
            vc, ic = len(turn["cited_valid"]), len(turn["cited_invalid"])
            flag = f"[green]OK: {vc} verified[/green]"
            if ic:
                flag += f" | [red]✗ {ic} unverified ({', '.join(turn['cited_invalid'][:3])})[/red]"
            console.print(f"\n  [dim][Citation Check: {flag} | {turn['latency_s']}s][/dim]")

        def on_judge_start() -> None:
            console.rule("[bold yellow]Phase 4: Neutral Judge Evaluating Verified Evidence")

        graph = build_debate_graph(
            llm,
            on_turn_start=on_turn_start,
            on_token=on_token,
            on_thought=on_thought,
            on_turn_end=on_turn_end,
            on_judge_start=on_judge_start,
        )

        run_id = uuid.uuid4().hex[:12]
        final_state = graph.invoke({
            "run_id": run_id,
            "repo_a_id": repo_a_id,
            "repo_b_id": repo_b_id,
            "dossier_a": dossier_a,
            "dossier_b": dossier_b,
            "evidence_a": evidence_a,
            "evidence_b": evidence_b,
            "round_num": 1,
            "max_rounds": rounds,
            "turns": [],
            "cited_symbols": {"A": [], "B": []},
            "verdict": {},
        })

        verdict = final_state["verdict"]
        turns = final_state["turns"]
        tel = llm.telemetry()
        tel["files_skeletonized"] = file_telemetry["skeletonized"]
        tel["files_skipped"] = file_telemetry["skipped"]

        db.save_debate_run(
            run_id=run_id,
            repo_a_id=repo_a_id,
            repo_b_id=repo_b_id,
            model_id=cfg.model_id,
            total_calls=tel["total_calls"],
            prompt_tokens=tel["prompt_tokens"],
            completion_tokens=tel["completion_tokens"],
            verdict=verdict,
            turns=turns,
        )

        tbl = Table(title="Final Judge Verdict", show_lines=True)
        tbl.add_column("Dimension", style="bold")
        tbl.add_column(repo_a_id, justify="center")
        tbl.add_column(repo_b_id, justify="center")
        sa = verdict.get("scores", {}).get("repo_a", {})
        sb = verdict.get("scores", {}).get("repo_b", {})
        for label, key in [
            ("Usecase & Impact", "usecase_impact"),
            ("Technical Implementation", "technical_implementation"),
            ("Code Quality", "code_quality"),
            ("Evidence Rigor", "evidence_rigor"),
            ("TOTAL (/40)", "total"),
        ]:
            tbl.add_row(label, str(sa.get(key, "-")), str(sb.get(key, "-")))
        console.print(tbl)
        console.print(f"[bold green]Overall Winner:[/bold green] {verdict.get('winner_overall')}  |  "
                      f"[dim]API Calls: {tel['total_calls']}, Tokens: {tel['prompt_tokens'] + tel['completion_tokens']:,}[/dim]")
        console.print(
            f"[dim]File analysis telemetry: {file_telemetry['skeletonized']} skeletonized, "
            f"{file_telemetry['skipped']} skipped[/dim]"
        )

        slug_a = repo_a_id.replace("/", "_")
        slug_b = repo_b_id.replace("/", "_")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M")
        pdf_path = args.output or (cfg.output_dir / f"debate_{slug_a}_vs_{slug_b}_{stamp}.pdf")

        repo_a = db.get_repo(repo_a_id)
        repo_b = db.get_repo(repo_b_id)
        if repo_a is None:
            raise RuntimeError(f"Repository {repo_a_id} was not found in the local database.")
        if repo_b is None:
            raise RuntimeError(f"Repository {repo_b_id} was not found in the local database.")

        generate_pdf_report(
            output_path=pdf_path,
            repo_a=repo_a,
            repo_b=repo_b,
            turns=turns,
            verdict=verdict,
            telemetry=tel,
        )
        console.print(f"[bold cyan]OK: PDF report generated:[/bold cyan] {pdf_path}")
        return 0
    finally:
        db.close()


if __name__ == "__main__":
    raise SystemExit(main())
