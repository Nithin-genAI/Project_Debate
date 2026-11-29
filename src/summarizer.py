from __future__ import annotations
import json
from pathlib import Path
from typing import Any
from .db import LocalDB
from .llm_client import NemotronClient, extract_json


FILE_BATCH_SYSTEM = """You are a concise code analyst. You will receive a batch of source files with their AST symbols and truncated code.
Return ONLY a valid JSON array where each element has:
{"file": "<exact rel_path>", "role": "<1 sentence purpose>", "key_mechanisms": ["<concrete pattern/algorithm>"], "quality_note": "<1 factual strength or risk>"}
Be strictly factual. Do not invent symbols or behavior not shown."""

ROLLUP_SYSTEM = """You are a principal software architect producing a factual repository rollup from AST metrics, README/config metadata, and file summaries.
Return ONLY valid JSON with keys:
{
  "core_purpose": "...",
  "real_world_usecase": "<concrete value in reality, who uses it and what problem it solves>",
  "target_users": "...",
  "architecture_overview": "...",
  "tech_stack": ["..."],
  "notable_strengths": ["<claim citing exact `file:symbol` or `file`>"],
  "technical_gaps_or_risks": ["<factual limitation citing exact `file:symbol` or `file`>"]
}
Only cite files and symbols explicitly provided in the input."""


class RepoSummarizer:
    def __init__(self, db: LocalDB, llm: NemotronClient, top_k: int = 18, batch_size: int = 3):
        self.db = db
        self.llm = llm
        self.top_k = top_k
        self.batch_size = batch_size

    def summarize_repo(
        self,
        repo_id: str,
        root_dir: Path,
        meta_files: dict[str, str],
        refresh: bool = False,
        on_status: Any = None,
    ) -> dict[str, Any]:
        repo = self.db.get_repo(repo_id)
        assert repo is not None, f"Repo {repo_id} not ingested yet."

        if repo["rollup"] and not refresh:
            if on_status:
                on_status(f"[cache hit] {repo_id} already summarized in SQLite (0 LLM calls)")
            return repo["rollup"]

        top_files = self.db.get_top_files(repo_id, limit=self.top_k)
        pending = [f for f in top_files if refresh or not f["summary"]]

        for i in range(0, len(pending), self.batch_size):
            batch = pending[i : i + self.batch_size]
            if on_status:
                names = ", ".join(b["rel_path"] for b in batch)
                on_status(f"Summarizing {repo_id} batch {i // self.batch_size + 1}: {names}")
            prompt_blocks = []
            for f in batch:
                syms = self.db.get_file_symbols(repo_id, f["rel_path"])
                sym_str = ", ".join(f"{s['kind']}:{s['name']}@L{s['line_start']}" for s in syms[:25])
                code_path = root_dir / f["rel_path"]
                snippet = code_path.read_text(encoding="utf-8", errors="ignore")[:3200] if code_path.exists() else ""
                prompt_blocks.append(
                    f"FILE: {f['rel_path']} ({f['language']}, {f['loc']} LOC, complexity={f['complexity']}, entrypoint={bool(f['is_entrypoint'])})\n"
                    f"SYMBOLS: {sym_str or 'none'}\n"
                    f"IMPORTS: {', '.join(f['imports'][:12])}\n"
                    f"CODE SNIPPET:\n{snippet}"
                )
            res = self.llm.chat(
                FILE_BATCH_SYSTEM,
                "\n\n---\n\n".join(prompt_blocks),
                enable_thinking=False,
                output_tokens=900,
                temperature=0.2,
            )
            try:
                items = extract_json(res.content)
                by_file = {item.get("file"): item for item in items if isinstance(item, dict)}
            except Exception:
                by_file = {}

            for f in batch:
                summary = by_file.get(
                    f["rel_path"],
                    {"file": f["rel_path"], "role": "Summary parse fallback", "key_mechanisms": [], "quality_note": res.content[:200]},
                )
                self.db.update_file_summary(repo_id, f["rel_path"], summary)

        if on_status:
            on_status(f"Synthesizing technical & usecase rollup for {repo_id}...")
        refreshed_top = self.db.get_top_files(repo_id, limit=self.top_k)
        file_digest = []
        for f in refreshed_top:
            syms = self.db.get_file_symbols(repo_id, f["rel_path"])
            sym_names = [s["name"] for s in syms[:12]]
            file_digest.append({
                "file": f["rel_path"],
                "loc": f["loc"],
                "complexity": f["complexity"],
                "entrypoint": bool(f["is_entrypoint"]),
                "symbols": sym_names,
                "summary": f["summary"],
            })

        meta_digest = {k: v[:2500] for k, v in list(meta_files.items())[:4]}
        rollup_prompt = (
            f"REPO: {repo_id} (branch={repo['branch']}, analyzed_files={repo['analyzed_files']}, total_loc={repo['total_loc']})\n"
            f"LANGUAGES (LOC): {json.dumps(repo['languages'])}\n"
            f"METADATA / README EXCERPTS:\n{json.dumps(meta_digest, indent=2)}\n\n"
            f"TOP AST-INDEXED FILES & SUMMARIES:\n{json.dumps(file_digest, indent=2)}"
        )
        res = self.llm.chat(
            ROLLUP_SYSTEM,
            rollup_prompt,
            enable_thinking=True,
            reasoning_budget=1024,
            output_tokens=1100,
            temperature=0.2,
        )
        try:
            rollup = extract_json(res.content)
        except Exception:
            rollup = {
                "core_purpose": res.content[:400],
                "real_world_usecase": "See raw rollup text.",
                "target_users": "Unknown",
                "architecture_overview": "See file summaries.",
                "tech_stack": list(repo["languages"].keys()),
                "notable_strengths": [],
                "technical_gaps_or_risks": ["Rollup JSON parsing failed; raw fallback used."],
            }

        self.db.update_repo_rollup(repo_id, rollup)
        return rollup

    def build_evidence_dossier(self, repo_id: str) -> str:
        """Compact factual dossier + verified symbol table handed to debaters & judge."""
        repo = self.db.get_repo(repo_id)
        assert repo is not None
        top_files = self.db.get_top_files(repo_id, limit=self.top_k)

        lines = [
            f"=== REPO: {repo_id} ===",
            f"Files analyzed: {repo['analyzed_files']} (of {repo['total_files_found']}), Total LOC: {repo['total_loc']}, Languages: {repo['languages']}",
            f"ROLLUP: {json.dumps(repo['rollup'], indent=2)}",
            "VERIFIED EVIDENCE CATALOG (cite ONLY these exact `file` or `file:symbol` keys):",
        ]
        for f in top_files:
            syms = self.db.get_file_symbols(repo_id, f["rel_path"])
            sym_list = ", ".join(f"{f['rel_path']}:{s['name']}" for s in syms[:10])
            role = (f["summary"] or {}).get("role", "")
            qnote = (f["summary"] or {}).get("quality_note", "")
            lines.append(
                f"- `{f['rel_path']}` (LOC={f['loc']}, cx={f['complexity']}, ep={int(f['is_entrypoint'])}) | {role} | Note: {qnote}"
            )
            if sym_list:
                lines.append(f"  Symbols: {sym_list}")
        return "\n".join(lines)
