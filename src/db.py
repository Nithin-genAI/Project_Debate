from __future__ import annotations
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS repos (
    repo_id TEXT PRIMARY KEY,
    url TEXT NOT NULL,
    owner TEXT NOT NULL,
    name TEXT NOT NULL,
    branch TEXT NOT NULL,
    total_files_found INTEGER NOT NULL,
    analyzed_files INTEGER NOT NULL,
    total_loc INTEGER NOT NULL,
    languages_json TEXT NOT NULL,
    caveats_json TEXT NOT NULL,
    rollup_json TEXT,
    ingested_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS files (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    repo_id TEXT NOT NULL REFERENCES repos(repo_id) ON DELETE CASCADE,
    rel_path TEXT NOT NULL,
    language TEXT NOT NULL,
    loc INTEGER NOT NULL,
    complexity INTEGER NOT NULL,
    is_entrypoint INTEGER NOT NULL DEFAULT 0,
    centrality REAL NOT NULL DEFAULT 0.0,
    imports_json TEXT NOT NULL,
    summary_json TEXT,
    content_hash TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    UNIQUE(repo_id, rel_path)
);

CREATE TABLE IF NOT EXISTS symbols (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    repo_id TEXT NOT NULL REFERENCES repos(repo_id) ON DELETE CASCADE,
    file_path TEXT NOT NULL,
    name TEXT NOT NULL,
    kind TEXT NOT NULL,
    line_start INTEGER NOT NULL,
    line_end INTEGER NOT NULL,
    signature TEXT NOT NULL,
    calls_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_files_repo ON files(repo_id);
CREATE INDEX IF NOT EXISTS idx_symbols_repo ON symbols(repo_id, file_path);

CREATE TABLE IF NOT EXISTS debate_runs (
    run_id TEXT PRIMARY KEY,
    repo_a_id TEXT NOT NULL,
    repo_b_id TEXT NOT NULL,
    model_id TEXT NOT NULL,
    total_calls INTEGER NOT NULL DEFAULT 0,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    verdict_json TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS debate_turns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES debate_runs(run_id) ON DELETE CASCADE,
    turn_num INTEGER NOT NULL,
    round_num INTEGER NOT NULL,
    speaker TEXT NOT NULL,
    topic TEXT NOT NULL,
    content TEXT NOT NULL,
    cited_valid_json TEXT NOT NULL,
    cited_invalid_json TEXT NOT NULL
);
"""


class LocalDB:
    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(db_path))
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        file_columns = {
            row["name"] for row in self.conn.execute("PRAGMA table_info(files)")
        }
        if "metadata_json" not in file_columns:
            self.conn.execute(
                "ALTER TABLE files ADD COLUMN metadata_json TEXT NOT NULL DEFAULT '{}'"
            )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    def get_repo(self, repo_id: str) -> dict[str, Any] | None:
        row = self.conn.execute("SELECT * FROM repos WHERE repo_id = ?", (repo_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["languages"] = json.loads(d["languages_json"])
        d["caveats"] = json.loads(d["caveats_json"])
        d["rollup"] = json.loads(d["rollup_json"]) if d["rollup_json"] else None
        return d

    def clear_repo(self, repo_id: str) -> None:
        self.conn.execute("DELETE FROM repos WHERE repo_id = ?", (repo_id,))
        self.conn.commit()

    def upsert_repo(
        self,
        repo_id: str,
        url: str,
        owner: str,
        name: str,
        branch: str,
        total_files_found: int,
        analyzed_files: int,
        total_loc: int,
        languages: dict[str, int],
        caveats: list[str],
    ) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO repos
            (repo_id, url, owner, name, branch, total_files_found, analyzed_files,
             total_loc, languages_json, caveats_json, rollup_json, ingested_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)
            """,
            (
                repo_id, url, owner, name, branch, total_files_found, analyzed_files,
                total_loc, json.dumps(languages), json.dumps(caveats), self._now(),
            ),
        )
        self.conn.commit()

    def save_parsed_files(self, repo_id: str, files: list[dict[str, Any]], symbols: list[dict[str, Any]]) -> None:
        self.conn.execute("DELETE FROM files WHERE repo_id = ?", (repo_id,))
        self.conn.execute("DELETE FROM symbols WHERE repo_id = ?", (repo_id,))
        self.conn.executemany(
            """
            INSERT INTO files
            (repo_id, rel_path, language, loc, complexity, is_entrypoint, centrality, imports_json, content_hash, metadata_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    repo_id, f["rel_path"], f["language"], f["loc"], f["complexity"],
                    int(f["is_entrypoint"]), float(f["centrality"]),
                    json.dumps(f["imports"]), f["content_hash"], json.dumps(f.get("metadata", {})),
                )
                for f in files
            ],
        )
        self.conn.executemany(
            """
            INSERT INTO symbols
            (repo_id, file_path, name, kind, line_start, line_end, signature, calls_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    repo_id, s["file_path"], s["name"], s["kind"],
                    s["line_start"], s["line_end"], s["signature"], json.dumps(s["calls"]),
                )
                for s in symbols
            ],
        )
        self.conn.commit()

    def get_top_files(self, repo_id: str, limit: int = 18) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT * FROM files
            WHERE repo_id = ?
            ORDER BY is_entrypoint DESC, centrality DESC, (complexity + loc * 0.05) DESC
            LIMIT ?
            """,
            (repo_id, limit),
        ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["imports"] = json.loads(d["imports_json"])
            d["summary"] = json.loads(d["summary_json"]) if d["summary_json"] else None
            d["metadata"] = json.loads(d["metadata_json"] or "{}")
            out.append(d)
        return out

    def get_file_symbols(self, repo_id: str, file_path: str) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM symbols WHERE repo_id = ? AND file_path = ? ORDER BY line_start",
            (repo_id, file_path),
        ).fetchall()
        return [dict(r) for r in rows]

    def update_file_summary(self, repo_id: str, rel_path: str, summary: dict[str, Any]) -> None:
        self.conn.execute(
            "UPDATE files SET summary_json = ? WHERE repo_id = ? AND rel_path = ?",
            (json.dumps(summary), repo_id, rel_path),
        )
        self.conn.commit()

    def update_repo_rollup(self, repo_id: str, rollup: dict[str, Any]) -> None:
        self.conn.execute(
            "UPDATE repos SET rollup_json = ? WHERE repo_id = ?",
            (json.dumps(rollup), repo_id),
        )
        self.conn.commit()

    def get_evidence_index(self, repo_id: str) -> set[str]:
        """Returns valid citation keys: 'rel/path.py' and 'rel/path.py:SymbolName'."""
        keys: set[str] = set()
        for r in self.conn.execute("SELECT rel_path FROM files WHERE repo_id = ?", (repo_id,)):
            keys.add(r["rel_path"])
        for r in self.conn.execute("SELECT file_path, name FROM symbols WHERE repo_id = ?", (repo_id,)):
            keys.add(f"{r['file_path']}:{r['name']}")
        return keys

    def save_debate_run(
        self,
        run_id: str,
        repo_a_id: str,
        repo_b_id: str,
        model_id: str,
        total_calls: int,
        prompt_tokens: int,
        completion_tokens: int,
        verdict: dict[str, Any],
        turns: list[dict[str, Any]],
    ) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO debate_runs
            (run_id, repo_a_id, repo_b_id, model_id, total_calls, prompt_tokens,
             completion_tokens, verdict_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id, repo_a_id, repo_b_id, model_id, total_calls,
                prompt_tokens, completion_tokens, json.dumps(verdict), self._now(),
            ),
        )
        self.conn.execute("DELETE FROM debate_turns WHERE run_id = ?", (run_id,))
        self.conn.executemany(
            """
            INSERT INTO debate_turns
            (run_id, turn_num, round_num, speaker, topic, content, cited_valid_json, cited_invalid_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    run_id, t["turn_num"], t["round_num"], t["speaker"], t["topic"],
                    t["content"], json.dumps(t["cited_valid"]), json.dumps(t["cited_invalid"]),
                )
                for t in turns
            ],
        )
        self.conn.commit()
