from __future__ import annotations

import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

from reportlab.platypus import Paragraph, SimpleDocTemplate, Table

from src.db import LocalDB
from src.graph import build_debate_graph, finalize_judge_scores, verify_citations
from src.ingestor import RepoIngestor
from src.llm_client import LLMResult, NemotronClient
from src.parser import CodeParser
from src.report import _esc, generate_pdf_report


class NotebookIngestionTests(unittest.TestCase):
    def test_notebook_outputs_are_removed_before_size_limit_and_code_is_parsed(self) -> None:
        notebook = {
            "cells": [
                {"cell_type": "markdown", "source": ["# Modeling results\n", "## Training\n"]},
                {
                    "cell_type": "code",
                    "execution_count": 7,
                    "outputs": [{"data": {"image/png": "A" * 130_000}}],
                    "source": [
                        "%matplotlib inline\n",
                        "!pip install pandas\n",
                        "%%time\n",
                        "import pandas as pd\n",
                        "import torch.nn\n",
                        "from sklearn.model_selection import train_test_split\n",
                        "from xgboost import XGBClassifier\n",
                        "frame = pd.read_csv('data.csv')\n",
                        "train_test_split(frame)\n",
                        "model = XGBClassifier()\n",
                        "layer = torch.nn.Linear(2, 1)\n",
                    ],
                },
                {
                    "cell_type": "code",
                    "source": ["%%bash\n", "pip install numpy\n"],
                },
            ]
        }
        raw_notebook = json.dumps(notebook).encode("utf-8")
        self.assertGreater(len(raw_notebook), 100_000)

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            notebook_path = root / "analysis.ipynb"
            notebook_path.write_bytes(raw_notebook)
            result = RepoIngestor(root / "repos")._scan_files(
                "example/analysis",
                "https://github.com/example/analysis",
                "example",
                "analysis",
                "main",
                root,
            )

            self.assertEqual([item[0] for item in result.selected_files], ["analysis.ipynb"])
            self.assertNotIn("analysis.ipynb", result.skeletonized_paths)
            self.assertEqual(result.skipped_count, 0)
            code = result.normalized_sources["analysis.ipynb"]
            self.assertIn("# %% cell_1", code)
            self.assertIn("# [ipython-magic] %matplotlib inline", code)
            self.assertIn("# [ipython-magic] !pip install pandas", code)
            self.assertIn("# [ipython-magic] %%time", code)
            self.assertIn("# [ipython-magic] pip install numpy", code)
            self.assertEqual(result.markdown_headers["analysis.ipynb"], ["Modeling results", "Training"])

            records, _, _, parse_stats = CodeParser().parse_repo(
                result.selected_files,
                source_texts=result.normalized_sources,
                markdown_headers=result.markdown_headers,
            )
            self.assertEqual(parse_stats["skipped"], 0)
            self.assertEqual(records[0]["imports"][:3], ["pandas", "torch.nn", "sklearn.model_selection"])
            self.assertTrue(any(call.endswith("XGBClassifier") for call in records[0]["metadata"]["key_calls"]))
            self.assertIn("pandas.read_csv", records[0]["metadata"]["key_calls"])
            self.assertEqual(records[0]["metadata"]["markdown_headers"], ["Modeling results", "Training"])

            headers, normalized_code, _ = RepoIngestor._normalize_notebook(raw_notebook)
            cells = headers.get("cells")
            if not isinstance(cells, list) or len(cells) <= 1 or not isinstance(cells[1], dict):
                self.fail("Normalized notebook cells have an unexpected structure.")
            self.assertEqual(cells[1].get("outputs"), [])
            self.assertIsNone(cells[1].get("execution_count"))
            self.assertNotIn("A" * 1000, json.dumps(headers))
            self.assertTrue(normalized_code)

    def test_oversized_python_file_is_indexed_as_ast_skeleton(self) -> None:
        source = (
            "import os\n"
            "def outer(value: int) -> int:\n"
            "    import json\n"
            "    def nested():\n"
            "        return json.dumps(value)\n"
            "    return nested()\n"
            "class Model(BaseModel):\n"
            "    def predict(self, item):\n"
            "        return item\n"
            + ("# bounded prompt, full source remains local\n" * 4000)
        )
        self.assertGreater(len(source.encode()), 100_000)

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source_path = root / "large.py"
            source_path.write_text(source, encoding="utf-8")
            result = RepoIngestor(root / "repos")._scan_files(
                "example/large",
                "https://github.com/example/large",
                "example",
                "large",
                "main",
                root,
            )
            self.assertEqual(result.skeletonized_paths, {"large.py"})
            records, symbols, _, stats = CodeParser().parse_repo(
                result.selected_files,
                skeletonized_paths=result.skeletonized_paths,
            )

        self.assertEqual(stats["skeletonized"], 1)
        self.assertTrue(any("os" in imported for imported in records[0]["imports"]))
        self.assertFalse(any("json" in imported for imported in records[0]["imports"]))
        self.assertEqual(records[0]["metadata"]["skeletonized"], True)
        self.assertEqual([symbol["name"] for symbol in symbols], ["outer", "Model"])
        self.assertEqual(symbols[0]["signature"], "def outer(value: int) -> int:")
        self.assertEqual(symbols[0]["calls"], [])

    def test_production_signals_include_test_dependencies_and_infrastructure(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "test_parser.py").write_text("assert 1 == 1\nassert True\n", encoding="utf-8")
            (root / "module_test.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
            (root / "sample.test.ts").write_text("assert(value)\n", encoding="utf-8")
            (root / "requirements.txt").write_text("pandas>=2\nscikit-learn==1.5\n", encoding="utf-8")
            (root / "package.json").write_text(
                json.dumps({"dependencies": {"react": "^18"}, "devDependencies": {"vitest": "^2"}}),
                encoding="utf-8",
            )
            (root / "Dockerfile").write_text("FROM python:3.11\n", encoding="utf-8")
            (root / "docker-compose.yml").write_text("services: {}\n", encoding="utf-8")
            (root / ".env.example").write_text("API_KEY=\n", encoding="utf-8")
            workflow = root / ".github" / "workflows"
            workflow.mkdir(parents=True)
            (workflow / "ci.yml").write_text("name: CI\n", encoding="utf-8")

            signals = RepoIngestor._collect_production_signals(root)

        self.assertEqual(signals["test_file_count"], 3)
        self.assertEqual(signals["test_assertion_count"], 4)
        self.assertEqual(signals["dependencies"], ["pandas", "react", "scikit-learn", "vitest"])
        self.assertEqual(
            signals["infrastructure"],
            {
                "dockerfile": True,
                "docker_compose": True,
                "github_workflows": True,
                "env_example": True,
            },
        )

    def test_dependency_reader_ignores_unexpected_manifest_shapes(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "package.json"
            path.write_text(json.dumps(["not", "an", "object"]), encoding="utf-8")
            self.assertEqual(RepoIngestor._read_dependencies(path), [])

    def test_internal_imports_record_module_in_degree(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            entry = root / "main.py"
            core = root / "core.py"
            entry.write_text("from core import helper\nhelper()\n", encoding="utf-8")
            core.write_text("def helper():\n    return True\n", encoding="utf-8")

            records, _, _, _ = CodeParser().parse_repo([
                ("main.py", entry, "python"),
                ("core.py", core, "python"),
            ])

        core_record = next(record for record in records if record["rel_path"] == "core.py")
        self.assertEqual(core_record["metadata"]["in_degree"], 1)

    def test_notebook_metadata_survives_sqlite_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            database = LocalDB(Path(temp_dir) / "analysis.sqlite")
            try:
                database.upsert_repo(
                    repo_id="example/notebook",
                    url="https://github.com/example/notebook",
                    owner="example",
                    name="notebook",
                    branch="main",
                    total_files_found=1,
                    analyzed_files=1,
                    total_loc=2,
                    languages={"python": 2},
                    caveats=[],
                )
                database.save_parsed_files(
                    "example/notebook",
                    [{
                        "rel_path": "analysis.ipynb",
                        "language": "python",
                        "loc": 2,
                        "complexity": 1,
                        "is_entrypoint": True,
                        "centrality": 0.0,
                        "imports": ["pandas"],
                        "content_hash": "abc",
                        "metadata": {
                            "markdown_headers": ["Training"],
                            "key_calls": ["pandas.read_csv"],
                            "skeletonized": False,
                            "in_degree": 2,
                        },
                    }],
                    [],
                )
                file = database.get_top_files("example/notebook")[0]
            finally:
                database.close()

        self.assertEqual(file["metadata"]["markdown_headers"], ["Training"])
        self.assertEqual(file["metadata"]["key_calls"], ["pandas.read_csv"])
        self.assertEqual(file["metadata"]["in_degree"], 2)


class DownloadTimeoutTests(unittest.TestCase):
    def test_archive_download_uses_configured_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            zip_path = root / "repo.zip"
            zip_path.write_bytes(b"x" * 201)
            ingestor = RepoIngestor(root, download_timeout_seconds=420)

            with patch("src.ingestor.subprocess.run") as run:
                run.return_value.returncode = 0
                run.return_value.stderr = ""
                self.assertEqual(ingestor._download_zip_via_curl("example", "repo", zip_path), "main")

            command = run.call_args.args[0]
            self.assertEqual(command[command.index("--max-time") + 1], "420")


class JudgeScoringTests(unittest.TestCase):
    def test_bare_web_domains_are_not_reported_as_invalid_citations(self) -> None:
        valid, invalid = verify_citations(
            "Sources: `github.com`, `supabase.co`, `rbi.org.in`, `src/main.py:build`, `missing.py`.",
            {"src/main.py", "src/main.py:build"},
            set(),
        )

        self.assertEqual(valid, ["src/main.py:build"])
        self.assertEqual(invalid, ["missing.py"])

    def test_numeric_scores_override_model_winners_and_ties_are_explicit(self) -> None:
        verdict = finalize_judge_scores({
            "winner_overall": "repo_b",
            "winner_usecase": "repo_a",
            "scores": {
                "repo_a": {
                    "usecase_impact": 7,
                    "technical_implementation": 9,
                    "code_quality": 8,
                    "evidence_rigor": 7,
                    "total": 1,
                },
                "repo_b": {
                    "usecase_impact": 7,
                    "technical_implementation": 6,
                    "code_quality": 7,
                    "evidence_rigor": 6,
                    "total": 40,
                },
            },
        })

        self.assertEqual(verdict["winner_usecase"], "tie")
        self.assertEqual(verdict["winner_overall"], "repo_a")
        self.assertEqual(verdict["scores"]["repo_a"]["total"], 31)
        self.assertEqual(verdict["scores"]["repo_b"]["total"], 26)
        self.assertEqual(verdict["category_winners"]["usecase_impact"], "tie")

    def test_later_round_prompt_receives_previously_cited_symbols(self) -> None:
        llm = NemotronClient(api_key="", base_url="", model_id="test", dry_run=True)
        debater_prompts: list[str] = []

        def fake_chat(system: str, user: str, **kwargs: object) -> LLMResult:
            _ = kwargs
            if "neutral Principal Engineer" in system:
                content = json.dumps({
                    "scores": {
                        "repo_a": {"usecase_impact": 7, "technical_implementation": 7, "code_quality": 7, "evidence_rigor": 7},
                        "repo_b": {"usecase_impact": 6, "technical_implementation": 6, "code_quality": 6, "evidence_rigor": 6},
                    },
                })
            else:
                debater_prompts.append(user)
                content = "Evidence: `src/core.py:build`."
            return LLMResult(content, "", 0, 0, 0.0)

        with patch.object(llm, "chat", side_effect=fake_chat):
            graph = build_debate_graph(llm)
            graph.invoke({
                "run_id": "test",
                "repo_a_id": "example/a",
                "repo_b_id": "example/b",
                "dossier_a": "A dossier",
                "dossier_b": "B dossier",
                "evidence_a": {"src/core.py", "src/core.py:build"},
                "evidence_b": set(),
                "round_num": 1,
                "max_rounds": 2,
                "turns": [],
                "cited_symbols": {"A": [], "B": []},
                "verdict": {},
            })

        self.assertIn("SYMBOLS YOU ALREADY CITED: src/core.py:build", debater_prompts[2])


class PdfSanitizationTests(unittest.TestCase):
    def test_pdf_text_sanitizer_removes_math_and_markdown_delimiters(self) -> None:
        self.assertEqual(_esc("$cx=4$ and `file.py` and **bold**"), "cx=4 and file.py and bold")
        self.assertEqual(_esc(r"\(x=1\) and $$y=2$$"), "x=1 and y=2")
        self.assertEqual(_esc("$44/46$"), "44/&#8203;46")

    def test_pdf_has_executive_sections_without_telemetry_or_truncation(self) -> None:
        long_citation = "nested/" + ("very_long_module_name/" * 12) + "module.py:long_symbol_name"
        repo = {
            "repo_id": "example/repo",
            "branch": "main",
            "analyzed_files": 2,
            "total_files_found": 2,
            "total_loc": 20,
            "languages": {"python": 20},
            "caveats": [],
            "rollup": {
                "real_world_usecase": "Complete use case description with no truncation.",
                "target_users": "Analysts and engineers.",
                "architecture_overview": "A layered application with ingestion, analysis, and reporting modules.",
                "tech_stack": ["Python", "ReportLab"],
                "notable_strengths": [f"**Evidence traceability:** Uses `{long_citation}` for its core workflow."],
                "technical_gaps_or_risks": ["Limited external validation."],
            },
        }
        verdict = {
            "winner_overall": "tie",
            "winner_usecase": "tie",
            "winner_technical": "tie",
            "category_winners": {
                "usecase_impact": "tie",
                "technical_implementation": "tie",
                "code_quality": "repo_a",
                "evidence_rigor": "repo_b",
            },
            "scores": {"repo_a": {}, "repo_b": {}},
            "decisive_evidence": [{
                "repo": "repo_a",
                "citation": long_citation,
                "why_it_mattered": "This was the decisive implementation detail.",
            }],
            "caveats": [],
        }
        telemetry = {
            "model_id": "custom/test-model",
            "total_calls": 1,
            "prompt_tokens": 10,
            "completion_tokens": 10,
            "avg_latency_s": 0.2,
        }
        captured: dict[str, list[object]] = {}

        def capture_build(
            _document: SimpleDocTemplate,
            story: list[object],
            *_args: object,
            **_kwargs: object,
        ) -> None:
            _ = (_document, _args, _kwargs)
            captured["story"] = list(story)

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "report.pdf"
            repo_b = {**repo, "repo_id": "example/other"}
            with patch.object(SimpleDocTemplate, "build", capture_build):
                generate_pdf_report(output_path, repo, repo_b, [], verdict, telemetry)
            self.assertFalse(output_path.exists())

            generate_pdf_report(output_path, repo, repo_b, [], verdict, telemetry)
            self.assertTrue(output_path.read_bytes().startswith(b"%PDF-"))
            page_count = len(re.findall(rb"/Type\s*/Page\b", output_path.read_bytes()))
            self.assertGreater(page_count, 0)
            self.assertLessEqual(page_count, 4)

        def collect_text(flowables: list[object]) -> str:
            text = []
            for flowable in flowables:
                if isinstance(flowable, Paragraph):
                    text.append(flowable.text)
                elif isinstance(flowable, Table):
                    text.append(collect_text(getattr(flowable, "_cellvalues", [])))
                elif isinstance(flowable, list):
                    text.append(collect_text(flowable))
            return "\n".join(text)

        rendered_text = collect_text(captured["story"])
        readable_text = rendered_text.replace("&#8203;", "")
        self.assertIn("RepoDebate AI — Executive Report", rendered_text)
        self.assertIn("Comprehensive Executive Summary", rendered_text)
        self.assertIn("Quick Comparison", rendered_text)
        self.assertIn("Repository Profiles", rendered_text)
        self.assertIn("Judge Details", rendered_text)
        self.assertNotIn("custom/test-model", rendered_text)
        self.assertIn("TIE", rendered_text)
        self.assertIn("example/repo", readable_text)
        self.assertIn("example/other", readable_text)
        self.assertNotIn("30B-A3B MoE model", rendered_text)
        self.assertIn(long_citation, readable_text)
        self.assertNotIn("$", readable_text)
        self.assertNotIn("...", readable_text)
        self.assertNotIn("Evidence highlights", rendered_text)
        self.assertNotIn("Full Debate Transcript", rendered_text)
        self.assertNotIn("Telemetry & Limitations", rendered_text)

        tables = [
            flowable
            for flowable in captured["story"]
            if isinstance(flowable, Table)
        ]
        self.assertEqual(len(tables), 3)
        for table in tables:
            widths = getattr(table, "_colWidths", [])
            self.assertAlmostEqual(sum(widths), 178 * 72 / 25.4, places=2)
            for row in getattr(table, "_cellvalues", []):
                for cell in row:
                    self.assertIsInstance(cell, Paragraph)


if __name__ == "__main__":
    unittest.main()
