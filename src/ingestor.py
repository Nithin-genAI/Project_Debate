from __future__ import annotations
from dataclasses import dataclass
import ast
import json
from pathlib import Path
import re
import shutil
import subprocess
import zipfile

SKIP_DIRS = {
    ".git", ".github", "node_modules", "dist", "build", "out", "target",
    "__pycache__", ".venv", "venv", "env", ".mypy_cache", ".pytest_cache",
    ".tox", "vendor", "third_party", "coverage", ".next", ".nuxt", "Pods",
    ".ipynb_checkpoints",
}

SKIP_FILES = {
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock",
    "Cargo.lock", "Gemfile.lock", "composer.lock", "uv.lock", "go.sum",
}

CODE_EXTS = {
    ".py": "python", ".ipynb": "python", ".js": "javascript", ".mjs": "javascript", ".cjs": "javascript",
    ".ts": "typescript", ".tsx": "tsx", ".jsx": "javascript",
    ".go": "go", ".rs": "rust", ".java": "java", ".kt": "kotlin",
    ".c": "c", ".h": "c", ".cpp": "cpp", ".cc": "cpp", ".hpp": "cpp",
    ".cs": "c_sharp", ".rb": "ruby", ".php": "php", ".swift": "swift",
}

META_NAMES = {
    "readme.md", "readme.rst", "readme.txt", "pyproject.toml", "setup.py",
    "package.json", "cargo.toml", "go.mod", "dockerfile", "makefile",
    "docker-compose.yml", "docker-compose.yaml",
}


@dataclass
class IngestResult:
    repo_id: str
    url: str
    owner: str
    name: str
    branch: str
    root_dir: Path
    selected_files: list[tuple[str, Path, str]]  # (rel_path, abs_path, language)
    meta_files: dict[str, str]                   # rel_path -> truncated text
    total_files_found: int
    caveats: list[str]
    normalized_sources: dict[str, str]
    markdown_headers: dict[str, list[str]]
    skeletonized_paths: set[str]
    skipped_count: int
    production_signals: dict[str, object]


IMAGE_MIME_RE = re.compile(r"^image/(?:png|jpeg|jpg|gif|webp|svg\+xml)$", re.IGNORECASE)
MAGIC_LINE_RE = re.compile(r"^\s*(?:%|!)(?!\[ipython-magic\])")
NON_PYTHON_CELL_MAGIC_RE = re.compile(
    r"^\s*%%(?:bash|sh|script|sql|html|latex|javascript|js|writefile)\b",
    re.IGNORECASE,
)
DATA_URI_RE = re.compile(r"data:image/[^;]+;base64,[A-Za-z0-9+/=\r\n]+", re.IGNORECASE)
TEST_FILE_RE = re.compile(
    r"(?:^|/)test_[^/]+\.py$|(?:^|/)[^/]+_test\.py$|"
    r"(?:^|/)[^/]+\.(?:test|spec)\.(?:ts|tsx|js|jsx)$",
    re.IGNORECASE,
)


class RepositoryNotFoundError(RuntimeError):
    pass


def parse_github_ref(raw: str) -> tuple[str, str, str]:
    cleaned = raw.strip().rstrip("/")
    cleaned = re.sub(r"\.git$", "", cleaned)
    m = re.match(r"^(?:https?://github\.com/)?([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)$", cleaned)
    if not m:
        raise ValueError(f"Invalid GitHub repo reference: {raw!r}. Use 'owner/repo' or full GitHub URL.")
    owner, name = m.group(1), m.group(2)
    return owner, name, f"https://github.com/{owner}/{name}"


class RepoIngestor:
    def __init__(
        self,
        repos_dir: Path,
        max_file_bytes: int = 100_000,
        max_files: int = 200,
        download_timeout_seconds: int = 300,
    ):
        self.repos_dir = repos_dir
        self.max_file_bytes = max_file_bytes
        self.max_files = max_files
        self.download_timeout_seconds = download_timeout_seconds

    def ingest(self, repo_ref: str, refresh: bool = False) -> IngestResult:
        owner, name, url = parse_github_ref(repo_ref)
        repo_id = f"{owner}/{name}"
        target_dir = self.repos_dir / f"{owner}__{name}"
        zip_path = self.repos_dir / f"{owner}__{name}.zip"

        branch = "main"
        if refresh and target_dir.exists():
            shutil.rmtree(target_dir)

        if not target_dir.exists():
            branch = self._download_zip_via_curl(owner, name, zip_path)
            self._safe_extract(zip_path, target_dir)
            zip_path.unlink(missing_ok=True)
        else:
            marker = target_dir / ".branch"
            if marker.exists():
                branch = marker.read_text(encoding="utf-8").strip() or "main"

        root_dir = self._unwrap_single_root(target_dir)
        (target_dir / ".branch").write_text(branch, encoding="utf-8")

        return self._scan_files(repo_id, url, owner, name, branch, root_dir)

    def _download_zip_via_curl(self, owner: str, name: str, zip_path: Path) -> str:
        branches = ["main", "master"]
        last_err = ""
        all_branches_not_found = True
        for branch in branches:
            zip_url = f"https://github.com/{owner}/{name}/archive/refs/heads/{branch}.zip"
            proc = subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "2",
                    "--max-time",
                    str(self.download_timeout_seconds),
                    "-o",
                    str(zip_path),
                    zip_url,
                ],
                capture_output=True,
                text=True,
            )
            if proc.returncode == 0 and zip_path.exists() and zip_path.stat().st_size > 200:
                return branch
            last_err = proc.stderr.strip() or f"HTTP failure for branch '{branch}'"
            all_branches_not_found &= bool(
                re.search(r"returned error:\s*404\b", proc.stderr, re.IGNORECASE)
            )
            zip_path.unlink(missing_ok=True)

        if all_branches_not_found:
            raise RepositoryNotFoundError(
                f"{owner}/{name} was not found or is private, or has neither a main nor master branch."
            )
        raise RuntimeError(
            f"Failed to download {owner}/{name} via curl (tried main/master): {last_err}"
        )

    @staticmethod
    def _safe_extract(zip_path: Path, dest: Path) -> None:
        dest.mkdir(parents=True, exist_ok=True)
        dest_resolved = dest.resolve()
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.infolist():
                out_path = (dest / member.filename).resolve()
                if not str(out_path).startswith(str(dest_resolved)):
                    continue
                zf.extract(member, dest)

    @staticmethod
    def _unwrap_single_root(target_dir: Path) -> Path:
        entries = [p for p in target_dir.iterdir() if p.name != ".branch"]
        if len(entries) == 1 and entries[0].is_dir():
            return entries[0]
        return target_dir

    def _scan_files(
        self,
        repo_id: str,
        url: str,
        owner: str,
        name: str,
        branch: str,
        root_dir: Path,
    ) -> IngestResult:
        caveats = ["GitHub archive ZIPs exclude git submodules and commit history."]
        candidates: list[tuple[int, str, Path, str]] = []
        meta_files: dict[str, str] = {}
        normalized_sources: dict[str, str] = {}
        markdown_headers: dict[str, list[str]] = {}
        skeletonized_paths: set[str] = set()
        total_found = 0
        skipped_count = 0

        for path in sorted(root_dir.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(root_dir).as_posix()
            parts = set(path.relative_to(root_dir).parts[:-1])
            if parts & SKIP_DIRS:
                continue
            fname = path.name
            if fname in SKIP_FILES or fname.endswith(".min.js") or fname.endswith(".min.css"):
                continue

            size = path.stat().st_size
            if fname.lower() in META_NAMES and size <= 60_000:
                try:
                    meta_files[rel] = path.read_text(encoding="utf-8", errors="ignore")[:8000]
                except OSError:
                    pass

            lang = CODE_EXTS.get(path.suffix.lower())
            if not lang:
                continue
            total_found += 1

            try:
                raw_bytes = path.read_bytes()
            except OSError:
                skipped_count += 1
                continue

            if path.suffix.lower() == ".ipynb":
                try:
                    notebook, code, headers = self._normalize_notebook(raw_bytes)
                except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError):
                    skipped_count += 1
                    continue
                normalized_size = len(json.dumps(notebook, ensure_ascii=False).encode("utf-8"))
                normalized_sources[rel] = code
                markdown_headers[rel] = headers
                if not code.strip() and not headers:
                    skipped_count += 1
                    continue
                if normalized_size > self.max_file_bytes:
                    skeletonized_paths.add(rel)
            else:
                if not raw_bytes or not raw_bytes.strip():
                    skipped_count += 1
                    continue
                if self._is_binary(raw_bytes) or self._is_minified(path, raw_bytes):
                    skipped_count += 1
                    continue
                if size > self.max_file_bytes:
                    skeletonized_paths.add(rel)

            depth = len(path.relative_to(root_dir).parts)
            is_test = int(any(tok in rel.lower() for tok in ("test", "spec", "fixture", "example", "benchmark")))
            priority = is_test * 100 + depth
            candidates.append((priority, rel, path, lang))

        candidates.sort(key=lambda x: (x[0], x[1]))
        if len(candidates) > self.max_files:
            caveats.append(f"Capped analysis at {self.max_files} of {total_found} source files (prioritized core non-test modules).")
            candidates = candidates[: self.max_files]
        skeletonized_paths.intersection_update(rel for _, rel, _, _ in candidates)
        if skeletonized_paths:
            caveats.append(f"AST skeletonized {len(skeletonized_paths)} source files above the {self.max_file_bytes // 1000}KB normalized-size limit.")
        if skipped_count:
            caveats.append(f"Skipped {skipped_count} empty, binary, minified, unreadable, or invalid notebook files.")

        selected = [(rel, p, lang) for _, rel, p, lang in candidates]
        return IngestResult(
            repo_id=repo_id,
            url=url,
            owner=owner,
            name=name,
            branch=branch,
            root_dir=root_dir,
            selected_files=selected,
            meta_files=meta_files,
            total_files_found=total_found,
            caveats=caveats,
            normalized_sources=normalized_sources,
            markdown_headers=markdown_headers,
            skeletonized_paths=skeletonized_paths,
            skipped_count=skipped_count,
            production_signals=self._collect_production_signals(root_dir),
        )

    @classmethod
    def _normalize_notebook(cls, raw_bytes: bytes) -> tuple[dict[str, object], str, list[str]]:
        notebook = json.loads(raw_bytes.decode("utf-8"))
        if not isinstance(notebook, dict) or not isinstance(notebook.get("cells"), list):
            raise ValueError("Invalid Jupyter notebook structure.")

        code_cells: list[str] = []
        markdown_headers: list[str] = []
        for index, cell in enumerate(notebook["cells"]):
            if not isinstance(cell, dict):
                continue
            cell_type = cell.get("cell_type")
            source = cell.get("source", "")
            if isinstance(source, list):
                source = "".join(str(part) for part in source)
            elif not isinstance(source, str):
                source = ""
            source = DATA_URI_RE.sub("[image omitted]", source)
            cell["source"] = source.splitlines(keepends=True)
            cell["outputs"] = []
            cell["execution_count"] = None

            if cell_type == "code":
                cell.pop("attachments", None)
                code_cells.append(f"# %% cell_{index}\n{cls._neutralize_magics(source)}")
            elif cell_type == "markdown":
                markdown_headers.extend(
                    match.group(1).strip()
                    for line in source.splitlines()
                    if (match := re.match(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$", line))
                )
                cell.pop("attachments", None)
            cls._strip_image_fields(cell)

        cls._strip_image_fields(notebook)
        code = "\n\n".join(code_cells)
        return notebook, code, markdown_headers

    @staticmethod
    def _neutralize_magics(source: str) -> str:
        normalized: list[str] = []
        in_non_python_cell_magic = False
        for line in source.splitlines():
            if NON_PYTHON_CELL_MAGIC_RE.match(line):
                in_non_python_cell_magic = True
            if in_non_python_cell_magic or MAGIC_LINE_RE.match(line):
                normalized.append(f"# [ipython-magic] {line}")
            else:
                normalized.append(line)
        return "\n".join(normalized) + ("\n" if source.endswith(("\n", "\r")) else "")

    @classmethod
    def _strip_image_fields(cls, value: object) -> None:
        if isinstance(value, dict):
            for key in list(value):
                if IMAGE_MIME_RE.match(str(key)):
                    del value[key]
                else:
                    cls._strip_image_fields(value[key])
        elif isinstance(value, list):
            for item in value:
                cls._strip_image_fields(item)
        elif isinstance(value, str):
            return

    @staticmethod
    def _is_binary(raw_bytes: bytes) -> bool:
        if b"\x00" in raw_bytes:
            return True
        sample = raw_bytes[:8192]
        control_bytes = sum(byte < 9 or 13 < byte < 32 for byte in sample)
        return bool(sample) and control_bytes / len(sample) > 0.05

    @staticmethod
    def _is_minified(path: Path, raw_bytes: bytes) -> bool:
        if path.suffix.lower() not in {".js", ".mjs", ".cjs", ".css"}:
            return False
        sample = raw_bytes[:20_000]
        lines = sample.splitlines()
        return len(sample) > 10_000 and len(lines) <= 2

    @classmethod
    def _collect_production_signals(cls, root_dir: Path) -> dict[str, object]:
        test_files: list[Path] = []
        for path in root_dir.rglob("*"):
            if not path.is_file():
                continue
            rel = path.relative_to(root_dir).as_posix()
            parts = set(path.relative_to(root_dir).parts[:-1])
            if parts & SKIP_DIRS:
                continue
            if TEST_FILE_RE.search(rel):
                test_files.append(path)

        assert_statements = 0
        for path in test_files:
            if path.suffix.lower() != ".py":
                try:
                    content = path.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                assert_statements += len(re.findall(r"\bassert\b", content))
                continue
            try:
                tree = ast.parse(path.read_text(encoding="utf-8", errors="ignore"))
            except (OSError, SyntaxError):
                continue
            assert_statements += sum(isinstance(node, ast.Assert) for node in ast.walk(tree))

        dependencies: list[str] = []
        for path in root_dir.rglob("*"):
            if not path.is_file() or path.name.lower() not in {"requirements.txt", "pyproject.toml", "package.json"}:
                continue
            parts = set(path.relative_to(root_dir).parts[:-1])
            if parts & SKIP_DIRS:
                continue
            dependencies.extend(cls._read_dependencies(path))

        dependencies = sorted(set(dependencies), key=str.casefold)[:50]
        relative_files = {
            path.relative_to(root_dir).as_posix().lower()
            for path in root_dir.rglob("*")
            if path.is_file()
        }
        return {
            "test_file_count": len(test_files),
            "test_assertion_count": assert_statements,
            "dependencies": dependencies,
            "infrastructure": {
                "dockerfile": any(Path(name).name == "dockerfile" for name in relative_files),
                "docker_compose": any(Path(name).name.startswith("docker-compose") for name in relative_files),
                "github_workflows": any(name.startswith(".github/workflows/") for name in relative_files),
                "env_example": ".env.example" in relative_files,
            },
        }

    @staticmethod
    def _read_dependencies(path: Path) -> list[str]:
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            return []

        if path.name.lower() == "requirements.txt":
            dependencies = []
            for line in text.splitlines():
                line = line.split("#", 1)[0].strip()
                match = re.match(r"([A-Za-z0-9][A-Za-z0-9_.-]*)", line)
                if match and not line.startswith("-"):
                    dependencies.append(match.group(1))
            return dependencies

        if path.name.lower() == "package.json":
            try:
                manifest = json.loads(text)
            except json.JSONDecodeError:
                return []
            if not isinstance(manifest, dict):
                return []
            dependencies = []
            for section in ("dependencies", "devDependencies", "peerDependencies"):
                section_data = manifest.get(section)
                if isinstance(section_data, dict):
                    dependencies.extend(str(name) for name in section_data)
            return dependencies

        try:
            import tomllib

            manifest = tomllib.loads(text)
        except (ImportError, ValueError):
            return []
        project = manifest.get("project")
        if not isinstance(project, dict):
            project = {}
        raw_dependencies = project.get("dependencies")
        dependencies = list(raw_dependencies) if isinstance(raw_dependencies, list) else []
        optional_dependencies = project.get("optional-dependencies")
        if isinstance(optional_dependencies, dict):
            dependencies.extend(
                name
                for group in optional_dependencies.values()
                if isinstance(group, list)
                for name in group
            )
        tool = manifest.get("tool")
        poetry = tool.get("poetry") if isinstance(tool, dict) else {}
        if not isinstance(poetry, dict):
            poetry = {}
        for section in ("dependencies", "dev-dependencies"):
            section_data = poetry.get(section)
            if isinstance(section_data, dict):
                dependencies.extend(section_data.keys())
        return [re.split(r"[\[<>=!~;\s]", str(name), maxsplit=1)[0] for name in dependencies]
