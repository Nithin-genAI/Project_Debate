from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import re
import shutil
import subprocess
import zipfile

SKIP_DIRS = {
    ".git", ".github", "node_modules", "dist", "build", "out", "target",
    "__pycache__", ".venv", "venv", "env", ".mypy_cache", ".pytest_cache",
    ".tox", "vendor", "third_party", "coverage", ".next", ".nuxt", "Pods",
}

SKIP_FILES = {
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock",
    "Cargo.lock", "Gemfile.lock", "composer.lock", "uv.lock", "go.sum",
}

CODE_EXTS = {
    ".py": "python", ".js": "javascript", ".mjs": "javascript", ".cjs": "javascript",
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


def parse_github_ref(raw: str) -> tuple[str, str, str]:
    cleaned = raw.strip().rstrip("/")
    cleaned = re.sub(r"\.git$", "", cleaned)
    m = re.match(r"^(?:https?://github\.com/)?([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)$", cleaned)
    if not m:
        raise ValueError(f"Invalid GitHub repo reference: {raw!r}. Use 'owner/repo' or full GitHub URL.")
    owner, name = m.group(1), m.group(2)
    return owner, name, f"https://github.com/{owner}/{name}"


class RepoIngestor:
    def __init__(self, repos_dir: Path, max_file_bytes: int = 100_000, max_files: int = 200):
        self.repos_dir = repos_dir
        self.max_file_bytes = max_file_bytes
        self.max_files = max_files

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
        for branch in branches:
            zip_url = f"https://github.com/{owner}/{name}/archive/refs/heads/{branch}.zip"
            proc = subprocess.run(
                ["curl", "-fsSL", "--retry", "2", "--max-time", "60", "-o", str(zip_path), zip_url],
                capture_output=True,
                text=True,
            )
            if proc.returncode == 0 and zip_path.exists() and zip_path.stat().st_size > 200:
                return branch
            last_err = proc.stderr.strip() or f"HTTP failure for branch '{branch}'"
            zip_path.unlink(missing_ok=True)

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
        total_found = 0
        skipped_large = 0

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
            if size == 0 or size > self.max_file_bytes:
                skipped_large += 1
                continue

            depth = len(path.relative_to(root_dir).parts)
            is_test = int(any(tok in rel.lower() for tok in ("test", "spec", "fixture", "example", "benchmark")))
            priority = is_test * 100 + depth
            candidates.append((priority, rel, path, lang))

        candidates.sort(key=lambda x: (x[0], x[1]))
        if len(candidates) > self.max_files:
            caveats.append(f"Capped analysis at {self.max_files} of {total_found} source files (prioritized core non-test modules).")
            candidates = candidates[: self.max_files]
        if skipped_large:
            caveats.append(f"Skipped {skipped_large} empty or >{self.max_file_bytes // 1000}KB source files.")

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
        )
