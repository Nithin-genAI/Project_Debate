from dataclasses import dataclass
from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    nvidia_api_key: str = os.getenv("NVIDIA_API_KEY", "")
    nvidia_base_url: str = os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1")
    model_id: str = os.getenv("MODEL_ID", "nvidia/nemotron-3.5-lightning-30b-a3b")

    rate_limit_rpm: int = int(os.getenv("RATE_LIMIT_RPM", "35"))
    nim_max_tokens: int = int(os.getenv("NIM_MAX_TOKENS", "8192"))
    max_file_bytes: int = int(os.getenv("MAX_FILE_BYTES", "100000"))
    max_files_per_repo: int = int(os.getenv("MAX_FILES_PER_REPO", "200"))
    github_download_timeout_seconds: int = int(os.getenv("GITHUB_DOWNLOAD_TIMEOUT_SECONDS", "300"))
    top_k_summarize: int = int(os.getenv("TOP_K_SUMMARIZE", "18"))
    summary_batch_size: int = int(os.getenv("SUMMARY_BATCH_SIZE", "3"))
    debate_rounds: int = int(os.getenv("DEBATE_ROUNDS", "4"))

    data_dir: Path = Path(os.getenv("DATA_DIR", "data"))
    output_dir: Path = Path(os.getenv("OUTPUT_DIR", "reports"))

    @property
    def db_path(self) -> Path:
        return self.data_dir / "repo_debate.sqlite"

    @property
    def repos_dir(self) -> Path:
        return self.data_dir / "repos"


def get_settings() -> Settings:
    s = Settings()
    s.data_dir.mkdir(parents=True, exist_ok=True)
    s.repos_dir.mkdir(parents=True, exist_ok=True)
    s.output_dir.mkdir(parents=True, exist_ok=True)
    return s
