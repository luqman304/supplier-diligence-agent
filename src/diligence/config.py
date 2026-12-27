"""Runtime settings, read from the environment or a local .env file."""

from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    anthropic_api_key: SecretStr | None = None
    agent_model: str = "claude-haiku-5-5"
    agent_effort: str = "low"
    judge_model: str = "claude-sonnet-5-6"

    data_dir: Path = Path("data")
    # Published weekly by .github/workflows/data.yml
    contracts_url: str = (
        "https://github.com/luqman304/supplier-diligence-agent/releases/download/data-latest/contracts.parquet"
    )

    # Limits that keep a public deployment affordable
    max_tool_calls: int = 10
    daily_budget_usd: float = 1.0
    runs_per_ip_per_hour: int = 6
    max_concurrent_runs: int = 2

    @property
    def contracts_path(self) -> Path:
        return self.data_dir / "contracts.parquet"

    @property
    def runs_db(self) -> Path:
        return self.data_dir / "runs.db"

    @property
    def checkpoint_db(self) -> Path:
        return self.data_dir / "checkpoints.db"


@lru_cache
def get_settings() -> Settings:
    return Settings()
