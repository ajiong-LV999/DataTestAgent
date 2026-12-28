"""Application settings loaded from environment variables or .env file."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_project_root() -> Path:
    # src/datascope/core/config.py -> project root is 4 levels up
    return Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="DATASCOPE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    project_root: Path = Field(default_factory=_default_project_root)
    llm_mode: Literal["mock", "openai"] = "mock"
    llm_api_key: str = ""
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.1

    data_dir: Path = Field(default_factory=lambda: _default_project_root() / "runtime_data")
    trace_dir: Path = Field(
        default_factory=lambda: _default_project_root() / "runtime_data" / "traces"
    )

    max_graph_steps: int = 12
    max_tool_calls: int = 20
    tool_timeout_seconds: float = 10.0

    patrol_cron_hour: int = 8
    patrol_cron_minute: int = 30

    @property
    def config_dir(self) -> Path:
        return self.project_root / "config"

    @property
    def lineage_path(self) -> Path:
        return self.config_dir / "lineage.yaml"

    @property
    def sop_knowledge_path(self) -> Path:
        return self.config_dir / "sop_knowledge.json"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "bigdata_platform.db"

    @property
    def sig_dir(self) -> Path:
        return self.data_dir / "raw_sig_server"

    @property
    def log_dir(self) -> Path:
        return self.data_dir / "container_logs"

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        self.sig_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_dirs()
    return settings
