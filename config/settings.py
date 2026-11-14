"""Central configuration for AdaptiveTutor.

Values come from environment variables (optionally loaded from a ``.env`` file at
the project root). No credentials are stored in source code and no paid API is
required: the default provider is a local Ollama server, and a deterministic
``mock`` provider exists for offline use and tests.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
CONFIG_DIR: Path = PROJECT_ROOT / "config"
PROMPTS_DIR: Path = CONFIG_DIR / "prompts"
DATA_DIR: Path = PROJECT_ROOT / "data"
DOMAIN_DIR: Path = DATA_DIR / "domain"
EVALUATION_DIR: Path = DATA_DIR / "evaluation"
PROFILES_PATH: Path = DATA_DIR / "synthetic_students" / "profiles.json"
RESULTS_DIR: Path = PROJECT_ROOT / "results"


def load_dotenv(path: Path | None = None) -> None:
    """Minimal ``.env`` loader (KEY=VALUE lines). Existing env vars win."""
    env_path = path or PROJECT_ROOT / ".env"
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


class LLMSettings(BaseModel):
    provider: Literal["ollama", "mock"] = "ollama"
    model: str = "llama3.2:3b"
    base_url: str = "http://localhost:11434"
    temperature: float = Field(0.1, ge=0.0, le=2.0)
    seed: int = 42
    timeout_seconds: float = Field(60.0, gt=0)
    max_tokens: int = Field(400, gt=0)
    fallback_on_error: bool = True


class Settings(BaseModel):
    llm: LLMSettings = LLMSettings()
    knowledge_tracker: Literal["bkt", "rule_based"] = "bkt"
    database_path: Path = DATA_DIR / "adaptive_tutor.db"
    log_level: str = "INFO"

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv()
        env = os.environ
        db = Path(env.get("DATABASE_PATH", str(DATA_DIR / "adaptive_tutor.db")))
        if not db.is_absolute():
            db = PROJECT_ROOT / db
        return cls(
            llm=LLMSettings(
                provider=env.get("LLM_PROVIDER", "ollama"),  # type: ignore[arg-type]
                model=env.get("LLM_MODEL", "llama3.2:3b"),
                base_url=env.get("LLM_BASE_URL", "http://localhost:11434"),
                temperature=float(env.get("LLM_TEMPERATURE", "0.1")),
                seed=int(env.get("LLM_SEED", "42")),
                timeout_seconds=float(env.get("LLM_TIMEOUT_SECONDS", "60")),
                max_tokens=int(env.get("LLM_MAX_TOKENS", "400")),
                fallback_on_error=_bool(env.get("LLM_FALLBACK_ON_ERROR"), True),
            ),
            knowledge_tracker=env.get("KNOWLEDGE_TRACKER", "bkt"),  # type: ignore[arg-type]
            database_path=db,
            log_level=env.get("LOG_LEVEL", "INFO"),
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings.from_env()
