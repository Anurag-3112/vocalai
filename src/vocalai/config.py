"""Runtime configuration loaded from environment variables and .env files."""

from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings for VocalAi."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: SecretStr = Field(default=SecretStr(""), validation_alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-2.5-flash", validation_alias="GEMINI_MODEL")
    gemini_base_url: str = Field(
        default="https://generativelanguage.googleapis.com/v1beta",
        validation_alias="GEMINI_BASE_URL",
    )
    db_path: Path = Field(default=Path("vocalai.db"), validation_alias="VOCALAI_DB_PATH")
    llm_timeout_seconds: float = Field(
        default=15.0,
        validation_alias="VOCALAI_LLM_TIMEOUT_SECONDS",
    )
    llm_max_retries: int = Field(
        default=2,
        validation_alias="VOCALAI_LLM_MAX_RETRIES",
    )
    llm_rpm: int = Field(default=30, validation_alias="VOCALAI_LLM_RPM")
    llm_tpm: int = Field(default=60_000, validation_alias="VOCALAI_LLM_TPM")
    llm_rpd: int = Field(default=1_500, validation_alias="VOCALAI_LLM_RPD")
    llm_tpd: int = Field(default=1_000_000, validation_alias="VOCALAI_LLM_TPD")
    llm_circuit_failure_threshold: int = Field(
        default=5,
        validation_alias="VOCALAI_LLM_CIRCUIT_FAILURE_THRESHOLD",
    )
    llm_circuit_cooldown_seconds: float = Field(
        default=30.0,
        validation_alias="VOCALAI_LLM_CIRCUIT_COOLDOWN_SECONDS",
    )
    max_concurrency: int = Field(
        default=16,
        validation_alias="VOCALAI_MAX_CONCURRENCY",
    )
    log_level: str = Field(default="INFO", validation_alias="VOCALAI_LOG_LEVEL")
    api_key: SecretStr = Field(
        default=SecretStr(""),
        validation_alias="VOCALAI_API_KEY",
    )
    api_max_request_bytes: int = Field(
        default=2_000_000,
        validation_alias="VOCALAI_API_MAX_REQUEST_BYTES",
    )
    live_turn_timeout_seconds: float = Field(
        default=2.0,
        validation_alias="VOCALAI_LIVE_TURN_TIMEOUT_SECONDS",
    )


def load_settings() -> Settings:
    """Return a fresh Settings instance from the current environment."""
    return Settings()
