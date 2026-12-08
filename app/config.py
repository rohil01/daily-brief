"""Application settings, validated once at startup (pydantic-settings)."""

from functools import lru_cache
from typing import Literal

from pydantic import SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

Provider = Literal["anthropic", "openai", "google_genai", "nvidia"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- LLM router -------------------------------------------------------
    llm_provider: Provider = "anthropic"
    anthropic_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    google_api_key: SecretStr | None = None
    nvidia_api_key: SecretStr | None = None
    anthropic_model: str = "claude-sonnet-5-5"
    openai_model: str = "gpt-4.1-mini"
    google_model: str = "gemini-2.5-flash"
    nvidia_model: str = "meta/llama-3.3-70b-instruct"
    llm_timeout_s: float = 45.0
    # Allows running with no provider key at all (tests inject a fake model).
    allow_no_llm: bool = False

    # --- Data -------------------------------------------------------------
    mock_data: bool = False
    http_timeout_s: float = 5.0
    weather_cache_ttl_s: int = 900
    news_cache_ttl_s: int = 600
    max_news_queries: int = 8
    news_items_per_query: int = 6
    user_agent: str = "daily-brief-demo/0.1"

    # --- Retry policy (exponential backoff + full jitter) -----------------
    retry_attempts: int = 4
    retry_multiplier_s: float = 0.5
    retry_max_wait_s: float = 8.0

    # --- Guardrails / storage ---------------------------------------------
    guardrails_disabled: str = ""  # comma-separated guard names
    checkpoint_db: str = "data/checkpoints.db"
    log_level: str = "INFO"

    @property
    def disabled_guards(self) -> set[str]:
        return {g.strip() for g in self.guardrails_disabled.split(",") if g.strip()}

    def key_for(self, provider: Provider) -> SecretStr | None:
        return {
            "anthropic": self.anthropic_api_key,
            "openai": self.openai_api_key,
            "google_genai": self.google_api_key,
            "nvidia": self.nvidia_api_key,
        }[provider]

    def model_for(self, provider: Provider) -> str:
        return {
            "anthropic": self.anthropic_model,
            "openai": self.openai_model,
            "google_genai": self.google_model,
            "nvidia": self.nvidia_model,
        }[provider]

    @property
    def available_providers(self) -> list[Provider]:
        """Providers that have a key, default provider first."""
        order: list[Provider] = [self.llm_provider] + [
            p for p in ("anthropic", "openai", "google_genai", "nvidia") if p != self.llm_provider
        ]
        return [p for p in order if self.key_for(p)]

    @model_validator(mode="after")
    def _fail_fast(self) -> "Settings":
        if self.allow_no_llm:
            return self
        if not self.available_providers:
            raise ValueError(
                "No LLM provider key set. Add at least one of ANTHROPIC_API_KEY, OPENAI_API_KEY, "
                "GOOGLE_API_KEY, NVIDIA_API_KEY to .env (see .env.example)."
            )
        if not self.key_for(self.llm_provider):
            raise ValueError(f"LLM_PROVIDER={self.llm_provider} but its API key is not set.")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
