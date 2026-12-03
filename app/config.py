from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LlmProvider = Literal["fake", "openai", "kimi", "openrouter", "ollama"]
EmbeddingProvider = Literal["fake", "openai", "ollama", "none"]

DISCLAIMER = (
    "Ferramenta informativa de pesquisa legislativa, não substitui "
    "orientação jurídica ou contábil."
)

REFUSAL_MESSAGE = (
    "Não encontrei base legal suficiente nos textos indexados para responder "
    "com segurança. Reformule a pergunta com foco na Reforma Tributária "
    "(IBS, CBS, Imposto Seletivo, EC 132/2023 ou LC 214/2025) ou consulte a "
    "legislação original no Planalto."
)

DEFAULT_LLM_MODELS: dict[str, str] = {
    "openai": "gpt-4o-mini",
    "kimi": "kimi-k2-turbo-preview",
    "openrouter": "openai/gpt-4o-mini",
    "ollama": "llama3.1",
    "fake": "fake",
}

DEFAULT_LLM_BASE_URLS: dict[str, str] = {
    "openai": "https://api.openai.com/v1",
    "kimi": "https://api.moonshot.ai/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "ollama": "http://localhost:11434/v1",
    "fake": "",
}

DEFAULT_EMBEDDING_MODELS: dict[str, str] = {
    "openai": "text-embedding-3-small",
    "ollama": "nomic-embed-text",
    "fake": "fake-hashing-v1",
    "none": "",
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = "postgresql+psycopg://impostos:impostos@127.0.0.1:5432/impostos"
    host: str = "0.0.0.0"
    port: int = Field(default=8000, alias="PORT")
    app_port: int = 8091

    llm_provider: LlmProvider = "fake"
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = ""
    llm_timeout_seconds: float = 300.0

    embedding_provider: EmbeddingProvider = "fake"
    embedding_base_url: str = ""
    embedding_api_key: str = ""
    embedding_model: str = ""
    embedding_dim: int = 256
    embedding_timeout_seconds: float = 60.0

    retrieval_top_k: int = 8
    rrf_k: int = 60
    min_confidence: float = 0.18

    support_url: str = ""
    support_label: str = "Apoie o projeto"

    auto_ingest: bool = True
    skip_db_init: bool = False
    log_level: str = "INFO"

    @field_validator("support_url", "llm_api_key", "embedding_api_key", mode="before")
    @classmethod
    def _blank_as_empty(cls, value: object) -> object:
        if value is None:
            return ""
        if isinstance(value, str):
            return value.strip()
        return value

    @property
    def embeddings_enabled(self) -> bool:
        return self.embedding_provider != "none"

    @property
    def retrieval_mode(self) -> Literal["hybrid", "fts"]:
        return "hybrid" if self.embeddings_enabled else "fts"

    @property
    def resolved_llm_base_url(self) -> str:
        return self.llm_base_url or DEFAULT_LLM_BASE_URLS.get(self.llm_provider, "")

    @property
    def resolved_llm_model(self) -> str:
        return self.llm_model or DEFAULT_LLM_MODELS.get(self.llm_provider, "fake")

    @property
    def resolved_embedding_base_url(self) -> str:
        if self.embedding_base_url:
            return self.embedding_base_url
        if self.embedding_provider == "openai":
            return "https://api.openai.com/v1"
        if self.embedding_provider == "ollama":
            return "http://localhost:11434/v1"
        return self.resolved_llm_base_url

    @property
    def resolved_embedding_model(self) -> str:
        return self.embedding_model or DEFAULT_EMBEDDING_MODELS.get(
            self.embedding_provider, ""
        )

    @property
    def resolved_embedding_api_key(self) -> str:
        return self.embedding_api_key or self.llm_api_key

    @property
    def support_enabled(self) -> bool:
        return bool(self.support_url)


@lru_cache
def get_settings() -> Settings:
    return Settings()


def reset_settings_cache() -> None:
    get_settings.cache_clear()
