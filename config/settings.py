from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: str = Field(default="", validation_alias="GEMINI_API_KEY")

    chroma_path: str = "./data/chroma"
    local_papers_dir: str = "./local_papers"

    embedding_model: str = "BAAI/bge-large-en-v1.5"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    max_research_iterations: int = 3
    max_queries_per_question: int = 5
    max_search_results_per_source: int = 5

    arxiv_enabled: bool = True
    arxiv_queries_per_question: int = 3

    retrieval_top_k: int = 30
    rerank_top_k: int = 8

    request_timeout_seconds: int = 20
    max_pdf_size_mb: int = 30

    gemini_model: str = "gemini-3.6-flash"
    # Comma-separated; tried in order when gemini_model is
    # overloaded or out of quota (see src/llm.py).
    gemini_fallback_models: str = "gemini-3.5-flash,gemini-3.8-flash,gemini-3.5-flash-lite"
    # Total attempts per Gemini call and model, including the first.
    gemini_retry_attempts: int = 3

    @property
    def gemini_fallback_model_list(self) -> list[str]:
        return [
            name.strip()
            for name in self.gemini_fallback_models.split(",")
            if name.strip()
        ]

    @property
    def max_pdf_bytes(self) -> int:
        return self.max_pdf_size_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    return Settings()
