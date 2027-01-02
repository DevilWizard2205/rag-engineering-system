"""Configuration for the API process. Importing this module loads no models."""

import re
from pathlib import Path
from typing import Self

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SEED_INDEX = PROJECT_ROOT / "data" / "chroma"


class Settings(BaseSettings):
    """Read once per app. Environment variables override the project .env file."""

    model_config = SettingsConfigDict(
        env_prefix="RAG_",
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8-sig",
        # Ignore unrelated dotenv entries such as OPENAI_API_KEY.
        dotenv_filtering="match_prefix",
        extra="forbid",
        frozen=True,
        validate_by_name=True,
        str_strip_whitespace=True,
        hide_input_in_errors=True,
    )

    service_name: str = Field(default="rag-engineering-system", min_length=1)
    api_key: SecretStr | None = Field(default=None, repr=False, exclude=True)
    rate_limit_per_minute: int = Field(default=60, gt=0, le=100_000)
    max_request_bytes: int = Field(default=32 * 1024, gt=0)
    nvidia_api_key: SecretStr | None = Field(
        default=None,
        validation_alias="NVIDIA_API_KEY",
        repr=False,
        exclude=True,
    )

    chroma_dir: Path = Path("data/api_chroma")
    chroma_collection: str = Field(default="rag_api_chunks", min_length=3)
    max_upload_bytes: int = Field(default=10 * 1024 * 1024, gt=0)

    embedding_model: str = Field(default="all-MiniLM-L6-v2", min_length=1)
    reranker_model: str = Field(
        default="cross-encoder/ms-marco-MiniLM-L-6-v2", min_length=1
    )
    rrf_k: int = Field(default=60, gt=0)
    retrieval_top_k: int = Field(default=10, gt=0)
    final_top_k: int = Field(default=5, gt=0)

    nemotron_model: str = Field(
        default="nvidia/nemotron-3.5-lightning-30b-a3b", min_length=1
    )
    temperature: float = Field(default=0.2, ge=0, le=2)
    max_tokens: int = Field(default=2048, gt=0)
    confidence_threshold: float = Field(default=0.5, ge=0, le=1)
    verify_evidence: bool = True
    citation_repair: bool = False

    @field_validator("api_key")
    @classmethod
    def validate_service_key(cls, value: SecretStr | None) -> SecretStr | None:
        key = value.get_secret_value() if value is not None else ""
        if not key.strip():
            return None
        if not re.fullmatch(r"[A-Za-z0-9_-]{32,128}", key):
            raise ValueError("RAG_API_KEY requires 32 to 128 URL-safe characters")
        return value

    @field_validator("nvidia_api_key")
    @classmethod
    def normalize_key(cls, key: SecretStr | None) -> SecretStr | None:
        value = key.get_secret_value().strip() if key is not None else ""
        return SecretStr(value) if value else None

    @field_validator("chroma_dir")
    @classmethod
    def resolve_api_index(cls, path: Path) -> Path:
        # Anchor relative paths to the repository even when launched elsewhere.
        directory = (PROJECT_ROOT / path.expanduser()).resolve()
        if not str(path).strip() or directory == PROJECT_ROOT:
            raise ValueError("RAG_CHROMA_DIR must specify a storage directory")
        if directory.is_relative_to(SEED_INDEX.resolve()):
            raise ValueError("RAG_CHROMA_DIR must stay outside the seed index")
        return directory

    @model_validator(mode="after")
    def validate_pipeline(self) -> Self:
        if self.api_key is not None and self.api_key == self.nvidia_api_key:
            raise ValueError("Use separate service and NVIDIA keys")
        if self.final_top_k > self.retrieval_top_k:
            raise ValueError("RAG_FINAL_TOP_K cannot exceed RAG_RETRIEVAL_TOP_K")
        if self.citation_repair and not self.verify_evidence:
            raise ValueError("RAG_CITATION_REPAIR requires RAG_VERIFY_EVIDENCE")
        return self
