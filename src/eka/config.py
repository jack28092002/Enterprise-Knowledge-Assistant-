"""
Application configuration.

All settings are loaded from environment variables (or a .env file).
Never hard-code secrets here — put real values in .env (which is gitignored).
Use .env.example as the template.

Usage:
    from eka.config import settings
    print(settings.llm_model)
"""

from enum import Enum

from pydantic_settings import BaseSettings, SettingsConfigDict


class AppEnv(str, Enum):
    """Valid application environments."""

    development = "development"
    testing = "testing"
    production = "production"


class LogLevel(str, Enum):
    """Valid log levels."""

    debug = "DEBUG"
    info = "INFO"
    warning = "WARNING"
    error = "ERROR"


class LLMProvider(str, Enum):
    """
    Supported LLM providers.

    - ollama: local, free, no API key needed (default for development)
    - bedrock: AWS Bedrock (Claude / Titan Text) — requires AWS credentials
    """

    ollama = "ollama"
    bedrock = "bedrock"


class EmbeddingProvider(str, Enum):
    """
    Supported embedding providers.

    - huggingface: local sentence-transformers model (default for development)
    - bedrock: AWS Bedrock Titan Embeddings — requires AWS credentials
    """

    huggingface = "huggingface"
    bedrock = "bedrock"


class Settings(BaseSettings):
    """
    Central settings object.

    pydantic-settings automatically reads values from:
    1. Environment variables (highest priority)
    2. A .env file in the project root (if present)
    3. The defaults defined below (lowest priority)

    All fields are validated on startup — a missing required field or a
    value outside the allowed enum raises a clear error immediately.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,  # APP_ENV and app_env both work
        extra="ignore",  # ignore unknown env vars instead of erroring
    )

    # ── Application ────────────────────────────────────────────────────────────
    app_env: AppEnv = AppEnv.development
    log_level: LogLevel = LogLevel.info
    app_name: str = "Enterprise Knowledge Assistant"
    app_version: str = "0.1.0"

    # ── Vector store ───────────────────────────────────────────────────────────
    vector_db_path: str = "./data/vectordb"
    vector_db_collection: str = "eka_documents"
    retrieval_top_k: int = 4  # number of chunks returned per query

    # ── Embedding ──────────────────────────────────────────────────────────────
    embedding_provider: EmbeddingProvider = EmbeddingProvider.huggingface
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # ── LLM ────────────────────────────────────────────────────────────────────
    llm_provider: LLMProvider = LLMProvider.ollama
    llm_model: str = "llama3.2:3b"
    ollama_base_url: str = "http://localhost:11434"
    llm_timeout: int = 120  # seconds — Ollama on CPU can be slow; raise if needed

    # ── AWS Bedrock (only needed when provider=bedrock) ────────────────────────
    aws_region: str = "us-east-1"
    bedrock_embedding_model_id: str = "amazon.titan-embed-text-v2:0"
    bedrock_llm_model_id: str = "anthropic.claude-3-haiku-20240307-v1:0"
    # AWS credentials come from environment variables or IAM role — never stored here
    # AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY are read by boto3 automatically

    # ── Ingestion ──────────────────────────────────────────────────────────────
    data_raw_dir: str = "./data/raw"  # directory scanned by POST /ingest

    # ── Chunking ───────────────────────────────────────────────────────────────
    chunk_size: int = 512  # characters per chunk — justified in ADR-003
    chunk_overlap: int = 50  # overlap between consecutive chunks


# Module-level singleton — import this everywhere.
# On import, pydantic-settings reads the .env file and validates all values.
settings = Settings()
