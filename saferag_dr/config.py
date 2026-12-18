"""Configuration loader for SafeRAG-DR from environment variables."""

from dataclasses import dataclass
from pathlib import Path
import os
from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    """Centralized configuration mapped from .env variables."""

    flask_env: str
    flask_host: str
    flask_port: int
    flask_debug: bool
    secret_key: str
    cors_origins: str
    admin_api_key: str

    knowledge_base_dir: Path
    storage_dir: Path
    chunk_size: int
    chunk_overlap: int

    vector_db_backend: str
    embedding_model: str
    allow_offline_embedding_fallback: bool

    top_k_semantic: int
    top_k_bm25: int
    top_k_final: int
    rrf_k: int
    semantic_weight: float
    bm25_weight: float

    llm_provider: str
    llm_temperature: float
    llm_max_tokens: int
    openai_api_key: str
    openai_model: str
    openai_base_url: str
    gemini_api_key: str
    gemini_model: str
    ollama_base_url: str
    ollama_model: str

    min_consistency_score: float
    min_confidence_score: float
    max_regeneration_attempts: int
    strict_safety_mode: bool


def _as_bool(value: str, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def load_settings() -> Settings:
    """Load and validate environment settings."""
    kb_dir = Path(os.getenv("KNOWLEDGE_BASE_DIR", "data/trusted_resources"))
    if not kb_dir.is_absolute():
        kb_dir = BASE_DIR / kb_dir

    storage_dir = Path(os.getenv("STORAGE_DIR", "storage"))
    if not storage_dir.is_absolute():
        storage_dir = BASE_DIR / storage_dir

    return Settings(
        flask_env=os.getenv("FLASK_ENV", "development"),
        flask_host=os.getenv("FLASK_HOST", "127.0.0.1"),
        flask_port=int(os.getenv("FLASK_PORT", "5000")),
        flask_debug=_as_bool(os.getenv("FLASK_DEBUG", "false")),
        secret_key=os.getenv("SECRET_KEY", "saferag-dr-dev-secret-key"),
        cors_origins=os.getenv("CORS_ORIGINS", "*"),
        admin_api_key=os.getenv("ADMIN_API_KEY", "saferag-admin-2026"),
        knowledge_base_dir=kb_dir,
        storage_dir=storage_dir,
        chunk_size=int(os.getenv("CHUNK_SIZE", "450")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "80")),
        vector_db_backend=os.getenv("VECTOR_DB_BACKEND", "faiss").lower(),
        embedding_model=os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        allow_offline_embedding_fallback=_as_bool(
            os.getenv("ALLOW_OFFLINE_EMBEDDING_FALLBACK", "true"), True
        ),
        top_k_semantic=int(os.getenv("TOP_K_SEMANTIC", "8")),
        top_k_bm25=int(os.getenv("TOP_K_BM25", "8")),
        top_k_final=int(os.getenv("TOP_K_FINAL", "4")),
        rrf_k=int(os.getenv("RRF_K", "60")),
        semantic_weight=float(os.getenv("SEMANTIC_WEIGHT", "0.55")),
        bm25_weight=float(os.getenv("BM25_WEIGHT", "0.45")),
        llm_provider=os.getenv("LLM_PROVIDER", "local").lower(),
        llm_temperature=float(os.getenv("LLM_TEMPERATURE", "0.1")),
        llm_max_tokens=int(os.getenv("LLM_MAX_TOKENS", "600")),
        openai_api_key=os.getenv("OPENAI_API_KEY", ""),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        openai_base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        ollama_model=os.getenv("OLLAMA_MODEL", "llama3.1"),
        min_consistency_score=float(os.getenv("MIN_CONSISTENCY_SCORE", "0.35")),
        min_confidence_score=float(os.getenv("MIN_CONFIDENCE_SCORE", "0.45")),
        max_regeneration_attempts=int(os.getenv("MAX_REGENERATION_ATTEMPTS", "2")),
        strict_safety_mode=_as_bool(os.getenv("STRICT_SAFETY_MODE", "true"), True),
    )
