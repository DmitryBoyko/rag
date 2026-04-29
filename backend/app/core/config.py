from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = Field(default="HippoRAG Backend", alias="APP_NAME")
    api_key: str = Field(default="dev-key", alias="API_KEY")

    uploads_dir: str = Field(default="data/uploads", alias="UPLOADS_DIR")
    documents_metadata_path: str = Field(
        default="data/metadata/documents.json",
        alias="DOCUMENTS_METADATA_PATH",
    )
    database_url: str = Field(
        default="sqlite:///data/app.db",
        alias="DATABASE_URL",
    )
    storage_mode: str = Field(default="local", alias="STORAGE_MODE")
    s3_endpoint_url: str = Field(default="http://minio:9000", alias="S3_ENDPOINT_URL")
    s3_region: str = Field(default="us-east-1", alias="S3_REGION")
    s3_access_key_id: str = Field(default="minioadmin", alias="S3_ACCESS_KEY_ID")
    s3_secret_access_key: str = Field(default="minioadmin", alias="S3_SECRET_ACCESS_KEY")
    s3_bucket_name: str = Field(default="documents", alias="S3_BUCKET_NAME")

    hipporag_save_dir: str = Field(default="data/hipporag", alias="HIPPORAG_SAVE_DIR")
    llm_model_name: str = Field(default="Qwen/Qwen2.5-7B-Instruct", alias="LLM_MODEL_NAME")
    llm_base_url: str = Field(default="http://vllm:8000/v1", alias="LLM_BASE_URL")
    llm_api_key: str = Field(default="local", alias="LLM_API_KEY")

    embedding_mode: str = Field(default="local_model", alias="EMBEDDING_MODE")
    embedding_model_name: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        alias="EMBEDDING_MODEL_NAME",
    )
    embedding_base_url: str = Field(default="", alias="EMBEDDING_BASE_URL")
    embedding_api_key: str = Field(default="local", alias="EMBEDDING_API_KEY")
    embedding_device: str = Field(default="cpu", alias="EMBEDDING_DEVICE")
    embedding_batch_size: int = Field(default=32, alias="EMBEDDING_BATCH_SIZE")

    retrieval_top_k: int = Field(default=50, alias="RETRIEVAL_TOP_K")
    qa_top_k: int = Field(default=5, alias="QA_TOP_K")
    linking_top_k: int = Field(default=8, alias="LINKING_TOP_K")
    chunk_size_words: int = Field(default=220, alias="CHUNK_SIZE_WORDS")
    chunk_overlap_words: int = Field(default=40, alias="CHUNK_OVERLAP_WORDS")
    web_enrichment_enabled: bool = Field(default=False, alias="WEB_ENRICHMENT_ENABLED")
    web_max_results: int = Field(default=20, alias="WEB_MAX_RESULTS")
    web_rerank_top_k: int = Field(default=10, alias="WEB_RERANK_TOP_K")
    web_query_expansion_enabled: bool = Field(default=True, alias="WEB_QUERY_EXPANSION_ENABLED")
    web_query_expansion_variants: int = Field(default=3, alias="WEB_QUERY_EXPANSION_VARIANTS")
    web_expand_top_n: int = Field(default=4, alias="WEB_EXPAND_TOP_N")
    web_strict_source_verification_enabled: bool = Field(
        default=True,
        alias="WEB_STRICT_SOURCE_VERIFICATION_ENABLED",
    )
    web_confidence_gate_enabled: bool = Field(default=True, alias="WEB_CONFIDENCE_GATE_ENABLED")
    web_confidence_min_score: float = Field(default=2.2, alias="WEB_CONFIDENCE_MIN_SCORE")
    web_confidence_min_docs: int = Field(default=2, alias="WEB_CONFIDENCE_MIN_DOCS")
    web_trust_scoring_enabled: bool = Field(default=True, alias="WEB_TRUST_SCORING_ENABLED")
    web_timeout_sec: int = Field(default=8, alias="WEB_TIMEOUT_SEC")
    web_max_chars_per_doc: int = Field(default=1800, alias="WEB_MAX_CHARS_PER_DOC")
    web_min_mix_docs: int = Field(default=2, alias="WEB_MIN_MIX_DOCS")
    web_distill_enabled: bool = Field(default=False, alias="WEB_DISTILL_ENABLED")
    web_distill_top_n: int = Field(default=2, alias="WEB_DISTILL_TOP_N")
    web_distill_input_max_chars: int = Field(default=6000, alias="WEB_DISTILL_INPUT_MAX_CHARS")
    qa_require_citations: bool = Field(default=True, alias="QA_REQUIRE_CITATIONS")
    memory_feature_enabled: bool = Field(default=True, alias="MEMORY_FEATURE_ENABLED")
    memory_default_enabled: bool = Field(default=False, alias="MEMORY_DEFAULT_ENABLED")
    memory_history_last_k: int = Field(default=12, alias="MEMORY_HISTORY_LAST_K")
    memory_history_max_chars: int = Field(default=4000, alias="MEMORY_HISTORY_MAX_CHARS")
    memory_summary_max_chars: int = Field(default=1200, alias="MEMORY_SUMMARY_MAX_CHARS")
    memory_summarize_after_messages: int = Field(default=24, alias="MEMORY_SUMMARIZE_AFTER_MESSAGES")
    memory_summarize_after_chars: int = Field(default=9000, alias="MEMORY_SUMMARIZE_AFTER_CHARS")
    memory_retention_days: int = Field(default=30, alias="MEMORY_RETENTION_DAYS")
    memory_session_max_messages: int = Field(default=300, alias="MEMORY_SESSION_MAX_MESSAGES")
    memory_write_rate_limit_per_minute: int = Field(default=80, alias="MEMORY_WRITE_RATE_LIMIT_PER_MINUTE")
    memory_read_rate_limit_per_minute: int = Field(default=120, alias="MEMORY_READ_RATE_LIMIT_PER_MINUTE")
    memory_query_rewrite_enabled: bool = Field(default=False, alias="MEMORY_QUERY_REWRITE_ENABLED")
    memory_semantic_top_k: int = Field(default=3, alias="MEMORY_SEMANTIC_TOP_K")
    memory_export_token_ttl_sec: int = Field(default=300, alias="MEMORY_EXPORT_TOKEN_TTL_SEC")


@lru_cache
def get_settings() -> Settings:
    return Settings()
