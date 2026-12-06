"""
Central config — loads environment variables once, used across all nodes
that need API keys or tunable thresholds (per .env.example).
"""
import os
from dotenv import load_dotenv

load_dotenv(encoding="utf-8-sig")  # utf-8-sig strips a BOM if present, behaves
                                     # identically to plain utf-8 if not — safe
                                     # either way. Added after a BOM on .env's
                                     # first line silently broke ANTHROPIC_API_KEY
                                     # loading earlier (dotenv_values showed the
                                     # key as '\ufeffANTHROPIC_API_KEY').


class Settings:
    ANTHROPIC_API_KEY: str = os.environ.get("ANTHROPIC_API_KEY", "")
    # One place to change the model. claude-sonnet-4-5 was retired by
    # Anthropic on 2026-11-30 — every request naming it now fails, which
    # silently took the whole pipeline down. See sentinel_gcp/llm.py for
    # the thinking / response-shape changes that came with the upgrade.
    ANTHROPIC_MODEL: str = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5-5")
    # Sonnet 5.5 thinks by default. "between_tools" turns off up-front
    # thinking, matching how the pipeline behaved on Sonnet 4.5 (and its
    # token cost). Set to "adaptive" to let the model think, or to an
    # empty string to omit the field entirely (needed for older models).
    ANTHROPIC_THINKING: str = os.environ.get("ANTHROPIC_THINKING", "between_tools")
    # Thinking mode for compliance_check only — the one node making a real
    # regulatory judgment call. Empty = use ANTHROPIC_THINKING. "adaptive"
    # lets the model reason before answering (thinking tokens are billed as
    # output; typically a few cents per run). Try it with
    # scripts/rerun_compliance.py before setting it here.
    ANTHROPIC_THINKING_COMPLIANCE: str = os.environ.get("ANTHROPIC_THINKING_COMPLIANCE", "")
    # Reasoning effort for compliance_check only. "high" stops adaptive
    # thinking from skimming a 17-passage assessment. Empty = global/API default.
    ANTHROPIC_EFFORT_COMPLIANCE: str = os.environ.get("ANTHROPIC_EFFORT_COMPLIANCE", "high")
    # Optional: "low" | "medium" | "high". Empty = API default.
    ANTHROPIC_EFFORT: str = os.environ.get("ANTHROPIC_EFFORT", "")
    # Comma-separated browser origins allowed to call the API directly.
    # In the nginx deployment the UI and API share one origin, so this
    # only matters for local dev (Vite on :5173) or a split deployment.
    CORS_ALLOW_ORIGINS: list[str] = [
        o.strip() for o in os.environ.get(
            "CORS_ALLOW_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
        ).split(",") if o.strip()
    ]
    PINECONE_API_KEY: str = os.environ.get("PINECONE_API_KEY", "")
    PINECONE_INDEX_NAME: str = os.environ.get("PINECONE_INDEX_NAME", "sentinel-gcp-regulations")
    # Which namespace the app reads. A corpus rebuild is written to a NEW
    # namespace and switched to here only after it checks out — the old one
    # stays intact as an instant rollback (see ingestion/upsert_to_pinecone.py).
    PINECONE_NAMESPACE: str = os.environ.get("PINECONE_NAMESPACE", "default")
    VECTOR_STORE_BACKEND: str = os.environ.get("VECTOR_STORE_BACKEND", "faiss")
    DATABASE_URL: str = os.environ.get("DATABASE_URL", "")
    MAX_EXTRACTION_RETRIES: int = int(os.environ.get("MAX_EXTRACTION_RETRIES", "1"))
    CONFIDENCE_WEIGHT_EXTRACTION: float = float(os.environ.get("CONFIDENCE_WEIGHT_EXTRACTION", "0.3"))
    CONFIDENCE_WEIGHT_RETRIEVAL: float = float(os.environ.get("CONFIDENCE_WEIGHT_RETRIEVAL", "0.3"))
    CONFIDENCE_WEIGHT_LLM_CERTAINTY: float = float(os.environ.get("CONFIDENCE_WEIGHT_LLM_CERTAINTY", "0.4"))


settings = Settings()