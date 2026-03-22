from dataclasses import dataclass
import os
from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv(usecwd=True), override=False)


def _parse_csv(value: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in value.split(",") if item.strip())


@dataclass(frozen=True)
class Settings:
    app_name: str = os.getenv("APP_NAME", "Cold Start Detector API")
    api_prefix: str = "/api"
    mongo_url: str = os.getenv("MONGO_URL", "mongodb://localhost:27017")
    mongo_db: str = os.getenv("MONGO_DB", "cold_start_detector")
    mongo_server_selection_timeout_ms: int = int(os.getenv("MONGO_SERVER_SELECTION_TIMEOUT_MS", "1000"))
    databricks_host: str = os.getenv("DATABRICKS_HOST", "")
    databricks_token: str = os.getenv("DATABRICKS_TOKEN", "")
    databricks_warehouse_id: str = os.getenv("DATABRICKS_WAREHOUSE_ID", "")
    delta_table_name: str = os.getenv("DELTA_TABLE_NAME", "anomaly_events")
    anomaly_events_path: str = os.getenv("ANOMALY_EVENTS_PATH", "artifacts/stream/anomaly_events.jsonl")
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    retrieval_backend: str = os.getenv("RETRIEVAL_BACKEND", "auto")
    faiss_index_path: str = os.getenv("FAISS_INDEX_PATH", "artifacts/faiss/sop.index")
    faiss_metadata_path: str = os.getenv("FAISS_METADATA_PATH", "artifacts/faiss/sop.metadata.json")
    cors_origins: tuple[str, ...] = _parse_csv(os.getenv("CORS_ORIGINS", "http://localhost:3000"))


settings = Settings()
