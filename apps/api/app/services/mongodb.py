from datetime import datetime, timezone
from functools import lru_cache

from pymongo import DESCENDING, MongoClient
from pymongo.errors import PyMongoError

from app.core.config import settings


def _normalize_anomaly_event(event: dict[str, object]) -> dict[str, object]:
    normalized = dict(event)
    event_ts = normalized.get("event_ts") or normalized.get("timestamp")
    normalized["event_ts"] = str(event_ts) if event_ts is not None else None
    normalized["status"] = str(normalized.get("status") or ("anomaly" if normalized.get("is_anomaly") else "normal"))
    normalized["is_anomaly"] = bool(normalized.get("is_anomaly") or normalized["status"] == "anomaly")
    return normalized


@lru_cache(maxsize=1)
def _get_client() -> MongoClient:
    return MongoClient(
        settings.mongo_url,
        serverSelectionTimeoutMS=settings.mongo_server_selection_timeout_ms,
    )


def get_database():
    try:
        client = _get_client()
        client.admin.command("ping")
        return client[settings.mongo_db]
    except PyMongoError:
        return None


def _upsert_document(collection_name: str, payload: dict[str, object], unique_filter: dict[str, object]) -> bool:
    database = get_database()
    if database is None:
        return False
    try:
        database[collection_name].update_one(unique_filter, {"$set": payload}, upsert=True)
        return True
    except PyMongoError:
        return False


def save_anomaly_event(event: dict[str, object]) -> bool:
    payload = _normalize_anomaly_event(event)
    payload["saved_at"] = datetime.now(timezone.utc).isoformat()
    unique_filter = {
        "image_path": payload.get("image_path"),
        "event_ts": payload.get("event_ts"),
    }
    return _upsert_document("anomaly_events", payload, unique_filter)


def save_diagnostic_report(report: dict[str, object]) -> bool:
    payload = dict(report)
    payload["saved_at"] = datetime.now(timezone.utc).isoformat()
    unique_filter = {
        "image_path": payload.get("image_path"),
        "event_ts": payload.get("event_ts"),
        "analysis_source": payload.get("analysis_source"),
    }
    return _upsert_document("diagnostic_reports", payload, unique_filter)


def save_ticket_draft(ticket: dict[str, object]) -> bool:
    payload = dict(ticket)
    payload["saved_at"] = datetime.now(timezone.utc).isoformat()
    unique_filter = {
        "title": payload.get("title"),
        "image_path": payload.get("image_path"),
        "event_ts": payload.get("event_ts"),
    }
    return _upsert_document("ticket_drafts", payload, unique_filter)


def fetch_recent_anomaly_events(limit: int = 20) -> list[dict[str, object]]:
    database = get_database()
    if database is None:
        return []
    try:
        cursor = database["anomaly_events"].find({}, {"_id": 0}).sort(
            [("event_ts", DESCENDING), ("saved_at", DESCENDING)]
        ).limit(max(limit, 0))
        return [_normalize_anomaly_event(document) for document in cursor]
    except PyMongoError:
        return []
