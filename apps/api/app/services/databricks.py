import json
from pathlib import Path

from app.core.config import settings
from app.services.mongodb import fetch_recent_anomaly_events, save_anomaly_event


def _normalize_anomaly_event(event: dict[str, object]) -> dict[str, object]:
    normalized = dict(event)
    event_ts = normalized.get("event_ts") or normalized.get("timestamp")
    normalized["event_ts"] = str(event_ts) if event_ts is not None else None
    normalized["status"] = str(normalized.get("status") or ("anomaly" if normalized.get("is_anomaly") else "normal"))
    normalized["is_anomaly"] = bool(normalized.get("is_anomaly") or normalized["status"] == "anomaly")
    return normalized


def _normalize_databricks_host(host: str) -> str:
    return host.removeprefix("https://").removeprefix("http://").strip().rstrip("/")


def _databricks_is_configured() -> bool:
    return all((settings.databricks_host, settings.databricks_token, settings.databricks_warehouse_id))


def _load_local_anomaly_events() -> list[dict[str, object]]:
    events_path = Path(settings.anomaly_events_path)
    if not events_path.exists():
        return []

    events: list[dict[str, object]] = []
    with events_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            payload = line.strip()
            if not payload:
                continue
            try:
                event = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if isinstance(event, dict):
                events.append(_normalize_anomaly_event(event))
    return events


def _load_databricks_anomaly_events(limit: int) -> list[dict[str, object]]:
    if not _databricks_is_configured():
        return []
    try:
        from databricks import sql
    except ImportError:
        return []

    query = (
        "SELECT event_ts, image_path, source_label, source_label AS category, mse_score, threshold, 'databricks_sql' AS threshold_strategy, is_anomaly, status "
        f"FROM {settings.delta_table_name} ORDER BY event_ts DESC LIMIT {max(limit, 0)}"
    )
    try:
        with sql.connect(
            server_hostname=_normalize_databricks_host(settings.databricks_host),
            http_path=f"/sql/1.0/warehouses/{settings.databricks_warehouse_id}",
            access_token=settings.databricks_token,
        ) as connection:
            with connection.cursor() as cursor:
                cursor.execute(query)
                columns = [str(column[0]) for column in cursor.description or []]
                rows = cursor.fetchall()
        events = [_normalize_anomaly_event(dict(zip(columns, row))) for row in rows]
        for event in events:
            save_anomaly_event(event)
        return events
    except Exception:
        return []


def fetch_recent_anomalies(limit: int = 20) -> list[dict[str, object]]:
    events = _load_databricks_anomaly_events(limit)
    if not events:
        events = fetch_recent_anomaly_events(limit)
    if not events:
        events = _load_local_anomaly_events()
        for event in events[: max(limit, 0)]:
            save_anomaly_event(event)
    events.sort(key=lambda event: str(event.get("event_ts") or event.get("timestamp") or ""), reverse=True)
    return events[: max(limit, 0)]
