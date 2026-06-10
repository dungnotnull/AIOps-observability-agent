"""
Coroot REST API client.

Fetches metrics, service maps, and trace data from Coroot v0.19.0.
"""

import logging
from datetime import datetime, timezone, timedelta
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

try:
    import httpx
    HTTPX_AVAILABLE = True
except ImportError:
    HTTPX_AVAILABLE = False
    logger.warning("httpx not installed — using urllib fallback")


class CorootClient:
    """Async client for Coroot REST API v0.19.0."""

    def __init__(self, base_url: str = "http://coroot:8080", api_key: str = ""):
        self.base_url = base_url.rstrip("/")
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    async def get_red_metrics(
        self, service: str | None = None, window_minutes: int = 10
    ) -> pd.DataFrame:
        """
        Fetch RED metrics (Rate, Errors, Duration) from Coroot API.

        Returns DataFrame with columns: timestamp, service, rate, error_rate, p50_ms, p95_ms, p99_ms
        """
        end = datetime.now(timezone.utc)
        start = end - timedelta(minutes=window_minutes)
        params = {
            "from": int(start.timestamp()),
            "to": int(end.timestamp()),
            "step": "15s",
        }
        if service:
            params["service"] = service

        endpoint = f"{self.base_url}/api/v1/metrics/red"
        try:
            data = await self._get(endpoint, params)
            return self._parse_red_metrics(data)
        except Exception as exc:
            logger.error("Failed to fetch RED metrics from Coroot: %s", exc)
            raise

    async def get_service_map(self) -> dict[str, Any]:
        """Fetch the service dependency graph from Coroot."""
        endpoint = f"{self.base_url}/api/v1/service-map"
        try:
            return await self._get(endpoint, {})
        except Exception as exc:
            logger.error("Failed to fetch service map from Coroot: %s", exc)
            return {"nodes": [], "edges": []}

    async def get_traces(
        self, service: str, window_minutes: int = 5
    ) -> list[dict[str, Any]]:
        """Fetch trace data for a specific service."""
        end = datetime.now(timezone.utc)
        start = end - timedelta(minutes=window_minutes)
        params = {
            "service": service,
            "from": int(start.timestamp()),
            "to": int(end.timestamp()),
            "limit": 100,
        }
        endpoint = f"{self.base_url}/api/v1/traces"
        try:
            data = await self._get(endpoint, params)
            return data.get("traces", [])
        except Exception as exc:
            logger.warning("Failed to fetch traces for %s: %s", service, exc)
            return []

    async def _get(self, url: str, params: dict) -> Any:
        if HTTPX_AVAILABLE:
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.get(url, params=params, headers=self.headers)
                resp.raise_for_status()
                return resp.json()
        else:
            import json
            import urllib.request
            from urllib.parse import urlencode
            full_url = f"{url}?{urlencode(params)}" if params else url
            req = urllib.request.Request(full_url, headers=self.headers)
            with urllib.request.urlopen(req, timeout=15) as r:
                return json.loads(r.read())

    def _parse_red_metrics(self, data: dict) -> pd.DataFrame:
        """Parse Coroot API metric response into a DataFrame."""
        rows = []
        for service_data in data.get("services", []):
            service = service_data.get("name", "unknown")
            for point in service_data.get("data_points", []):
                rows.append({
                    "timestamp": pd.Timestamp(point["timestamp"], unit="s", tz="UTC"),
                    "service": service,
                    "rate": float(point.get("rate", 0)),
                    "error_rate": float(point.get("error_rate", 0)),
                    "p50_ms": float(point.get("p50_ms", 0)),
                    "p95_ms": float(point.get("p95_ms", 0)),
                    "p99_ms": float(point.get("p99_ms", 0)),
                })
        if not rows:
            return pd.DataFrame(
                columns=["timestamp", "service", "rate", "error_rate", "p50_ms", "p95_ms", "p99_ms"]
            )
        return pd.DataFrame(rows)
