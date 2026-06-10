"""
Prometheus HTTP API client for RED metrics and SLI history.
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


class PrometheusClient:
    """Async client for Prometheus HTTP API v1."""

    DEFAULT_QUERIES = {
        "rate": 'sum(rate(http_requests_total{{service="{service}"}}[1m]))',
        "error_rate": 'sum(rate(http_requests_total{{service="{service}",status=~"5.."}}[1m])) / sum(rate(http_requests_total{{service="{service}"}}[1m]))',
        "p50_ms": 'histogram_quantile(0.50, sum(rate(http_request_duration_seconds_bucket{{service="{service}"}}[1m])) by (le)) * 1000',
        "p95_ms": 'histogram_quantile(0.95, sum(rate(http_request_duration_seconds_bucket{{service="{service}"}}[1m])) by (le)) * 1000',
        "p99_ms": 'histogram_quantile(0.99, sum(rate(http_request_duration_seconds_bucket{{service="{service}"}}[1m])) by (le)) * 1000',
    }

    SLI_QUERIES = {
        "availability": 'avg_over_time(up{{service="{service}"}}[5m])',
        "p99_latency_ms": 'histogram_quantile(0.99, sum(rate(http_request_duration_seconds_bucket{{service="{service}"}}[5m])) by (le)) * 1000',
    }

    def __init__(self, base_url: str = "http://prometheus:9090"):
        self.base_url = base_url.rstrip("/")

    async def get_red_metrics(
        self, service: str | None = None, window_minutes: int = 10
    ) -> pd.DataFrame:
        """Fetch RED metrics from Prometheus for all services (or a specific one)."""
        end = datetime.now(timezone.utc)
        start = end - timedelta(minutes=window_minutes)
        services = [service] if service else await self._discover_services()

        all_rows = []
        for svc in services:
            for metric_name, query_template in self.DEFAULT_QUERIES.items():
                query = query_template.format(service=svc)
                try:
                    result = await self._query_range(query, start, end, step="15s")
                    for ts, val in result:
                        all_rows.append({
                            "timestamp": ts,
                            "service": svc,
                            "metric": metric_name,
                            "value": val,
                        })
                except Exception as exc:
                    logger.debug("Prometheus query failed for %s/%s: %s", svc, metric_name, exc)

        if not all_rows:
            return pd.DataFrame(
                columns=["timestamp", "service", "rate", "error_rate", "p50_ms", "p95_ms", "p99_ms"]
            )

        df_long = pd.DataFrame(all_rows)
        df_wide = df_long.pivot_table(
            index=["timestamp", "service"], columns="metric", values="value"
        ).reset_index()
        df_wide.columns.name = None
        return df_wide

    async def get_sli_history(
        self, service: str | None = None, days: int = 7
    ) -> pd.DataFrame:
        """Fetch SLI history for SLO forecasting."""
        end = datetime.now(timezone.utc)
        start = end - timedelta(days=days)
        services = [service] if service else await self._discover_services()

        rows = []
        for svc in services:
            for sli_name, query_template in self.SLI_QUERIES.items():
                query = query_template.format(service=svc)
                try:
                    result = await self._query_range(query, start, end, step="5m")
                    for ts, val in result:
                        rows.append({
                            "timestamp": ts,
                            "service": svc,
                            "sli_name": sli_name,
                            "value": val,
                        })
                except Exception as exc:
                    logger.debug("SLI query failed for %s/%s: %s", svc, sli_name, exc)

        return pd.DataFrame(rows) if rows else pd.DataFrame(
            columns=["timestamp", "service", "sli_name", "value"]
        )

    async def _query_range(
        self, query: str, start: datetime, end: datetime, step: str = "1m"
    ) -> list[tuple[pd.Timestamp, float]]:
        """Execute a Prometheus range query."""
        params = {
            "query": query,
            "start": start.timestamp(),
            "end": end.timestamp(),
            "step": step,
        }
        data = await self._get(f"{self.base_url}/api/v1/query_range", params)
        results = []
        for result in data.get("data", {}).get("result", []):
            for ts, val in result.get("values", []):
                try:
                    results.append((pd.Timestamp(ts, unit="s", tz="UTC"), float(val)))
                except (ValueError, TypeError):
                    pass
        return results

    async def _discover_services(self) -> list[str]:
        """Discover service names from Prometheus labels."""
        try:
            data = await self._get(
                f"{self.base_url}/api/v1/label/service/values", {}
            )
            return data.get("data", [])[:20]  # cap at 20 services
        except Exception:
            return ["api-gateway", "checkout", "payment", "inventory", "auth"]

    async def _get(self, url: str, params: dict) -> Any:
        if HTTPX_AVAILABLE:
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.get(url, params=params)
                resp.raise_for_status()
                return resp.json()
        else:
            import json
            import urllib.request
            from urllib.parse import urlencode
            full_url = f"{url}?{urlencode(params)}" if params else url
            with urllib.request.urlopen(full_url, timeout=15) as r:
                return json.loads(r.read())
