"""
Agent-to-agent notification integration.

Provides hooks for cross-agent alert distribution and knowledge sharing.
Supports webhook-based and file-based notification patterns for
interoperability with other agents in the ecosystem.
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

logger = logging.getLogger(__name__)


class AlertNotifier:
    """
    Multi-channel alert notifier for cross-agent communication.

    Supports:
    - Webhook notifications (Slack, PagerDuty, generic HTTP)
    - File-based notifications for agent-p2p-network integration
    - Memory-logged notifications for audit trail
    """

    def __init__(self, config: dict):
        self.config = config
        self.alerts_config = config.get("alerts", {})
        self.webhooks = self.alerts_config.get("webhooks", {})
        self.output_dir = Path(config.get("agent", {}).get("output_dir", "./output"))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._notification_log: list[dict[str, Any]] = []

    async def notify_anomaly(self, anomaly: dict, root_cause: dict | None = None) -> list[dict]:
        """Send anomaly alert through all configured channels."""
        alert = self._build_alert(
            alert_type="anomaly",
            severity=anomaly.get("severity", "medium"),
            title=f"Anomaly detected on {anomaly.get('service', 'unknown')}",
            details={
                "service": anomaly.get("service"),
                "anomaly_score": anomaly.get("anomaly_score"),
                "severity": anomaly.get("severity"),
                "anomalous_metrics": anomaly.get("anomalous_metrics", []),
                "root_cause": root_cause,
            },
        )
        return await self._dispatch(alert)

    async def notify_slo_breach(self, forecast: dict) -> list[dict]:
        """Send SLO breach prediction alert through all configured channels."""
        alert = self._build_alert(
            alert_type="slo_breach",
            severity="high" if forecast.get("breach_probability", 0) > 0.8 else "warning",
            title=f"SLO breach predicted for {forecast.get('service', 'unknown')} {forecast.get('sli', '')}",
            details={
                "service": forecast.get("service"),
                "sli": forecast.get("sli"),
                "breach_probability": forecast.get("breach_probability"),
                "time_to_breach_minutes": forecast.get("time_to_breach_minutes"),
                "target": forecast.get("target"),
                "forecasted_value": forecast.get("forecast_value_at_horizon"),
            },
        )
        return await self._dispatch(alert)

    async def notify_incident(self, runbook: dict, root_cause: dict | None = None) -> list[dict]:
        """Send incident notification with runbook reference."""
        alert = self._build_alert(
            alert_type="incident",
            severity=runbook.get("severity", "medium"),
            title=f"Incident: {runbook.get('title', 'Untitled')}",
            details={
                "runbook_title": runbook.get("title"),
                "affected_services": runbook.get("affected_services", []),
                "severity": runbook.get("severity"),
                "root_cause_service": root_cause.get("root_service") if root_cause else None,
                "summary": runbook.get("summary", "")[:500],
            },
        )
        return await self._dispatch(alert)

    async def _dispatch(self, alert: dict) -> list[dict]:
        """Dispatch alert to all configured channels."""
        results = []

        # Webhook channels
        for name, url in self.webhooks.items():
            if url:
                result = await self._send_webhook(name, url, alert)
                results.append(result)

        # File-based notification (for agent-p2p-network integration)
        file_result = self._write_alert_file(alert)
        results.append(file_result)

        # Log notification
        self._notification_log.append(alert)

        logger.info("Alert dispatched: type=%s severity=%s channels=%d",
                    alert["alert_type"], alert["severity"], len(results))
        return results

    async def _send_webhook(self, name: str, url: str, alert: dict) -> dict:
        """Send alert to a webhook endpoint."""
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                if "slack" in name.lower():
                    payload = self._format_slack(alert)
                elif "pagerduty" in name.lower():
                    payload = self._format_pagerduty(alert)
                else:
                    payload = alert

                resp = await client.post(url, json=payload)
                resp.raise_for_status()
                return {"channel": name, "status": "sent", "status_code": resp.status_code}
        except Exception as exc:
            logger.warning("Webhook %s failed: %s", name, exc)
            return {"channel": name, "status": "failed", "error": str(exc)}

    def _write_alert_file(self, alert: dict) -> dict:
        """Write alert to output directory for agent-p2p-network consumption."""
        try:
            ts = alert.get("timestamp", datetime.now(timezone.utc).isoformat())
            safe_ts = ts.replace(":", "-").replace(".", "-")
            filename = self.output_dir / f"alert_{alert['alert_type']}_{safe_ts}.json"
            with open(filename, "w", encoding="utf-8") as f:
                json.dump(alert, f, indent=2, default=str)
            return {"channel": "file", "status": "written", "path": str(filename)}
        except Exception as exc:
            logger.warning("Alert file write failed: %s", exc)
            return {"channel": "file", "status": "failed", "error": str(exc)}

    def _build_alert(
        self, alert_type: str, severity: str, title: str, details: dict
    ) -> dict[str, Any]:
        """Build a standardized alert envelope."""
        return {
            "source": "coroot-enhanced",
            "version": "1.0.0",
            "alert_type": alert_type,
            "severity": severity,
            "title": title,
            "details": details,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    def _format_slack(self, alert: dict) -> dict:
        """Format alert for Slack webhook."""
        severity_colors = {
            "critical": "#FF0000",
            "high": "#FF6600",
            "medium": "#FFAA00",
            "low": "#36A64F",
            "warning": "#FFAA00",
        }
        color = severity_colors.get(alert.get("severity", "medium"), "#808080")
        details = alert.get("details", {})
        return {
            "attachments": [
                {
                    "color": color,
                    "title": f"[coroot-enhanced] {alert.get('title', 'Alert')}",
                    "text": alert.get("title", ""),
                    "fields": [
                        {"title": k, "value": str(v), "short": True}
                        for k, v in list(details.items())[:8]
                    ],
                    "footer": f"Severity: {alert.get('severity', 'unknown')} | {alert.get('timestamp', '')}",
                }
            ]
        }

    def _format_pagerduty(self, alert: dict) -> dict:
        """Format alert for PagerDuty Events API v2."""
        severity_map = {
            "critical": "critical",
            "high": "error",
            "medium": "warning",
            "low": "info",
            "warning": "warning",
        }
        return {
            "routing_key": self.alerts_config.get("pagerduty_routing_key", ""),
            "event_action": "trigger",
            "payload": {
                "summary": f"[coroot-enhanced] {alert.get('title', 'Alert')}",
                "severity": severity_map.get(alert.get("severity", "medium"), "warning"),
                "source": "coroot-enhanced",
                "component": alert.get("details", {}).get("service", "unknown"),
                "group": "observability",
                "class": alert.get("alert_type", "alert"),
                "custom_details": alert.get("details", {}),
            },
        }

    def get_notification_history(self, limit: int = 100) -> list[dict]:
        """Return recent notification history from the in-memory log."""
        return self._notification_log[-limit:]