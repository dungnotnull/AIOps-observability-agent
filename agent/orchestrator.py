"""
coroot-enhanced — Core Orchestrator
Coordinates the polling loop: metrics fetch → anomaly detection → root cause → SLO forecast → runbook.
"""

import asyncio
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Alert notifier for cross-agent integration
try:
    from agent.tools.alert_notifier import AlertNotifier
    ALERT_NOTIFIER_AVAILABLE = True
except ImportError:
    ALERT_NOTIFIER_AVAILABLE = False


class CorootOrchestrator:
    """
    Central decision loop for the coroot-enhanced AIOps agent.

    Modules are lazy-initialized on first use to keep startup time low and
    avoid loading PyTorch/Prophet unless the corresponding pipeline step is reached.
    """

    def __init__(self, config_path: str | Path | None = None):
        from config.settings import load_config
        self.cfg = load_config(config_path)
        self.poll_interval: int = self.cfg.get("agent", {}).get("poll_interval_seconds", 60)

        # Lazy module references
        self._anomaly_detector = None
        self._root_cause_analyzer = None
        self._slo_predictor = None
        self._runbook_generator = None

        # Memory is always initialized eagerly
        from agent.memory.memory_manager import MemoryManager
        data_dir = Path(__file__).parent.parent / "data"
        data_dir.mkdir(exist_ok=True)
        self.memory = MemoryManager(db_path=data_dir / "memory.db")

        # Alert deduplication: track recently-alerted services
        self._recent_alerts: dict[str, datetime] = {}
        self._dedup_window_seconds: int = self.cfg.get("agent", {}).get("dedup_window_seconds", 300)

        # Alert notifier for cross-agent integration (Slack, PagerDuty, file)
        self._notifier: AlertNotifier | None = None
        if ALERT_NOTIFIER_AVAILABLE:
            try:
                self._notifier = AlertNotifier(config=self.cfg)
            except Exception as exc:
                logger.warning("Alert notifier initialization failed: %s", exc)
                self._notifier = None

    # ── Lazy module loaders ──────────────────────────────────────────────

    def _get_anomaly_detector(self):
        if self._anomaly_detector is None:
            from agent.modules.lstm_anomaly_detector import LSTMAnomalyDetector
            self._anomaly_detector = LSTMAnomalyDetector(config=self.cfg)
        return self._anomaly_detector

    def _get_root_cause_analyzer(self):
        if self._root_cause_analyzer is None:
            from agent.modules.root_cause_analyzer import RootCauseAnalyzer
            self._root_cause_analyzer = RootCauseAnalyzer(config=self.cfg)
        return self._root_cause_analyzer

    def _get_slo_predictor(self):
        if self._slo_predictor is None:
            from agent.modules.slo_predictor import SLOPredictor
            self._slo_predictor = SLOPredictor(config=self.cfg)
        return self._slo_predictor

    def _get_runbook_generator(self):
        if self._runbook_generator is None:
            from agent.modules.runbook_generator import RunbookGenerator
            self._runbook_generator = RunbookGenerator(config=self.cfg)
        return self._runbook_generator

    # ── Core pipeline ─────────────────────────────────────────────────────

    async def run_once(self, target_service: str | None = None) -> dict[str, Any]:
        """Run the full analysis pipeline once and return results."""
        start_ts = datetime.now(timezone.utc)
        result: dict[str, Any] = {
            "timestamp": start_ts.isoformat(),
            "anomalies": [],
            "root_cause": None,
            "slo_forecasts": [],
            "runbook": None,
            "errors": [],
        }

        try:
            # Step 1: Fetch metrics
            metrics_df = await self._fetch_metrics(target_service)
            if metrics_df is None or metrics_df.empty:
                logger.warning("No metrics available for analysis.")
                result["errors"].append("No metrics data available")
                return result

            # Step 2: LSTM anomaly detection
            try:
                detector = self._get_anomaly_detector()
                anomalies = detector.detect(metrics_df)
                result["anomalies"] = anomalies
                self.memory.save_anomalies(anomalies)
                logger.info("Anomaly detection complete: %d anomalies found", len(anomalies))
            except Exception as exc:
                logger.error("Anomaly detection failed: %s", exc)
                result["errors"].append(f"anomaly_detection: {exc}")
                anomalies = []

            # Step 3: Root cause analysis (only if anomalies detected)
            if anomalies:
                top_anomaly = max(anomalies, key=lambda a: a.get("anomaly_score", 0))
                if not self._is_recently_alerted(top_anomaly["service"]):
                    try:
                        rc_analyzer = self._get_root_cause_analyzer()
                        root_cause = await rc_analyzer.analyze(top_anomaly, metrics_df)
                        result["root_cause"] = root_cause
                        self.memory.save_root_cause_report(root_cause)
                        self._mark_alerted(top_anomaly["service"])

                        # Notify cross-agent channels
                        if self._notifier:
                            try:
                                await self._notifier.notify_anomaly(top_anomaly, result.get("root_cause"))
                            except Exception as nexc:
                                logger.warning("Alert notification failed: %s", nexc)
                    except Exception as exc:
                        logger.error("Root cause analysis failed: %s", exc)
                        result["errors"].append(f"root_cause: {exc}")

            # Step 4: SLO forecasting (parallel, all services)
            try:
                predictor = self._get_slo_predictor()
                slo_history = await self._fetch_slo_history(target_service)
                slo_targets = self.cfg.get("slo_targets", {})
                forecasts = await predictor.forecast_all(slo_history, slo_targets)
                result["slo_forecasts"] = forecasts
                self.memory.save_slo_forecasts(forecasts)

                # Notify SLO breach predictions
                at_risk = [f for f in forecasts if f.get("breach_probability", 0) > 0.6]
                if at_risk and self._notifier:
                    try:
                        for f in at_risk:
                            await self._notifier.notify_slo_breach(f)
                    except Exception as nexc:
                        logger.warning("SLO breach notification failed: %s", nexc)
            except Exception as exc:
                logger.error("SLO forecasting failed: %s", exc)
                result["errors"].append(f"slo_forecast: {exc}")

            # Step 5: Runbook generation (if any alert was generated)
            if result["anomalies"] or any(
                f.get("breach_probability", 0) > 0.6 for f in result.get("slo_forecasts", [])
            ):
                try:
                    generator = self._get_runbook_generator()
                    incident = {
                        "anomalies": result["anomalies"],
                        "root_cause": result["root_cause"],
                        "slo_forecasts": result["slo_forecasts"],
                        "timestamp": start_ts.isoformat(),
                    }
                    runbook = await generator.generate(incident)
                    result["runbook"] = runbook
                    self.memory.save_runbook(runbook)

                    # Notify incident with runbook reference
                    if self._notifier:
                        try:
                            await self._notifier.notify_incident(runbook, result.get("root_cause"))
                        except Exception as nexc:
                            logger.warning("Incident notification failed: %s", nexc)
                except Exception as exc:
                    logger.error("Runbook generation failed: %s", exc)
                    result["errors"].append(f"runbook: {exc}")

        except Exception as exc:
            logger.exception("Orchestrator pipeline failed: %s", exc)
            result["errors"].append(f"pipeline: {exc}")

        elapsed = (datetime.now(timezone.utc) - start_ts).total_seconds()
        result["elapsed_seconds"] = round(elapsed, 2)
        logger.info("Analysis cycle complete in %.1fs — %d anomalies, %d SLO at-risk",
                    elapsed,
                    len(result["anomalies"]),
                    sum(1 for f in result.get("slo_forecasts", []) if f.get("breach_probability", 0) > 0.3))
        return result

    async def run_slo_forecast(
        self,
        target_service: str | None = None,
        forecast_minutes: int = 60,
    ) -> dict[str, Any]:
        """Run SLO forecast only."""
        predictor = self._get_slo_predictor()
        slo_history = await self._fetch_slo_history(target_service)
        slo_targets = self.cfg.get("slo_targets", {})
        forecasts = await predictor.forecast_all(
            slo_history, slo_targets, forecast_minutes=forecast_minutes
        )
        return {"forecasts": forecasts}

    async def run_root_cause(self, service: str) -> dict[str, Any]:
        """Run root cause analysis for a specific service."""
        metrics_df = await self._fetch_metrics(service)
        synthetic_anomaly = {
            "service": service,
            "anomaly_score": 1.0,
            "severity": "high",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        rc_analyzer = self._get_root_cause_analyzer()
        return await rc_analyzer.analyze(synthetic_anomaly, metrics_df)

    async def run_monitor_loop(self):
        """Continuous monitoring loop — runs indefinitely."""
        logger.info("Starting monitoring loop (poll_interval=%ds)", self.poll_interval)
        while True:
            try:
                await self.run_once()
            except Exception as exc:
                logger.error("Monitor loop error: %s", exc)
            await asyncio.sleep(self.poll_interval)

    # ── Data fetchers ──────────────────────────────────────────────────────

    async def _fetch_metrics(self, target_service: str | None):
        """Fetch RED metrics from Coroot API or Prometheus."""
        try:
            from agent.tools.coroot_client import CorootClient
            client = CorootClient(
                base_url=self.cfg.get("coroot", {}).get("base_url", "http://coroot:8080"),
                api_key=self.cfg.get("coroot", {}).get("api_key", ""),
            )
            return await client.get_red_metrics(service=target_service, window_minutes=10)
        except Exception as exc:
            logger.warning("Coroot client failed (%s), trying Prometheus fallback", exc)
            try:
                from agent.tools.prometheus_client import PrometheusClient
                prom = PrometheusClient(
                    base_url=self.cfg.get("prometheus", {}).get("base_url", "http://prometheus:9090")
                )
                return await prom.get_red_metrics(service=target_service, window_minutes=10)
            except Exception as exc2:
                logger.error("Prometheus fallback also failed: %s", exc2)
                return self._generate_mock_metrics()

    async def _fetch_slo_history(self, target_service: str | None):
        """Fetch 7-day SLI history for SLO forecasting."""
        try:
            from agent.tools.prometheus_client import PrometheusClient
            prom = PrometheusClient(
                base_url=self.cfg.get("prometheus", {}).get("base_url", "http://prometheus:9090")
            )
            return await prom.get_sli_history(service=target_service, days=7)
        except Exception as exc:
            logger.warning("SLI history fetch failed: %s — using mock data", exc)
            return self._generate_mock_sli_history()

    def _generate_mock_metrics(self):
        """Generate synthetic metrics for testing when no data source is available."""
        import numpy as np
        import pandas as pd
        services = ["checkout", "payment", "inventory", "auth", "api-gateway"]
        now = pd.Timestamp.utcnow()
        rows = []
        for svc in services:
            for i in range(600):  # 10 minutes at 1s resolution
                ts = now - pd.Timedelta(seconds=600 - i)
                base_rate = np.random.normal(100, 5)
                base_error = np.random.normal(0.01, 0.002)
                base_p95 = np.random.normal(200, 10)
                rows.append({
                    "timestamp": ts,
                    "service": svc,
                    "rate": max(0, base_rate),
                    "error_rate": max(0, base_error),
                    "p50_ms": max(0, base_p95 * 0.5),
                    "p95_ms": max(0, base_p95),
                    "p99_ms": max(0, base_p95 * 1.5),
                })
        return pd.DataFrame(rows)

    def _generate_mock_sli_history(self):
        """Generate synthetic SLI history for SLO forecasting testing."""
        import numpy as np
        import pandas as pd
        services = ["checkout", "payment", "inventory", "auth", "api-gateway"]
        now = pd.Timestamp.utcnow()
        rows = []
        for svc in services:
            for i in range(7 * 24 * 12):  # 7 days at 5-min resolution
                ts = now - pd.Timedelta(minutes=(7 * 24 * 12 - i) * 5)
                availability = np.random.normal(0.999, 0.001)
                p99_latency = np.random.normal(300, 20)
                rows.append({
                    "timestamp": ts,
                    "service": svc,
                    "sli_name": "availability",
                    "value": min(1.0, max(0.0, availability)),
                })
                rows.append({
                    "timestamp": ts,
                    "service": svc,
                    "sli_name": "p99_latency_ms",
                    "value": max(0, p99_latency),
                })
        return pd.DataFrame(rows)

    # ── Deduplication helpers ──────────────────────────────────────────────

    def _is_recently_alerted(self, service: str) -> bool:
        last_alert = self._recent_alerts.get(service)
        if last_alert is None:
            return False
        elapsed = (datetime.now(timezone.utc) - last_alert).total_seconds()
        return elapsed < self._dedup_window_seconds

    def _mark_alerted(self, service: str):
        self._recent_alerts[service] = datetime.now(timezone.utc)
        # Prune old entries
        cutoff = datetime.now(timezone.utc)
        self._recent_alerts = {
            svc: ts for svc, ts in self._recent_alerts.items()
            if (cutoff - ts).total_seconds() < self._dedup_window_seconds * 2
        }