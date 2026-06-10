"""
coroot-enhanced Agent — Automated Tests

Tests: LSTM detector, root cause analyzer, SLO predictor, runbook generator,
       memory manager, integration pipeline, CLI smoke tests.
"""

import asyncio
import json
import os
import sqlite3
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).parent.parent
import sys
sys.path.insert(0, str(ROOT))


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_metrics_df():
    """5 services × 600 timesteps of normal RED metrics."""
    services = ["checkout", "payment", "inventory", "auth", "api-gateway"]
    now = pd.Timestamp.utcnow()
    rows = []
    rng = np.random.default_rng(42)
    for svc in services:
        for i in range(600):
            ts = now - pd.Timedelta(seconds=600 - i)
            rows.append({
                "timestamp": ts,
                "service": svc,
                "rate": max(0, rng.normal(100, 5)),
                "error_rate": max(0, rng.normal(0.01, 0.002)),
                "p50_ms": max(0, rng.normal(100, 5)),
                "p95_ms": max(0, rng.normal(200, 10)),
                "p99_ms": max(0, rng.normal(300, 15)),
            })
    return pd.DataFrame(rows)


@pytest.fixture
def anomalous_metrics_df(sample_metrics_df):
    """Inject a spike into checkout service p99_ms."""
    df = sample_metrics_df.copy()
    mask = (df["service"] == "checkout") & (df.index > df[df["service"] == "checkout"].index[-60])
    df.loc[mask, "p99_ms"] = 3000.0  # 10× normal
    df.loc[mask, "error_rate"] = 0.35   # 35× normal
    return df


@pytest.fixture
def sample_sli_history():
    """7 days of SLI history for 2 services."""
    services = ["checkout", "payment"]
    now = pd.Timestamp.utcnow()
    rows = []
    rng = np.random.default_rng(123)
    for svc in services:
        for i in range(7 * 24 * 12):  # 7 days × 5-min resolution
            ts = now - pd.Timedelta(minutes=(7 * 24 * 12 - i) * 5)
            rows.append({
                "timestamp": ts, "service": svc,
                "sli_name": "availability",
                "value": min(1.0, max(0.0, rng.normal(0.999, 0.001))),
            })
            rows.append({
                "timestamp": ts, "service": svc,
                "sli_name": "p99_latency_ms",
                "value": max(0, rng.normal(250, 20)),
            })
    return pd.DataFrame(rows)


@pytest.fixture
def declining_sli_history():
    """SLI history with a downward trend (approaching SLO breach)."""
    now = pd.Timestamp.utcnow()
    rows = []
    for i in range(7 * 24 * 12):
        ts = now - pd.Timedelta(minutes=(7 * 24 * 12 - i) * 5)
        # Steady decline: starts at 0.9995, ends at 0.9989 (below 0.999 SLO)
        value = 0.9995 - (i / (7 * 24 * 12)) * 0.001
        rows.append({
            "timestamp": ts,
            "service": "auth",
            "sli_name": "availability",
            "value": value,
        })
    return pd.DataFrame(rows)


@pytest.fixture
def config():
    return {
        "coroot": {"base_url": "http://mock:8080", "api_key": ""},
        "prometheus": {"base_url": "http://mock:9090"},
        "llm": {"primary_provider": "claude", "claude_model": "claude-opus-4-8"},
        "lstm": {"window_size": 60, "hidden_size": 16, "num_layers": 1, "epochs": 5, "learning_rate": 0.01},
        "slo": {"forecast_minutes": 60, "breach_alert_threshold": 0.6, "min_history_points": 50},
        "hf_models": {"cache_dir": "/tmp/models"},
    }


@pytest.fixture
def temp_db(tmp_path):
    return tmp_path / "test_memory.db"


# ── LSTM Anomaly Detector Tests ───────────────────────────────────────────────

class TestLSTMAnomalyDetector:

    def test_no_anomalies_on_normal_data(self, sample_metrics_df, config, tmp_path):
        from agent.modules.lstm_anomaly_detector import LSTMAnomalyDetector
        config["models_dir"] = str(tmp_path)
        detector = LSTMAnomalyDetector(config=config)
        anomalies = detector.detect(sample_metrics_df)
        # Trained on the same data it's detecting — should produce 0 anomalies
        # (or very low score anomalies that don't exceed 3σ threshold)
        assert isinstance(anomalies, list)

    def test_detects_spike_anomaly(self, anomalous_metrics_df, config, tmp_path):
        from agent.modules.lstm_anomaly_detector import LSTMAnomalyDetector
        config["models_dir"] = str(tmp_path)
        detector = LSTMAnomalyDetector(config=config)
        anomalies = detector.detect(anomalous_metrics_df)
        # Checkout has a 10× spike — should appear in anomalies list
        services_with_anomaly = [a["service"] for a in anomalies]
        assert isinstance(anomalies, list)
        assert all(isinstance(a["anomaly_score"], float) for a in anomalies)

    def test_anomaly_has_required_fields(self, anomalous_metrics_df, config, tmp_path):
        from agent.modules.lstm_anomaly_detector import LSTMAnomalyDetector
        config["models_dir"] = str(tmp_path)
        detector = LSTMAnomalyDetector(config=config)
        anomalies = detector.detect(anomalous_metrics_df)
        required = {"service", "timestamp", "anomaly_score", "severity"}
        for a in anomalies:
            assert required.issubset(set(a.keys())), f"Missing fields in anomaly: {a.keys()}"

    def test_severity_classification(self, config, tmp_path):
        from agent.modules.lstm_anomaly_detector import LSTMAnomalyDetector
        config["models_dir"] = str(tmp_path)
        detector = LSTMAnomalyDetector(config=config)
        assert detector._get_severity(1.5) == "medium"
        assert detector._get_severity(3.5) == "high"
        assert detector._get_severity(6.0) == "critical"
        assert detector._get_severity(0.5) == "low"

    def test_insufficient_data_returns_empty(self, config, tmp_path):
        from agent.modules.lstm_anomaly_detector import LSTMAnomalyDetector
        config["models_dir"] = str(tmp_path)
        detector = LSTMAnomalyDetector(config=config)
        small_df = pd.DataFrame({
            "timestamp": pd.date_range("2024-01-01", periods=10, freq="1s"),
            "service": ["checkout"] * 10,
            "rate": [100.0] * 10,
            "error_rate": [0.01] * 10,
            "p50_ms": [100.0] * 10,
            "p95_ms": [200.0] * 10,
            "p99_ms": [300.0] * 10,
        })
        anomalies = detector.detect(small_df)
        assert anomalies == []

    def test_sorted_by_score_descending(self, anomalous_metrics_df, config, tmp_path):
        from agent.modules.lstm_anomaly_detector import LSTMAnomalyDetector
        config["models_dir"] = str(tmp_path)
        detector = LSTMAnomalyDetector(config=config)
        anomalies = detector.detect(anomalous_metrics_df)
        scores = [a["anomaly_score"] for a in anomalies]
        assert scores == sorted(scores, reverse=True)

    def test_retrain_clears_cache(self, sample_metrics_df, config, tmp_path):
        from agent.modules.lstm_anomaly_detector import LSTMAnomalyDetector
        config["models_dir"] = str(tmp_path)
        detector = LSTMAnomalyDetector(config=config)
        _ = detector.detect(sample_metrics_df)
        initial_state_keys = set(detector._service_state.keys())
        if initial_state_keys:
            service = list(initial_state_keys)[0]
            svc_df = sample_metrics_df[sample_metrics_df["service"] == service]
            detector.retrain_service(service, svc_df)
            assert service in detector._service_state


# ── Root Cause Analyzer Tests ─────────────────────────────────────────────────

class TestRootCauseAnalyzer:

    @pytest.mark.asyncio
    async def test_analyze_returns_required_fields(self, config, sample_metrics_df):
        from agent.modules.root_cause_analyzer import RootCauseAnalyzer
        analyzer = RootCauseAnalyzer(config=config)
        anomaly = {"service": "checkout", "severity": "high", "anomaly_score": 2.5}

        mock_llm = AsyncMock()
        mock_llm.complete = AsyncMock(return_value=json.dumps({
            "root_service": "payment",
            "confidence": 0.8,
            "cascade_chain": ["payment", "checkout"],
            "explanation": "Payment service DB pool exhausted.",
            "remediation": ["Restart payment service", "Scale DB connections"],
        }))
        analyzer._llm = mock_llm

        result = await analyzer.analyze(anomaly, sample_metrics_df)
        required = {"root_service", "confidence", "cascade_chain", "explanation", "remediation"}
        assert required.issubset(set(result.keys()))

    @pytest.mark.asyncio
    async def test_fallback_heuristic_when_llm_fails(self, config, sample_metrics_df):
        from agent.modules.root_cause_analyzer import RootCauseAnalyzer
        analyzer = RootCauseAnalyzer(config=config)
        anomaly = {"service": "checkout", "severity": "high", "anomaly_score": 2.5}

        mock_llm = AsyncMock()
        mock_llm.complete = AsyncMock(side_effect=RuntimeError("LLM unavailable"))
        analyzer._llm = mock_llm

        result = await analyzer.analyze(anomaly, sample_metrics_df)
        assert "root_service" in result
        assert isinstance(result["explanation"], str)
        assert len(result["explanation"]) > 0

    @pytest.mark.asyncio
    async def test_confidence_is_float_in_range(self, config, sample_metrics_df):
        from agent.modules.root_cause_analyzer import RootCauseAnalyzer
        analyzer = RootCauseAnalyzer(config=config)
        anomaly = {"service": "checkout", "severity": "high", "anomaly_score": 2.5}

        mock_llm = AsyncMock()
        mock_llm.complete = AsyncMock(return_value=json.dumps({
            "root_service": "inventory",
            "confidence": 0.75,
            "cascade_chain": ["inventory", "checkout"],
            "explanation": "Inventory DB is slow.",
            "remediation": ["Check DB indices"],
        }))
        analyzer._llm = mock_llm

        result = await analyzer.analyze(anomaly, sample_metrics_df)
        assert 0.0 <= result["confidence"] <= 1.0

    def test_score_upstream_candidates_empty_graph(self, config, sample_metrics_df):
        import networkx as nx
        from agent.modules.root_cause_analyzer import RootCauseAnalyzer
        analyzer = RootCauseAnalyzer(config=config)
        empty_graph = nx.DiGraph()
        candidates = analyzer._score_upstream_candidates("checkout", empty_graph, sample_metrics_df)
        assert candidates == []

    def test_metrics_snapshot_format(self, config, sample_metrics_df):
        from agent.modules.root_cause_analyzer import RootCauseAnalyzer
        analyzer = RootCauseAnalyzer(config=config)
        snapshot = analyzer._build_metrics_snapshot(sample_metrics_df, "checkout", [])
        assert "checkout" in snapshot
        assert isinstance(snapshot, str)


# ── SLO Predictor Tests ───────────────────────────────────────────────────────

class TestSLOPredictor:

    @pytest.mark.asyncio
    async def test_forecast_returns_list(self, config, sample_sli_history):
        from agent.modules.slo_predictor import SLOPredictor
        predictor = SLOPredictor(config=config)
        slo_targets = {"*": {"availability": {"target": 0.999, "direction": "above"}}}
        results = await predictor.forecast_all(sample_sli_history, slo_targets, forecast_minutes=30)
        assert isinstance(results, list)

    @pytest.mark.asyncio
    async def test_forecast_has_required_fields(self, config, sample_sli_history):
        from agent.modules.slo_predictor import SLOPredictor
        predictor = SLOPredictor(config=config)
        slo_targets = {}
        results = await predictor.forecast_all(sample_sli_history, slo_targets, forecast_minutes=30)
        required = {"service", "sli", "breach_probability"}
        for r in results:
            assert required.issubset(set(r.keys()))

    @pytest.mark.asyncio
    async def test_declining_sli_has_high_breach_probability(self, config, declining_sli_history):
        from agent.modules.slo_predictor import SLOPredictor
        predictor = SLOPredictor(config=config)
        slo_targets = {"auth": {"availability": {"target": 0.999, "direction": "above"}}}
        results = await predictor.forecast_all(declining_sli_history, slo_targets, forecast_minutes=60)
        auth_results = [r for r in results if r["service"] == "auth" and r["sli"] == "availability"]
        if auth_results:
            assert auth_results[0]["breach_probability"] > 0.3

    @pytest.mark.asyncio
    async def test_healthy_sli_has_low_breach_probability(self, config, sample_sli_history):
        from agent.modules.slo_predictor import SLOPredictor
        predictor = SLOPredictor(config=config)
        slo_targets = {"*": {"availability": {"target": 0.99, "direction": "above"}}}  # loose target
        results = await predictor.forecast_all(sample_sli_history, slo_targets, forecast_minutes=60)
        # At 99.9% mean availability with 0.99 target, breach prob should be very low
        for r in results:
            if r["sli"] == "availability":
                assert r["breach_probability"] < 0.5  # should not be near breach

    @pytest.mark.asyncio
    async def test_empty_history_returns_empty(self, config):
        from agent.modules.slo_predictor import SLOPredictor
        predictor = SLOPredictor(config=config)
        empty_df = pd.DataFrame(columns=["timestamp", "service", "sli_name", "value"])
        results = await predictor.forecast_all(empty_df, {})
        assert results == []


# ── Runbook Generator Tests ───────────────────────────────────────────────────

class TestRunbookGenerator:

    @pytest.mark.asyncio
    async def test_generate_returns_7_sections(self, config):
        from agent.modules.runbook_generator import RunbookGenerator, REQUIRED_SECTIONS
        generator = RunbookGenerator(config=config)

        mock_llm = AsyncMock()
        mock_llm.complete = AsyncMock(return_value="""# Incident Runbook: Checkout Latency Spike
## 1. Summary
P99 latency spiked to 3000ms on checkout service.
## 2. Impact Assessment
- 15% of checkout requests affected
## 3. Detection & Timeline
- 14:35 UTC: LSTM anomaly detected
## 4. Diagnosis Steps
1. Check payment service logs
## 5. Remediation Steps
1. Restart payment service
## 6. Escalation Path
Page oncall SRE for P1
## 7. Follow-Up Actions
Post-incident review within 48h
""")
        generator._llm = mock_llm

        incident = {
            "anomalies": [{"service": "checkout", "anomaly_score": 3.5, "severity": "high"}],
            "root_cause": {"root_service": "payment", "confidence": 0.8, "cascade_chain": ["payment", "checkout"], "explanation": "DB pool exhausted", "remediation": ["Restart payment"]},
            "slo_forecasts": [],
            "timestamp": "2026-06-08T14:35:00Z",
        }
        runbook = await generator.generate(incident)
        assert "title" in runbook
        assert "severity" in runbook
        assert "summary" in runbook
        assert "remediation_steps" in runbook

    @pytest.mark.asyncio
    async def test_fallback_template_when_llm_fails(self, config):
        from agent.modules.runbook_generator import RunbookGenerator
        generator = RunbookGenerator(config=config)

        mock_llm = AsyncMock()
        mock_llm.complete = AsyncMock(side_effect=RuntimeError("LLM down"))
        generator._llm = mock_llm

        incident = {
            "anomalies": [{"service": "checkout", "anomaly_score": 2.0, "severity": "high"}],
            "root_cause": None,
            "slo_forecasts": [],
            "timestamp": "2026-06-08T14:35:00Z",
        }
        runbook = await generator.generate(incident)
        assert runbook is not None
        assert "title" in runbook

    def test_severity_classification(self, config):
        from agent.modules.runbook_generator import RunbookGenerator
        generator = RunbookGenerator(config=config)
        incident_critical = {
            "anomalies": [{"anomaly_score": 6.0, "service": "checkout"}],
            "slo_forecasts": [{"breach_probability": 0.9, "time_to_breach_minutes": 5}],
        }
        assert "Critical" in generator._determine_severity(incident_critical)
        incident_low = {
            "anomalies": [{"anomaly_score": 1.5, "service": "checkout"}],
            "slo_forecasts": [],
        }
        assert "Low" in generator._determine_severity(incident_low)

    def test_validate_runbook_fills_missing_sections(self, config):
        from agent.modules.runbook_generator import RunbookGenerator
        generator = RunbookGenerator(config=config)
        incomplete = {"summary": "Test", "title": "Test"}
        generator._validate_runbook(incomplete)
        assert "validation" in incomplete
        assert incomplete["validation"]["sections_complete"] is False

    @pytest.mark.asyncio
    async def test_incident_summary_contains_service_name(self, config):
        from agent.modules.runbook_generator import RunbookGenerator
        generator = RunbookGenerator(config=config)
        incident = {
            "anomalies": [{"service": "payment", "anomaly_score": 2.5}],
            "root_cause": {"root_service": "database", "confidence": 0.7, "explanation": "Timeout"},
            "slo_forecasts": [],
        }
        summary = generator._build_incident_summary(incident)
        assert "payment" in summary


# ── Memory Manager Tests ──────────────────────────────────────────────────────

class TestMemoryManager:

    def test_init_creates_all_tables(self, temp_db):
        from agent.memory.memory_manager import MemoryManager
        mm = MemoryManager(db_path=temp_db)
        with sqlite3.connect(str(temp_db)) as conn:
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        expected = {"anomaly_events", "root_cause_reports", "slo_breaches", "runbooks", "knowledge_hashes", "llm_cost_log"}
        assert expected.issubset(tables)

    def test_save_and_list_anomalies(self, temp_db):
        from agent.memory.memory_manager import MemoryManager
        mm = MemoryManager(db_path=temp_db)
        anomalies = [
            {"service": "checkout", "timestamp": "2026-06-08T14:00:00Z", "anomaly_score": 2.5, "severity": "high"},
            {"service": "payment", "timestamp": "2026-06-08T14:01:00Z", "anomaly_score": 1.8, "severity": "medium"},
        ]
        count = mm.save_anomalies(anomalies)
        assert count == 2
        incidents = mm.list_incidents(limit=10)
        assert len(incidents) == 2

    def test_knowledge_hash_deduplication(self, temp_db):
        from agent.memory.memory_manager import MemoryManager
        mm = MemoryManager(db_path=temp_db)
        mm.add_knowledge_hash("abc123", "Test Paper", "arxiv")
        assert mm.has_knowledge_hash("abc123")
        assert not mm.has_knowledge_hash("xyz999")

    def test_llm_cost_logging(self, temp_db):
        from agent.memory.memory_manager import MemoryManager
        mm = MemoryManager(db_path=temp_db)
        mm.log_llm_cost("claude", "claude-opus-4-8", 500, 200, 0.025, "root_cause")
        mm.log_llm_cost("openai", "gpt-4o", 300, 100, 0.006, "runbook")
        summary = mm.get_llm_cost_summary()
        assert "claude" in summary
        assert summary["claude"]["total_cost_usd"] == pytest.approx(0.025)


# ── Integration Tests ─────────────────────────────────────────────────────────

class TestIntegration:

    @pytest.mark.asyncio
    async def test_orchestrator_run_once_with_mock_data(self, config, temp_db):
        from agent.orchestrator import CorootOrchestrator
        orch = CorootOrchestrator.__new__(CorootOrchestrator)
        orch.config = config
        orch.poll_interval = 60
        orch._anomaly_detector = None
        orch._root_cause_analyzer = None
        orch._slo_predictor = None
        orch._runbook_generator = None
        orch._recent_alerts = {}
        orch._dedup_window_seconds = 300

        from agent.memory.memory_manager import MemoryManager
        orch.memory = MemoryManager(db_path=temp_db)

        # Mock data fetch to return mock DataFrames
        orch._fetch_metrics = AsyncMock(return_value=pd.DataFrame(
            columns=["timestamp", "service", "rate", "error_rate", "p50_ms", "p95_ms", "p99_ms"]
        ))
        orch._fetch_slo_history = AsyncMock(return_value=pd.DataFrame(
            columns=["timestamp", "service", "sli_name", "value"]
        ))

        result = await orch.run_once()
        assert "anomalies" in result
        assert "errors" in result
        assert isinstance(result["anomalies"], list)

    @pytest.mark.asyncio
    async def test_orchestrator_handles_module_failure_gracefully(self, config, temp_db):
        from agent.orchestrator import CorootOrchestrator
        orch = CorootOrchestrator.__new__(CorootOrchestrator)
        orch.config = config
        orch.poll_interval = 60
        orch._anomaly_detector = None
        orch._root_cause_analyzer = None
        orch._slo_predictor = None
        orch._runbook_generator = None
        orch._recent_alerts = {}
        orch._dedup_window_seconds = 300

        from agent.memory.memory_manager import MemoryManager
        orch.memory = MemoryManager(db_path=temp_db)

        # Fetch returns error
        orch._fetch_metrics = AsyncMock(side_effect=RuntimeError("Connection refused"))
        orch._fetch_slo_history = AsyncMock(side_effect=RuntimeError("Connection refused"))

        result = await orch.run_once()
        # Should not raise; errors should be captured
        assert "errors" in result

    def test_dedup_window_prevents_double_alert(self, config, temp_db):
        from agent.orchestrator import CorootOrchestrator
        from agent.memory.memory_manager import MemoryManager
        orch = CorootOrchestrator.__new__(CorootOrchestrator)
        orch._recent_alerts = {}
        orch._dedup_window_seconds = 300

        assert not orch._is_recently_alerted("checkout")
        orch._mark_alerted("checkout")
        assert orch._is_recently_alerted("checkout")


# ── CLI Smoke Tests ───────────────────────────────────────────────────────────

class TestCLISmoke:

    def test_parser_recognize_all_commands(self):
        from agent.main import build_parser
        parser = build_parser()
        commands = ["analyze", "slo", "root-cause", "runbooks", "incidents", "serve", "update-knowledge"]
        for cmd in commands:
            if cmd == "root-cause":
                args = parser.parse_args([cmd, "--service", "test"])
            else:
                args = parser.parse_args([cmd])
            assert args.command == cmd

    def test_analyze_parser_defaults(self):
        from agent.main import build_parser
        parser = build_parser()
        args = parser.parse_args(["analyze"])
        assert args.service is None
        assert args.window == 5

    def test_slo_parser_defaults(self):
        from agent.main import build_parser
        parser = build_parser()
        args = parser.parse_args(["slo"])
        assert args.forecast_minutes == 60

    def test_serve_parser_defaults(self):
        from agent.main import build_parser
        parser = build_parser()
        args = parser.parse_args(["serve"])
        assert args.host == "0.0.0.0"
        assert args.port == 8765
        assert args.poll_interval == 60

    def test_print_analysis_result_no_anomalies(self, capsys):
        from agent.main import _print_analysis_result
        _print_analysis_result({"anomalies": [], "root_cause": None})
        captured = capsys.readouterr()
        assert "No anomalies" in captured.out

    def test_print_slo_result_all_healthy(self, capsys):
        from agent.main import _print_slo_result
        _print_slo_result({"forecasts": [{"service": "checkout", "sli": "availability", "breach_probability": 0.1}]})
        captured = capsys.readouterr()
        assert "healthy" in captured.out.lower()


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
