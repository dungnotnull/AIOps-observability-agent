"""
Memory Manager for coroot-enhanced.

SQLite-backed persistent storage for:
- anomaly_events: detected anomalies with scores
- root_cause_reports: root cause analysis results
- slo_breaches: SLO breach predictions and actuals
- runbooks: generated incident runbooks
- metric_samples: raw metric snapshots
- knowledge_hashes: dedup for knowledge updater
- llm_cost_log: LLM API cost tracking
"""

import json
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class MemoryManager:
    """Thread-safe SQLite memory manager."""

    def __init__(self, db_path: str | Path = "data/memory.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _init_db(self):
        with self._conn() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS anomaly_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    service TEXT NOT NULL,
                    detected_at TEXT NOT NULL,
                    anomaly_score REAL NOT NULL,
                    severity TEXT NOT NULL,
                    anomalous_metrics TEXT,
                    detector_type TEXT,
                    raw_data TEXT,
                    created_at TEXT DEFAULT (datetime('now'))
                );

                CREATE TABLE IF NOT EXISTS root_cause_reports (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    anomalous_service TEXT NOT NULL,
                    root_service TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    cascade_chain TEXT,
                    explanation TEXT,
                    remediation TEXT,
                    analyzed_at TEXT NOT NULL,
                    created_at TEXT DEFAULT (datetime('now'))
                );

                CREATE TABLE IF NOT EXISTS slo_breaches (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    service TEXT NOT NULL,
                    sli_name TEXT NOT NULL,
                    breach_probability REAL NOT NULL,
                    time_to_breach_minutes INTEGER,
                    target REAL,
                    direction TEXT,
                    is_at_risk INTEGER DEFAULT 0,
                    forecasted_at TEXT NOT NULL,
                    created_at TEXT DEFAULT (datetime('now'))
                );

                CREATE TABLE IF NOT EXISTS runbooks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    severity TEXT,
                    summary TEXT,
                    affected_services TEXT,
                    raw_markdown TEXT,
                    validation TEXT,
                    created_at TEXT DEFAULT (datetime('now'))
                );

                CREATE TABLE IF NOT EXISTS metric_samples (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    service TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    rate REAL,
                    error_rate REAL,
                    p50_ms REAL,
                    p95_ms REAL,
                    p99_ms REAL,
                    created_at TEXT DEFAULT (datetime('now'))
                );

                CREATE TABLE IF NOT EXISTS knowledge_hashes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    url_hash TEXT UNIQUE NOT NULL,
                    title TEXT,
                    source TEXT,
                    added_at TEXT DEFAULT (datetime('now'))
                );

                CREATE TABLE IF NOT EXISTS llm_cost_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    input_tokens INTEGER NOT NULL,
                    output_tokens INTEGER NOT NULL,
                    cost_usd REAL,
                    task_type TEXT,
                    created_at TEXT DEFAULT (datetime('now'))
                );

                CREATE INDEX IF NOT EXISTS idx_anomaly_service ON anomaly_events(service);
                CREATE INDEX IF NOT EXISTS idx_anomaly_detected ON anomaly_events(detected_at);
                CREATE INDEX IF NOT EXISTS idx_slo_service ON slo_breaches(service);
                CREATE INDEX IF NOT EXISTS idx_runbook_created ON runbooks(created_at);
                CREATE INDEX IF NOT EXISTS idx_knowledge_hash ON knowledge_hashes(url_hash);
            """)

    # ── Anomaly Events ────────────────────────────────────────────────────────

    def save_anomalies(self, anomalies: list[dict]) -> int:
        """Persist a list of anomaly events. Returns count saved."""
        if not anomalies:
            return 0
        rows = []
        for a in anomalies:
            rows.append((
                a.get("service", "unknown"),
                a.get("timestamp", datetime.now(timezone.utc).isoformat()),
                float(a.get("anomaly_score", 0)),
                a.get("severity", "unknown"),
                json.dumps(a.get("anomalous_metrics", [])),
                a.get("detector_type", "lstm"),
                json.dumps(a),
            ))
        with self._conn() as conn:
            conn.executemany(
                "INSERT INTO anomaly_events (service, detected_at, anomaly_score, severity, "
                "anomalous_metrics, detector_type, raw_data) VALUES (?,?,?,?,?,?,?)",
                rows,
            )
        return len(rows)

    def list_incidents(self, limit: int = 20) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT service, detected_at, anomaly_score, severity FROM anomaly_events "
                "ORDER BY detected_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    # ── Root Cause Reports ────────────────────────────────────────────────────

    def save_root_cause_report(self, report: dict) -> int:
        with self._conn() as conn:
            cur = conn.execute(
                "INSERT INTO root_cause_reports "
                "(anomalous_service, root_service, confidence, cascade_chain, explanation, remediation, analyzed_at) "
                "VALUES (?,?,?,?,?,?,?)",
                (
                    report.get("anomalous_service", "unknown"),
                    report.get("root_service", "unknown"),
                    float(report.get("confidence", 0)),
                    json.dumps(report.get("cascade_chain", [])),
                    report.get("explanation", ""),
                    json.dumps(report.get("remediation", [])),
                    report.get("analyzed_at", datetime.now(timezone.utc).isoformat()),
                ),
            )
        return cur.lastrowid

    # ── SLO Forecasts ─────────────────────────────────────────────────────────

    def save_slo_forecasts(self, forecasts: list[dict]) -> int:
        if not forecasts:
            return 0
        rows = []
        for f in forecasts:
            rows.append((
                f.get("service", "unknown"),
                f.get("sli", "unknown"),
                float(f.get("breach_probability", 0)),
                f.get("time_to_breach_minutes"),
                f.get("target"),
                f.get("direction", "above"),
                1 if f.get("is_at_risk") else 0,
                f.get("forecasted_at", datetime.now(timezone.utc).isoformat()),
            ))
        with self._conn() as conn:
            conn.executemany(
                "INSERT INTO slo_breaches "
                "(service, sli_name, breach_probability, time_to_breach_minutes, target, direction, is_at_risk, forecasted_at) "
                "VALUES (?,?,?,?,?,?,?,?)",
                rows,
            )
        return len(rows)

    def get_slo_summary(self) -> dict:
        with self._conn() as conn:
            at_risk = conn.execute(
                "SELECT service, sli_name, breach_probability, time_to_breach_minutes "
                "FROM slo_breaches WHERE is_at_risk=1 "
                "ORDER BY forecasted_at DESC LIMIT 20"
            ).fetchall()
            total_forecasts = conn.execute(
                "SELECT COUNT(*) FROM slo_breaches WHERE date(forecasted_at) = date('now')"
            ).fetchone()[0]
        return {
            "at_risk_slos": [dict(r) for r in at_risk],
            "forecasts_today": total_forecasts,
        }

    # ── Runbooks ──────────────────────────────────────────────────────────────

    def save_runbook(self, runbook: dict) -> int:
        with self._conn() as conn:
            cur = conn.execute(
                "INSERT INTO runbooks (title, severity, summary, affected_services, raw_markdown, validation) "
                "VALUES (?,?,?,?,?,?)",
                (
                    runbook.get("title", "Untitled"),
                    runbook.get("severity", "unknown"),
                    runbook.get("summary", ""),
                    json.dumps(runbook.get("affected_services", [])),
                    runbook.get("raw_markdown", ""),
                    json.dumps(runbook.get("validation", {})),
                ),
            )
        return cur.lastrowid

    def list_runbooks(self, limit: int = 10) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT id, title, severity, affected_services, created_at FROM runbooks "
                "ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        result = []
        for r in rows:
            d = dict(r)
            try:
                d["affected_services"] = json.loads(d.get("affected_services", "[]"))
            except Exception:
                pass
            result.append(d)
        return result

    # ── Knowledge Hashes ──────────────────────────────────────────────────────

    def has_knowledge_hash(self, url_hash: str) -> bool:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT 1 FROM knowledge_hashes WHERE url_hash=?", (url_hash,)
            ).fetchone()
        return row is not None

    def add_knowledge_hash(self, url_hash: str, title: str = "", source: str = ""):
        with self._conn() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO knowledge_hashes (url_hash, title, source) VALUES (?,?,?)",
                (url_hash, title, source),
            )

    # ── LLM Cost Log ─────────────────────────────────────────────────────────

    def log_llm_cost(
        self, provider: str, model: str,
        input_tokens: int, output_tokens: int,
        cost_usd: float, task_type: str = "",
    ):
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO llm_cost_log (provider, model, input_tokens, output_tokens, cost_usd, task_type) "
                "VALUES (?,?,?,?,?,?)",
                (provider, model, input_tokens, output_tokens, cost_usd, task_type),
            )

    def get_llm_cost_summary(self) -> dict[str, Any]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT provider, SUM(cost_usd) as total_cost, COUNT(*) as calls "
                "FROM llm_cost_log GROUP BY provider"
            ).fetchall()
        return {r["provider"]: {"total_cost_usd": r["total_cost"], "calls": r["calls"]} for r in row}

    # ── Retention ────────────────────────────────────────────────────────────

    def prune_old_data(self, retention_days: int = 90):
        """Remove data older than retention_days from all tables."""
        cutoff = f"datetime('now', '-{retention_days} days')"
        tables = [
            "anomaly_events", "root_cause_reports", "slo_breaches",
            "metric_samples", "llm_cost_log",
        ]
        with self._conn() as conn:
            for table in tables:
                conn.execute(f"DELETE FROM {table} WHERE created_at < {cutoff}")
        logger.info("Pruned data older than %d days", retention_days)
