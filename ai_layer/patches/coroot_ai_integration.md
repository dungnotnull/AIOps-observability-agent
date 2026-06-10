# AI Layer Integration Patches — coroot-enhanced

**Upstream:** Coroot v0.19.0
**Patch type:** Sidecar (no upstream code changes)
**Date:** 2026-06-08

---

## Integration Pattern

Unlike traditional forks that modify upstream code, coroot-enhanced uses a **REST API sidecar pattern**:

```
┌────────────────────────┐        REST API        ┌──────────────────────────┐
│  Coroot v0.19.0        │◄──────────────────────►│  coroot-ai-agent         │
│  (upstream, unchanged) │                         │  (Python AI sidecar)     │
│                        │                         │                          │
│  eBPF metrics          │                         │  LSTM anomaly detection  │
│  Service maps          │                         │  Prophet SLO forecasting │
│  Trace storage         │                         │  LLM root cause analysis │
│  Basic dashboards      │                         │  Runbook generation      │
└────────────────────────┘                         └──────────────────────────┘
```

---

## Data Flow

### Metrics Polling (60s interval)
```
Coroot /api/v1/metrics/red
  → parse to DataFrame [timestamp, service, rate, error_rate, p50_ms, p95_ms, p99_ms]
  → LSTM autoencoder per service
  → If anomaly: fetch service map + traces
  → Root cause BFS + LLM analysis
  → Store to SQLite memory
```

### SLO Forecasting (60s interval, parallel)
```
Prometheus /api/v1/query_range (availability, p99_latency)
  → 7-day SLI history per service
  → Prophet time-series fit
  → 60-minute forecast + breach probability
  → Alert if P(breach) > 0.6 AND time_to_breach < 60 min
```

### Runbook Generation (triggered by alerts)
```
Incident context (anomalies + root_cause + slo_forecasts)
  → MiniLM embed incident summary
  → FAISS retrieve top-3 similar historical runbooks
  → LLM generate 7-section runbook
  → Validate 7 sections present
  → Store to SQLite + output directory
```

---

## Coroot REST API Adapter Notes

### Authentication
Coroot v0.19.0 uses optional Bearer token auth. The `CorootClient` passes
`Authorization: Bearer {api_key}` header if `COROOT_API_KEY` is set.
For local development with no auth configured, leave `COROOT_API_KEY` empty.

### Service Map Format
Coroot returns service map as:
```json
{
  "nodes": [{"id": "service-name", "type": "service"}],
  "edges": [{"source": "service-a", "target": "service-b", "requests_per_second": 100}]
}
```
Direction: `source → target` means `source calls target`.
RootCauseAnalyzer uses `.reverse()` to traverse upstream (callers).

### Trace Format
```json
{
  "traces": [
    {
      "trace_id": "abc123",
      "service": "checkout",
      "operation": "HTTP POST /checkout",
      "duration_ms": 450,
      "status": "error",
      "error": "upstream timeout"
    }
  ]
}
```

---

## Known Limitations

1. **Coroot API rate limits:** The AI sidecar polls every 60s. If Coroot API has rate limits configured, increase `POLL_INTERVAL_SECONDS` to 120+.

2. **ClickHouse trace data:** Traces require ClickHouse to be running. If trace fetch fails, root cause analyzer falls back to heuristic scoring only.

3. **LSTM cold start:** On first deployment, LSTM models have no training data. The first 10 minutes of operation trains the model on observed data. Anomaly detection is unavailable during this window (gracefully handled by returning empty anomalies).

4. **Prophet seasonality:** Prophet requires at least 2 full seasonal cycles (2 weeks for weekly seasonality). For new services, the statistical trend fallback is used instead.

---

## Adding New AI Features

To add a new AI capability (e.g., deployment impact analysis):

1. Create `agent/modules/deployment_analyzer.py`
2. Add to orchestrator: call the module in `run_once()` after existing steps
3. Add config section to `config/agent_config.yaml`
4. Add tests to `tests/test_agent.py`
5. Update `CLAUDE.md` module list
6. Update `SECOND-KNOWLEDGE-BRAIN.md` with relevant research

No Coroot upstream modifications needed.
