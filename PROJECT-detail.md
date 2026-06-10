# coroot-enhanced — Full Technical Specification

## Executive Summary

coroot-enhanced forks Coroot (an eBPF-based observability platform, v0.19.0) and adds a Python-based AI/ML sidecar that delivers:
1. **LSTM anomaly detection** on RED metrics (Rate, Errors, Duration) per service
2. **AI root cause analysis** with cross-service trace correlation and LLM explanation
3. **Predictive SLO breach alerting** using Prophet time-series forecasting
4. **Automated incident runbook generation** via LLM API

Coroot already provides excellent eBPF instrumentation, service map visualization, and metric collection. This agent adds intelligence on top via a REST API sidecar — zero modifications to Coroot's Go codebase.

---

## Problem Statement

**Domain context:** Production Kubernetes/Docker environments generate overwhelming telemetry. Traditional threshold-based alerting produces alert storms (thousands of alerts from a single root cause), and manual incident investigation takes 30-90 minutes.

**What coroot-enhanced solves:**
- **Alert fatigue:** LSTM reconstruction-error anomaly detection fires on true structural anomalies, not threshold crossings
- **Root cause blindness:** Cross-service trace correlation + LLM identifies the actual origin service in a cascade
- **Reactive SLO management:** Prophet forecasting gives 15-60 minutes advance warning of SLO breaches
- **Runbook toil:** LLM generates draft runbook entries so oncall engineers don't start from scratch

---

## Target Users & Use Cases

| User | Trigger | Agent Action |
|------|---------|--------------|
| SRE oncall | P95 latency spike on `checkout-service` | LSTM flags anomaly → root cause trace → LLM identifies `inventory-service` DB pool exhaustion → runbook generated |
| Platform team | Weekly SLO review | Prophet forecast shows `auth-service` will breach 99.9% availability in 4 days → proactive alert |
| DevOps engineer | "Why is payment slow?" NL query | Agent queries Coroot API → builds dependency graph → LLM natural language explanation |
| Engineering manager | Monthly incident review | Agent generates incident summaries across all services → Markdown report |

---

## Agent Architecture

```
External Triggers:
  - Scheduled polling (60s interval)
  - CLI command
  - HTTP POST /analyze

                  ┌─────────────────────────────────┐
                  │  CoorootOrchestrator             │
                  │  (agent/orchestrator.py)         │
                  │                                  │
                  │  1. fetch_metrics()              │
                  │  2. lstm_anomaly_detector.run()  │
                  │  3. [if anomaly] root_cause.run()│
                  │  4. slo_predictor.forecast()     │
                  │  5. [if breach risk] alert()     │
                  │  6. runbook_generator.generate() │
                  └────────────┬────────────────────┘
                               │
            ┌──────────────────┼──────────────────────┐
            ↓                  ↓                       ↓
  ┌─────────────────┐  ┌──────────────────┐  ┌─────────────────────┐
  │ LSTM Anomaly    │  │ Root Cause       │  │ SLO Predictor       │
  │ Detector        │  │ Analyzer         │  │ (Prophet + NBEATS)  │
  │                 │  │                  │  │                     │
  │ - LSTM encoder  │  │ - Trace fetch    │  │ - 7-day history     │
  │ - recon error   │  │ - Dep graph      │  │ - 60min forecast    │
  │ - threshold     │  │ - LLM chain      │  │ - breach prob       │
  └─────────────────┘  └──────────────────┘  └─────────────────────┘
            │                  │                       │
            └──────────────────┴───────────────────────┘
                               ↓
                  ┌─────────────────────────┐
                  │ Runbook Generator       │
                  │ - BGE-large embed       │
                  │ - Template retrieval    │
                  │ - LLM draft runbook     │
                  │ - Markdown export       │
                  └─────────────────────────┘
                               ↓
                  ┌─────────────────────────┐
                  │ Output Artifacts        │
                  │ - Incident alerts (JSON)│
                  │ - Runbooks (Markdown)   │
                  │ - SLO forecast (JSON)   │
                  │ - Root cause chain (MD) │
                  └─────────────────────────┘
```

---

## Full Module Catalog

### `lstm_anomaly_detector.py`

**Responsibility:** Train an LSTM autoencoder on normal RED metric windows; detect anomalies via reconstruction error.

**Inputs:**
- `metrics_df`: DataFrame with columns [timestamp, service, rate, error_rate, p50_ms, p95_ms, p99_ms]
- `window_size`: int (default 60 — 60 data points = 1 minute at 1s resolution)

**Outputs:**
- `anomalies`: List[Dict] with keys: service, timestamp, anomaly_score, metric_dimensions, severity

**Algorithm:**
1. Normalize metrics per service (min-max scaling)
2. Create sliding windows of `window_size` timesteps
3. LSTM autoencoder: encoder (2-layer LSTM → 32 units) + decoder (2-layer LSTM → reconstruct)
4. Reconstruction error (MSE) per window
5. Anomaly if MSE > mean_train_error + 3σ
6. Online retraining: new 24h of normal data → update model weights weekly

**Quality gate:** Precision ≥ 0.85 on synthetic anomaly injection test set

---

### `root_cause_analyzer.py`

**Responsibility:** Given an anomalous service, fetch trace data, build dependency graph, and identify root cause via LLM reasoning.

**Inputs:**
- `anomaly`: Dict from lstm_anomaly_detector
- `service_map`: NetworkX DiGraph from Coroot API (nodes=services, edges=calls)
- `traces`: List of recent spans for the anomalous service window

**Outputs:**
- `root_cause_report`: Dict with keys: root_service, confidence, chain, llm_explanation, recommendations

**Algorithm:**
1. Fetch last 5-minute traces for anomalous service from Coroot API
2. Build directed dependency graph: A → B means A calls B
3. Traverse upstream from anomalous service (BFS, depth ≤ 5 hops)
4. Score each upstream service by: error_rate_delta × call_depth_weight
5. Top-3 candidate root services → pass to LLM with metric context
6. LLM prompt: "Given these upstream services and their metrics, which is most likely the root cause and why?"
7. Parse LLM response → structured dict with confidence score

**Quality gate:** LLM response must include service name that appears in dependency graph

---

### `slo_predictor.py`

**Responsibility:** Forecast SLI trends and predict the probability and time-to-breach for each SLO.

**Inputs:**
- `sli_history`: DataFrame [timestamp, service, sli_name, value] — 7 days of history
- `slo_targets`: Dict {service: {sli_name: {target, window_hours}}}

**Outputs:**
- `forecasts`: List[Dict] with keys: service, sli, forecast_60min, breach_probability, time_to_breach_minutes

**Algorithm:**
1. For each (service, SLI) pair: fit Prophet model on 7-day history
2. Generate 60-minute forecast with 80% CI
3. breach_probability = fraction of CI samples below SLO target
4. time_to_breach: first minute where P50 forecast breaches target
5. N-BEATS fallback: if Prophet fails (insufficient data), use N-BEATS with 168-step (7-day) lookback
6. Alert if breach_probability > 0.6 AND time_to_breach < 60 minutes

**Quality gate:** MAPE ≤ 15% on hold-out test set (last 2h of history)

---

### `runbook_generator.py`

**Responsibility:** Generate structured incident runbooks from incident context using LLM API and historical runbook templates.

**Inputs:**
- `incident`: Dict with keys: anomaly, root_cause_report, slo_forecast, affected_services
- `runbook_library`: List of past runbook embeddings from memory_manager

**Outputs:**
- `runbook`: Dict with keys: title, severity, summary, timeline, diagnosis_steps, remediation_steps, escalation, follow_up

**Algorithm:**
1. Embed incident summary with `all-MiniLM-L6-v2`
2. Retrieve top-3 similar historical runbooks from SQLite+FAISS
3. LLM prompt: "Given this incident context and these similar past runbooks, generate a structured runbook"
4. Parse LLM Markdown output → structured Dict
5. Store to memory_manager for future retrieval

**Quality gate:** Runbook must contain all 7 required sections; LLM output validated by JSON schema

---

## HuggingFace Model Selection

| Model | Task | Benchmark | Reason |
|-------|------|-----------|--------|
| `BAAI/bge-large-en-v1.5` | Incident embedding, similarity retrieval | MTEB #1 (as of 2024-Q1) | Best retrieval accuracy for technical English text |
| `facebook/bart-large-cnn` | Incident abstract summary | ROUGE-L 44.2 on CNN/DM | Production-proven abstractive summarization |
| `sentence-transformers/all-MiniLM-L6-v2` | Fast runbook template lookup | MTEB score 56.3, 80MB | Low-latency (5ms) retrieval, fits in 256MB RAM |
| `Salesforce/codet5p-770m` | Log/config snippet understanding | HumanEval 32.4% | Code-aware for infrastructure log analysis |

---

## LLM API Integration Spec

### Provider Chain
```
Primary:  Claude claude-opus-4-8 (long context: 200K tokens — trace data is large)
Fallback: OpenAI gpt-4o (structured JSON output for alert formatting)
Offline:  Ollama llama3 (privacy mode for internal telemetry)
```

### Prompt Templates

**Root Cause Analysis:**
```
System: You are an SRE expert analyzing distributed system failures.
User: Service {service} is showing anomalous behavior.
Upstream dependencies: {dependency_list}
Metrics snapshot (last 5 min): {metrics_json}
Recent error traces: {trace_sample}
Identify the root cause, explain the failure cascade, and provide 3 remediation steps.
Output JSON: {root_service, confidence_0_to_1, cascade_chain, explanation, remediation}
```

**Runbook Generation:**
```
System: You are an SRE writing incident runbook documentation.
User: Incident: {incident_summary}
Similar past runbooks: {runbook_examples}
Generate a runbook with sections: Summary, Impact, Detection, Diagnosis Steps, Remediation, Escalation, Follow-Up
```

**Token budget:** Root cause: ~2000 input + 500 output; Runbook: ~3000 input + 1500 output

---

## E2E Execution Flow

```
1. Orchestrator wakes (scheduled or triggered)
2. Fetch RED metrics for all services from Coroot REST API + Prometheus
3. Feed metrics to LSTM anomaly detector
4. If anomalies detected:
   a. Fetch service map and trace data from Coroot API
   b. Run root_cause_analyzer → get root cause chain
   c. LLM explains cascade
   d. Push structured alert to output queue
5. Run SLO predictor on all services (parallel)
6. If SLO breach predicted:
   a. Generate breach alert with time-to-breach estimate
7. If any alert generated:
   a. Run runbook_generator → draft runbook
   b. Save to memory + output directory
8. Log metrics to memory_manager
9. Sleep until next poll interval
```

---

## SECOND-KNOWLEDGE-BRAIN.md Integration

- **Sources:** ArXiv cs.DC + cs.LG + cs.NI, NSDI proceedings, Google SRE book, USENIX SREcon, Honeycomb/Lightstep blogs, Coroot GitHub releases
- **Crawl config:** ArXiv API query `cat:cs.DC AND (anomaly OR SLO OR observability OR root-cause)`, date filter: last 90 days
- **Update schedule:** Weekly (Sunday 02:00 UTC)
- **Dedup:** URL hash + title SHA256 — skip if already present
- **Impact on agent:** SECOND-KNOWLEDGE-BRAIN provides up-to-date algorithms for LSTM training, Prophet parameter tuning, and prompt engineering improvements

---

## Docker Services

| Service | Image | Purpose |
|---------|-------|---------|
| `coroot-ai-agent` | python:3.12-slim | AI sidecar (this codebase) |
| `coroot` | ghcr.io/coroot/coroot:0.19.0 | Upstream Coroot (pinned) |
| `prometheus` | prom/prometheus:v2.52.0 | Metrics storage |
| `clickhouse` | clickhouse/clickhouse-server:24.5 | Trace storage (Coroot backend) |
| `ollama` | ollama/ollama:latest | Offline LLM |

---

## Quality Gates

1. **LSTM anomaly precision ≥ 0.85** — measured via synthetic anomaly injection (spike + pattern shift)
2. **SLO forecast MAPE ≤ 15%** — validated on held-out 2h window before each model refresh
3. **Root cause accuracy ≥ 70%** — measured on historical incident dataset (service with highest score matches actual root cause)
4. **Runbook completeness ≥ 7/7 sections** — JSON schema validation after every LLM call
5. **End-to-end latency ≤ 45s** — from anomaly detection trigger to runbook ready

---

## Test Scenarios (Summary)

1. Single service latency spike → LSTM detects → root cause identified → runbook generated
2. Cascading failure (DB → service A → service B) → root cause chains to DB correctly
3. SLO predicted breach 30 min ahead → alert fired, remediation suggested
4. Healthy services → no false-positive alerts (precision check)
5. Offline mode (Ollama) → all features work without internet
6. High cardinality (50+ services) → system stays below 45s latency
7. Knowledge updater run → ≥5 new papers added to SECOND-KNOWLEDGE-BRAIN.md

---

## Key Design Decisions

1. **Sidecar architecture:** Python AI layer calls Coroot REST API. No Go code modifications. This allows Coroot upgrades without AI layer breakage.
2. **LSTM over Isolation Forest:** LSTM captures temporal patterns (gradual degradation), not just point anomalies. Critical for SLO prediction accuracy.
3. **Prophet primary, N-BEATS fallback:** Prophet handles trend+seasonality well for short SLI windows; N-BEATS requires more history but is more accurate for complex patterns.
4. **BGE-large for embeddings:** Best MTEB retrieval score justifies the 560MB model size for runbook retrieval where accuracy matters.
5. **Claude as primary LLM:** 200K context window allows full trace data in a single prompt. Critical for complex cascading failure analysis.
