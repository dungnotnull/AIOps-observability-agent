# coroot-enhanced — AIOps Observability Agent

**Tagline:** Fork of Coroot + LSTM anomaly detection + AI root cause + predictive SLO breach alerting

**Current Build Phase:** Phase 1 — Core Agent Modules

---

## Problem Statement

Modern distributed systems generate thousands of metrics, traces, and logs per second. Coroot provides excellent eBPF-based observability but lacks intelligent anomaly detection, root cause reasoning, and predictive SLO management. Operations teams spend 60-80% of incident response time correlating data manually. This agent forks Coroot and adds an AI/ML intelligence layer: LSTM-based RED metric anomaly detection, cross-service trace correlation with LLM-explained cascading failures, Prophet-based SLO breach prediction, and automatic incident runbook generation — transforming raw telemetry into actionable intelligence.

---

## Agent Architecture

```
Telemetry Stream (Coroot REST/Prometheus)
        ↓
┌──────────────────────────────────────────────────────────┐
│  Orchestrator (agent/orchestrator.py)                    │
│  ┌──────────────────────────────────────────────────┐    │
│  │  Polling Loop: fetch metrics → run modules       │    │
│  └──────────────────────────────────────────────────┘    │
│       ↕                  ↕                  ↕            │
│  ┌──────────┐  ┌──────────────┐  ┌──────────────────┐   │
│  │  LSTM    │  │  Root Cause  │  │  SLO Predictor   │   │
│  │ Anomaly  │  │  Analyzer    │  │  (Prophet/NBEATS) │   │
│  └──────────┘  └──────────────┘  └──────────────────┘   │
│       ↕                ↕                                  │
│  ┌──────────────────────────────────────────────────┐    │
│  │  Runbook Generator (LLM → incident docs)         │    │
│  └──────────────────────────────────────────────────┘    │
└──────────────────────────────────────────────────────────┘
        ↓              ↓              ↓
   LLM API       HuggingFace    Coroot REST API
  (llm_client)  (hf_model_mgr) (metrics/traces)
        ↓
  Incident Report / Runbook / Alert
```

---

## Module List (`agent/modules/`)

| File | Responsibility |
|------|----------------|
| `lstm_anomaly_detector.py` | LSTM autoencoder trained on RED metrics (Rate, Errors, Duration); detects anomalous time windows with reconstruction error threshold |
| `root_cause_analyzer.py` | Cross-service trace correlation; builds dependency graph; LLM explains cascading failure chains |
| `slo_predictor.py` | Prophet + N-BEATS time-series forecasting on SLI trends; predicts SLO breach N minutes ahead |
| `runbook_generator.py` | LLM synthesizes metrics context + historical incidents → draft incident runbook entries + auto-summaries |

---

## Tools (`agent/tools/`)

| File | Responsibility |
|------|----------------|
| `coroot_client.py` | REST API client for Coroot — fetches metrics, service maps, trace data |
| `prometheus_client.py` | Direct Prometheus query for RED metrics and custom SLIs |

---

## HuggingFace Models

| Model ID | Task | Why Chosen |
|----------|------|------------|
| `BAAI/bge-large-en-v1.5` | Incident text embedding for semantic similarity | MTEB leaderboard top performer for retrieval |
| `facebook/bart-large-cnn` | Incident summary generation | Strong abstractive summarization, production-tested |
| `sentence-transformers/all-MiniLM-L6-v2` | Fast runbook template retrieval | Low latency for real-time similarity search |
| `Salesforce/codet5p-770m` | Log/config snippet understanding | Code-aware encoder for infrastructure context |

---

## LLM API Integration

| Provider | Priority | Use Cases |
|----------|----------|-----------|
| Claude (claude-opus-4-8) | Primary | Root cause chain explanation, runbook generation, incident summary narrative |
| OpenAI (gpt-4o) | Fallback | Structured JSON output for alert formatting |
| Ollama (llama3) | Offline | Privacy-sensitive internal incident data |

---

## Knowledge Crawl Sources

- **ArXiv:** cs.DC (distributed computing), cs.NI (networking), cs.LG (time-series ML)
- **NSDI proceedings:** network system design and observability papers
- **USENIX SREcon:** SLO engineering, incident management research
- **Honeycomb/Lightstep engineering blogs:** observability best practices
- **Google SRE book updates:** SLI/SLO/SLA framework
- **Coroot GitHub releases:** upstream changelogs and new features
- **Update frequency:** Weekly (Sunday 02:00); Coroot releases: daily check

---

## Supporting Tools (`tools/`)

| File | Responsibility |
|------|----------------|
| `knowledge_updater.py` | crawl4ai pipeline → ArXiv + NSDI + SRE blogs → SECOND-KNOWLEDGE-BRAIN.md weekly |
| `llm_client.py` | Unified Claude/GPT-4o/Ollama client with streaming, retry, cost tracking |
| `hf_model_manager.py` | HuggingFace lazy loader with local cache, ONNX export, idle unload |

---

## Active Development Tasks

- [x] CLAUDE.md created
- [x] PROJECT-detail.md created
- [x] PROJECT-DEVELOPMENT-PHASE-TRACKING.md created
- [x] SECOND-KNOWLEDGE-BRAIN.md created
- [x] agent/main.py created
- [x] agent/orchestrator.py created
- [x] agent/modules/lstm_anomaly_detector.py created
- [x] agent/modules/root_cause_analyzer.py created
- [x] agent/modules/slo_predictor.py created
- [x] agent/modules/runbook_generator.py created
- [x] agent/memory/memory_manager.py created
- [x] tools/knowledge_updater.py created
- [x] tools/llm_client.py created
- [x] tools/hf_model_manager.py created
- [x] config/agent_config.yaml created
- [x] config/.env.example created
- [x] docker/docker-compose.yml created
- [x] tests/test-scenarios.md created
- [x] tests/test_agent.py created
- [x] requirements.txt created
- [x] upstream/README.md created
- [x] ai_layer/patches/coroot_ai_integration.md created

---

**Upstream:** Coroot v0.19.0 (pinned)
**Cluster:** D — DevOps, Infrastructure & Security Intelligence
**Architecture:** Sidecar AI container — no upstream Go code modifications
