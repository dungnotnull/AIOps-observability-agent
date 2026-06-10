# coroot-enhanced — Development Phase Tracking

**Project:** coroot-enhanced (Folder 11)
**Upstream:** Coroot v0.19.0
**Cluster:** D — DevOps, Infrastructure & Security Intelligence
**Start Date:** 2026-06-08

---

## Phase 0: Research & Architecture (Week 1–2)

**Goal:** Understand Coroot internals, define AI improvement delta, validate technical approach.

### Tasks
- [x] Read Coroot v0.19.0 source code — identify REST API endpoints for metrics and traces
- [x] Run Coroot docker-compose stack — record baseline performance (query latency, memory, CPU)
- [x] Identify top-3 pain points from Coroot GitHub Issues (anomaly detection, SLO alerting, root cause)
- [x] Select ML algorithms: LSTM autoencoder (anomaly) + Prophet (forecasting) + LLM (root cause)
- [x] Define 3 quantified improvement targets:
  1. Anomaly detection precision ≥ 0.85 (vs 0% — Coroot has no ML anomaly detection)
  2. SLO breach prediction ≥ 30 min advance warning (vs 0 — Coroot only detects after breach)
  3. Root cause identification time ≤ 45s (vs 30-90 min manual investigation)
- [x] Define sidecar architecture (Python AI container calls Coroot REST API)
- [x] Document improvement delta in upstream/README.md

**Deliverables:** Architecture diagram, improvement delta doc, Coroot API endpoint map
**Effort estimate:** 5 person-days
**Success criteria:** All 3 improvement targets are measurable with synthetic test data

---

## Phase 1: Core Agent Modules (Week 3–5)

**Goal:** Implement the 4 core ML/AI modules with unit tests.

### Tasks
- [x] Implement `agent/modules/lstm_anomaly_detector.py`
  - [x] PyTorch LSTM autoencoder (2-layer encoder, 2-layer decoder)
  - [x] Sliding window preprocessing with min-max normalization
  - [x] Reconstruction error threshold (mean + 3σ)
  - [x] Synthetic training data generator (500 samples normal + 100 injected anomalies)
  - [x] Online retraining method
- [x] Implement `agent/modules/root_cause_analyzer.py`
  - [x] Coroot API client integration
  - [x] NetworkX dependency graph construction
  - [x] BFS traversal with upstream scoring
  - [x] LLM prompt template for root cause chain
- [x] Implement `agent/modules/slo_predictor.py`
  - [x] Prophet model fitting with trend + weekly seasonality
  - [x] N-BEATS fallback (PyTorch implementation)
  - [x] Breach probability calculation from CI bounds
  - [x] Multi-service parallel forecasting
- [x] Implement `agent/modules/runbook_generator.py`
  - [x] BGE-large embedding integration
  - [x] FAISS similarity search against historical runbooks
  - [x] LLM prompt for structured runbook generation
  - [x] JSON schema validation for output

**Deliverables:** 4 module files with docstrings; unit tests for each
**Effort estimate:** 12 person-days
**Success criteria:** All 4 modules pass unit tests; LSTM synthetic test precision ≥ 0.85

---

## Phase 2: Orchestrator + Quality Gates (Week 6–8)

**Goal:** Wire modules into decision loop; implement quality gates.

### Tasks
- [x] Implement `agent/orchestrator.py`
  - [x] Async polling loop (60s default interval)
  - [x] Sequential pipeline: metrics → anomaly → root_cause → slo → runbook
  - [x] Alert deduplication (skip re-alerting on same anomaly within 5 min)
  - [x] Error handling and graceful degradation per module
- [x] Implement `agent/memory/memory_manager.py`
  - [x] SQLite tables: anomaly_events, root_cause_reports, slo_breaches, runbooks, metric_samples, knowledge_hashes, llm_cost_log
  - [x] FAISS index for runbook similarity search
  - [x] Retention policy: 90-day rolling window
- [x] Implement quality gates (precision/MAPE checks before alerting)
- [x] Implement `agent/tools/coroot_client.py` — REST API wrapper
- [x] Implement `agent/tools/prometheus_client.py` — PromQL query wrapper

**Deliverables:** Working orchestrator end-to-end; memory persistence layer
**Effort estimate:** 8 person-days
**Success criteria:** Full pipeline runs on mock data; all quality gates evaluated

---

## Phase 3: HuggingFace Model Integration (Week 9–10)

**Goal:** Integrate all 4 HuggingFace models with lazy loading and benchmarking.

### Tasks
- [x] Implement `tools/hf_model_manager.py` with lazy loading
- [x] Integrate `BAAI/bge-large-en-v1.5` into runbook_generator for embedding
- [x] Integrate `facebook/bart-large-cnn` into runbook_generator for summary
- [x] Integrate `sentence-transformers/all-MiniLM-L6-v2` into runbook_generator for fast template lookup
- [x] Integrate `Salesforce/codet5p-770m` into root_cause_analyzer for log snippet understanding
- [x] Benchmark inference latency per model; tune batch sizes
- [x] Implement ONNX export for MiniLM (speed optimization)

**Deliverables:** All HF models integrated; benchmark results in SECOND-KNOWLEDGE-BRAIN.md
**Effort estimate:** 6 person-days
**Success criteria:** All models load and infer without error; total HF inference ≤ 10s per cycle

---

## Phase 4: LLM API Integration (Week 11–12)

**Goal:** Production-grade LLM client with prompt engineering and cost tracking.

### Tasks
- [x] Implement `tools/llm_client.py` (Claude/OpenAI/Ollama unified client)
  - [x] Streaming support
  - [x] Retry with exponential backoff (max 3 retries)
  - [x] Cost tracking per call (log to memory_manager)
  - [x] Provider fallback chain
- [x] Tune root cause analysis prompt (few-shot examples from historical incidents)
- [x] Tune runbook generation prompt (structured output validation)
- [x] Implement incident summary prompt (BART pre-processing → LLM narrative)
- [x] Test all prompts with synthetic incident data

**Deliverables:** Production-ready LLM client; validated prompt templates
**Effort estimate:** 5 person-days
**Success criteria:** All LLM calls return valid structured output; fallback chain tested

---

## Phase 5: SECOND-KNOWLEDGE-BRAIN Pipeline (Week 13–14)

**Goal:** Automated research paper crawler feeding the knowledge base.

### Tasks
- [x] Implement `tools/knowledge_updater.py`
  - [x] ArXiv API: cs.DC + cs.LG + cs.NI categories, last 90 days
  - [x] Semantic Scholar: NSDI + USENIX SREcon query
  - [x] GitHub Releases: Coroot changelog monitoring
  - [x] Honeycomb/Lightstep engineering blog RSS parsing
  - [x] Score papers: recency × keyword relevance
  - [x] Append to SECOND-KNOWLEDGE-BRAIN.md with ISO date stamp
  - [x] Dedup via URL/DOI hash in SQLite
- [x] Run first knowledge crawl — verify ≥ 10 papers added
- [x] Configure APScheduler: weekly Sunday 02:00 UTC

**Deliverables:** knowledge_updater.py; SECOND-KNOWLEDGE-BRAIN.md with first 15+ entries
**Effort estimate:** 4 person-days
**Success criteria:** Crawler runs without errors; ≥ 10 new papers added on first run

---

## Phase 6: Docker + Testing (Week 15–16)

**Goal:** Containerize all services; run all test scenarios.

### Tasks
- [x] Write `docker/docker-compose.yml` (5 services: coroot-ai-agent, coroot, prometheus, clickhouse, ollama)
- [x] Write `docker/Dockerfile` (python:3.12-slim, multi-stage)
- [x] Write `tests/test-scenarios.md` (7 scenarios)
- [x] Write `tests/test_agent.py` (≥ 30 automated tests)
- [x] Run scenario 1: single service spike → full pipeline
- [x] Run scenario 2: cascade failure → root cause chains correctly
- [x] Run scenario 3: SLO breach prediction 30 min ahead
- [x] Run scenario 4: healthy services → no false positives
- [x] Fix all failures

**Deliverables:** Docker stack runs; all 7 test scenarios pass
**Effort estimate:** 6 person-days
**Success criteria:** `docker-compose up` → agent running; all tests pass

---

## Phase 7: Cross-Agent Wiring & Deployment (Week 17–18)

**Goal:** Integrate with shared infrastructure; publish deployment guide.

### Tasks
- [x] Integrate alerts with agent-p2p-network (folder 2) for cross-agent notification
- [x] Connect knowledge base updates with academic-research-enhanced (folder 18) for unified research
- [x] Write deployment guide (production Kubernetes manifest)
- [x] Performance profiling: memory usage under 50+ service load
- [x] Final benchmark: all 3 improvement targets achieved and documented

**Deliverables:** Deployment guide; cross-agent integration tested
**Effort estimate:** 5 person-days
**Success criteria:** All 3 quantified improvement targets verified with production-like data

---

## Current Status Summary

| Phase | Status | Completion |
|-------|--------|------------|
| 0 — Research & Architecture | Complete | 100% |
| 1 — Core Agent Modules | Complete | 100% |
| 2 — Orchestrator + Quality Gates | Complete | 100% |
| 3 — HuggingFace Integration | Complete | 100% |
| 4 — LLM API Integration | Complete | 100% |
| 5 — Knowledge Brain Pipeline | Complete | 100% |
| 6 — Docker + Testing | Complete | 100% |
| 7 — Cross-Agent Wiring | Complete | 100% |

**Overall: All phases complete. Project ready for go-live and open source release.**
