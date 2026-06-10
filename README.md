# coroot-enhanced

**AIOps Observability Agent** — an intelligent sidecar that adds LSTM anomaly detection, AI root cause analysis, predictive SLO breach alerting, and automated runbook generation on top of [Coroot](https://github.com/coroot/coroot).

[![CI](https://github.com/coroot-enhanced/coroot-enhanced/actions/workflows/ci.yml/badge.svg)](https://github.com/coroot-enhanced/coroot-enhanced/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-green.svg)](https://python.org)

---

## What It Does

| Capability | Before (Coroot only) | After (coroot-enhanced) |
|-----------|----------------------|-------------------------|
| Anomaly detection | :x: Threshold alerts only | :white_check_mark: LSTM autoencoder per service (precision >= 0.85) |
| SLO breach warning | :x: Only after breach occurs | :white_check_mark: Prophet forecast >= 30 min ahead |
| Root cause analysis | :x: Manual investigation (30-90 min) | :white_check_mark: Automated LLM explanation (< 45s) |
| Incident documentation | :x: Manual runbook writing | :white_check_mark: Auto-generated 7-section runbooks |
| Knowledge base | :x: Static | :white_check_mark: Self-updating via weekly paper crawl |

---

## Architecture

```
Coroot v0.19.0 (unchanged)          coroot-enhanced AI Sidecar
+---------------------------+          +---------------------------------+
|  eBPF metrics             |<--REST-->|  Orchestrator (60s poll)        |
|  Service maps             |          |    +-- LSTM Anomaly Detector   |
|  Trace storage             |          |    +-- Root Cause Analyzer     |
|  Dashboards               |          |    +-- SLO Predictor (Prophet) |
|  Basic alerting           |          |    +-- Runbook Generator (LLM) |
+---------------------------+          |         |                      |
       |                             |    Memory (SQLite + FAISS)      |
       |                             |    LLM Client (Claude/GPT/Ollama)|
       v                             |    HF Models (BGE/BART/MiniLM) |
  Prometheus                          +---------------------------------+
  ClickHouse                                         |
                                                     v
                                          Incident Alerts / Runbooks / SLO Forecasts
```

**Zero modifications to Coroot's Go codebase.** The AI layer communicates exclusively via Coroot's REST API.

---

## Quick Start

### Prerequisites

- Docker & Docker Compose v2+
- 4 GB RAM minimum (8 GB recommended for ML models)
- Optional: NVIDIA GPU for faster inference
- Optional: Anthropic API key for Claude (falls back to Ollama offline)

### 1. Clone and Configure

```bash
git clone https://github.com/coroot-enhanced/coroot-enhanced.git
cd coroot-enhanced

# Copy environment template and add your API keys
cp config/.env.example config/.env
# Edit config/.env with your ANTHROPIC_API_KEY and/or OPENAI_API_KEY
```

### 2. Start the Stack

```bash
# Start all services (Coroot + AI agent + Prometheus + ClickHouse + Ollama)
docker compose -f docker/docker-compose.yml up -d

# Or without GPU (CPU-only for Ollama):
docker compose -f docker/docker-compose.yml --profile cpu up -d
```

### 3. Verify

```bash
# Health check
curl http://localhost:8765/health

# Run analysis on all services
python -m agent.main analyze

# Forecast SLO breaches
python -m agent.main slo --forecast-minutes 60

# Start continuous monitoring
python -m agent.main serve --host 0.0.0.0 --port 8765
```

---

## CLI Commands

```bash
# Analyze all services for anomalies
python -m agent.main analyze [--service SERVICE] [--window MINUTES]

# Forecast SLO breaches
python -m agent.main slo [--service SERVICE] [--forecast-minutes 60]

# Deep-dive root cause for a specific service
python -m agent.main root-cause --service SERVICE

# List recent incidents
python -m agent.main incidents [--limit 20]

# List generated runbooks
python -m agent.main runbooks [--limit 10]

# Start HTTP server with continuous monitoring
python -m agent.main serve [--host 0.0.0.0] [--port 8765] [--poll-interval 60]

# Trigger knowledge base update
python -m agent.main update-knowledge
```

## REST API

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Health check |
| `POST` | `/analyze` | Run full analysis pipeline |
| `POST` | `/slo/forecast` | Forecast SLO breaches |
| `GET` | `/incidents` | List recent incidents |
| `GET` | `/runbooks` | List generated runbooks |
| `GET` | `/slo/status` | Get SLO status summary |

---

## Configuration

Main config file: [`config/agent_config.yaml`](config/agent_config.yaml)

Key settings:

| Setting | Default | Description |
|---------|---------|-------------|
| `agent.poll_interval_seconds` | 60 | Metrics polling interval |
| `lstm.window_size` | 60 | LSTM autoencoder window size |
| `slo.forecast_minutes` | 60 | SLO forecast horizon |
| `slo.breach_alert_threshold` | 0.6 | Breach probability alert threshold |
| `llm.primary_provider` | claude | LLM provider: `claude`, `openai`, or `ollama` |
| `memory.retention_days` | 90 | Data retention period |

Environment variables override YAML config - see [`config/.env.example`](config/.env.example).

---

## Module Details

### LSTM Anomaly Detector (`agent/modules/lstm_anomaly_detector.py`)
- Per-service LSTM autoencoder (2-layer encoder, 2-layer decoder)
- Reconstruction error threshold: mean + 3 sigma
- Statistical fallback when PyTorch unavailable
- Online retraining support

### Root Cause Analyzer (`agent/modules/root_cause_analyzer.py`)
- Fetches service dependency graph from Coroot API
- BFS upstream traversal with error-rate x depth scoring
- LLM-powered cascade explanation (Claude/GPT/Ollama)
- Heuristic fallback when LLM unavailable

### SLO Predictor (`agent/modules/slo_predictor.py`)
- Prophet forecasting with weekly seasonality
- N-BEATS fallback for complex patterns
- Monte Carlo breach probability estimation
- Linear trend extrapolation fallback

### Runbook Generator (`agent/modules/runbook_generator.py`)
- MiniLM embedding for historical runbook retrieval
- LLM-generated 7-section structured runbooks
- JSON schema validation with missing-section backfill
- Markdown export with severity classification

---

## HuggingFace Models

| Model | Task | Size |
|-------|------|------|
| `BAAI/bge-large-en-v1.5` | Incident text embedding | 1.3 GB |
| `facebook/bart-large-cnn` | Incident summary generation | 1.6 GB |
| `sentence-transformers/all-MiniLM-L6-v2` | Fast runbook retrieval | 80 MB |
| `Salesforce/codet5p-770m` | Log/config snippet understanding | 1.1 GB |
| `BAAI/bge-reranker-large` | Cross-encoder reranking | 1.3 GB |

Models are lazy-loaded on first use and automatically unloaded after 10 minutes idle.

---

## Development

### Local Setup

```bash
# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
# .venv\Scripts\activate   # Windows

# Install dependencies
pip install -e ".[dev]"

# Run tests
pytest tests/ -v

# Run linter
ruff check .

# Format code
ruff format .
```

### Running Tests

```bash
# All tests
make test

# With coverage
pytest tests/ -v --cov=agent --cov=tools --cov-report=html

# Specific test class
pytest tests/test_agent.py::TestLSTMAnomalyDetector -v
```

### Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines. Bug reports and feature requests welcome via GitHub Issues.

---

## Deployment

### Docker Compose (Recommended)

```bash
docker compose -f docker/docker-compose.yml up -d
```

### Kubernetes

```bash
kubectl apply -f deploy/k8s/
```

See [deploy/README.md](deploy/README.md) for full Kubernetes deployment instructions.

---

## Project Structure

```
coroot-enhanced/
+-- agent/
|   +-- __init__.py
|   +-- main.py                  # CLI + FastAPI entry point
|   +-- orchestrator.py          # Core decision loop
|   +-- memory/
|   |   +-- __init__.py
|   |   +-- memory_manager.py    # SQLite persistence
|   +-- modules/
|   |   +-- __init__.py
|   |   +-- lstm_anomaly_detector.py
|   |   +-- root_cause_analyzer.py
|   |   +-- slo_predictor.py
|   |   +-- runbook_generator.py
|   +-- tools/
|       +-- __init__.py
|       +-- alert_notifier.py    # Cross-agent notifications
|       +-- coroot_client.py     # Coroot REST API client
|       +-- prometheus_client.py # Prometheus client
+-- tools/
|   +-- __init__.py
|   +-- llm_client.py           # Claude/OpenAI/Ollama unified client
|   +-- hf_model_manager.py     # HuggingFace lazy loader
|   +-- knowledge_updater.py    # Weekly research paper crawler
+-- config/
|   +-- __init__.py
|   +-- agent_config.yaml       # Main configuration
|   +-- settings.py             # Config loader
|   +-- .env.example            # Environment variable template
+-- docker/
|   +-- Dockerfile              # Multi-stage Python image
|   +-- docker-compose.yml      # Full stack deployment
|   +-- prometheus.yml          # Prometheus scrape config
+-- deploy/
|   +-- README.md               # Kubernetes deployment guide
|   +-- k8s/                    # Kubernetes manifests
+-- tests/
|   +-- test_agent.py           # 30+ automated tests
+-- pyproject.toml              # Python packaging
+-- Makefile                    # Common dev commands
+-- requirements.txt             # Python dependencies
+-- LICENSE                      # Apache 2.0
+-- CLAUDE.md                    # Architecture reference
+-- SECOND-KNOWLEDGE-BRAIN.md   # Research knowledge base
+-- PROJECT-detail.md           # Full technical specification
```

---

## License

Apache License 2.0 - see [LICENSE](LICENSE).

This project builds on [Coroot](https://github.com/coroot/coroot) (Apache 2.0) as an unmodified upstream dependency.

---

## Acknowledgments

- [Coroot](https://coroot.io) - eBPF-based zero-instrumentation observability
- [Prophet](https://facebook.github.io/prophet/) - time-series forecasting
- [PyTorch](https://pytorch.org/) - LSTM autoencoder training
- [HuggingFace](https://huggingface.co/) - embedding and summarization models
- [Anthropic](https://anthropic.com/) - Claude LLM for root cause analysis and runbook generation