# Kubernetes Deployment Guide - coroot-enhanced

## Prerequisites

- Kubernetes 1.27+ with kubectl configured
- At least 4 GB RAM available for the AI agent pod
- Persistent volume provisioner (default StorageClass)
- Optional: NVIDIA GPU device plugin for Ollama acceleration

## Quick Deploy

### 1. Create secrets

```bash
# Edit deploy/k8s/01-secrets.yaml with your actual API keys before deploying
kubectl apply -f deploy/k8s/01-secrets.yaml
```

### 2. Deploy all resources

```bash
kubectl apply -f deploy/k8s/
```

### 3. Verify

```bash
kubectl get pods -n coroot-enhanced
kubectl port-forward svc/coroot-ai-agent 8765:8765 -n coroot-enhanced
curl http://localhost:8765/health
kubectl logs -f deployment/coroot-ai-agent -n coroot-enhanced
```

## Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| COROOT_BASE_URL | http://coroot:8080 | Coroot API endpoint |
| PROMETHEUS_BASE_URL | http://prometheus:9090 | Prometheus endpoint |
| OLLAMA_BASE_URL | http://ollama:11434 | Ollama LLM endpoint |
| LOG_LEVEL | INFO | Logging level (DEBUG, INFO, WARNING, ERROR) |
| POLL_INTERVAL_SECONDS | 60 | Metrics polling interval |
| ANTHROPIC_API_KEY | (required) | Anthropic Claude API key |
| OPENAI_API_KEY | (optional) | OpenAI GPT-4o API key |

### Resource Requirements

| Resource | Request | Limit | Notes |
|----------|---------|-------|-------|
| CPU | 500m | 2 | Spikes during LSTM training |
| Memory | 1Gi | 4Gi | HuggingFace models require ~2GB |
| Storage (models) | 10Gi | - | HuggingFace model cache |
| Storage (data) | 5Gi | - | SQLite + FAISS index |
| Storage (output) | 2Gi | - | Generated runbooks |

## Monitoring

The agent exposes a /health endpoint on port 8765. Prometheus scrape config is included in the pod annotations.

## Ollama (Offline LLM)

For air-gapped or privacy-sensitive deployments, deploy Ollama alongside the agent and pull the llama3 model inside the Ollama pod.

## Troubleshooting

### Pod stuck in CrashLoopBackOff

Check logs: kubectl logs deployment/coroot-ai-agent -n coroot-enhanced --previous

Common causes: Missing API keys, OOM killed, Coroot not reachable.

### Models not downloading

HuggingFace models download on first use (~5 GB total). Ensure internet access and sufficient storage.

### Slow inference on CPU

Use Ollama with smaller models, disable HF models in config, or increase poll interval to 120s.

## Cleanup

```bash
kubectl delete -f deploy/k8s/
```