.PHONY: help install dev test lint format typecheck clean docker-up docker-down docker-logs

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*'  | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", 1, 2}'

install: ## Install package in current environment
	pip install -e .

dev: ## Install with dev dependencies
	pip install -e ".[dev]"

test: ## Run all tests
	pytest tests/ -v --tb=short

test-cov: ## Run tests with coverage report
	pytest tests/ -v --cov=agent --cov=tools --cov-report=term-missing --cov-report=html

test-integration: ## Run only integration tests (requires running services)
	pytest tests/ -v -m integration

lint: ## Check code style with ruff
	ruff check .

format: ## Auto-format code with ruff
	ruff format .

typecheck: ## Run mypy type checking
	mypy agent/ tools/ config/ --ignore-missing-imports

clean: ## Remove build artifacts and caches
	rm -rf build/ dist/ *.egg-info .pytest_cache .mypy_cache .ruff_cache htmlcov/
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true

docker-up: ## Start all services via Docker Compose
	docker compose -f docker/docker-compose.yml up -d

docker-up-cpu: ## Start services without GPU (CPU-only Ollama)
	docker compose -f docker/docker-compose.yml --profile cpu up -d

docker-down: ## Stop all Docker services
	docker compose -f docker/docker-compose.yml down

docker-logs: ## Follow AI agent logs
	docker compose -f docker/docker-compose.yml logs -f coroot-ai-agent

docker-build: ## Build Docker image
	docker compose -f docker/docker-compose.yml build

knowledge-update: ## Run knowledge base crawler
	python -m agent.main update-knowledge

audit: ## Check dependencies for known vulnerabilities
	pip-audit