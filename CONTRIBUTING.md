# Contributing to coroot-enhanced

Thank you for your interest in contributing! This guide covers how to set up your development environment and submit changes.

## Quick Start

1. **Fork** the repository on GitHub
2. **Clone** your fork locally:

```bash
git clone https://github.com/YOUR_USERNAME/coroot-enhanced.git
cd coroot-enhanced
```

3. **Create a virtual environment** and install dev dependencies:

```bash
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
pip install -e ".[dev]"
```

4. **Create a feature branch**:

```bash
git checkout -b feature/your-feature-name
```

## Development Workflow

### Running Tests

```bash
# Run all tests
make test

# Run with coverage
pytest tests/ -v --cov=agent --cov=tools --cov-report=term-missing

# Run a specific test class
pytest tests/test_agent.py::TestLSTMAnomalyDetector -v
```

### Code Style

We use [ruff](https://docs.astral.sh/ruff/) for linting and formatting:

```bash
# Check for issues
make lint

# Auto-format
make format
```

### Type Checking

```bash
make typecheck
```

## Pull Request Process

1. **Ensure all tests pass** - `make test` must complete with zero failures
2. **Add tests** for any new functionality - aim for >= 80% coverage on new code
3. **Update documentation** - if you add a module or change behavior, update `CLAUDE.md` and the relevant docstrings
4. **Keep PRs focused** - one logical change per PR
5. **Write clear commit messages** - follow [Conventional Commits](https://www.conventionalcommits.org/):

```
feat: add deployment impact analyzer module
fix: handle empty DataFrame in SLO predictor
docs: update architecture diagram
refactor: extract embedding logic from runbook generator
```

## Adding a New Module

To add a new AI capability (e.g., deployment impact analysis):

1. Create `agent/modules/your_module.py` with a class that accepts `config: dict` in `__init__`
2. Add to orchestrator: call the module in `run_once()` after existing steps
3. Add config section to `config/agent_config.yaml`
4. Add tests to `tests/test_agent.py`
5. Update `CLAUDE.md` module list and `PROJECT-detail.md`

## Reporting Bugs

Open a [GitHub Issue](https://github.com/coroot-enhanced/coroot-enhanced/issues) with:

- **Coroot version**: output of `curl http://localhost:8080/api/v1/version`
- **Agent version**: output of `curl http://localhost:8765/health`
- **Steps to reproduce**
- **Expected vs actual behavior**
- **Logs**: relevant output from `docker logs coroot-ai-agent`

## Security Vulnerabilities

See [SECURITY.md](SECURITY.md) for responsible disclosure guidelines.

## Code of Conduct

See [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

## License

By contributing, you agree that your contributions will be licensed under the [Apache License 2.0](LICENSE).