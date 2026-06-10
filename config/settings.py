"""Load agent configuration from YAML file with environment variable overrides."""

import os
from pathlib import Path

import yaml


def load_config(config_path=None) -> dict:
    if config_path is None:
        config_path = Path(__file__).parent / "agent_config.yaml"
    config_path = Path(config_path)

    if config_path.exists():
        with open(config_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    else:
        cfg = {}

    # Apply environment variable overrides
    overrides = {
        ("coroot", "base_url"): "COROOT_BASE_URL",
        ("coroot", "api_key"): "COROOT_API_KEY",
        ("prometheus", "base_url"): "PROMETHEUS_BASE_URL",
        ("llm", "ollama_base_url"): "OLLAMA_BASE_URL",
        ("llm", "ollama_model"): "OLLAMA_MODEL",
        ("agent", "poll_interval_seconds"): "POLL_INTERVAL_SECONDS",
        ("agent", "log_level"): "LOG_LEVEL",
        ("memory", "db_path"): "DB_PATH",
    }
    for (section, key), env_var in overrides.items():
        val = os.environ.get(env_var)
        if val is not None:
            cfg.setdefault(section, {})[key] = val

    return cfg
