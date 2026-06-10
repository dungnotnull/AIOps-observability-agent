"""
LSTM Autoencoder Anomaly Detector for RED Metrics.

Trains a per-service LSTM autoencoder on normal RED metric windows.
Anomaly = reconstruction error exceeds mean_train_error + 3σ threshold.
"""

import logging
import pickle
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── Optional PyTorch import ───────────────────────────────────────────────────
try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    logger.warning("PyTorch not available — using statistical fallback for anomaly detection")


class LSTMAutoencoder(nn.Module if TORCH_AVAILABLE else object):
    """LSTM autoencoder: encoder compresses → decoder reconstructs input sequence."""

    def __init__(self, input_size: int, hidden_size: int = 32, num_layers: int = 2):
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch required for LSTMAutoencoder")
        super().__init__()
        self.encoder = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.decoder = nn.LSTM(
            input_size=hidden_size,
            hidden_size=input_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.output_layer = nn.Linear(input_size, input_size)

    def forward(self, x):
        _, (hidden, _) = self.encoder(x)
        # Repeat the final hidden state across the sequence length for decoding
        seq_len = x.shape[1]
        context = hidden[-1].unsqueeze(1).repeat(1, seq_len, 1)
        decoded, _ = self.decoder(context)
        return self.output_layer(decoded)


class LSTMAnomalyDetector:
    """
    Per-service LSTM autoencoder anomaly detector.

    For each service, trains (or loads) an LSTM autoencoder on the last
    24h of normal RED metric windows. Detects anomalies by comparing
    reconstruction error against a threshold: mean + 3σ of training errors.
    """

    METRIC_COLS = ["rate", "error_rate", "p50_ms", "p95_ms", "p99_ms"]
    DEFAULT_WINDOW = 60      # 60 timesteps per window
    DEFAULT_STRIDE = 10      # stride for window extraction
    SEVERITY_THRESHOLDS = {
        "critical": 5.0,
        "high": 3.0,
        "medium": 2.0,
    }

    def __init__(self, config: dict):
        self.config = config
        self.window_size: int = config.get("lstm", {}).get("window_size", self.DEFAULT_WINDOW)
        self.hidden_size: int = config.get("lstm", {}).get("hidden_size", 32)
        self.num_layers: int = config.get("lstm", {}).get("num_layers", 2)
        self.epochs: int = config.get("lstm", {}).get("epochs", 30)
        self.lr: float = config.get("lstm", {}).get("learning_rate", 1e-3)

        models_dir = Path(__file__).parent.parent.parent / "models"
        models_dir.mkdir(exist_ok=True)
        self.models_dir = models_dir

        # Per-service state: {service_name: (model | None, scaler, threshold_mean, threshold_std)}
        self._service_state: dict[str, dict] = {}

    def detect(self, metrics_df: pd.DataFrame) -> list[dict[str, Any]]:
        """
        Run anomaly detection across all services in metrics_df.

        Returns list of anomaly dicts with keys:
          service, timestamp, anomaly_score, severity, anomalous_metrics
        """
        anomalies = []
        services = metrics_df["service"].unique() if "service" in metrics_df.columns else []

        for service in services:
            svc_df = metrics_df[metrics_df["service"] == service].copy()
            svc_df = svc_df.sort_values("timestamp")

            try:
                service_anomalies = self._detect_service(service, svc_df)
                anomalies.extend(service_anomalies)
            except Exception as exc:
                logger.error("Anomaly detection failed for %s: %s", service, exc)

        return sorted(anomalies, key=lambda a: a["anomaly_score"], reverse=True)

    def _detect_service(self, service: str, svc_df: pd.DataFrame) -> list[dict]:
        """Detect anomalies for a single service."""
        if len(svc_df) < self.window_size:
            logger.debug("Insufficient data for %s (%d < %d)", service, len(svc_df), self.window_size)
            return []

        available_cols = [c for c in self.METRIC_COLS if c in svc_df.columns]
        if not available_cols:
            logger.warning("No RED metric columns found for %s", service)
            return []

        state = self._get_or_train_service(service, svc_df, available_cols)
        return self._score_windows(service, svc_df, available_cols, state)

    def _get_or_train_service(self, service: str, svc_df: pd.DataFrame, cols: list[str]) -> dict:
        """Load cached model or train a new one."""
        model_path = self.models_dir / f"lstm_{service.replace('/', '_')}.pkl"

        if service not in self._service_state:
            if model_path.exists():
                try:
                    with open(model_path, "rb") as f:
                        self._service_state[service] = pickle.load(f)
                    logger.debug("Loaded LSTM model for %s from cache", service)
                except Exception:
                    self._service_state[service] = self._train(service, svc_df, cols)
            else:
                self._service_state[service] = self._train(service, svc_df, cols)
                try:
                    with open(model_path, "wb") as f:
                        pickle.dump(self._service_state[service], f)
                except Exception:
                    pass  # Cache write failure is non-fatal

        return self._service_state[service]

    def _train(self, service: str, svc_df: pd.DataFrame, cols: list[str]) -> dict:
        """Train LSTM autoencoder (or statistical fallback) on recent normal data."""
        logger.info("Training anomaly model for service: %s", service)
        matrix = svc_df[cols].values.astype(np.float32)

        # Normalize
        scaler_mean = matrix.mean(axis=0)
        scaler_std = matrix.std(axis=0) + 1e-8
        normalized = (matrix - scaler_mean) / scaler_std

        # Extract windows
        windows = self._extract_windows(normalized)
        if len(windows) < 10:
            return self._train_statistical_fallback(service, matrix, scaler_mean, scaler_std)

        if TORCH_AVAILABLE:
            return self._train_lstm(service, windows, cols, scaler_mean, scaler_std)
        else:
            return self._train_statistical_fallback(service, matrix, scaler_mean, scaler_std)

    def _train_lstm(
        self, service: str, windows: np.ndarray, cols: list[str],
        scaler_mean: np.ndarray, scaler_std: np.ndarray,
    ) -> dict:
        """Train LSTM autoencoder on normalized windows."""
        model = LSTMAutoencoder(input_size=len(cols), hidden_size=self.hidden_size, num_layers=self.num_layers)
        optimizer = torch.optim.Adam(model.parameters(), lr=self.lr)
        criterion = nn.MSELoss()

        X = torch.tensor(windows, dtype=torch.float32)
        train_size = int(len(X) * 0.9)
        X_train = X[:train_size]

        model.train()
        for epoch in range(self.epochs):
            optimizer.zero_grad()
            reconstructed = model(X_train)
            loss = criterion(reconstructed, X_train)
            loss.backward()
            optimizer.step()

        # Compute threshold from training reconstruction errors
        model.eval()
        with torch.no_grad():
            train_recon = model(X_train)
            train_errors = ((train_recon - X_train) ** 2).mean(dim=(1, 2)).numpy()

        threshold_mean = float(train_errors.mean())
        threshold_std = float(train_errors.std())
        logger.info("LSTM trained for %s: threshold=%.4f ± %.4f", service, threshold_mean, threshold_std)

        return {
            "type": "lstm",
            "model": model,
            "scaler_mean": scaler_mean,
            "scaler_std": scaler_std,
            "threshold_mean": threshold_mean,
            "threshold_std": threshold_std,
            "trained_at": datetime.now(timezone.utc).isoformat(),
        }

    def _train_statistical_fallback(
        self, service: str, matrix: np.ndarray,
        scaler_mean: np.ndarray, scaler_std: np.ndarray,
    ) -> dict:
        """Statistical fallback: use z-score based anomaly detection."""
        logger.info("Using statistical fallback for %s (PyTorch unavailable)", service)
        col_means = matrix.mean(axis=0)
        col_stds = matrix.std(axis=0) + 1e-8
        return {
            "type": "statistical",
            "col_means": col_means,
            "col_stds": col_stds,
            "scaler_mean": scaler_mean,
            "scaler_std": scaler_std,
            "threshold_mean": 3.0,
            "threshold_std": 0.5,
            "trained_at": datetime.now(timezone.utc).isoformat(),
        }

    def _score_windows(
        self, service: str, svc_df: pd.DataFrame, cols: list[str], state: dict
    ) -> list[dict]:
        """Score recent windows and return those that exceed the threshold."""
        matrix = svc_df[cols].values.astype(np.float32)
        scaler_mean = state["scaler_mean"]
        scaler_std = state["scaler_std"]
        normalized = (matrix - scaler_mean) / scaler_std

        # Only score the most recent window
        if len(normalized) < self.window_size:
            return []

        recent_window = normalized[-self.window_size:]
        threshold_mean = state["threshold_mean"]
        threshold_std = state["threshold_std"]
        anomaly_threshold = threshold_mean + 3 * threshold_std

        if state["type"] == "lstm" and TORCH_AVAILABLE:
            model = state["model"]
            model.eval()
            x = torch.tensor(recent_window[np.newaxis, :, :], dtype=torch.float32)
            with torch.no_grad():
                recon = model(x)
                score = float(((recon - x) ** 2).mean().item())
        else:
            z_scores = np.abs((matrix[-self.window_size:] - state["col_means"]) / state["col_stds"])
            score = float(z_scores.mean())

        if score <= anomaly_threshold:
            return []

        normalized_score = score / (anomaly_threshold + 1e-8)
        severity = self._get_severity(normalized_score)
        anomalous_metrics = self._identify_anomalous_metrics(
            svc_df[cols].iloc[-self.window_size:].values, scaler_mean, scaler_std
        )

        return [{
            "service": service,
            "timestamp": svc_df["timestamp"].iloc[-1].isoformat()
            if hasattr(svc_df["timestamp"].iloc[-1], "isoformat")
            else str(svc_df["timestamp"].iloc[-1]),
            "anomaly_score": round(normalized_score, 4),
            "raw_reconstruction_error": round(score, 6),
            "severity": severity,
            "anomalous_metrics": anomalous_metrics,
            "detector_type": state["type"],
        }]

    def _extract_windows(self, matrix: np.ndarray) -> np.ndarray:
        """Extract overlapping windows from a 2D time series matrix."""
        n_windows = (len(matrix) - self.window_size) // self.DEFAULT_STRIDE + 1
        if n_windows < 1:
            return np.array([])
        windows = np.stack([
            matrix[i * self.DEFAULT_STRIDE: i * self.DEFAULT_STRIDE + self.window_size]
            for i in range(n_windows)
        ])
        return windows

    def _identify_anomalous_metrics(
        self, window: np.ndarray, mean: np.ndarray, std: np.ndarray
    ) -> list[str]:
        """Return metric names with z-score > 2 in the recent window."""
        z_scores = np.abs((window - mean) / (std + 1e-8))
        mean_z_per_col = z_scores.mean(axis=0)
        anomalous = []
        for i, z in enumerate(mean_z_per_col):
            if z > 2.0 and i < len(self.METRIC_COLS):
                anomalous.append(self.METRIC_COLS[i])
        return anomalous

    def _get_severity(self, normalized_score: float) -> str:
        if normalized_score >= self.SEVERITY_THRESHOLDS["critical"]:
            return "critical"
        if normalized_score >= self.SEVERITY_THRESHOLDS["high"]:
            return "high"
        if normalized_score >= self.SEVERITY_THRESHOLDS["medium"]:
            return "medium"
        return "low"

    def retrain_service(self, service: str, svc_df: pd.DataFrame):
        """Force-retrain the model for a specific service with fresh data."""
        if service in self._service_state:
            del self._service_state[service]
        model_path = self.models_dir / f"lstm_{service.replace('/', '_')}.pkl"
        if model_path.exists():
            model_path.unlink()
        available_cols = [c for c in self.METRIC_COLS if c in svc_df.columns]
        self._get_or_train_service(service, svc_df, available_cols)
        logger.info("Model retrained for service: %s", service)
