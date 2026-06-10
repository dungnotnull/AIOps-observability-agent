"""
SLO Breach Predictor using Prophet (primary) and N-BEATS fallback.

Forecasts SLI trends 60 minutes ahead and computes breach probability.
"""

import asyncio
import logging
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False
    logger.warning("Prophet not available — using statistical fallback for SLO prediction")

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


# ── N-BEATS fallback model ────────────────────────────────────────────────────

class NBEATSSimple(nn.Module if TORCH_AVAILABLE else object):
    """Simplified N-BEATS block for SLI forecasting fallback."""

    def __init__(self, lookback: int, forecast_steps: int, units: int = 64):
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch required for NBEATSSimple")
        super().__init__()
        self.lookback = lookback
        self.forecast_steps = forecast_steps
        self.net = nn.Sequential(
            nn.Linear(lookback, units),
            nn.ReLU(),
            nn.Linear(units, units),
            nn.ReLU(),
            nn.Linear(units, forecast_steps),
        )

    def forward(self, x):
        return self.net(x)


class SLOPredictor:
    """
    Multi-service SLO breach predictor.

    For each (service, SLI) pair:
    1. Fit Prophet on 7-day history (handles trend + weekly seasonality)
    2. Forecast next 60 minutes
    3. Compute breach probability from CI bounds
    4. If breach_probability > 0.6 and time_to_breach < 60 min → alert
    """

    DEFAULT_FORECAST_MINUTES = 60
    BREACH_ALERT_THRESHOLD = 0.6
    MIN_HISTORY_POINTS = 50  # Minimum data points required for Prophet

    def __init__(self, config: dict):
        self.config = config
        self.forecast_minutes: int = config.get("slo", {}).get(
            "forecast_minutes", self.DEFAULT_FORECAST_MINUTES
        )

    async def forecast_all(
        self,
        sli_history,
        slo_targets: dict,
        forecast_minutes: int | None = None,
    ) -> list[dict[str, Any]]:
        """
        Forecast SLO breaches for all (service, SLI) pairs in sli_history.

        Args:
            sli_history: DataFrame with columns [timestamp, service, sli_name, value]
            slo_targets: Dict like {service: {sli_name: {target, window_hours, direction}}}
                        direction = "above" (e.g., availability ≥ 0.999) or "below" (p99_ms ≤ 500)
            forecast_minutes: Override forecast horizon

        Returns:
            List of forecast dicts sorted by breach_probability desc
        """
        if sli_history is None or (hasattr(sli_history, 'empty') and sli_history.empty):
            return []

        horizon = forecast_minutes or self.forecast_minutes
        pairs = self._extract_pairs(sli_history)

        # Run forecasts concurrently
        tasks = []
        for service, sli_name in pairs:
            svc_sli_df = sli_history[
                (sli_history["service"] == service) & (sli_history["sli_name"] == sli_name)
            ] if "service" in sli_history.columns and "sli_name" in sli_history.columns else sli_history

            target_config = (slo_targets.get(service, {}).get(sli_name) or
                             slo_targets.get("*", {}).get(sli_name) or {})

            tasks.append(self._forecast_single(service, sli_name, svc_sli_df, target_config, horizon))

        forecasts = await asyncio.gather(*tasks, return_exceptions=True)
        results = []
        for f in forecasts:
            if isinstance(f, Exception):
                logger.warning("SLO forecast error: %s", f)
                continue
            if f is not None:
                results.append(f)

        return sorted(results, key=lambda x: x.get("breach_probability", 0), reverse=True)

    async def _forecast_single(
        self,
        service: str,
        sli_name: str,
        svc_df: pd.DataFrame,
        target_config: dict,
        forecast_minutes: int,
    ) -> dict[str, Any] | None:
        """Forecast a single (service, SLI) pair."""
        if svc_df.empty or len(svc_df) < self.MIN_HISTORY_POINTS:
            return None

        target = target_config.get("target")
        direction = target_config.get("direction", "above")  # "above" = higher is better (e.g., availability)

        if target is None:
            # Use default targets
            target = self._default_target(sli_name)
            direction = self._default_direction(sli_name)

        try:
            if PROPHET_AVAILABLE and len(svc_df) >= self.MIN_HISTORY_POINTS:
                forecast_df = await asyncio.get_event_loop().run_in_executor(
                    None, self._prophet_forecast, svc_df, forecast_minutes
                )
            else:
                forecast_df = self._statistical_forecast(svc_df, forecast_minutes)

            return self._compute_breach_metrics(
                service, sli_name, forecast_df, target, direction, forecast_minutes
            )
        except Exception as exc:
            logger.error("Forecast failed for %s[%s]: %s", service, sli_name, exc)
            return {
                "service": service,
                "sli": sli_name,
                "breach_probability": 0.0,
                "time_to_breach_minutes": None,
                "forecast_value_at_horizon": None,
                "target": target,
                "error": str(exc),
            }

    def _prophet_forecast(self, svc_df: pd.DataFrame, forecast_minutes: int) -> pd.DataFrame:
        """Fit Prophet and generate forecast. Runs in thread executor."""
        df_prophet = svc_df[["timestamp", "value"]].rename(
            columns={"timestamp": "ds", "value": "y"}
        )
        df_prophet["ds"] = pd.to_datetime(df_prophet["ds"])
        df_prophet = df_prophet.sort_values("ds").dropna()

        model = Prophet(
            yearly_seasonality=False,
            weekly_seasonality=True,
            daily_seasonality=True,
            changepoint_prior_scale=0.05,
            interval_width=0.80,
        )
        model.fit(df_prophet)

        future = model.make_future_dataframe(periods=forecast_minutes, freq="1min")
        forecast = model.predict(future)
        return forecast.tail(forecast_minutes)[["ds", "yhat", "yhat_lower", "yhat_upper"]]

    def _statistical_forecast(self, svc_df: pd.DataFrame, forecast_minutes: int) -> pd.DataFrame:
        """Simple linear trend extrapolation as fallback."""
        values = svc_df["value"].values[-min(len(svc_df), 60):]
        n = len(values)
        x = np.arange(n)
        if n >= 2:
            slope = np.polyfit(x, values, 1)[0]
        else:
            slope = 0.0

        last_value = float(values[-1])
        last_ts = pd.to_datetime(svc_df["timestamp"].iloc[-1])
        std = float(values.std()) if n > 1 else abs(last_value * 0.01)

        rows = []
        for i in range(1, forecast_minutes + 1):
            yhat = last_value + slope * i
            rows.append({
                "ds": last_ts + pd.Timedelta(minutes=i),
                "yhat": yhat,
                "yhat_lower": yhat - 1.28 * std,  # ~80% CI
                "yhat_upper": yhat + 1.28 * std,
            })
        return pd.DataFrame(rows)

    def _compute_breach_metrics(
        self,
        service: str,
        sli_name: str,
        forecast_df: pd.DataFrame,
        target: float,
        direction: str,
        forecast_minutes: int,
    ) -> dict[str, Any]:
        """Compute breach probability and time-to-breach from forecast CI."""
        if forecast_df.empty:
            return {
                "service": service, "sli": sli_name, "breach_probability": 0.0,
                "time_to_breach_minutes": None, "forecast_value_at_horizon": None,
                "target": target,
            }

        yhats = forecast_df["yhat"].values
        ylowers = forecast_df["yhat_lower"].values
        yuppers = forecast_df["yhat_upper"].values

        # Sample from CI (Monte Carlo approximation with 1000 samples)
        rng = np.random.default_rng(42)
        n_samples = 1000
        breach_counts = 0

        for step in range(len(yhats)):
            mid = yhats[step]
            spread = (yuppers[step] - ylowers[step]) / (2 * 1.28)  # approximate σ
            samples = rng.normal(mid, max(spread, 1e-8), n_samples)

            if direction == "above":
                step_breach = (samples < target).mean()
            else:  # below
                step_breach = (samples > target).mean()

            breach_counts = max(breach_counts, step_breach)

        breach_probability = float(breach_counts)

        # Time to breach: first minute where P50 (yhat) breaches target
        time_to_breach = None
        for i, yhat in enumerate(yhats):
            if direction == "above" and yhat < target:
                time_to_breach = i + 1
                break
            elif direction == "below" and yhat > target:
                time_to_breach = i + 1
                break

        return {
            "service": service,
            "sli": sli_name,
            "breach_probability": round(breach_probability, 4),
            "time_to_breach_minutes": time_to_breach,
            "forecast_value_at_horizon": round(float(yhats[-1]), 6) if len(yhats) > 0 else None,
            "target": target,
            "direction": direction,
            "is_at_risk": breach_probability > self.BREACH_ALERT_THRESHOLD and (
                time_to_breach is not None and time_to_breach <= forecast_minutes
            ),
            "forecasted_at": datetime.now(timezone.utc).isoformat(),
        }

    def _extract_pairs(self, sli_history: pd.DataFrame) -> list[tuple[str, str]]:
        """Extract unique (service, sli_name) pairs from history."""
        if "service" in sli_history.columns and "sli_name" in sli_history.columns:
            return list(sli_history.groupby(["service", "sli_name"]).groups.keys())
        return []

    def _default_target(self, sli_name: str) -> float:
        defaults = {
            "availability": 0.999,
            "p99_latency_ms": 500.0,
            "p95_latency_ms": 200.0,
            "error_rate": 0.01,
        }
        return defaults.get(sli_name, 0.999)

    def _default_direction(self, sli_name: str) -> str:
        above_slis = {"availability"}
        return "above" if sli_name in above_slis else "below"
