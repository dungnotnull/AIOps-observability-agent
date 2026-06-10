"""
Root Cause Analyzer for cascading failures.

Fetches trace data, builds service dependency graph, scores upstream services,
and uses LLM to explain the failure chain.
"""

import logging
from datetime import datetime, timezone
from typing import Any

import networkx as nx
import numpy as np

logger = logging.getLogger(__name__)


class RootCauseAnalyzer:
    """
    Cross-service root cause analysis.

    1. Fetch trace data for anomalous service from Coroot API
    2. Build directed dependency graph (A → B = A calls B)
    3. BFS upstream traversal with scoring: error_rate_delta × depth_weight
    4. Top-3 candidates → LLM for explanation and recommendation
    """

    MAX_BFS_DEPTH = 5
    TOP_CANDIDATES = 3

    def __init__(self, config: dict):
        self.config = config
        self._llm = None
        self._coroot_client = None

    def _get_llm(self):
        if self._llm is None:
            from tools.llm_client import LLMClient
            self._llm = LLMClient(config=self.config)
        return self._llm

    def _get_coroot_client(self):
        if self._coroot_client is None:
            from agent.tools.coroot_client import CorootClient
            self._coroot_client = CorootClient(
                base_url=self.config.get("coroot", {}).get("base_url", "http://coroot:8080"),
                api_key=self.config.get("coroot", {}).get("api_key", ""),
            )
        return self._coroot_client

    async def analyze(self, anomaly: dict, metrics_df) -> dict[str, Any]:
        """
        Run full root cause analysis for the given anomaly.

        Returns dict with: root_service, confidence, cascade_chain, explanation, remediation
        """
        service = anomaly.get("service", "unknown")
        logger.info("Starting root cause analysis for service: %s", service)

        # Step 1: Fetch service dependency graph
        service_map = await self._fetch_service_map()

        # Step 2: Fetch traces for the anomalous service
        traces = await self._fetch_traces(service, window_minutes=5)

        # Step 3: Build upstream candidate scoring
        candidates = self._score_upstream_candidates(service, service_map, metrics_df)

        # Step 4: Prepare context for LLM
        metrics_snapshot = self._build_metrics_snapshot(metrics_df, service, candidates)
        dependency_text = self._dependency_graph_to_text(service_map, service)
        trace_sample = self._format_trace_sample(traces)

        # Step 5: LLM root cause explanation
        try:
            llm_result = await self._llm_root_cause(
                anomalous_service=service,
                anomaly=anomaly,
                candidates=candidates,
                metrics_snapshot=metrics_snapshot,
                dependency_text=dependency_text,
                trace_sample=trace_sample,
            )
        except Exception as exc:
            logger.error("LLM root cause failed: %s", exc)
            llm_result = self._heuristic_root_cause(service, candidates, anomaly)

        # Validate root_service is in the graph
        if llm_result.get("root_service") and service_map.has_node(llm_result["root_service"]):
            pass  # Valid
        elif candidates:
            llm_result["root_service"] = candidates[0]["service"]
            llm_result["confidence"] = max(0.5, llm_result.get("confidence", 0.5) - 0.1)

        result = {
            "anomalous_service": service,
            "root_service": llm_result.get("root_service", service),
            "confidence": round(llm_result.get("confidence", 0.5), 3),
            "cascade_chain": llm_result.get("cascade_chain", [service]),
            "explanation": llm_result.get("explanation", "Root cause analysis unavailable."),
            "remediation": llm_result.get("remediation", []),
            "top_candidates": candidates[:self.TOP_CANDIDATES],
            "analyzed_at": datetime.now(timezone.utc).isoformat(),
        }

        logger.info("Root cause identified: %s (confidence=%.2f)",
                    result["root_service"], result["confidence"])
        return result

    def _score_upstream_candidates(
        self, service: str, service_map: nx.DiGraph, metrics_df
    ) -> list[dict]:
        """
        Score all upstream services by: error_rate_delta × (1 / (depth + 1)).

        Higher score = more likely root cause.
        """
        if not service_map.has_node(service):
            return []

        # BFS upstream (callers of the anomalous service)
        # In service map: edge A → B means A is called by B (or A calls B, depending on convention)
        # We use reverse graph to walk upstream (callers)
        reverse_map = service_map.reverse()

        candidates: dict[str, dict] = {}
        queue = [(service, 0)]
        visited = {service}

        while queue:
            current, depth = queue.pop(0)
            if depth > self.MAX_BFS_DEPTH:
                continue
            for neighbor in reverse_map.neighbors(current):
                if neighbor in visited:
                    continue
                visited.add(neighbor)
                error_rate = self._get_service_error_rate(neighbor, metrics_df)
                score = error_rate * (1.0 / (depth + 1))
                candidates[neighbor] = {
                    "service": neighbor,
                    "depth": depth + 1,
                    "error_rate": round(error_rate, 4),
                    "score": round(score, 4),
                }
                queue.append((neighbor, depth + 1))

        sorted_candidates = sorted(candidates.values(), key=lambda c: c["score"], reverse=True)
        return sorted_candidates[:self.TOP_CANDIDATES * 2]

    def _get_service_error_rate(self, service: str, metrics_df) -> float:
        """Get the mean error rate for a service from metrics_df."""
        if metrics_df is None or metrics_df.empty:
            return np.random.uniform(0.001, 0.05)  # mock for testing
        svc_data = metrics_df[metrics_df["service"] == service] if "service" in metrics_df.columns else metrics_df
        if svc_data.empty or "error_rate" not in svc_data.columns:
            return 0.0
        return float(svc_data["error_rate"].mean())

    async def _fetch_service_map(self) -> nx.DiGraph:
        """Fetch the service dependency graph from Coroot API."""
        try:
            client = self._get_coroot_client()
            raw_map = await client.get_service_map()
            graph = nx.DiGraph()
            for node in raw_map.get("nodes", []):
                graph.add_node(node["id"])
            for edge in raw_map.get("edges", []):
                graph.add_edge(edge["source"], edge["target"])
            return graph
        except Exception as exc:
            logger.warning("Could not fetch service map: %s — using mock", exc)
            return self._build_mock_service_map()

    async def _fetch_traces(self, service: str, window_minutes: int = 5) -> list[dict]:
        """Fetch recent traces for a service."""
        try:
            client = self._get_coroot_client()
            return await client.get_traces(service=service, window_minutes=window_minutes)
        except Exception as exc:
            logger.warning("Could not fetch traces for %s: %s", service, exc)
            return self._generate_mock_traces(service)

    def _build_mock_service_map(self) -> nx.DiGraph:
        """Mock service dependency graph for testing."""
        graph = nx.DiGraph()
        edges = [
            ("api-gateway", "checkout"),
            ("api-gateway", "auth"),
            ("checkout", "payment"),
            ("checkout", "inventory"),
            ("payment", "fraud-detection"),
            ("inventory", "database"),
        ]
        for src, dst in edges:
            graph.add_edge(src, dst)
        return graph

    def _generate_mock_traces(self, service: str) -> list[dict]:
        """Generate mock trace data for testing."""
        return [
            {
                "trace_id": f"trace_{i:04d}",
                "service": service,
                "operation": "HTTP GET /api/v1/checkout",
                "duration_ms": 150 + i * 10,
                "status": "error" if i % 5 == 0 else "ok",
                "error": "connection timeout" if i % 5 == 0 else None,
            }
            for i in range(10)
        ]

    def _build_metrics_snapshot(self, metrics_df, service: str, candidates: list) -> str:
        """Format a metrics snapshot for LLM consumption."""
        lines = [f"Service: {service}"]
        if metrics_df is not None and not metrics_df.empty:
            for svc in [service] + [c["service"] for c in candidates[:3]]:
                svc_data = metrics_df[metrics_df["service"] == svc].tail(60) if "service" in metrics_df.columns else metrics_df.tail(60)
                if svc_data.empty:
                    continue
                lines.append(f"\n{svc}:")
                for col in ["rate", "error_rate", "p95_ms", "p99_ms"]:
                    if col in svc_data.columns:
                        lines.append(f"  {col}: mean={svc_data[col].mean():.3f} max={svc_data[col].max():.3f}")
        return "\n".join(lines)

    def _dependency_graph_to_text(self, graph: nx.DiGraph, service: str) -> str:
        """Convert the dependency graph around a service to human-readable text."""
        lines = [f"Upstream callers of {service}:"]
        try:
            reverse = graph.reverse()
            for i, pred in enumerate(nx.bfs_tree(reverse, service, depth_limit=3).nodes()):
                if pred != service:
                    lines.append(f"  - {pred} (depth {nx.shortest_path_length(reverse, service, pred)})")
        except Exception:
            lines.append("  (graph traversal unavailable)")
        return "\n".join(lines)

    def _format_trace_sample(self, traces: list[dict]) -> str:
        """Format trace sample for LLM."""
        if not traces:
            return "No trace data available."
        sample = traces[:5]
        parts = []
        for t in sample:
            parts.append(
                f"trace_id={t.get('trace_id')} status={t.get('status')} "
                f"duration={t.get('duration_ms')}ms error={t.get('error', 'none')}"
            )
        return "\n".join(parts)

    async def _llm_root_cause(
        self,
        anomalous_service: str,
        anomaly: dict,
        candidates: list,
        metrics_snapshot: str,
        dependency_text: str,
        trace_sample: str,
    ) -> dict:
        """Call LLM for root cause explanation."""
        import json as json_lib

        severity = anomaly.get("severity", "high")
        candidate_text = "\n".join(
            f"- {c['service']}: error_rate={c['error_rate']:.4f} score={c['score']:.4f}"
            for c in candidates[:5]
        )

        prompt = f"""A {severity} anomaly was detected on service [{anomalous_service}].

Metric snapshot (last 5 minutes):
{metrics_snapshot}

{dependency_text}

Top upstream candidate root causes (scored by error_rate × 1/depth):
{candidate_text}

Recent error traces (sample):
{trace_sample}

Identify the most likely root cause service, explain the failure cascade step by step,
and provide 3 specific remediation actions.

Respond with valid JSON only:
{{
  "root_service": "<service_name>",
  "confidence": <float 0.0-1.0>,
  "cascade_chain": ["<service1>", "<service2>"],
  "explanation": "<2-3 sentence narrative of what happened>",
  "remediation": ["<action1>", "<action2>", "<action3>"]
}}"""

        llm = self._get_llm()
        response = await llm.complete(
            prompt=prompt,
            system="You are a senior SRE expert analyzing distributed system failures. Respond with valid JSON only.",
            max_tokens=800,
        )

        # Parse JSON from response
        import re
        json_match = re.search(r'\{.*\}', response, re.DOTALL)
        if json_match:
            try:
                return json_lib.loads(json_match.group())
            except json_lib.JSONDecodeError:
                pass

        # Fallback if JSON parsing fails
        return self._heuristic_root_cause(anomalous_service, candidates, anomaly)

    def _heuristic_root_cause(self, service: str, candidates: list, anomaly: dict) -> dict:
        """Heuristic fallback when LLM is unavailable."""
        root = candidates[0]["service"] if candidates else service
        return {
            "root_service": root,
            "confidence": 0.5,
            "cascade_chain": [root, service] if root != service else [service],
            "explanation": (
                f"Heuristic analysis: {root} shows the highest upstream error rate delta, "
                f"suggesting it may be causing cascading failures to {service}."
            ),
            "remediation": [
                f"Check {root} pod logs for recent errors",
                f"Verify {root} database connections and connection pool settings",
                f"Consider restarting {root} if error rate exceeds 5%",
            ],
        }
