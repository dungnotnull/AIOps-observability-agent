#!/usr/bin/env python3
"""
coroot-enhanced — AIOps Observability Agent
Entry point: CLI and FastAPI server mode.
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from agent.orchestrator import CorootOrchestrator


app = FastAPI(
    title="coroot-enhanced AI Agent",
    description="AIOps sidecar: LSTM anomaly detection, root cause analysis, SLO prediction, runbook generation",
    version="1.0.0",
)

_orchestrator: CorootOrchestrator | None = None


def get_orchestrator() -> CorootOrchestrator:
    global _orchestrator
    if _orchestrator is None:
        _orchestrator = CorootOrchestrator()
    return _orchestrator


# ── Pydantic models ───────────────────────────────────────────────────────────

class AnalyzeRequest(BaseModel):
    service: str | None = None
    window_minutes: int = 5


class SLORequest(BaseModel):
    service: str | None = None
    forecast_minutes: int = 60


# ── FastAPI routes ────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok", "agent": "coroot-enhanced"}


@app.post("/analyze")
async def analyze(req: AnalyzeRequest):
    orch = get_orchestrator()
    result = await orch.run_once(target_service=req.service)
    return result


@app.post("/slo/forecast")
async def slo_forecast(req: SLORequest):
    orch = get_orchestrator()
    result = await orch.run_slo_forecast(
        target_service=req.service,
        forecast_minutes=req.forecast_minutes,
    )
    return result


@app.get("/incidents")
async def list_incidents(limit: int = 20):
    orch = get_orchestrator()
    return orch.memory.list_incidents(limit=limit)


@app.get("/runbooks")
async def list_runbooks(limit: int = 10):
    orch = get_orchestrator()
    return orch.memory.list_runbooks(limit=limit)


@app.get("/slo/status")
async def slo_status():
    orch = get_orchestrator()
    return orch.memory.get_slo_summary()


# ── CLI ───────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="coroot-enhanced AIOps Agent",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Commands:
  analyze          Run full anomaly detection + root cause pipeline once
  slo              Forecast SLO breaches for all services
  root-cause       Deep-dive root cause analysis for a specific service
  runbooks         List recent generated runbooks
  incidents        List recent detected incidents
  serve            Start FastAPI server (continuous monitoring)
  update-knowledge Run the research paper crawler now

Examples:
  python main.py analyze --service checkout-service
  python main.py slo --forecast-minutes 60
  python main.py root-cause --service payment-service
  python main.py serve --host 0.0.0.0 --port 8765
  python main.py update-knowledge
        """,
    )
    subparsers = parser.add_subparsers(dest="command")

    # analyze
    p_analyze = subparsers.add_parser("analyze", help="Run anomaly detection + root cause pipeline")
    p_analyze.add_argument("--service", help="Target service (default: all services)")
    p_analyze.add_argument("--window", type=int, default=5, help="Analysis window in minutes (default: 5)")
    p_analyze.add_argument("--json", action="store_true", help="Output as JSON")

    # slo
    p_slo = subparsers.add_parser("slo", help="Forecast SLO breaches")
    p_slo.add_argument("--service", help="Target service (default: all services)")
    p_slo.add_argument("--forecast-minutes", type=int, default=60, help="Forecast horizon (default: 60)")
    p_slo.add_argument("--json", action="store_true", help="Output as JSON")

    # root-cause
    p_rc = subparsers.add_parser("root-cause", help="Root cause analysis for a service")
    p_rc.add_argument("--service", required=True, help="Anomalous service name")
    p_rc.add_argument("--json", action="store_true", help="Output as JSON")

    # runbooks
    p_rb = subparsers.add_parser("runbooks", help="List recent generated runbooks")
    p_rb.add_argument("--limit", type=int, default=10, help="Max runbooks to display")

    # incidents
    p_inc = subparsers.add_parser("incidents", help="List recent detected incidents")
    p_inc.add_argument("--limit", type=int, default=20, help="Max incidents to display")

    # serve
    p_serve = subparsers.add_parser("serve", help="Start FastAPI monitoring server")
    p_serve.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    p_serve.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    p_serve.add_argument("--poll-interval", type=int, default=60, help="Metric poll interval in seconds")

    # update-knowledge
    subparsers.add_parser("update-knowledge", help="Run research paper crawler now")

    return parser


async def cmd_analyze(args):
    orch = get_orchestrator()
    print(f"Running analysis{f' for {args.service}' if args.service else ' for all services'}...")
    result = await orch.run_once(target_service=args.service)
    if getattr(args, "json", False):
        print(json.dumps(result, indent=2, default=str))
    else:
        _print_analysis_result(result)


async def cmd_slo(args):
    orch = get_orchestrator()
    print(f"Forecasting SLO breaches (horizon: {args.forecast_minutes} min)...")
    result = await orch.run_slo_forecast(
        target_service=args.service,
        forecast_minutes=args.forecast_minutes,
    )
    if getattr(args, "json", False):
        print(json.dumps(result, indent=2, default=str))
    else:
        _print_slo_result(result)


async def cmd_root_cause(args):
    orch = get_orchestrator()
    print(f"Running root cause analysis for: {args.service}...")
    result = await orch.run_root_cause(service=args.service)
    if getattr(args, "json", False):
        print(json.dumps(result, indent=2, default=str))
    else:
        _print_root_cause(result)


async def cmd_runbooks(args):
    orch = get_orchestrator()
    runbooks = orch.memory.list_runbooks(limit=args.limit)
    if not runbooks:
        print("No runbooks found.")
        return
    for rb in runbooks:
        print(f"\n[{rb.get('created_at', 'N/A')}] {rb.get('title', 'Untitled')}")
        print(f"  Severity: {rb.get('severity', 'N/A')} | Services: {rb.get('affected_services', [])}")


async def cmd_incidents(args):
    orch = get_orchestrator()
    incidents = orch.memory.list_incidents(limit=args.limit)
    if not incidents:
        print("No incidents found.")
        return
    for inc in incidents:
        print(f"\n[{inc.get('detected_at', 'N/A')}] {inc.get('service', 'N/A')} "
              f"— score: {inc.get('anomaly_score', 0):.3f} | severity: {inc.get('severity', 'N/A')}")


async def cmd_update_knowledge():
    from tools.knowledge_updater import KnowledgeUpdater
    updater = KnowledgeUpdater(
        knowledge_brain_path=ROOT / "SECOND-KNOWLEDGE-BRAIN.md",
        db_path=ROOT / "data" / "memory.db",
    )
    print("Running knowledge crawler...")
    added = await updater.run()
    print(f"Knowledge update complete. {added} new entries added to SECOND-KNOWLEDGE-BRAIN.md.")


def _print_analysis_result(result: dict):
    anomalies = result.get("anomalies", [])
    if not anomalies:
        print("✓ No anomalies detected.")
        return
    print(f"⚠ {len(anomalies)} anomal{'y' if len(anomalies) == 1 else 'ies'} detected:\n")
    for a in anomalies:
        print(f"  Service: {a.get('service')} | Score: {a.get('anomaly_score', 0):.3f} | "
              f"Severity: {a.get('severity', 'N/A')}")
    rc = result.get("root_cause")
    if rc:
        print(f"\nRoot Cause: {rc.get('root_service')} (confidence: {rc.get('confidence', 0):.0%})")
        print(f"  {rc.get('explanation', '')}")
    runbook = result.get("runbook")
    if runbook:
        print(f"\nRunbook generated: {runbook.get('title', 'Incident Runbook')}")


def _print_slo_result(result: dict):
    forecasts = result.get("forecasts", [])
    if not forecasts:
        print("✓ All SLOs healthy — no breaches predicted.")
        return
    at_risk = [f for f in forecasts if f.get("breach_probability", 0) > 0.3]
    if not at_risk:
        print(f"✓ All {len(forecasts)} SLOs healthy.")
        return
    print(f"⚠ {len(at_risk)} SLO(s) at risk:\n")
    for f in at_risk:
        print(f"  {f.get('service')} [{f.get('sli')}]: "
              f"breach prob {f.get('breach_probability', 0):.0%} "
              f"in {f.get('time_to_breach_minutes', 'N/A')} min")


def _print_root_cause(result: dict):
    if not result:
        print("No root cause data available.")
        return
    print(f"Root Service: {result.get('root_service')}")
    print(f"Confidence: {result.get('confidence', 0):.0%}")
    print(f"Cascade: {' → '.join(result.get('cascade_chain', []))}")
    print(f"\nExplanation:\n  {result.get('explanation', 'N/A')}")
    rems = result.get("remediation", [])
    if rems:
        print("\nRemediation Steps:")
        for i, r in enumerate(rems, 1):
            print(f"  {i}. {r}")


async def async_main():
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "analyze":
        await cmd_analyze(args)
    elif args.command == "slo":
        await cmd_slo(args)
    elif args.command == "root-cause":
        await cmd_root_cause(args)
    elif args.command == "runbooks":
        await cmd_runbooks(args)
    elif args.command == "incidents":
        await cmd_incidents(args)
    elif args.command == "update-knowledge":
        await cmd_update_knowledge()
    elif args.command == "serve":
        orch = get_orchestrator()
        orch.poll_interval = args.poll_interval

        import threading
        def run_monitor():
            asyncio.run(orch.run_monitor_loop())

        monitor_thread = threading.Thread(target=run_monitor, daemon=True)
        monitor_thread.start()

        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    else:
        parser.print_help()


def main():
    asyncio.run(async_main())


if __name__ == "__main__":
    main()
