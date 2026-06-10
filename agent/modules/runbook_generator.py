"""
Runbook Generator — produces structured incident runbooks via LLM API.

1. Embeds the incident with MiniLM for fast similarity lookup
2. Retrieves top-3 similar historical runbooks from FAISS index
3. Generates a 7-section runbook via LLM
4. Validates output structure with JSON schema check
"""

import json
import logging
import re
from datetime import datetime, timezone
from typing import Any

logger = logging.getLogger(__name__)

REQUIRED_SECTIONS = [
    "Summary",
    "Impact Assessment",
    "Detection & Timeline",
    "Diagnosis Steps",
    "Remediation Steps",
    "Escalation Path",
    "Follow-Up Actions",
]


class RunbookGenerator:
    """
    Generates structured incident runbooks from incident context.

    Uses MiniLM for fast runbook template retrieval and Claude/GPT for generation.
    """

    def __init__(self, config: dict):
        self.config = config
        self._llm = None
        self._hf_mgr = None
        self._faiss_index = None
        self._runbook_store: list[dict] = []

    def _get_llm(self):
        if self._llm is None:
            from tools.llm_client import LLMClient
            self._llm = LLMClient(config=self.config)
        return self._llm

    def _get_hf_mgr(self):
        if self._hf_mgr is None:
            from tools.hf_model_manager import HFModelManager
            self._hf_mgr = HFModelManager(config=self.config)
        return self._hf_mgr

    async def generate(self, incident: dict) -> dict[str, Any]:
        """
        Generate a structured runbook for the given incident.

        Args:
            incident: Dict with keys: anomalies, root_cause, slo_forecasts, timestamp

        Returns:
            Runbook dict with 7 sections + metadata
        """
        # Build incident summary for retrieval
        incident_summary = self._build_incident_summary(incident)
        severity = self._determine_severity(incident)

        # Retrieve similar historical runbooks
        similar_runbooks = await self._retrieve_similar_runbooks(incident_summary)

        # Generate runbook via LLM
        try:
            runbook_md = await self._llm_generate_runbook(
                incident=incident,
                incident_summary=incident_summary,
                severity=severity,
                similar_runbooks=similar_runbooks,
            )
        except Exception as exc:
            logger.error("LLM runbook generation failed: %s", exc)
            runbook_md = self._template_runbook(incident, incident_summary, severity)

        # Parse and validate
        runbook = self._parse_runbook_markdown(runbook_md, incident, severity)
        self._validate_runbook(runbook)

        # Store for future retrieval
        await self._store_runbook(runbook, incident_summary)

        return runbook

    def _build_incident_summary(self, incident: dict) -> str:
        """Build a concise incident summary for embedding and LLM context."""
        parts = []
        anomalies = incident.get("anomalies", [])
        if anomalies:
            services = list({a["service"] for a in anomalies})
            parts.append(f"Anomaly detected on: {', '.join(services)}")
            max_score = max(a.get("anomaly_score", 0) for a in anomalies)
            parts.append(f"Max anomaly score: {max_score:.3f}")

        rc = incident.get("root_cause")
        if rc:
            parts.append(f"Root cause: {rc.get('root_service')} (confidence={rc.get('confidence', 0):.0%})")
            parts.append(f"Cascade: {' → '.join(rc.get('cascade_chain', []))}")

        slo_at_risk = [
            f for f in incident.get("slo_forecasts", [])
            if f.get("breach_probability", 0) > 0.3
        ]
        if slo_at_risk:
            parts.append(f"{len(slo_at_risk)} SLO(s) at risk of breach")

        return ". ".join(parts) if parts else "General service anomaly detected."

    def _determine_severity(self, incident: dict) -> str:
        """Determine incident severity from anomaly scores and SLO risk."""
        anomalies = incident.get("anomalies", [])
        max_score = max((a.get("anomaly_score", 0) for a in anomalies), default=0)

        slo_critical = any(
            f.get("breach_probability", 0) > 0.8 and f.get("time_to_breach_minutes", 999) < 15
            for f in incident.get("slo_forecasts", [])
        )

        if slo_critical or max_score > 5.0:
            return "P1 - Critical"
        if max_score > 3.0:
            return "P2 - High"
        if max_score > 2.0:
            return "P3 - Medium"
        return "P4 - Low"

    async def _retrieve_similar_runbooks(self, incident_summary: str) -> list[dict]:
        """Retrieve the top-3 similar runbooks using MiniLM + cosine similarity."""
        if not self._runbook_store:
            return []

        try:
            hf_mgr = self._get_hf_mgr()
            query_embedding = hf_mgr.embed_text(
                incident_summary, model_key="sentence_similarity"
            )
            if query_embedding is None:
                return []

            import numpy as np
            similarities = []
            for rb in self._runbook_store:
                stored_emb = rb.get("embedding")
                if stored_emb is not None:
                    sim = float(np.dot(query_embedding, stored_emb) /
                                (np.linalg.norm(query_embedding) * np.linalg.norm(stored_emb) + 1e-8))
                    similarities.append((sim, rb))

            similarities.sort(key=lambda x: x[0], reverse=True)
            return [rb for _, rb in similarities[:3]]
        except Exception as exc:
            logger.warning("Runbook retrieval failed: %s", exc)
            return []

    async def _llm_generate_runbook(
        self,
        incident: dict,
        incident_summary: str,
        severity: str,
        similar_runbooks: list[dict],
    ) -> str:
        """Call LLM to generate a structured runbook."""
        rc = incident.get("root_cause", {})
        affected_services = list({
            a["service"] for a in incident.get("anomalies", [])
        })
        root_cause_text = (
            f"Root cause: {rc.get('root_service')} — {rc.get('explanation', 'N/A')}"
            if rc else "Root cause: under investigation"
        )

        similar_text = ""
        if similar_runbooks:
            similar_text = "\nSimilar past incidents for reference:\n"
            for rb in similar_runbooks[:2]:
                similar_text += f"- [{rb.get('severity', 'N/A')}] {rb.get('title', 'N/A')}: {rb.get('summary', '')[:200]}\n"

        remediation_steps = rc.get("remediation", []) if rc else []
        remediation_text = "\n".join(f"  - {r}" for r in remediation_steps) if remediation_steps else "  - Investigate service logs"

        prompt = f"""Generate an incident runbook for the following incident:

INCIDENT SUMMARY: {incident_summary}
SEVERITY: {severity}
AFFECTED SERVICES: {', '.join(affected_services) or 'unknown'}
{root_cause_text}
TIMESTAMP: {incident.get('timestamp', datetime.now(timezone.utc).isoformat())}
{similar_text}

RECOMMENDED REMEDIATION FROM ROOT CAUSE ANALYSIS:
{remediation_text}

Generate a runbook with exactly these 7 sections in Markdown format:
# Incident Runbook: [descriptive title]
## 1. Summary
## 2. Impact Assessment
## 3. Detection & Timeline
## 4. Diagnosis Steps
## 5. Remediation Steps
## 6. Escalation Path
## 7. Follow-Up Actions

Be specific and actionable. Reference the actual service names."""

        llm = self._get_llm()
        return await llm.complete(
            prompt=prompt,
            system="You are an SRE technical writer creating incident response runbooks. Be concise and action-oriented.",
            max_tokens=2000,
        )

    def _template_runbook(self, incident: dict, summary: str, severity: str) -> str:
        """Generate a template runbook when LLM is unavailable."""
        rc = incident.get("root_cause", {})
        affected = list({a["service"] for a in incident.get("anomalies", [])})
        root_svc = rc.get("root_service", "unknown") if rc else "unknown"
        ts = incident.get("timestamp", datetime.now(timezone.utc).isoformat())

        return f"""# Incident Runbook: Anomaly in {', '.join(affected) or 'unknown'}
## 1. Summary
{summary}

## 2. Impact Assessment
- Severity: {severity}
- Affected services: {', '.join(affected) or 'unknown'}
- Root cause service: {root_svc}

## 3. Detection & Timeline
- Detected at: {ts}
- Method: LSTM autoencoder anomaly detection

## 4. Diagnosis Steps
1. Check pod logs for {root_svc}: `kubectl logs -l app={root_svc} --tail=100`
2. Verify database connections: `kubectl exec -it {root_svc}-pod -- psql -c "SELECT count(*) FROM pg_stat_activity;"`
3. Review recent deployments: `kubectl rollout history deployment/{root_svc}`

## 5. Remediation Steps
{chr(10).join(f"{i+1}. {r}" for i, r in enumerate(rc.get("remediation", ["Restart the affected service", "Scale up replicas", "Check upstream dependencies"])))}

## 6. Escalation Path
- P1/P2: Page on-call SRE immediately
- P3/P4: Create Jira ticket, assign to team

## 7. Follow-Up Actions
- Post-incident review within 48 hours
- Update runbook with findings
- Add monitoring for identified root cause
"""

    def _parse_runbook_markdown(self, markdown: str, incident: dict, severity: str) -> dict:
        """Parse Markdown runbook into a structured dict."""
        title_match = re.search(r'^# (.+)$', markdown, re.MULTILINE)
        title = title_match.group(1).replace("Incident Runbook: ", "") if title_match else "Incident Runbook"

        sections: dict[str, str] = {}
        current_section = None
        current_lines: list[str] = []

        for line in markdown.split("\n"):
            section_match = re.match(r'^## \d+\.\s*(.+)$', line)
            if section_match:
                if current_section:
                    sections[current_section] = "\n".join(current_lines).strip()
                current_section = section_match.group(1)
                current_lines = []
            elif current_section:
                current_lines.append(line)

        if current_section:
            sections[current_section] = "\n".join(current_lines).strip()

        affected_services = list({a["service"] for a in incident.get("anomalies", [])})

        return {
            "title": title,
            "severity": severity,
            "summary": sections.get("Summary", ""),
            "impact_assessment": sections.get("Impact Assessment", ""),
            "detection_timeline": sections.get("Detection & Timeline", ""),
            "diagnosis_steps": sections.get("Diagnosis Steps", ""),
            "remediation_steps": sections.get("Remediation Steps", ""),
            "escalation_path": sections.get("Escalation Path", ""),
            "follow_up_actions": sections.get("Follow-Up Actions", ""),
            "raw_markdown": markdown,
            "affected_services": affected_services,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

    def _validate_runbook(self, runbook: dict):
        """Validate that the runbook contains all required sections."""
        section_map = {
            "Summary": "summary",
            "Impact Assessment": "impact_assessment",
            "Detection & Timeline": "detection_timeline",
            "Diagnosis Steps": "diagnosis_steps",
            "Remediation Steps": "remediation_steps",
            "Escalation Path": "escalation_path",
            "Follow-Up Actions": "follow_up_actions",
        }
        missing = [
            name for name, key in section_map.items()
            if not runbook.get(key, "").strip()
        ]
        if missing:
            logger.warning("Runbook missing sections: %s", missing)
            for name, key in section_map.items():
                if name in missing:
                    runbook[key] = f"[To be completed — {name} not generated]"

        runbook["validation"] = {
            "sections_complete": len(missing) == 0,
            "missing_sections": missing,
        }

    async def _store_runbook(self, runbook: dict, incident_summary: str):
        """Store runbook with embedding for future retrieval."""
        try:
            hf_mgr = self._get_hf_mgr()
            embedding = hf_mgr.embed_text(incident_summary, model_key="sentence_similarity")
            runbook_with_embedding = {**runbook, "embedding": embedding}
            self._runbook_store.append(runbook_with_embedding)
        except Exception as exc:
            logger.warning("Failed to embed and store runbook: %s", exc)
            self._runbook_store.append(runbook)
