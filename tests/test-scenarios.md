# coroot-enhanced — Test Scenarios

## Scenario 1: Single Service Latency Spike → Full Pipeline

**Description:**
`checkout-service` p99 latency spikes from 200ms to 2000ms over 5 minutes.

**Trigger:** LSTM reconstruction error exceeds threshold on `checkout-service` metrics.

**Expected Behavior:**
1. `lstm_anomaly_detector` detects anomaly on `checkout-service` within one 60s poll cycle
2. `root_cause_analyzer` fetches trace data, finds `payment-service` with 40% error rate in dependency graph
3. LLM identifies `payment-service` DB pool exhaustion as root cause
4. `runbook_generator` produces a 7-section runbook with specific remediation steps
5. All artifacts persisted to SQLite memory
6. Total elapsed time ≤ 45 seconds

**Pass Criteria:**
- Anomaly score > 1.0
- Root cause service = "payment-service" (or upstream candidate appears in top-3)
- Runbook contains all 7 required sections
- Pipeline elapsed < 45s

---

## Scenario 2: Cascading Failure (DB → Service A → Service B)

**Description:**
`inventory-database` pod crashes. This causes `inventory-service` error rate to rise to 30%, which
then causes `checkout-service` to time out on inventory checks, raising its error rate to 15%.

**Trigger:** LSTM detects anomaly on `checkout-service` AND `inventory-service` simultaneously.

**Expected Behavior:**
1. Both services flagged as anomalous (dedup prevents double-alert within 5 minutes)
2. Root cause analyzer traverses: checkout → inventory → inventory-database
3. Cascade chain includes all 3 services
4. LLM explanation describes database crash as root cause with cascade path
5. Runbook includes database-specific recovery steps

**Pass Criteria:**
- `cascade_chain` includes at least 2 services
- Root cause service = "inventory-database" or "inventory-service" (depth ≤ 2 hops)
- Explanation mentions "database" or "connection" failure
- No duplicate alerts for the same service within 5 minutes (dedup check)

---

## Scenario 3: SLO Predicted Breach 30+ Minutes Ahead

**Description:**
`auth-service` availability has been slowly degrading over 6 hours due to a memory leak.
Current availability: 99.95%. SLO target: 99.9%. Prophet forecast shows it will drop below 99.9% in 35 minutes.

**Trigger:** SLO predictor runs on 7-day SLI history with downward trend.

**Expected Behavior:**
1. Prophet fits trend model on 7-day availability history
2. 60-minute forecast shows breach at ~35 minutes
3. `breach_probability` > 0.6
4. Alert generated with: service=auth-service, sli=availability, time_to_breach=~35
5. Runbook generated with capacity scaling recommendation

**Pass Criteria:**
- `breach_probability` ≥ 0.6
- `time_to_breach_minutes` is between 20 and 60
- `is_at_risk` = True
- Alert does not fire for a healthy service with stable SLI

---

## Scenario 4: Healthy Services — No False Positives

**Description:**
All 5 services (`api-gateway`, `checkout`, `payment`, `inventory`, `auth`) are healthy with stable
RED metrics at normal operating levels for 24 hours. No deployments, no errors.

**Trigger:** Regular 60s polling cycle.

**Expected Behavior:**
1. LSTM reports 0 anomalies (reconstruction errors within normal range)
2. SLO predictor: all `breach_probability` values < 0.3
3. No runbooks generated
4. No alerts fired
5. Memory usage stays below 500MB

**Pass Criteria:**
- `anomalies` list is empty
- All SLO `breach_probability` < 0.3
- No entries added to runbooks table
- Elapsed time < 30s

---

## Scenario 5: Offline Mode (Ollama Fallback)

**Description:**
`ANTHROPIC_API_KEY` is invalid. `OPENAI_API_KEY` is invalid. Ollama is running locally with `llama3`.

**Trigger:** CLI command: `python main.py analyze --service checkout`

**Expected Behavior:**
1. Claude provider attempt fails with authentication error
2. OpenAI provider attempt fails with authentication error
3. Ollama provider is tried and succeeds
4. Root cause explanation is generated (possibly lower quality but structurally valid)
5. Runbook generated with heuristic fallback if Ollama also lacks JSON output

**Pass Criteria:**
- No uncaught exception raised
- Response returned (even if from heuristic fallback)
- Error log shows provider fallback chain attempted
- LLM cost log shows `provider=ollama`

---

## Scenario 6: High Cardinality — 50+ Services

**Description:**
The system is monitoring 50 services simultaneously. 3 services have anomalies. The remaining 47 are healthy.

**Trigger:** Regular polling cycle with 50-service mock metrics DataFrame.

**Expected Behavior:**
1. LSTM runs per-service anomaly detection for all 50 services
2. Only the 3 anomalous services exceed threshold
3. SLO forecasting runs for all 50 services (parallelized via asyncio.gather)
4. Root cause analysis runs for the highest-scored anomalous service only
5. Total elapsed time ≤ 45 seconds

**Pass Criteria:**
- Exactly 3 anomalies detected (no false positives on healthy services)
- SLO forecasts produced for all 50 services
- Total elapsed ≤ 45s (performance gate)
- Memory footprint < 1GB during peak

---

## Scenario 7: Knowledge Updater Run

**Description:**
Manual trigger of the research paper crawler via CLI: `python main.py update-knowledge`

**Trigger:** CLI command.

**Expected Behavior:**
1. ArXiv API queried for cs.DC, cs.LG, cs.NI categories with observability keywords
2. Semantic Scholar queried for 2 queries
3. GitHub Releases checked for coroot, prometheus, opentelemetry
4. At least 5 new papers/releases found (assuming dedup hasn't seen them all)
5. SECOND-KNOWLEDGE-BRAIN.md updated with new entries (date-stamped)
6. knowledge_hashes table updated in SQLite

**Pass Criteria:**
- `update-knowledge` command completes without error
- SECOND-KNOWLEDGE-BRAIN.md file size increases
- At least 1 new entry in knowledge_hashes table
- Log shows "Knowledge update complete: N new entries added"
- No duplicate entries added on second run (dedup check)
