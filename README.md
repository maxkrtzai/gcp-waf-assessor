# GCP Well-Architected Framework Multi-Agent Assessor (`gcp-waf-assessor`)

An enterprise-grade **ADK 2.0 (`google-adk >= 2.14.1`) Multi-Agent Assessment Team** that ingests technical design documents, systematically evaluates all **6 core pillars of the Google Cloud Well-Architected Framework (WAF)** plus the cross-pillar **AI & ML / SAIF perspective**, identifies evidence-backed architectural gaps (`P0`–`P3`), computes deterministic composite readiness scores, and generates prioritized Google Cloud remediation roadmaps gated by **Human-in-the-Loop (HITL)** sign-off.

> **Synthetic Sample Notice:** All sample technical architecture documents under `samples/` (`NovaPay`, `AuraHealth`, `ZephyrRetail`) are 100% synthetic workloads containing zero real customer, production, or internal data or credentials.

---

## Architecture Overview

```mermaid
flowchart TD
    User(["Cloud Architect / Reviewer"]) --> Plugins["Runner-Wide ADK 2.0 Plugins<br/>• WafSecurityAndPolicyPlugin (Prompt-Injection Defense & Cloud Model Armor)<br/>• ObservabilityAndAuditPlugin (Structured JSON Logs, Intent/Outcome, OTel, Cloud DLP PII Scrubbing)"]
    Plugins --> Coord["root_agent: gcp_waf_assessor<br/>(Executive Coordinator LlmAgent — Strategic Pro/Flash/Lite Router)"]

    Coord -->|"Full Technical Doc Review"| WF["ADK 2.0 Graph Workflow<br/>(waf_assessment_workflow)"]
    Coord -->|"Targeted Pillar Deep-Dive (mode='task')"| Subs["6 Task-Mode Specialist Sub-Agents<br/>(Typed Pydantic Schemas)"]
    Coord -->|"Official Sign-Off (require_confirmation=True)"| HITL["publish_approved_remediation_roadmap<br/>(Human-in-the-Loop Approval + Secret Manager HMAC)"]

    subgraph WorkflowGraph ["ADK 2.0 Graph Workflow (Parallel Fan-Out + JoinNode + Self-Eval Loop)"]
        Prep["prepare_waf_assessment_bundle<br/>(PII Scrub + Inventory + Vector Checklist Lookup)"]
        Prep --> P1["wf_operational_excellence (Flash)"]
        Prep --> P2["wf_security_compliance (Pro + FallbackModel)"]
        Prep --> P3["wf_reliability (Flash)"]
        Prep --> P4["wf_cost_optimization (Flash)"]
        Prep --> P5["wf_performance_optimization (Flash)"]
        Prep --> P6["wf_sustainability (Flash)"]

        P1 & P2 & P3 & P4 & P5 & P6 --> Join["JoinNode('merge_all_six_pillars')"]
        Join --> Score["score_and_persist_pillars<br/>(Deterministic Weighted Scoring + SQLite Vector DB)"]
        Score --> Synth["cross_pillar_gap_synthesizer<br/>(Pro + FallbackModel — Trade-Offs & Phased GCP Roadmap)"]
        Synth --> Gate["self_evaluation_quality_gate<br/>(Rubric Critic Loop)"]
        Gate -->|"route='revise' (max 2)"| Synth
        Gate -->|"route='approved'"| Report["format_final_waf_report"]
    end

    Coord -.->|"Non-Blocking asyncio.Task"| AsyncMem["AsyncMemoryConsolidator<br/>(Background Vector Indexing + ADK Memory Bank / SqliteMemoryService)"]
```

---

## Evaluated GCP Well-Architected Dimensions

| Pillar ID | GCP WAF Dimension | Core & AI/ML Controls Verified |
|---|---|---|
| `operational_excellence` | **Operational Excellence** | Terraform IaC with remote state, keyless WIF CI/CD, progressive rollouts, OpenTelemetry logs/metrics/traces, SRE SLIs/SLOs/burn-rate alerts, runbooks, MLOps/AgentOps eval gates |
| `security_compliance` | **Security, Privacy, and Compliance** | Least-privilege IAM, Agent/Workload Identity, Zero Trust (PSC, Cloud Armor, IAP, VPC-SC), Secret Manager, Cloud KMS CMEK, Cloud DLP PII scrubbing, SAIF & Model Armor |
| `reliability` | **Reliability** | Multi-zone HA & multi-region DR, zero SPOFs, explicit RTO/RPO, PITR backups & game days, horizontal autoscaling, jittered retries/DLQs, connection pooling, AI `FallbackModel` |
| `cost_optimization` | **Cost Optimization** | FinOps labels/budgets/anomaly alerts, rightsizing & scale-to-zero, CUDs & Spot VMs, GCS Autoclass/lifecycles, BigQuery partitioning/clustering, AI model routing/caching/compaction |
| `performance_optimization` | **Performance Optimization** | Purpose-built primitives (Cloud Run, GKE, AlloyDB, Spanner, Bigtable, BigQuery), Cloud CDN & Memorystore caching, async Pub/Sub decoupling, parallel agent fan-out, Vector Search |
| `sustainability` | **Sustainability** | Low-CO2 high-CFE% region selection, Carbon Footprint BigQuery exports, serverless & Axion Arm efficiency, storage/log TTL pruning, right-sized AI models & Cloud TPUs |

---

## AgentOps Code Review Matrix Alignment

| Category | Engineering Capability | Implementation Location |
|---|---|---|
| **1. Tool & Interface Design** | Comprehensive Google-style docstrings, descriptive domain tool names, strict Pydantic v2 JSON schemas (`extra="forbid"`), and guided `ToolErrorResponse` recovery instructions | `app/tools.py`, `app/schemas.py` |
| **2. Context & Memory** | XML system constitutions (`static_instruction`), ADK `EventsCompactionConfig` + `LlmEventSummarizer` + sliding-window compaction, persistent SQLite vector/FTS store + `SqliteSessionService`/`SqliteMemoryService`, and non-blocking `AsyncMemoryConsolidator` | `app/prompts.py`, `app/compaction.py`, `app/knowledge_store.py`, `app/memory.py`, `app/app_utils/services.py` |
| **3. Orchestration & Logic** | Coordinator `LlmAgent` + ADK 2.0 `Workflow` (6-way parallel fan-out, `JoinNode`, routed self-eval loop) + 6 `mode="task"` specialists, Flash-Lite/Flash/Pro `FallbackModel` routing, `WafSecurityAndPolicyPlugin` + Cloud Model Armor + self-eval critic, and `ResumabilityConfig` + `require_confirmation` HITL gates | `app/agent.py`, `app/workflow.py`, `app/specialists.py`, `app/model_router.py`, `app/guardrails.py` |
| **4. Observability & Tracing** | Structured Cloud Logging JSON formatter (zero `print()`), paired `INTENT` vs `OUTCOME` audit events with `correlation_id`, OpenTelemetry distributed spans, and active `SensitiveDataScrubber` (Cloud DLP + regex/Luhn) across logs & memory | `app/observability.py`, `app/pii_redaction.py`, `app/fast_api_app.py` |
| **5. Infrastructure & CI/CD** | Golden evaluation dataset & rubric harness (`agents-cli eval run` + `pytest`), `agents-cli` manifest + single-project & CI/CD Terraform IaC + GitHub Actions WIF pipelines, and `SecretManagerConfigLoader` (`google-cloud-secret-manager`) with per-secret IAM | `tests/eval/`, `tests/unit/`, `deployment/terraform/`, `.github/workflows/`, `app/secrets.py` |

---

## Quickstart & CLI Operations (`agents-cli`)

### 1. Environment Setup
```bash
cp .env.example .env
# Edit .env with your GOOGLE_CLOUD_PROJECT (uses Application Default Credentials; no API keys in files)
uv sync --dev
```

### 2. Inspect Project & Run Locally
```bash
# Inspect ADK / agents-cli project metadata
agents-cli info

# Launch interactive ADK Web Playground
agents-cli playground

# Run a single prompt against the local agent
agents-cli run "Assess samples/sample_flawed_fintech_ai_architecture.md across all 6 GCP WAF pillars"
```

### 3. Run Unit Tests & Golden Evaluation Suites
```bash
# Run unit verification matrix (all 19 AgentOps criteria) & deterministic golden regression suite
uv run pytest tests/unit tests/eval/test_golden_regression_suite.py

# Or with standard library unittest:
python3 -m unittest discover -s tests/unit -t . -v
python3 -m unittest discover -s tests/eval -p "test_*.py" -t . -v

# Run live LLM-graded evaluation suite via agents-cli
agents-cli eval run \
  --dataset tests/eval/datasets/basic-dataset.json \
  --config tests/eval/eval_config.yaml
```

### 4. Provision Infrastructure (Terraform) & Deploy to Cloud Run
```bash
# Preview single-project Terraform plan (Cloud Run, Agent Identity, Secret Manager, DLP, BigQuery Telemetry)
agents-cli infra single-project

# Create secret in Google Cloud Secret Manager (never commit secret values)
echo -n "$SIGNING_SECRET" | gcloud secrets create gcp-waf-assessor-webhook-signing-key \
  --project="$GOOGLE_CLOUD_PROJECT" --data-file=-

# Dry-run preflight checks and deploy with Secret Manager injection
agents-cli deploy --dry-run
agents-cli deploy --project "$GOOGLE_CLOUD_PROJECT" \
  --secrets "WAF_WEBHOOK_SIGNING_SECRET=gcp-waf-assessor-webhook-signing-key"
```

---

## Repository Structure

```text
gcp-waf-assessor/
├── agents-cli-manifest.yaml          # agents-cli 1.17.0 ADK Python manifest
├── .agents-cli-spec.md               # Architecture & tool specification
├── app/
│   ├── agent.py                      # Root Coordinator Agent & resumable ADK 2.0 App
│   ├── workflow.py                   # ADK 2.0 Graph Workflow (6-pillar fan-out, JoinNode, self-eval loop, HITL)
│   ├── specialists.py                # Factory functions for 6 WAF specialist agents & synthesizer
│   ├── tools.py                      # Schema-validated tools with docstrings, guided errors & HITL
│   ├── schemas.py                    # Strict Pydantic v2 input/output JSON schemas
│   ├── prompts.py                    # XML system constitutions for Coordinator, Specialists & Synthesizer
│   ├── model_router.py               # Strategic Flash-Lite / Flash / Pro + FallbackModel router
│   ├── compaction.py                 # ADK EventsCompactionConfig, ContextCacheConfig & sliding window
│   ├── knowledge_store.py            # Persistent SQLite vector + lexical store (36 WAF controls + history)
│   ├── memory.py                     # Non-blocking AsyncMemoryConsolidator background worker
│   ├── guardrails.py                 # WafSecurityAndPolicyPlugin (Model Armor) & self-eval critic
│   ├── observability.py              # Structured JSON logging, INTENT/OUTCOME audit & OTel spans
│   ├── pii_redaction.py              # Active Cloud DLP + regex/Luhn PII & secret scrubber
│   ├── secrets.py                    # Google Cloud Secret Manager loader (zero hardcoded keys)
│   ├── data/waf_controls.json        # 36 authoritative GCP WAF + AI/ML SAIF controls
│   ├── fast_api_app.py               # FastAPI + A2A v0.3/v1.0 + OTLP serving entrypoint
│   └── app_utils/                    # Shared session, memory & artifact services
├── samples/                          # Strictly synthetic technical architecture documents
├── deployment/terraform/             # Single-project & CI/CD Terraform IaC (Secret Manager, WIF, Telemetry)
├── .github/workflows/                # PR checks (unit + golden eval gates), Staging & Prod CD
└── tests/
    ├── unit/                         # 95-point AgentOps Code Review Matrix verification tests
    ├── eval/                         # Golden evaluation dataset, rubric evaluator & regression suite
    └── integration/                  # Streaming ADK & A2A server integration tests
```
