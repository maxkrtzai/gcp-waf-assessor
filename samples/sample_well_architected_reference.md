# Technical Design Document: AuraHealth Cloud-Native Triage & Telemetry Platform (Synthetic)

**Document ID:** SYN-ARCH-002
**Author:** Synthetic Platform Engineering (`platform-demo@example.org`)
**Status:** Production Candidate v2.4
**Target Environment:** Google Cloud Platform (`aurahealth-demo-synthetic`)

---

## 1. Architecture Overview
AuraHealth provides a cloud-native patient appointment scheduling API and a clinician-facing AI summarization assistant. All environments (`dev`, `staging`, `prod`) are provisioned declaratively with Terraform using remote versioned GCS state buckets and enforced via Policy Controller in CI.

## 2. Compute, Networking & Edge Security
- **Ingress & Perimeter:** Public HTTPS traffic terminates at a Global External Application Load Balancer on Premium Network Tier protected by Google Cloud Armor (OWASP CRS 3.3 WAF rules, adaptive DDoS protection, and per-IP rate limiting) and Cloud CDN for static assets.
- **Compute Runtime:** Stateless APIs run on Regional Cloud Run across 3 zones in `us-central1` (selected for high Carbon-Free Energy CFE% and <30ms regional user latency), using minimal distroless containers, startup CPU boost, `min-instances=2` on critical triage endpoints, and scale-to-zero on non-critical internal services.
- **Zero Trust Networking:** Backends communicate over Serverless VPC Access with Private Google Access and Private Service Connect (PSC) to managed databases. VPC Service Controls (VPC-SC) perimeters protect regulated storage and BigQuery datasets. Admin access uses Identity-Aware Proxy (IAP) with zero public SSH/DB IPs.

## 3. Data, Caching & Analytics
- **Transactional Store:** AlloyDB for PostgreSQL configured with Regional High Availability (automatic cross-zone failover <60s), Read Pool replicas for reporting queries, IAM database authentication, connection pooling, automated daily backups, cross-region DR replication to `us-west1` (documented RTO = 15 minutes, RPO = 5 minutes, tested quarterly in DR game days), and Cloud KMS CMEK encryption.
- **Caching & Messaging:** Hot session and reference lookups hit Memorystore for Valkey (Standard HA tier) with jittered TTLs. Heavy document ingestion and notifications decouple asynchronously through Cloud Pub/Sub topics with Dead-Letter Queues (DLQs) and idempotent consumers.
- **Analytics:** Telemetry lands in BigQuery partitioned by `event_date` (`require_partition_filter = true`) and clustered by `facility_id`, with 90-day partition expiration on raw logs and Cloud Storage Autoclass + lifecycle policies on archival buckets.

## 4. AI & Agentic Triage Summarizer (SAIF Aligned)
- **Model Routing & Token Efficiency:** Routine entity extraction uses `gemini-3.8-flash` with `static_instruction` prefix caching and ADK `EventsCompactionConfig` history summarization; complex multi-record synthesis routes to `gemini-3.1-pro-preview` wrapped in `FallbackModel` with bounded 30s HTTP timeouts and exponential backoff. Offline cohort summaries use Vertex AI Batch Prediction.
- **AI Security & Privacy:** All prompts and outputs pass through Sensitive Data Protection (Cloud DLP API) PII/PHI de-identification and Google Cloud Model Armor floor guardrails. RAG retrieval uses Vertex AI Search with strict clinician-scoped ACLs. Any schedule modification or clinical Escalation action pauses behind an explicit Human-in-the-Loop confirmation hook.

## 5. Identity, Operations, FinOps & Sustainability
- **IAM & Secrets:** Dedicated per-service identities with least-privilege resource-scoped roles; GitHub Actions deploys via keyless Workload Identity Federation with canary traffic splitting (10% -> 50% -> 100%) and automated rollback on Cloud Monitoring SLO burn-rate alerts (99.95% availability SLO, p95 latency < 350ms). All third-party credentials live in Secret Manager with 30-day rotation.
- **Observability:** OpenTelemetry exports distributed traces to Cloud Trace, correlated with structured JSON logs in Cloud Logging and agent trajectory events in BigQuery Agent Analytics, backed by linked Markdown runbooks.
- **FinOps & Sustainability:** Mandatory Terraform labels (`env`, `cost_center`, `service`), Cloud Billing Budgets + anomaly alerts, 1-year Flexible CUDs for baseline compute/AlloyDB, Spot Cloud Run Jobs for batch ETL, and scheduled Carbon Footprint exports to BigQuery tracking gCO2e per 1,000 triage sessions.
