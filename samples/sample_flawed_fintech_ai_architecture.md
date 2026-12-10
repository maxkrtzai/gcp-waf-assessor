# Technical Design Document: NovaPay Retail Checkout & AI Dispute Assistant (Synthetic)

**Document ID:** SYN-ARCH-001
**Author:** Synthetic Architecture Team (`architect-demo@example.org`)
**Status:** Draft for Pre-Launch Review
**Target Environment:** Google Cloud Platform (`novapay-demo-synthetic`)

---

## 1. Executive Summary
NovaPay is launching an online retail checkout API paired with a Generative AI customer dispute resolution assistant. Expected peak traffic is 2,500 requests/second during flash sales, handling payment metadata, order history, and automated refund recommendations.

## 2. Compute & Application Layer
- **Primary Backend:** A single `n2-standard-16` Compute Engine VM deployed in `us-east4-a` running Docker Compose (FastAPI checkout service + NGINX).
- **Scaling:** Vertical scaling performed manually during planned holiday sales by stopping the VM and resizing the machine type.
- **Background Processing:** Receipt PDF generation, webhook delivery, and vector embedding creation execute synchronously inside the `/checkout` HTTP request handler (average latency 14.5 seconds under load).

## 3. Data & Analytics Layer
- **Transactional Database:** Cloud SQL for PostgreSQL 15 Zonal instance in `us-east4-a` with a public IPv4 address (`0.0.0.0/0` authorized network protected by a shared database password). Automated backups run weekly; Point-in-Time Recovery (PITR) is disabled to save disk space. No RTO or RPO targets have been formally defined.
- **Analytics Warehouse:** All raw clickstream and transaction events (approx. 45 TB) land in a single unpartitioned, unclustered BigQuery table `events_all`. Customer dashboards run `SELECT * FROM events_all` on every page load without caching.
- **Object Storage:** Customer dispute attachments are uploaded to a Standard-class Cloud Storage bucket `novapay-disputes-raw` with no lifecycle rules, object versioning, or CMEK encryption.

## 4. AI & Agentic Dispute Assistant
- **Model Usage:** Every customer chat message—including simple FAQ greetings, intent classification, and refund policy lookups—calls a frontier reasoning model with maximum thinking tokens and zero context caching. Full 80-turn chat histories are resent verbatim on every turn.
- **GPU Serving:** Two `a2-highgpu-1g` Compute Engine VMs run 24/7 in `us-east4-a` for custom OCR inference, averaging 4% GPU utilization outside business hours.
- **Tools & Autonomy:** The AI assistant has a `issue_instant_refund` database tool that directly executes SQL `UPDATE` statements to refund any dollar amount immediately based on user chat input, with no human confirmation gate and no input prompt-injection filtering.
- **RAG Pipeline:** Raw customer dispute emails (containing names, phone numbers, and partial card details) are indexed directly into an in-memory Python list of embeddings reloaded at startup, without PII scrubbing or per-user ACL filtering.

## 5. Security & Identity
- **IAM:** Both the Compute Engine VM and CI scripts use the default Compute Engine service account granted `roles/editor` at the project level.
- **Secrets:** Stripe/payment gateway keys, database passwords, and LLM API keys are stored in a `.env.production` file committed to the team repository and baked into the Docker image.
- **Edge Perimeter:** The NGINX container listens directly on a static external IP without Cloud Armor WAF, DDoS protection, or rate limiting. Engineers SSH directly to port 22 (`0.0.0.0/0`) for debugging.

## 6. Operations, Deployment & Sustainability
- **Provisioning & Releases:** Infrastructure was created manually in the Google Cloud Console. Deployments run via an `scp` + `docker compose up -d` bash script from developer laptops with a static service account JSON key.
- **Observability:** Application code uses `print()` statements logged to local `/var/log/app.log` with infinite retention; Cloud Trace and SLO burn-rate alerts are not configured.
- **FinOps & Sustainability:** No GCP resource labels, billing budgets, Committed Use Discounts, or Carbon Footprint exports are enabled. All batch analytics and AI jobs run in `us-east4` regardless of grid carbon intensity.
