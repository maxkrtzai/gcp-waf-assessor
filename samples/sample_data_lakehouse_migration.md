# Technical Design Document: ZephyrRetail Real-Time Inventory & Forecasting Lakehouse (Synthetic)

**Document ID:** SYN-ARCH-003
**Author:** Synthetic Data Platform Team (`data-eng-demo@example.org`)
**Status:** Architecture Review v1.2
**Target Environment:** Google Cloud Platform (`zephyrretail-demo-synthetic`)

---

## 1. Workload Summary
ZephyrRetail processes point-of-sale (POS) inventory streams from 1,800 retail stores and generates daily SKU demand forecasts using Vertex AI.

## 2. Ingestion & Streaming Pipeline
- **Event Bus:** Store POS terminals publish JSON events through Apigee API Gateway to regional Cloud Pub/Sub topics in `us-central1` with Dead-Letter Topics configured after 5 delivery attempts.
- **Stream Processing:** Apache Beam pipelines on Cloud Dataflow (Streaming Engine + Autoscaling enabled) enrich events and stream them into BigQuery Storage Write API.

## 3. Lakehouse Storage & Analytics
- **Analytical Warehouse:** BigQuery tables are partitioned by `transaction_date` and clustered by `store_id` and `sku_id`. However, `require_partition_filter` is not enabled, and ad-hoc analysts run uncapped on-demand queries with no BigQuery Edition autoscaling slot caps or `maximum_bytes_billed` limits.
- **Data Lake:** Raw POS archives land in a Multi-Region (`US`) Cloud Storage bucket in Standard storage class with no lifecycle transitions or retention expiration, accumulating 180 TB of cold historical files over 4 years.

## 4. AI Demand Forecasting & Merchandising Copilot
- **Batch Forecasting:** Nightly demand forecasting runs on Vertex AI Pipelines using `n1-standard-32` + NVIDIA T4 GPUs in `asia-east1`, copying 8 TB of training data across regions from `US` multi-region buckets every night.
- **Merchandising Copilot Agent:** Store managers query an internal Gemini-powered copilot connected to BigQuery. The copilot uses dedicated service accounts with `roles/bigquery.dataViewer`, but lacks Sensitive Data Protection (Cloud DLP) scrubbing for customer loyalty notes, has no Model Armor prompt-injection guardrails, and does not compact multi-turn chat histories.

## 5. Security, Operations & Sustainability
- **Provisioning & CI/CD:** Terraform provisions Pub/Sub, Dataflow, and BigQuery resources via Cloud Build triggers, but Terraform state is stored in a single unversioned bucket without state locking, and service account JSON keys are rotated manually once a year.
- **Observability:** Cloud Monitoring alerts exist for Dataflow system lag, but no formal end-to-end data freshness SLOs, OpenTelemetry traces on the Copilot API, or Carbon Footprint BigQuery exports are configured.
