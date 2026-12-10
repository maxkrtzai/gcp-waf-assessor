# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# ====================================================================
# Secret Manager & Sensitive Data Protection (DLP) IAM
# ====================================================================

resource "google_secret_manager_secret" "waf_webhook_signing_key" {
  project   = var.project_id
  secret_id = "${var.project_name}-webhook-signing-key"

  labels = {
    app       = var.project_name
    managed   = "terraform"
    component = "security"
  }

  replication {
    auto {}
  }

  depends_on = [google_project_service.services]
}

# Least-privilege per-secret grant (NOT project-wide secretAccessor)
resource "google_secret_manager_secret_iam_member" "agent_identity_webhook_secret_accessor" {
  project   = var.project_id
  secret_id = google_secret_manager_secret.waf_webhook_signing_key.secret_id
  role      = "roles/secretmanager.secretAccessor"
  member    = local.agent_identity_principal
}

resource "google_secret_manager_secret_iam_member" "app_sa_webhook_secret_accessor" {
  project   = var.project_id
  secret_id = google_secret_manager_secret.waf_webhook_signing_key.secret_id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.app_sa.email}"
}

# Allow the runtime Agent Identity to invoke Sensitive Data Protection (Cloud DLP)
# for active PII redaction on logs and memory pipelines.
resource "google_project_iam_member" "agent_identity_dlp_user" {
  project    = var.project_id
  role       = "roles/dlp.user"
  member     = local.agent_identity_principal
  depends_on = [google_project_service.services]
}
