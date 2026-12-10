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
# Secret Manager & Cloud DLP IAM across Staging and Production
# ====================================================================

resource "google_secret_manager_secret" "waf_webhook_signing_key" {
  for_each  = local.deploy_project_ids
  project   = each.value
  secret_id = "${var.project_name}-webhook-signing-key"

  labels = {
    app         = var.project_name
    environment = each.key
    managed     = "terraform"
  }

  replication {
    auto {}
  }

  depends_on = [google_project_service.deploy_project_services]
}

# Least-privilege per-secret grant scoped to each environment's Agent Identity
resource "google_secret_manager_secret_iam_member" "agent_identity_webhook_secret_accessor" {
  for_each  = local.deploy_project_ids
  project   = each.value
  secret_id = google_secret_manager_secret.waf_webhook_signing_key[each.key].secret_id
  role      = "roles/secretmanager.secretAccessor"
  member    = local.agent_identity_principals[each.key]
}

resource "google_project_iam_member" "agent_identity_dlp_user" {
  for_each   = local.deploy_project_ids
  project    = each.value
  role       = "roles/dlp.user"
  member     = local.agent_identity_principals[each.key]
  depends_on = [google_project_service.deploy_project_services]
}
