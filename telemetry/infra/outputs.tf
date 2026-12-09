output "d1_database_id" {
  description = "The id for ../wrangler.toml and for CLOUDFLARE_D1_DATABASE_ID. It is not a secret."
  value       = cloudflare_d1_database.telemetry.id
}

output "deploy_token" {
  description = "CI's CLOUDFLARE_API_TOKEN secret in the production environment (telemetry)."
  value       = cloudflare_account_token.deploy.value
  sensitive   = true
}

output "docs_deploy_token" {
  description = "CI's CLOUDFLARE_API_TOKEN secret in the docs-production environment (no D1)."
  value       = cloudflare_account_token.docs_deploy.value
  sensitive   = true
}

output "dashboard_token" {
  description = "The CLOUDFLARE_API_TOKEN for the dashboard and the backfill."
  value       = cloudflare_account_token.dashboard.value
  sensitive   = true
}
