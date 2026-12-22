# The account-level parts of the telemetry collector: the D1 database that keeps every event,
# three narrow API tokens, and the zone's rate-limiting rule. The Worker, its route, and its bindings live in ../wrangler.toml, and the
# table schema in ../migrations. CI deploys both on every push, so this changes rarely.

# The provider reads CLOUDFLARE_API_TOKEN. That token needs D1 Write, Account API Tokens Write, and,
# on the zone, Zone Read and Zone WAF Write.
provider "cloudflare" {}

data "cloudflare_zone" "collector" {
  filter = { name = var.zone_name }
}

data "cloudflare_account_api_token_permission_groups_list" "all" {
  account_id = var.account_id
}

locals {
  # Permission group ids by name, one map per scope. A few names exist once per scope, so a name
  # alone is ambiguous, and the order the API lists them in can change. one() fails the plan if a
  # name the tokens use is ever ambiguous within its scope too, rather than silently picking a
  # group. A duplicate among the names nothing here uses does not matter.
  groups = data.cloudflare_account_api_token_permission_groups_list.all.result
  account_groups = {
    for group in local.groups : group.name => group.id...
    if contains(group.scopes, "com.cloudflare.api.account")
  }
  zone_groups = {
    for group in local.groups : group.name => group.id...
    if contains(group.scopes, "com.cloudflare.api.account.zone")
  }
  account_permission = {
    for name in ["Workers Scripts Write", "D1 Write", "Account Analytics Read", "D1 Read"] :
    name => one(local.account_groups[name])
  }
  zone_permission = {
    for name in ["Workers Routes Write"] : name => one(local.zone_groups[name])
  }

  account_resources = jsonencode({ "com.cloudflare.api.account.${var.account_id}" = "*" })
  zone_resources = jsonencode({
    "com.cloudflare.api.account.zone.${data.cloudflare_zone.collector.id}" = "*"
  })
}

resource "cloudflare_d1_database" "telemetry" {
  account_id = var.account_id
  name       = "photo-tagger-telemetry"
  # The primary takes every write. Western Europe is where the dashboard runs.
  primary_location_hint = "weur"
  # One copy is enough for a few beacons a day. The API reports this even when it is not set.
  read_replication = { mode = "disabled" }

  lifecycle {
    # Replacing the database deletes every event in it. Cloudflare's read API does not return
    # primary_location_hint (it is create-time only), so ignore drift after an import.
    prevent_destroy = true
    ignore_changes  = [primary_location_hint]
  }
}

# CI's CLOUDFLARE_API_TOKEN secret: it deploys the Worker, attaches its custom domain, and applies
# the D1 migrations. Nothing else.
resource "cloudflare_account_token" "deploy" {
  account_id = var.account_id
  name       = "photo-tagger-telemetry-deploy"
  policies = [
    {
      effect = "allow"
      permission_groups = [
        for name in ["Workers Scripts Write", "D1 Write"] : { id = local.account_permission[name] }
      ]
      resources = local.account_resources
    },
    {
      effect            = "allow"
      permission_groups = [{ id = local.zone_permission["Workers Routes Write"] }]
      resources         = local.zone_resources
    },
  ]
}

# CI's CLOUDFLARE_API_TOKEN secret for the docs-production environment: it deploys the static docs
# Worker and its custom domain. It holds no D1 permission, but its reach is wider than the docs:
# Cloudflare scopes Workers Scripts Write to an account, not to one script, so this token can also
# replace the telemetry collector, which holds the D1 binding. Keep it only in the docs-production
# environment, and limit that environment's deployment branches to main in the repository
# settings. Moving the docs to an account of their own would remove the risk.
resource "cloudflare_account_token" "docs_deploy" {
  account_id = var.account_id
  name       = "photo-tagger-docs-deploy"
  policies = [
    {
      effect            = "allow"
      permission_groups = [{ id = local.account_permission["Workers Scripts Write"] }]
      resources         = local.account_resources
    },
    {
      effect            = "allow"
      permission_groups = [{ id = local.zone_permission["Workers Routes Write"] }]
      resources         = local.zone_resources
    },
  ]
}

# The dashboard's and the backfill's CLOUDFLARE_API_TOKEN: it reads the events and can write
# nothing.
resource "cloudflare_account_token" "dashboard" {
  account_id = var.account_id
  name       = "photo-tagger-telemetry-dashboard"
  policies = [
    {
      effect = "allow"
      permission_groups = [
        for name in ["Account Analytics Read", "D1 Read"] : { id = local.account_permission[name] }
      ]
      resources = local.account_resources
    },
  ]
}

# Blocks a flood from one address before it reaches the Worker, whose own limiter still costs one
# invocation per refused request. The Free plan allows one rule, matched by path only, with a period
# and a block of 10 seconds. Thus it also covers the home page of docs.tagger.photo, where no reader
# comes near the limit. This resource owns every rate-limiting rule of the zone.
resource "cloudflare_ruleset" "rate_limit" {
  zone_id = data.cloudflare_zone.collector.id
  name    = "photo-tagger rate limit"
  kind    = "zone"
  phase   = "http_ratelimit"
  rules = [
    {
      ref         = "root_path_flood"
      description = "Block an address that floods the collector"
      expression  = "(http.request.uri.path eq \"/\")"
      action      = "block"
      ratelimit = {
        characteristics     = ["cf.colo.id", "ip.src"]
        period              = 10
        requests_per_period = 30
        mitigation_timeout  = 10
      }
    },
  ]
}
