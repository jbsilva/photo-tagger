# photo-tagger telemetry collector

This directory holds the whole server side of photo-tagger's anonymous usage telemetry. It is a
small Cloudflare Worker that stores each beacon it receives, and no third-party analytics service is
involved. The code is in the repository, so anyone can read what the collector does.

[docs/telemetry.md](../docs/telemetry.md) describes the data that the client sends, the events that
make it send, and the ways to turn it off. The client code is in
[`src/photo_tagger/telemetry/`](../src/photo_tagger/telemetry/).

## Files

| File                                 | Purpose                                                            |
| ------------------------------------ | ------------------------------------------------------------------ |
| [`worker.js`](worker.js)             | The Worker. It checks and cleans a beacon, then stores it.         |
| [`worker.test.mjs`](worker.test.mjs) | Tests for the Worker (`uv run poe test-worker`, needs Node).       |
| [`wrangler.toml`](wrangler.toml)     | The Worker's configuration: its name, bindings, and custom domain. |
| [`schema.json`](schema.json)         | The Analytics Engine column layout that every tool here shares.    |
| [`migrations/`](migrations/)         | The schema of the D1 table that the Worker writes to.              |
| [`infra/`](infra/)                   | OpenTofu configuration for the Cloudflare resources.               |
| [`backfill.py`](backfill.py)         | Copies the events that Analytics Engine still holds into D1.       |
| [`queries.sql`](queries.sql)         | Starter SQL for each question the telemetry exists to answer.      |
| [`dashboard.py`](dashboard.py)       | A marimo dashboard over the stored events.                         |
| [`client.py`](client.py)             | Reads D1 and AE for the dashboard, with its read-only SQL guard.   |
| [`transforms.py`](transforms.py)     | Turns the stored events into the dashboard's tables and figures.   |
| [`demo.py`](demo.py)                 | Made-up v3 events for the dashboard's demo mode.                   |

## What it stores

Each beacon is one event: `run`, `crash`, `session`, `command`, or `launch`.
[docs/telemetry.md](../docs/telemetry.md) lists the fields. The Worker stores every event in two
places. Analytics Engine (AE) keeps it for three months, in one shared column layout.
[`schema.json`](schema.json) defines that layout for the Worker and the Python tools, and
[`queries.sql`](queries.sql) repeats the map of the columns. The last blob column (`blob19`) holds
the whole beacon as JSON when it fits in the 16 KB that AE allows for a row. Otherwise it is empty.
D1 keeps it with no expiry date, as one row of the `events` table, with the same JSON in the
`payload` column. The dashboard reads D1, so it can look back further than three months.

Before it stores a beacon, the Worker keeps only the top-level keys on a closed allowlist
(`ALLOWED_TOP_LEVEL_KEYS` in [`worker.js`](worker.js)) and drops every other key. `sample_weight` is
not on the list: only the backfill sets it, for a sampled AE row. Only the groups on a second
allowlist (`settings`, `setup`, `gui`, `review`, `video`, `display`, `features`, `details`) may hold
an object, and that object may hold plain values only. The Worker drops each list and each deeper
object, caps the number of keys, and cuts every string to a fixed length without splitting a
character. Thus a hostile client cannot make a row bigger or change its shape. Older clients still
send schema v1 or v2, and the Worker accepts both.

The Worker refuses a request that it cannot store:

- `404 Not Found` for a path other than `/`, and `405 Method Not Allowed` for a method other than
  `POST`.
- `415 Unsupported Media Type` for a body that is not `application/json`.
- `400 Bad Request` for a body that is not JSON, or not a beacon it knows: an unknown schema
  version, event, or interface; an install or session id that is not a UUID; a v3 beacon without its
  app version, ids, event, or interface; a group that is not an object; or a local clock out of
  range.
- `413 Payload Too Large` for a body over 32 KB, however it is sent.
- `429 Too Many Requests` for more than 60 beacons a minute from one IPv4 address or one IPv6 `/64`
  network, which is what one IPv6 user usually holds.

Before a request reaches the Worker, a Cloudflare rate-limiting rule blocks an address for 10
seconds after 30 requests to `/` in 10 seconds. That answer is a `429` too. The Free plan can match
a path but not a host name, so the rule also covers the home page of `docs.tagger.photo`.

The Worker's rate limiter uses the address or the network as its key and stores nothing. The Worker
does not store IP addresses, set cookies, or send data back. The endpoint accepts writes only, and
it replies `204 No Content`.

## Infrastructure

Two tools manage the Cloudflare side, and both read files in this directory.
[OpenTofu](https://opentofu.org), in [`infra/`](infra/), manages the resources of the account, which
change rarely:

- the `photo-tagger-telemetry` D1 database,
- a deploy token for CI (`production` environment), which can deploy the telemetry Worker and change
  the schema of the database,
- a docs deploy token for CI (`docs-production` environment), which deploys the static docs Worker
  and its custom domain. It holds no D1 permission, but it can replace any Worker of the account,
  the collector too (see `main.tf`),
- a read-only token for the dashboard and the backfill,
- the rate-limiting rule of the `tagger.photo` zone.

Wrangler deploys the Worker from [`wrangler.toml`](wrangler.toml), with its bindings and the
`telemetry.tagger.photo` custom domain. It also applies the migrations in
[`migrations/`](migrations/) to the D1 table. The
[`deploy-telemetry.yml`](../.github/workflows/deploy-telemetry.yml) workflow does both steps after
the Worker tests pass. It runs on each push to `main` that changes the Worker, its tests,
[`schema.json`](schema.json), `wrangler.toml`, a migration, or the workflow itself. You can also
start it by hand from the Actions tab.

Analytics Engine needs no setup. The `photo_tagger_telemetry` dataset starts to exist with the first
write.

### Change the Cloudflare resources

Install OpenTofu 1.8 or later, for example the `opentofu` package of Homebrew or nixpkgs. Then
export these three variables:

1. `CLOUDFLARE_ACCOUNT_ID`: the Cloudflare account id.
2. `CLOUDFLARE_API_TOKEN`: a token with D1 Write, Account API Tokens Write, and, on the
   `tagger.photo` zone, Zone Read and Zone WAF Write.
3. `TF_VAR_state_passphrase`: the passphrase that encrypts the state, at least 16 characters.

Then run these tasks from the root of the repository:

```bash
uv run poe infra-plan    # Show what OpenTofu would change
uv run poe infra-apply   # Make the changes, after you type "yes"
```

OpenTofu keeps its state in `infra/terraform.tfstate`, and git ignores that file. The state holds
the values of the three tokens, so OpenTofu encrypts it with a key made from the passphrase. It
refuses to write the state or a saved plan in plain text. Keep the passphrase with your tokens.
Without the passphrase, the state cannot be read. If you lose the state or the passphrase, import
the database and the rate-limiting rule, and apply again:

```bash
export TF_VAR_account_id="$CLOUDFLARE_ACCOUNT_ID"
tofu -chdir=telemetry/infra import cloudflare_d1_database.telemetry \
  "$CLOUDFLARE_ACCOUNT_ID/fb3c2ad8-1808-4e07-bb8e-ea5b936ad7d8"
tofu -chdir=telemetry/infra import cloudflare_ruleset.rate_limit \
  "zones/65d035efc9c56e66c1ea3b0595389775/995b900f49434284a6f1eb0517467e00"
uv run poe infra-apply
```

That apply makes three new tokens. Delete the old ones on the API tokens page of the Cloudflare
dashboard.

After an apply that makes a new token, put its value where it is used:

```bash
# The deploy token is the CLOUDFLARE_API_TOKEN secret of the production environment (telemetry).
tofu -chdir=telemetry/infra output -raw deploy_token \
  | gh secret set CLOUDFLARE_API_TOKEN --env production
# The docs deploy token is the CLOUDFLARE_API_TOKEN secret of the docs-production environment.
tofu -chdir=telemetry/infra output -raw docs_deploy_token \
  | gh secret set CLOUDFLARE_API_TOKEN --env docs-production
# The read-only token is the CLOUDFLARE_TELEMETRY_READ_TOKEN of the dashboard and the backfill.
tofu -chdir=telemetry/infra output -raw dashboard_token
# The database id goes in wrangler.toml and in CLOUDFLARE_D1_DATABASE_ID. It is not a secret.
tofu -chdir=telemetry/infra output -raw d1_database_id
```

The `docs.yml` workflow deploys from the `docs-production` environment. Create that environment
before you push a commit that starts `docs.yml`. If it does not exist, GitHub makes an empty one
with no branch limit, and the job falls back to the repository-level token (or fails without it).
Give the environment both secrets: `CLOUDFLARE_API_TOKEN` (the docs deploy token, as above) and
`CLOUDFLARE_ACCOUNT_ID`.

The two environments protect the secrets only after two more steps:

1. In the repository settings, under Environments > (name) > Deployment branches, allow only `main`.
   Do this for `production` and for `docs-production`.
2. Set `CLOUDFLARE_ACCOUNT_ID` on both environments. Then delete the repository-level
   `CLOUDFLARE_API_TOKEN` and `CLOUDFLARE_ACCOUNT_ID`.

```bash
gh secret set CLOUDFLARE_ACCOUNT_ID --env production --body "$CLOUDFLARE_ACCOUNT_ID"
gh secret set CLOUDFLARE_ACCOUNT_ID --env docs-production --body "$CLOUDFLARE_ACCOUNT_ID"
gh secret delete CLOUDFLARE_API_TOKEN
gh secret delete CLOUDFLARE_ACCOUNT_ID
```

Until then, every workflow can read the old repository-level secrets.

### Rotate a token

Rotate a token if it leaks, or once a year. OpenTofu replaces the token and Cloudflare revokes the
old one, so the next run that uses the old value fails. Put the new value in place right away:

```bash
export TF_VAR_account_id="$CLOUDFLARE_ACCOUNT_ID"
# The resource is deploy, docs_deploy, or dashboard.
tofu -chdir=telemetry/infra apply -replace=cloudflare_account_token.deploy
```

This needs the same three variables as `infra-apply`. Then set the new value as shown above, for the
token you replaced.

### Deploy from your machine

CI deploys the Worker on each push to `main` that changes it. To deploy from your machine, put the
deploy token in `CLOUDFLARE_API_TOKEN`. Then run these commands from this directory:

```bash
npx wrangler d1 migrations apply DB --remote
npx wrangler deploy
```

### Copy the Analytics Engine history into D1

A new D1 database starts empty, but Analytics Engine still has the last three months. After the
Worker starts to write to a new database, copy that history. Run these commands from this directory,
the script with the read-only token in `CLOUDFLARE_TELEMETRY_READ_TOKEN` and wrangler with the
deploy token in `CLOUDFLARE_API_TOKEN`:

```bash
uv run backfill.py > backfill.sql
npx wrangler d1 execute DB --remote --file backfill.sql
```

The backfill copies only the AE rows from before the second of the first D1 row. AE keeps whole
seconds and D1 keeps milliseconds, so this cut stores no event twice. But an event that only AE has
and that arrived in that same second is not copied. The script also needs `CLOUDFLARE_ACCOUNT_ID`
and `CLOUDFLARE_D1_DATABASE_ID`. The current database got its history on 2026-09-23.

## Query

To query Analytics Engine, use the statements in [`queries.sql`](queries.sql). Run them with the
[Analytics Engine SQL API](https://developers.cloudflare.com/analytics/analytics-engine/sql-api/) or
with the SQL console of the Cloudflare dashboard. To query D1, run
`npx wrangler d1 execute DB --remote --command "SELECT ..."` from this directory. The D1 table is
plain SQLite, so `payload ->> '$.settings.sidecar_mode'` reads any field of the JSON.

## Dashboard

[`dashboard.py`](dashboard.py) is a [marimo](https://marimo.io) notebook over the stored events.
With `CLOUDFLARE_D1_DATABASE_ID` set, it reads the D1 table. Without it, it reads Analytics Engine,
which keeps three months, so a longer window then shows three months only. The notebook never
writes.

It fetches the events once per refresh and computes every view from them. Thus each filter applies
at once to every view:

- Window: the last 7, 30, 90, or 365 days, or all time.
- Interface: CLI, GUI, or both.
- Installs: show only some install ids, or leave some out. By default, the dashboard leaves out the
  install id of the machine that runs it, so your own test runs do not count. It also leaves out the
  ids in `PHOTO_TAGGER_DASHBOARD_EXCLUDE` (separated by commas) and the all-zero id of the deploy
  checks.
- Development checkouts: by default, the dashboard hides the events of editable installs and of
  checkouts that are not installed.

The sections cover adoption, usage (models, tokens, and throughput), retries and pacing, videos, GUI
sessions, setup and hardware, and reliability and crashes. An install explorer lists the events of
one install. A SQL console runs your own statements against the same store. Each chart has a table
view, so no value depends on color or on a hover.

The views of the configuration, the GUI sessions, and the review of proposals read fields that
schema v3 added. Events from older clients do not have these fields, so those views count v3 events
only.

The notebook is a self-contained [PEP 723](https://peps.python.org/pep-0723/) script, so
[uv](https://docs.astral.sh/uv/) installs its dependencies into a temporary virtual environment. It
reads these environment variables:

1. `CLOUDFLARE_ACCOUNT_ID`: the Cloudflare account id.
2. `CLOUDFLARE_TELEMETRY_READ_TOKEN`: the read-only token from OpenTofu. It has Account Analytics
   Read and D1 Read, and nothing more. If it is not set, the dashboard uses `CLOUDFLARE_API_TOKEN`.
3. `CLOUDFLARE_D1_DATABASE_ID`: the id of the database. Without it, the dashboard reads Analytics
   Engine.

```bash
export CLOUDFLARE_ACCOUNT_ID=...
export CLOUDFLARE_TELEMETRY_READ_TOKEN="$(tofu -chdir=telemetry/infra output -raw dashboard_token)"
export CLOUDFLARE_D1_DATABASE_ID="$(tofu -chdir=telemetry/infra output -raw d1_database_id)"
uv run poe dashboard         # uvx marimo run --sandbox telemetry/dashboard.py
uv run poe dashboard-edit    # The same notebook in marimo edit, to change it
uv run poe dashboard-demo    # Made-up events, no credentials needed
```

If a variable is missing, the dashboard opens to setup instructions and does not fail. The demo task
sets `PHOTO_TAGGER_DASHBOARD_DEMO=1`, which shows made-up v3 events. You can then see every view
before real v3 data arrives.
