/**
 * photo-tagger telemetry collector (Cloudflare Worker).
 *
 * Accepts one anonymous JSON beacon per event ("run", "crash", "session", "command", "launch")
 * and stores it twice:
 *   - Analytics Engine: the fixed column layout queries.sql reads (blob1..18, double1..13), plus
 *     the whole sanitized beacon as JSON in blob19. AE keeps data for three months.
 *   - D1, when the DB binding exists: one row per beacon, the same JSON included. D1 keeps
 *     everything, so the dashboard can look back further than three months.
 * The fields come from src/photo_tagger/telemetry/ and are listed in docs/telemetry.md.
 *
 * It is deliberately minimal and privacy-preserving:
 *   - Write-only: it never reads anything back and returns an empty 204.
 *   - It stores no IP address, sets no cookies, and writes only allowlisted beacon fields.
 *   - A beacon is validated and sanitized before storage: only known top-level keys (never
 *     sample_weight), scalar values or one level of nesting under known group keys, and
 *     code-point-safe string clamping, so a hostile client cannot bloat or poison a row.
 *
 * Schema compatibility: v1 and v2 clients (older installs) keep working. New fields only ever
 * extend the layout, so old and new rows can be queried uniformly.
 */

import schema from "./schema.json" with { type: "json" };

const KNOWN_SCHEMAS = new Set([1, 2, 3]);
const ALLOWED_EVENTS = new Set(["run", "crash", "session", "command", "launch"]);
const ALLOWED_INTERFACES = new Set(["cli", "gui"]);
const UUID_PATTERN = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

// Clamp for the AE text columns.
const MAX_STR = 200;
// Clamp for strings inside the JSON payload. Lists like the flags a run used can run long.
const MAX_JSON_STR = 1000;
// Top-level fields allowed past MAX_JSON_STR. A crash stack names up to 40 frames by module,
// function, and line, which is what makes a crash report worth reading.
const LONG_JSON_STR = Object.freeze({ crash_stack: 6000 });
// A real beacon is a few KiB; anything bigger is not ours. The body is read with this cap, whatever
// Content-Length claims, so a hostile client cannot make the Worker parse megabytes of JSON.
const MAX_BODY_BYTES = 32768;
// Caps the number of keys a beacon may carry, nested ones included.
const MAX_KEYS = 400;
// AE caps all the blobs of one data point at 16 KB together, in bytes, and an index at 96 bytes.
const MAX_BLOBS_BYTES = 16384;
const MAX_INDEX_BYTES = 96;
const KEY_PATTERN = /^[a-z][a-z0-9_]{0,63}$/;

// Top-level keys that may hold one-level nested objects (settings, setup, gui, review, video,
// display, features, details). Any other top-level key must be a scalar.
export const ALLOWED_NESTED_KEYS = new Set([
  "settings",
  "setup",
  "gui",
  "review",
  "video",
  "display",
  "features",
  "details",
]);

// Closed allowlist of every top-level field emitted by photo-tagger (v1, v2, v3). Intentionally
// excludes `sample_weight` (which only backfill.py may add) and arbitrary unknown keys.
export const ALLOWED_TOP_LEVEL_KEYS = new Set([
  // Envelope
  "schema_version",
  "event",
  "install_id",
  "session_id",
  "app_version",
  "interface",
  "command",
  "consent",
  "uptime_seconds",
  "arch",
  "os",
  "os_release",
  "python_version",
  "cpu",
  "gpu",
  "cpu_count",
  "memory_gb",
  "install_method",
  "installer",
  "system_locale",
  "utc_offset_minutes",
  "local_hour",
  "local_weekday",
  "ci",
  "terminal",
  // Power (run)
  "power",
  "battery_percent",
  // RunInfo
  "provider",
  "model",
  "batch_size",
  "duration_seconds",
  "output_language",
  "ui_language",
  "file_types",
  "job",
  "trigger",
  "outcome",
  "error_kind",
  "success_count",
  "failure_count",
  "initial_failures",
  "cache_hits",
  "retry_successes",
  "workers",
  "input_tokens",
  "output_tokens",
  "total_tokens",
  "inference_calls",
  "inference_seconds",
  "dry_run",
  "failure_kinds",
  "failure_types",
  "language_repairs",
  "flagged",
  "vocabulary_mapped",
  "vocabulary_dropped",
  "rested_seconds",
  "rests_taken",
  "shoots",
  "photo_seconds_median",
  "photo_seconds_p90",
  "keywords_mean",
  "title_chars_mean",
  "description_chars_mean",
  // Crash
  "exception_type",
  "exception_module",
  "exception_chain",
  "crash_location",
  "crash_frames",
  "crash_stack",
  "libraries",
  // SessionInfo
  "session_seconds",
  "busy_seconds",
  "engaged_seconds",
  "idle_seconds",
  "unattended_seconds",
  "runs",
  "save_runs",
  "single_saves",
  "first_run_seconds",
  "photos_added",
  "photos_generated",
  "photos_saved",
  "photos_unsaved",
  "closed_with_unsaved",
  "view_mode",
  // CommandInfo
  "exit_code",
  // LaunchInfo
  "startup_seconds",
  // Nested groups
  ...ALLOWED_NESTED_KEYS,
]);

const encoder = new TextEncoder();
const byteLength = (text) => encoder.encode(text).length;

// Cut a string to at most maxChars Unicode code points without splitting surrogate pairs.
function sliceChars(text, maxChars) {
  if (text.length <= maxChars) return text;
  return Array.from(text).slice(0, maxChars).join("");
}

// Cut a string to at most maxBytes of UTF-8 without splitting a character.
function clampBytes(text, maxBytes) {
  if (byteLength(text) <= maxBytes) return text;
  let out = "";
  for (const char of text) {
    if (byteLength(out + char) > maxBytes) break;
    out += char;
  }
  return out;
}

// Read the body as text, or return null once it passes maxBytes, without buffering the rest.
async function readCapped(request, maxBytes) {
  if (!request.body) return "";
  const reader = request.body.getReader();
  const chunks = [];
  let size = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    size += value.byteLength;
    if (size > maxBytes) {
      await reader.cancel();
      return null;
    }
    chunks.push(value);
  }
  const bytes = new Uint8Array(size);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return new TextDecoder().decode(bytes);
}

// Coerce to a bounded string; anything non-string (or oversized) becomes a safe value.
const str = (v) => (typeof v === "string" ? sliceChars(v, MAX_STR) : "");
// Coerce to a finite number; NaN/Infinity/non-numbers become 0. Booleans count as 0 or 1.
const num = (v) => {
  if (typeof v === "boolean") return v ? 1 : 0;
  return typeof v === "number" && Number.isFinite(v) ? v : 0;
};

/**
 * Reduce one value to what may be stored: a clamped string, a finite number, a boolean, null, or
 * (for allowlisted nested groups only) an object of scalars. Anything else is dropped.
 */
function clean(value, allowObject, budget, limit = MAX_JSON_STR) {
  switch (typeof value) {
    case "string":
      return sliceChars(value, limit);
    case "number":
      return Number.isFinite(value) ? value : 0;
    case "boolean":
      return value;
    case "object":
      if (value === null) return null;
      if (Array.isArray(value) || !allowObject) return undefined;
      return cleanObject(value, true, budget);
    default:
      return undefined;
  }
}

const isGroup = ([, value]) => typeof value === "object" && value !== null;

function cleanObject(object, nested, budget) {
  const out = Object.create(null);
  let entries = Object.entries(object);
  // The scalars of the envelope first: a group of 400 junk keys sent before install_id would
  // otherwise spend the budget, and the beacon would be stored without its install id.
  if (!nested) entries = [...entries.filter((e) => !isGroup(e)), ...entries.filter(isGroup)];
  for (const [key, value] of entries) {
    if (!KEY_PATTERN.test(key)) continue;
    if (!nested && !ALLOWED_TOP_LEVEL_KEYS.has(key)) continue;
    // Charged only for a key that is kept: 400 unknown keys sent first used up the budget, and
    // the beacon was stored without its install id and event.
    if (budget.keys-- <= 0) break;
    const allowObject = !nested && ALLOWED_NESTED_KEYS.has(key);
    const limit =
      !nested && Object.hasOwn(LONG_JSON_STR, key) ? LONG_JSON_STR[key] : MAX_JSON_STR;
    const kept = clean(value, allowObject, budget, limit);
    if (kept !== undefined) out[key] = kept;
  }
  return out;
}

const sanitize = (body) => cleanObject(body, false, { keys: MAX_KEYS });

// Append the JSON as the last blob (schema.json's json_blob) when it fits in what the named blobs
// leave of AE's 16 KB, else "" (D1 still keeps it). The other blobs are cut at 200 code points,
// which is up to 800 bytes each.
function withJson(blobs, json) {
  const used = blobs.reduce((total, blob) => total + byteLength(blob), 0);
  return [...blobs, byteLength(json) <= MAX_BLOBS_BYTES - used ? json : ""];
}

function writeAnalytics(env, body, json) {
  const blobs = schema.blobs.map((name) => {
    const value = str(body[name]);
    return name === "event" ? value || "run" : value;
  });
  const doubles = schema.doubles.map((name) => num(body[name]));
  env.TELEMETRY.writeDataPoint({
    // index1: the random install id, so COUNT(DISTINCT index1) approximates active installs.
    indexes: [clampBytes(str(body.install_id), MAX_INDEX_BYTES)],
    // The named blobs follow schema.json; the last one holds the whole sanitized beacon as JSON.
    blobs: withJson(blobs, json),
    // The doubles follow schema.json.
    doubles,
  });
}

function insertEvent(env, cleaned, json) {
  return env.DB.prepare(
    "INSERT INTO events (received_at, install_id, session_id, event, interface, app_version, " +
      "schema_version, payload) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
  )
    .bind(
      new Date().toISOString(),
      str(cleaned.install_id),
      str(cleaned.session_id),
      str(cleaned.event) || "run",
      str(cleaned.interface),
      str(cleaned.app_version),
      num(cleaned.schema_version),
      json,
    )
    .run();
}

function isJsonContentType(request) {
  const header = request.headers.get("content-type") ?? "";
  const mediaType = header.split(";", 1)[0].trim().toLowerCase();
  return mediaType === "application/json";
}

// Every v3 client sends these, never empty (an install that cannot save its id still sends a fresh
// one), so a v3 body without them did not come from photo-tagger.
const V3_ENVELOPE = ["event", "interface", "install_id", "session_id", "app_version"];
// The client's local clock, which the dashboard plots on a weekday-by-hour grid.
const INTEGER_RANGES = Object.freeze({ local_hour: [0, 23], local_weekday: [0, 6] });

const isPlainObject = (value) =>
  value !== null && typeof value === "object" && !Array.isArray(value);

function hasValidShape(body) {
  if (body.schema_version === 3) {
    for (const key of V3_ENVELOPE) {
      if (typeof body[key] !== "string" || body[key] === "") return false;
    }
  }
  // A group the client sends as an object, sent as anything else, is no beacon of ours.
  for (const key of ALLOWED_NESTED_KEYS) {
    const value = body[key];
    if (value !== undefined && value !== null && !isPlainObject(value)) return false;
  }
  for (const [key, [low, high]] of Object.entries(INTEGER_RANGES)) {
    const value = body[key];
    if (value === undefined || value === null) continue;
    if (!Number.isInteger(value) || value < low || value > high) return false;
  }
  return true;
}

// A field the client may leave out or empty; when it is set, it must be a string that passes.
const isAbsentOrString = (value, accepts) =>
  value === undefined || value === "" || (typeof value === "string" && accepts(value));

function isValidBeacon(body) {
  if (!isPlainObject(body)) return false;
  if (!KNOWN_SCHEMAS.has(body.schema_version)) return false;
  if (!hasValidShape(body)) return false;
  // Every client since the first has sent a random UUID, so any other id is not ours.
  const isUuid = (value) => UUID_PATTERN.test(value);
  return (
    isAbsentOrString(body.event, (value) => ALLOWED_EVENTS.has(value)) &&
    isAbsentOrString(body.interface, (value) => ALLOWED_INTERFACES.has(value)) &&
    isAbsentOrString(body.install_id, isUuid) &&
    isAbsentOrString(body.session_id, isUuid)
  );
}

const SECURITY_HEADERS = Object.freeze({
  "X-Content-Type-Options": "nosniff",
  "Cache-Control": "no-store",
});

function reply(body, status, extraHeaders) {
  const headers = extraHeaders ? { ...SECURITY_HEADERS, ...extraHeaders } : SECURITY_HEADERS;
  return new Response(body, { status, headers });
}

// The limiter's key for a client address. An IPv6 user usually holds a whole /64 and can send each
// beacon from a new address in it, so the key is that network. IPv4 keeps the full address.
export function limiterKey(address) {
  if (!address) return "unknown";
  if (!address.includes(":")) return address;
  // An IPv4 address written as IPv6 (::ffff:203.0.113.7): every one of them shares a /64.
  if (address.includes(".")) return address.slice(address.lastIndexOf(":") + 1);
  // "::" stands for as many zero groups as it takes to reach eight.
  const [head, tail = ""] = address.toLowerCase().split("::");
  const groups = head ? head.split(":") : [];
  const end = tail ? tail.split(":") : [];
  while (groups.length + end.length < 8) groups.push("0");
  const network = [...groups, ...end].slice(0, 4).map((group) => group.replace(/^0+(?=.)/, ""));
  return `${network.join(":")}::/64`;
}

export default {
  async fetch(request, env, ctx) {
    if (request.method !== "POST") {
      return reply("Method Not Allowed", 405, { Allow: "POST" });
    }
    const { pathname } = new URL(request.url);
    if (pathname !== "/") {
      return reply("Not Found", 404);
    }
    // Every accepted beacon is a D1 row kept forever, so a flood from one client is cut off here.
    if (env.LIMITER) {
      const key = limiterKey(request.headers.get("cf-connecting-ip"));
      let allowed = true;
      try {
        ({ success: allowed } = await env.LIMITER.limit({ key }));
      } catch (error) {
        // A limiter that fails must not cost the beacon: let it through, as before the limiter.
        console.error("rate_limit_failed", String(error));
      }
      if (!allowed) return reply("Too Many Requests", 429);
    }

    // A declared length over the cap is refused before reading anything. The read below enforces
    // the cap either way, since a client can leave the header out or lie in it.
    // The media type first, so a body that is no beacon is never read.
    if (!isJsonContentType(request)) {
      return reply("Unsupported Media Type", 415);
    }
    const length = Number(request.headers.get("content-length") ?? 0);
    if (!Number.isFinite(length) || length < 0) {
      return reply("Bad Request", 400);
    }
    if (length > MAX_BODY_BYTES) {
      return reply("Payload Too Large", 413);
    }
    const text = await readCapped(request, MAX_BODY_BYTES);
    if (text === null) {
      return reply("Payload Too Large", 413);
    }

    let body;
    try {
      body = JSON.parse(text);
    } catch {
      return reply("Bad Request", 400);
    }

    // Reject anything that is not a beacon shape we know how to store.
    if (!isValidBeacon(body)) {
      return reply("Unsupported schema", 400);
    }

    const cleaned = sanitize(body);
    const json = JSON.stringify(cleaned);
    try {
      writeAnalytics(env, cleaned, json);
    } catch (error) {
      console.error("analytics_write_failed", String(error));
    }
    if (env.DB) {
      // After the response: the client is fire-and-forget, and D1 being slow must not hold it.
      ctx.waitUntil(
        insertEvent(env, cleaned, json).catch((error) =>
          console.error("d1_insert_failed", String(error)),
        ),
      );
    }

    // No body: the client is fire-and-forget and ignores the response.
    return reply(null, 204);
  },
};
