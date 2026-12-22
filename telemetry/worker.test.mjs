// Tests for the collector, no dependencies: `uv run poe test-worker`.
import assert from "node:assert/strict";
import { test } from "node:test";

import schema from "./schema.json" with { type: "json" };
import worker, { limiterKey } from "./worker.js";

// A stand-in for the Worker runtime: records what the collector writes and waits for it.
function fakeEnv({ withDb = true } = {}) {
  const points = [];
  const rows = [];
  const env = { TELEMETRY: { writeDataPoint: (point) => points.push(point) } };
  if (withDb) {
    env.DB = {
      prepare: (sql) => ({
        bind: (...values) => ({
          run: async () => {
            rows.push({ sql, values });
          },
        }),
      }),
    };
  }
  const pending = [];
  const ctx = { waitUntil: (promise) => pending.push(promise) };
  return { env, ctx, points, rows, settle: () => Promise.all(pending) };
}

function beacon(body, init = {}) {
  const text = typeof body === "string" ? body : JSON.stringify(body);
  const { url = "https://telemetry.tagger.photo/", headers, ...rest } = init;
  return new Request(url, {
    method: "POST",
    body: text,
    headers: {
      "content-type": "application/json",
      "content-length": String(new TextEncoder().encode(text).length),
      ...headers,
    },
    ...rest,
  });
}

const RUN = {
  schema_version: 3,
  event: "run",
  install_id: "7d0f3c4e-9d52-4b8a-8a1c-2a3e4f5a6b7c",
  session_id: "11111111-2222-4333-8444-555555555555",
  app_version: "0.10.0",
  interface: "gui",
  provider: "lmstudio",
  batch_size: 12,
  dry_run: false,
  settings: { sidecar_mode: "raw", backup: true, jpeg_dimensions: 640 },
  features: { viewer: 3 },
};

test("a v3 beacon lands in Analytics Engine and in D1 with the same JSON", async () => {
  const { env, ctx, points, rows, settle } = fakeEnv();
  const response = await worker.fetch(beacon(RUN), env, ctx);
  await settle();

  assert.equal(response.status, 204);
  assert.equal(points.length, 1);
  const [point] = points;
  assert.deepEqual(point.indexes, [RUN.install_id]);
  assert.equal(point.blobs[1], "gui");
  assert.equal(point.blobs[11], "run");
  assert.equal(point.doubles[1], 12);
  assert.equal(point.doubles[12], 0, "a boolean dry_run still lands as 0 or 1");
  const stored = JSON.parse(point.blobs[18]);
  assert.deepEqual(stored.settings, RUN.settings);

  assert.equal(rows.length, 1);
  const [, installId, sessionId, event, iface, version, schema, payload] = rows[0].values;
  assert.deepEqual(
    [installId, sessionId, event, iface, version, schema],
    [RUN.install_id, RUN.session_id, "run", "gui", "0.10.0", 3],
  );
  assert.equal(payload, point.blobs[18]);
});

test("a data point has exactly the slots schema.json names, the JSON copy last", async () => {
  const { env, ctx, points, settle } = fakeEnv();
  await worker.fetch(beacon(RUN), env, ctx);
  await settle();

  const [point] = points;
  assert.equal(point.blobs.length, schema.json_blob);
  assert.equal(point.blobs.length, schema.blobs.length + 1);
  assert.equal(point.doubles.length, schema.doubles.length);
  assert.equal(point.blobs[schema.blobs.indexOf("interface")], "gui");
  assert.equal(point.doubles[schema.doubles.indexOf("batch_size")], 12);
  assert.equal(JSON.parse(point.blobs[schema.json_blob - 1]).event, "run");
});

test("a true boolean lands as 1, not 0", async () => {
  const { env, ctx, points, settle } = fakeEnv();
  await worker.fetch(beacon({ ...RUN, dry_run: true }), env, ctx);
  await settle();

  assert.equal(points[0].doubles[12], 1);
});

test("the collector still works without a D1 binding", async () => {
  const { env, ctx, points, settle } = fakeEnv({ withDb: false });
  const response = await worker.fetch(beacon(RUN), env, ctx);
  await settle();
  assert.equal(response.status, 204);
  assert.equal(points.length, 1);
});

test("v1 and v2 beacons from older installs are still accepted", async () => {
  for (const schema_version of [1, 2]) {
    const { env, ctx, points } = fakeEnv();
    const response = await worker.fetch(beacon({ schema_version, install_id: RUN.install_id }), env, ctx);
    assert.equal(response.status, 204);
    assert.equal(points[0].blobs[11], "run", "a beacon without an event is a run");
  }
});

test("sanitizing drops unknown keys, sample_weight, lists, deep nesting; clamps text", async () => {
  const { env, ctx, points } = fakeEnv();
  await worker.fetch(
    beacon({
      ...RUN,
      "Bad Key": 1,
      sample_weight: 999999,
      unknown_top: "should be dropped",
      model: "🎉".repeat(1500),
      settings: { deeper: { deepest: 1 }, list: [1, 2], fine: "ok", crash_stack: "y".repeat(5000) },
      crash_stack: "z".repeat(9000),
    }),
    env,
    ctx,
  );
  const stored = JSON.parse(points[0].blobs[18]);
  assert.equal("Bad Key" in stored, false);
  assert.equal("sample_weight" in stored, false);
  assert.equal("unknown_top" in stored, false);
  assert.deepEqual(Object.keys(stored.settings), ["fine", "crash_stack"]);
  // Surrogate pairs are sliced by Unicode code point, never producing unpaired surrogates.
  assert.equal(Array.from(stored.model).length, 1000);
  assert.equal(Array.from(points[0].blobs[3]).length, 200);
  // Only a top-level crash stack gets the longer clamp.
  assert.equal(stored.crash_stack.length, 6000);
  assert.equal(stored.settings.crash_stack.length, 1000);
});

test("bad schemas, enums, v3 install ids, paths, media types, methods are refused", async () => {
  const { env, ctx } = fakeEnv();
  assert.equal((await worker.fetch(beacon({ schema_version: 99 }), env, ctx)).status, 400);
  assert.equal((await worker.fetch(beacon("{not json"), env, ctx)).status, 400);
  assert.equal(
    (await worker.fetch(beacon({ ...RUN, event: "bogus" }), env, ctx)).status,
    400,
  );
  assert.equal(
    (await worker.fetch(beacon({ ...RUN, interface: "web" }), env, ctx)).status,
    400,
  );
  assert.equal(
    (await worker.fetch(beacon({ ...RUN, install_id: "not-a-uuid" }), env, ctx)).status,
    400,
  );
  assert.equal(
    (await worker.fetch(beacon(RUN, { url: "https://telemetry.tagger.photo/extra" }), env, ctx))
      .status,
    404,
  );
  assert.equal(
    (await worker.fetch(beacon(RUN, { headers: { "content-type": "text/plain" } }), env, ctx))
      .status,
    415,
  );
  const huge = beacon({ schema_version: 3, crash_stack: "x".repeat(40000) });
  assert.equal((await worker.fetch(huge, env, ctx)).status, 413);
  const get = new Request("https://telemetry.tagger.photo/", { method: "GET" });
  assert.equal((await worker.fetch(get, env, ctx)).status, 405);
});

test("a v3 body without the envelope, with a bad group, or a bad clock is refused", async () => {
  const { env, ctx, points } = fakeEnv();
  const refused = [];
  for (const key of ["event", "interface", "install_id", "session_id", "app_version"]) {
    const { [key]: _dropped, ...rest } = RUN;
    refused.push(rest, { ...RUN, [key]: "" });
  }
  refused.push(
    { ...RUN, settings: "raw" },
    { ...RUN, features: [1, 2] },
    { ...RUN, local_hour: 24 },
    { ...RUN, local_weekday: -1 },
    { ...RUN, local_hour: 1.5 },
    { ...RUN, local_weekday: "3" },
  );
  for (const body of refused) {
    const response = await worker.fetch(beacon(body), env, ctx);
    assert.equal(response.status, 400, JSON.stringify(body));
  }
  assert.equal(points.length, 0);
  const fine = await worker.fetch(beacon({ ...RUN, local_hour: 23, local_weekday: 0 }), env, ctx);
  assert.equal(fine.status, 204);
});

test("unknown keys sent first do not use up the budget of the real ones", async () => {
  const { env, ctx, points } = fakeEnv();
  const noise = Object.fromEntries(Array.from({ length: 450 }, (_, i) => [`junk_${i}`, 1]));
  const response = await worker.fetch(beacon({ ...noise, ...RUN }), env, ctx);
  assert.equal(response.status, 204);
  const stored = JSON.parse(points[0].blobs[18]);
  assert.equal(stored.install_id, RUN.install_id);
  assert.equal(stored.event, "run");
});

test("a group of junk keys sent first does not crowd out the install id", async () => {
  const { env, ctx, points } = fakeEnv();
  const settings = Object.fromEntries(Array.from({ length: 450 }, (_, i) => [`junk_${i}`, 1]));
  const { settings: _real, ...envelope } = RUN;
  const response = await worker.fetch(beacon({ settings, ...envelope }), env, ctx);
  assert.equal(response.status, 204);
  const stored = JSON.parse(points[0].blobs[18]);
  assert.equal(stored.install_id, RUN.install_id);
  assert.equal(stored.event, "run");
});

test("a big body without a Content-Length is refused while it is read", async () => {
  const { env, ctx, points } = fakeEnv();
  const text = JSON.stringify({ ...RUN, crash_stack: "x".repeat(200000) });
  const stream = new ReadableStream({
    start(controller) {
      controller.enqueue(new TextEncoder().encode(text));
      controller.close();
    },
  });
  const request = new Request("https://telemetry.tagger.photo/", {
    method: "POST",
    body: stream,
    duplex: "half",
    headers: { "content-type": "application/json" },
  });
  assert.equal(request.headers.get("content-length"), null);
  assert.equal((await worker.fetch(request, env, ctx)).status, 413);
  assert.equal(points.length, 0);
});

test("blob19 only carries the JSON while every blob fits in AE's 16 KB", async () => {
  const { env, ctx, points, settle } = fakeEnv();
  // Eighteen blobs of 200 three-byte characters take 10.8 KB, and the JSON holds them plus more.
  const wide = "€".repeat(200);
  const names = ["app_version", "provider", "model", "arch", "os", "os_release"];
  names.push("python_version", "output_language", "ui_language", "file_types", "cpu", "gpu");
  names.push("exception_type", "crash_location", "crash_frames", "failure_kinds");
  const body = {
    ...RUN,
    ...Object.fromEntries(names.map((name) => [name, wide])),
    crash_stack: "€".repeat(2500),
  };
  await worker.fetch(beacon(body), env, ctx);
  await settle();
  const blobs = points[0].blobs;
  const bytes = blobs.reduce((total, blob) => total + new TextEncoder().encode(blob).length, 0);
  assert.ok(bytes <= 16384);
  assert.equal(blobs[18], "");
});

test("an install id that is no UUID is refused from every schema version", async () => {
  for (const schema_version of [1, 2, 3]) {
    const { env, ctx, points } = fakeEnv();
    const body = { schema_version, install_id: "i".repeat(150) };
    assert.equal((await worker.fetch(beacon(body), env, ctx)).status, 400);
    assert.equal(points.length, 0);
  }
});

test("a negative Content-Length is refused, and a 405 names the method allowed", async () => {
  const { env, ctx } = fakeEnv();
  const negative = beacon(RUN, { headers: { "content-length": "-5" } });
  assert.equal((await worker.fetch(negative, env, ctx)).status, 400);
  const get = new Request("https://telemetry.tagger.photo/", { method: "GET" });
  assert.equal((await worker.fetch(get, env, ctx)).headers.get("allow"), "POST");
});

test("an address over the rate limit is turned away before anything is stored", async () => {
  const { env, ctx, points } = fakeEnv();
  const keys = [];
  env.LIMITER = { limit: async ({ key }) => (keys.push(key), { success: false }) };
  const request = beacon(RUN, { headers: { "cf-connecting-ip": "203.0.113.7" } });
  assert.equal((await worker.fetch(request, env, ctx)).status, 429);
  assert.deepEqual(keys, ["203.0.113.7"]);
  assert.equal(points.length, 0);
});

test("the rate limit counts an IPv6 /64 as one client, and an IPv4 address as itself", () => {
  const network = "2001:db8:1:2::/64";
  for (const address of [
    "2001:db8:1:2::1",
    "2001:db8:1:2:aaaa:bbbb:cccc:dddd",
    "2001:0DB8:0001:0002:0:0:0:9",
  ]) {
    assert.equal(limiterKey(address), network, address);
  }
  assert.equal(limiterKey("2001:db8:1:3::1"), "2001:db8:1:3::/64");
  assert.equal(limiterKey("2001:db8::1"), "2001:db8:0:0::/64");
  assert.equal(limiterKey("::1"), "0:0:0:0::/64");
  assert.equal(limiterKey("203.0.113.7"), "203.0.113.7");
  assert.equal(limiterKey("::ffff:203.0.113.7"), "203.0.113.7");
  assert.equal(limiterKey(null), "unknown");
});

test("an IPv6 client over the rate limit is counted by its network", async () => {
  const { env, ctx } = fakeEnv();
  const keys = [];
  env.LIMITER = { limit: async ({ key }) => (keys.push(key), { success: false }) };
  const request = beacon(RUN, { headers: { "cf-connecting-ip": "2001:db8:1:2::1" } });
  assert.equal((await worker.fetch(request, env, ctx)).status, 429);
  assert.deepEqual(keys, ["2001:db8:1:2::/64"]);
});

test("a failing D1 insert never turns into an error response", async () => {
  const { env, ctx, settle } = fakeEnv();
  env.DB.prepare = () => ({
    bind: () => ({
      run: async () => {
        throw new Error("D1 is down");
      },
    }),
  });
  const response = await worker.fetch(beacon(RUN), env, ctx);
  await settle();
  assert.equal(response.status, 204);
});

test("non-UUID session_id is refused and responses carry security headers", async () => {
  const { env, ctx, points } = fakeEnv();
  const bad = await worker.fetch(beacon({ ...RUN, session_id: "not-a-uuid" }), env, ctx);
  assert.equal(bad.status, 400);
  assert.equal(bad.headers.get("x-content-type-options"), "nosniff");
  assert.equal(bad.headers.get("cache-control"), "no-store");
  assert.equal(points.length, 0);

  const ok = await worker.fetch(beacon(RUN), env, ctx);
  assert.equal(ok.status, 204);
  assert.equal(ok.headers.get("x-content-type-options"), "nosniff");
  assert.equal(ok.headers.get("cache-control"), "no-store");
});
