// Feeds client-built beacons to the real Worker. tests/test_telemetry_contract.py runs it.
// Reads a JSON array of beacon bodies on stdin, and prints one {status, stored} per body.
import { readFileSync } from "node:fs";

import worker from "../telemetry/worker.js";

const bodies = JSON.parse(readFileSync(0, "utf8"));
const results = [];
for (const body of bodies) {
  const rows = [];
  const pending = [];
  const env = {
    TELEMETRY: { writeDataPoint: () => {} },
    DB: {
      prepare: () => ({
        bind: (...values) => ({ run: async () => rows.push(values) }),
      }),
    },
  };
  const ctx = { waitUntil: (promise) => pending.push(promise) };
  const text = JSON.stringify(body);
  const request = new Request("https://telemetry.tagger.photo/", {
    method: "POST",
    body: text,
    headers: {
      "content-type": "application/json",
      "content-length": String(new TextEncoder().encode(text).length),
    },
  });
  const response = await worker.fetch(request, env, ctx);
  await Promise.all(pending);
  // The payload column of the D1 row: the beacon as the Worker kept it.
  const stored = rows.length === 1 ? JSON.parse(rows[0].at(-1)) : null;
  results.push({ status: response.status, stored });
}
process.stdout.write(JSON.stringify(results));
