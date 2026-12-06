"""Verify Node bridge fetch preload removes undici 300s timeout cleanly."""
import os
from pathlib import Path
import shutil
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[2]
PRELOAD = ROOT / "scripts" / "runtime" / "node_bridge_fetch_timeout.mjs"
PINNED_NODE = Path("/mnt/afs/250010100/miniconda/envs/dci-bench/bin/node")
NODE_BIN = str(PINNED_NODE) if PINNED_NODE.is_file() else shutil.which("node")


@unittest.skipUnless(NODE_BIN, "requires Node.js runtime")
class NodeBridgeFetchTimeoutTests(unittest.TestCase):
    def test_preload_handles_local_chat_completions_errors_abort_and_passthrough(self):
        script = r"""
import assert from "node:assert/strict";
import http from "node:http";

const server = http.createServer(async (req, res) => {
  const chunks = [];
  for await (const chunk of req) chunks.push(chunk);
  const rawBody = Buffer.concat(chunks).toString("utf8");

  if (req.url === "/v1/chat/completions" && req.method === "POST") {
    const body = JSON.parse(rawBody);
    if (body.mode === "slow") {
      await new Promise((r) => setTimeout(r, 250));
      res.writeHead(200, { "content-type": "application/json", "x-bridge-test": "ok" });
      res.end(JSON.stringify({ ok: true, echo: body.text }));
      return;
    }
    if (body.mode === "error503") {
      res.writeHead(503, { "content-type": "application/json" });
      res.end(JSON.stringify({ error: { message: "unavailable" } }));
      return;
    }
    if (body.mode === "hang") {
      await new Promise((r) => setTimeout(r, 2000));
      if (!res.writableEnded) {
        res.writeHead(200);
        res.end("{}");
      }
      return;
    }
  }
  if (req.url === "/health" && req.method === "GET") {
    res.writeHead(200, { "content-type": "text/plain" });
    res.end("healthy");
    return;
  }
  res.writeHead(404);
  res.end("not found");
});

await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
const { port } = server.address();
const baseUrl = `http://127.0.0.1:${port}`;

try {
  // 1. Slow UTF-8 POST /v1/chat/completions round-trips cleanly
  const resp1 = await fetch(`${baseUrl}/v1/chat/completions`, {
    method: "POST",
    headers: { "content-type": "application/json", authorization: "Bearer test" },
    body: JSON.stringify({ mode: "slow", text: "中文测试🎉" }),
  });
  assert.equal(resp1.status, 200);
  assert.equal(resp1.headers.get("x-bridge-test"), "ok");
  assert.deepEqual(await resp1.json(), { ok: true, echo: "中文测试🎉" });

  // 2. Non-200 preserves status and JSON error body
  const resp2 = await fetch(`${baseUrl}/v1/chat/completions`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ mode: "error503" }),
  });
  assert.equal(resp2.status, 503);
  assert.deepEqual(await resp2.json(), { error: { message: "unavailable" } });

  // 3. AbortSignal cancels in-flight request
  await assert.rejects(
    fetch(`${baseUrl}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ mode: "hang" }),
      signal: AbortSignal.timeout(50),
    }),
    (err) => err && (err.name === "TimeoutError" || err.name === "AbortError"),
  );

  // 4. Non-/chat/completions GET passes through to original fetch
  const resp4 = await fetch(`${baseUrl}/health`);
  assert.equal(resp4.status, 200);
  assert.equal(await resp4.text(), "healthy");
} finally {
  server.closeAllConnections?.();
  server.close();
}
"""
        env = dict(os.environ, NODE_OPTIONS=f"--import {PRELOAD}")
        proc = subprocess.run(
            [NODE_BIN, "--input-type=module", "-e", script],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

    def test_inspect_bridge_ts_suite_passes_with_preload(self):
        env = dict(os.environ, NODE_OPTIONS=f"--import {PRELOAD}")
        proc = subprocess.run(
            [NODE_BIN, "--import", "tsx", "--test", "scripts/adapters/inspect-bridge.test.ts"],
            cwd=ROOT / "pi-dci",
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)


if __name__ == "__main__":
    unittest.main()
