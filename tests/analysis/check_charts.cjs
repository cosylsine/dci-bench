#!/usr/bin/env node
// Usage: node tests/analysis/check_charts.cjs <report-directory>
const { chromium } = require("playwright-core");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { pathToFileURL } = require("node:url");
const { gunzipSync } = require("node:zlib");

const files = [
  "pr.svg", "leaderboard-fair.svg", "task-heatmap.svg", "returned-k.svg",
  "lite-full-forest.svg", "pareto-efficiency.svg", "intents-compare.svg", "intent-transitions.svg",
];

function inspectChart() {
  const root = document.documentElement;
  const failures = [];
  if (root.localName !== "svg" || !root.getAttribute("viewBox") || document.querySelector("parsererror")) {
    return { failures: ["Invalid SVG document"] };
  }
  if (!root.querySelector(":scope > title")?.textContent.trim()) failures.push("Missing title");
  if (root.querySelector("script, image, foreignObject, [href]") || /url\(\s*(?!#)/i.test(root.outerHTML)) {
    failures.push("External content");
  }
  const bounds = root.getBoundingClientRect();
  const text = Array.from(root.querySelectorAll("text")).map(element => ({
    label: Array.from(element.childNodes).filter(n => n.nodeType === 3).map(n => n.textContent).join(""),
    box: element.getBoundingClientRect(),
  }));
  if (!text.some(t => /[\u4e00-\u9fff]/u.test(t.label))) failures.push("No Chinese text");
  for (const [i, current] of text.entries()) {
    const a = current.box;
    if (!a.width || !a.height || a.left < bounds.left - 1 || a.right > bounds.right + 1 ||
        a.top < bounds.top - 1 || a.bottom > bounds.bottom + 1) {
      failures.push("Label out of bounds or empty: " + current.label);
    }
    for (let j = 0; j < i; j++) {
      const b = text[j].box;
      const dx = Math.min(a.right, b.right) - Math.max(a.left, b.left);
      const dy = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
      if (dx > 2 && dy > 2) failures.push("Overlap: " + current.label + " / " + text[j].label);
    }
  }
  return { elements: root.querySelectorAll("*").length, text: text.length, failures: failures.slice(0, 5) };
}

async function main() {
  const directory = path.resolve(process.argv[2]);
  const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH, args: ["--disable-gpu"] });
  const page = await browser.newPage({ viewport: { width: 1600, height: 1200 }, offline: true });
  let failures = 0, checked = 0;
  async function inspect(name, url) {
    await page.goto(url);
    await page.evaluate(() => document.fonts.ready);
    const result = await page.evaluate(inspectChart);
    console.log(name, JSON.stringify(result));
    checked++;
    if (result.failures.length) failures++;
  }
  for (const file of files) {
    await inspect(file, pathToFileURL(path.join(directory, file)).href);
  }
  const html = fs.readFileSync(path.join(directory, "index.html"), "utf8");
  const reader = fs.readFileSync(path.join(directory, "reader.html"), "utf8");
  for (const file of files) {
    const svg = fs.readFileSync(path.join(directory, file), "utf8");
    assert(html.includes(svg) && reader.includes(svg), "Missing or changed chart " + file);
  }
  const variants = [...html.matchAll(/<script id="block-charts-([^"]+)" type="application\/octet-stream">([^<]+)<\/script>/g)];
  const expected = ["all", "en", "zh"].flatMap(lang => ["all", "full", "lite"].map(tier => lang + "-" + tier));
  assert.deepEqual(["all-all", ...variants.map(match => match[1])].sort(), expected);
  for (const [, name, payload] of variants) {
    const charts = JSON.parse(gunzipSync(Buffer.from(payload, "base64")).toString("utf8"));
    assert.deepEqual(Object.keys(charts).sort(), files.slice().sort());
    for (const [file, svg] of Object.entries(charts)) {
      await inspect(name + "/" + file, "data:image/svg+xml;base64," + Buffer.from(svg).toString("base64"));
    }
  }
  console.log("The default charts in both standalone pages match all 8 SVG files byte for byte.");
  await browser.close();
  console.log("Passed", checked - failures, "/", checked);
  if (failures) process.exitCode = 1;
}

main().catch(error => { console.error(error); process.exit(1); });
