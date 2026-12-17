#!/usr/bin/env node
// Run with playwright-core and CHROMIUM_PATH. No browser assets go into the published report.
// node tests/analysis/check_portal.cjs results/analysis/test16-20261212/reports/latest
const { chromium } = require("playwright-core");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const http = require("node:http");
const os = require("node:os");
const path = require("node:path");
const { gunzipSync } = require("node:zlib");
const { pathToFileURL } = require("node:url");

const root = path.resolve(process.argv[2]);
const read = name => JSON.parse(fs.readFileSync(path.join(root, name), "utf8"));
const html = fs.readFileSync(path.join(root, "index.html"), "utf8");
const reader = fs.readFileSync(path.join(root, "reader.html"), "utf8");
const models = read("overview.json");
const summary = read("coverage.json");
const formal = summary.samples === 32000;
const highlights = fs.readFileSync(path.join(root, "findings.jsonl"), "utf8").split("\n")
  .filter(Boolean).map(line => JSON.parse(line))
  .filter(row => row.reader_title && row.scope_level === "cohort_final" && !row.superseded_by);
const agentCount = models.filter(row => row.model_kind === "llm_agent").length;
const h = read("H.json").tables;
const tasks = h.task_diagnostic_summary.length;
const shared = h.shared_uncredited_first;
const nZero = h.task_diagnostic_summary.reduce((s, r) => s + r.all_model_zero_hit_question_count, 0);
const chartNames = fs.readdirSync(root).filter(f => f.endsWith(".svg"));
const hasToolIntents = fs.existsSync(path.join(root, "figures/tool-intents.svg"));
const fields = ["f1_at_10", "f1_at_avg_k", "oracle_k_f1", "r_precision", "precision_at_10",
  "recall_at_10", "ndcg_at_10", "valid_mean_k", "avg_gold_k", "mean_calls", "wall_seconds_mean"];

function checkBytes() {
  for (const source of [html, reader]) {
    assert.doesNotMatch(source, /<[^>]+\s(?:src|srcset|poster)=|<[^>]+\shref="(?!#|data:)|@import\s/i);
    assert.doesNotMatch(source, /\bfetch\s*\(|\.src\s*=|XMLHttpRequest|eval\(/);
    assert.equal((source.match(/<svg /g) || []).length, source === reader && hasToolIntents ? 9 : 8);
  }
  assert.doesNotMatch(reader, /<script\b/);
  const blocks = new Map([...html.matchAll(/<script id="block-([^"]+)" type="application\/octet-stream">([^<]+)<\/script>/g)]
    .map(([, name, payload]) => [name, payload]));
  const shards = [...blocks.keys()].filter(key => key.startsWith("trace-"));
  const maxTrace = Math.max(...shards.map(key => blocks.get(key).length));
  for (const name of ["report.md", "manifest.json", "coverage.json", "overview.json"]) {
    assert.deepEqual(gunzipSync(Buffer.from(blocks.get(name), "base64")), fs.readFileSync(path.join(root, name)));
  }
  const core = Buffer.byteLength(html) - [...blocks.values()].reduce((sum, value) => sum + value.length, 0);
  console.log("Standalone bytes", Buffer.byteLength(html), "reader", Buffer.byteLength(reader),
    "interface and static content", core, "trace blocks", shards.length, "largest encoded", maxTrace);
  assert(core < 1500 * 1024 && maxTrace < 5 * 1024 * 1024);
  assert.equal([...blocks.keys()].filter(k => k.startsWith("scores-")).length, tasks);
  assert.equal(chartNames.length, 8);
  if (summary.samples === 36000) {
    assert.equal(models.length, 18);
    assert.equal(agentCount, 11);
    assert.equal(tasks, 20);
    assert.equal(shared.length, 158);
    assert.equal(nZero, 34);
    assert.equal(shards.length, 100);
    assert.equal(summary.annotation_summary.accepted_calls, 58237);
  }
  if (formal) {
    assert.equal(models.length, 16);
    assert.equal(tasks, 20);
    assert.equal(shared.length, 141);
    assert.equal(nZero, 38);
    assert.equal(shards.length, 100);
  }
}

async function mount(host, source, sandbox, explicitBase) {
  const base = '<base href="https://yuque.invalid/workspace/example/">';
  await host.setContent('<!doctype html><head>' + (explicitBase ? "" : base) + '</head>' +
    '<body style="margin:0"><iframe id="report" style="display:block;width:100%;height:100vh;border:0"></iframe>');
  const srcdoc = explicitBase ? source.replace("<head>", "<head>" + base) : source;
  await host.locator("#report").evaluate((frame, args) => {
    frame.setAttribute("sandbox", args.sandbox);
    frame.srcdoc = args.srcdoc;
  }, {srcdoc, sandbox});
  const frame = host.frames().find(f => f.parentFrame() === host.mainFrame());
  await frame.waitForSelector("#overview h1");
  assert.equal(frame.url(), "about:srcdoc");
  return frame;
}

async function inspect(browser, origin, width) {
  const embedded = !origin;
  const offline = embedded || origin.protocol === "file:";
  const host = await browser.newPage({viewport: {width, height: 900}, offline, acceptDownloads: true});
  const errors = [], requests = [];
  host.setDefaultTimeout(15000);
  host.on("console", msg => { if (msg.type() === "error") errors.push(msg.text()); });
  host.on("pageerror", e => errors.push(e.message));
  host.on("response", response => { if (!response.ok()) errors.push(response.url()); });
  await host.route("**/*", async route => {
    const url = route.request().url().split("#")[0];
    if (origin && url === origin.href) {
      requests.push(url);
      return route.continue();
    }
    errors.push("Unexpected request " + url);
    await route.abort();
  });
  const page = embedded ? await mount(host, html, "allow-scripts", width === 768) : host;
  if (embedded) {
    assert.equal(await page.evaluate(() => document.baseURI), "https://yuque.invalid/workspace/example/");
  } else await page.goto(origin.href);
  const click = selector => page.locator(selector).click();
  const select = (id, key) => page.selectOption("#" + id, key);
  const text = selector => page.locator(selector).textContent();
  async function open(id) {
    await click('nav a[href="#' + id + '"]');
    await page.waitForSelector("#" + id + '[data-ready="true"]');
    assert.equal(await page.locator("main > section:visible").count(), 1);
    assert.equal(await page.locator("nav a[aria-current]").getAttribute("href"), "#" + id);
    assert.equal(await page.locator("#alert").isHidden(), true, await text("#alert"));
    await page.evaluate(() => document.fonts.ready);
    const layout = await page.evaluate(() => ({
      width: document.documentElement.scrollWidth, inner: innerWidth,
      escaped: [...document.querySelectorAll("main > section:not([hidden]) .panel, nav, footer")]
        .filter(n => n.getBoundingClientRect().right > innerWidth + 1 || n.getBoundingClientRect().left < -1)
        .map(n => n.className),
    }));
    assert(layout.width <= layout.inner, JSON.stringify({id, layout}));
    assert.deepEqual(layout.escaped, []);
    if (embedded) {
      assert.equal(page.url(), "about:srcdoc");
      assert.equal(host.url(), "about:blank");
    } else if (id !== "overview") assert.equal(new URL(page.url()).hash, "#" + id);
    assert.deepEqual(errors, []);
  }

  await open("overview");
  assert.equal(await page.evaluate(() => blocks.size), 0, "no compressed data should be parsed on the landing page");
  assert.equal(await page.locator("#kpis .kpi").count(), 4);
  assert.equal(await page.locator("#summary article").count(), 7 + highlights.length);
  const chart = page.locator("#chart svg");
  await chart.waitFor();
  const first = await chart.innerHTML();
  for (const name of chartNames) {
    await click('#chart-tabs [data-key="' + name + '"]');
    const title = await page.evaluate(n => JSON.parse(document.getElementById("portal-config").textContent).figures[n], name);
    assert.equal(await chart.getAttribute("aria-label"), title);
  }
  await click('#chart-tabs [data-key="leaderboard-fair.svg"]');
  await select("chart-language", "zh");
  await select("chart-tier", "full");
  await page.waitForFunction(() => document.querySelector("#chart-scope").textContent.includes("中文 ZH · Full"));
  assert.notEqual(await chart.innerHTML(), first);
  await click("#zoom-open");
  await click("#zoom-in");
  assert.equal(await text("#zoom-value"), "125%");
  await click("#zoom-fit");
  assert(await page.locator(".zoom-content").evaluate(n => n.scrollWidth <= n.clientWidth + 1));
  await click("#zoom-close");

  await open("leaderboard");
  const board = page.locator("#board-table tbody tr[data-model]");
  assert.equal(await board.count(), models.length);
  const values = {};
  for (const view of ["quality", "efficiency"]) {
    await click('#board-tabs [data-key="' + view + '"]');
    const actual = await board.evaluateAll(rows => rows.map(r => [r.dataset.model,
      Object.fromEntries([...r.querySelectorAll("[data-metric]")].map(cell => [
        cell.dataset.metric, {v: cell.dataset.value == null ? null : Number(cell.dataset.value), text: cell.textContent},
      ]))]));
    for (const [model, scores] of actual) values[model] = {...values[model], ...scores};
  }
  for (const model of models) {
    for (const field of fields) {
      const cell = values[model.model][field];
      assert.equal(cell.v, model[field], model.model + " " + field);
      if (model[field] == null) assert.equal(cell.text, "—");
      else {
        const ratio = fields.indexOf(field) < 7;
        const displayed = Number(cell.text.replaceAll(",", "").replace("%", ""));
        assert(Math.abs(displayed - model[field] * (ratio ? 100 : 1)) <= .005000001);
      }
    }
  }
  await select("board-kind", "reranker");
  const rerankers = models.filter(r => r.model_kind === "reranker");
  assert.equal(await board.count(), rerankers.length);
  await click('#board-tabs [data-key="quality"]');
  for (const key of ["f1_at_avg_k", "oracle_k_f1", "ndcg_at_10"]) {
    await select("board-metric", key);
    const expected = [...rerankers].sort((a, b) => b[key] - a[key]).map(r => r.model);
    assert.deepEqual(await board.evaluateAll(rows => rows.map(r => r.dataset.model)), expected);
    await click('th [data-sort="' + key + '"]');
    assert.equal(await page.locator("#board-table [aria-sort]").getAttribute("aria-sort"), "ascending");
  }
  await select("board-kind", "llm_agent");
  await select("board-language", "en");
  await select("board-task", "enterprise_en");
  await select("board-tier", "full");
  await select("board-gold", "1");
  await click('#board-tabs [data-key="selection"]');
  assert(await page.locator('[data-metric="seen"][data-value]').count() > 0);
  await click('#board-tabs [data-key="cache"]');
  assert(await page.locator('[data-metric="cache_hit_rate"][data-value]').count() > 0);
  await click("#board-reset");
  assert.equal(await board.count(), models.length);

  await open("window");
  for (const k of [1, 3, 5, 10]) {
    await select("window-cap", String(k));
    const cells = await page.locator("#caps-table tr.active td").allTextContents();
    assert.equal(cells[0], k + " 篇");
    assert.equal(await text("#window-kpis strong >> nth=0"), cells[2]);
    if (k === 10) assert.equal(cells[3], "0.00");
    if (summary.samples === 36000 && k === 3) {
      assert.equal(cells[2], "42.87%");
      assert.equal(await text("#window-kpis strong >> nth=2"), "1,300");
    }
    if (formal && k === 3) {
      assert.equal(cells[2], "42.07%");
      assert.equal(await text("#window-kpis strong >> nth=2"), "998");
    }
  }
  const deltas = await page.locator(".scale-row").evaluateAll(rows => rows.map(r => Number(r.dataset.delta)));
  assert.equal(deltas.length, 4);
  assert(Math.abs(deltas[0] + deltas[1] + deltas[2] - deltas[3]) < 1e-12);
  if (formal) assert(Math.abs(deltas[3] + .01565) < .00002);
  await select("window-model", "gpt-6-luna");
  await select("window-task", "enterprise_en");
  await select("window-gold", "1");
  await select("window-tier", "lite");
  assert.equal(await page.locator("#window-tasks tbody tr").count(), 1);

  await open("trajectories");
  await click("#trace-amended");
  await page.waitForSelector('#steps .amended[data-step="15"][aria-pressed="true"]');
  assert.match(await text("#trace-heading"), /Qwen3\.8-27B.*expertwritten\/165.*Full/);
  assert.match(await text("#step-detail"), /discover_candidates → inspect_verify/);
  assert.match(await text("#step-detail"), /d001304/);
  assert.match(await text("#step-detail"), /已独立复核已裁定本步已勘误/);
  assert.match(await text("#reliability"), /κ.*α.*三级/s);
  assert.match(await text("#steps"), /首现.*全文.*勘误/s);
  await page.locator("#steps .step").filter({hasText: "全文"}).first().click();
  assert.match(await text("#step-detail"), /Bash 完整正文.*原始轨迹.*盲标包/s);
  await click('#steps [data-step="14"]');
  assert.match(await text("#step-detail h3"), /第 14 步/);
  await click('#steps [data-step="15"]');
  assert.match(await text("#step-detail h3"), /inspect_verify/);
  await select("trace-model", "all");
  await select("trace-sort", "asc");
  const f1s = await page.evaluate(async () => {
    const index = await load("trajectories");
    return [...document.querySelector("#trace-choice").options]
      .map(o => index.find(r => r.sample_id === o.value).f1_at_10);
  });
  assert.equal(f1s.length, agentCount);
  assert.deepEqual(f1s, [...f1s].sort((a, b) => a - b));

  await open("review");
  async function verifyPreviews(expected) {
    const details = await page.evaluate(() => {
      const choices = document.getElementById("review-choice");
      const cases = [];
      for (let i = 0; i < choices.options.length; i++) {
        choices.selectedIndex = i;
        choices.dispatchEvent(new Event("change"));
        const excerpt = selector => document.querySelector("#comparison " + selector).textContent;
        cases.push([excerpt(".question .excerpt"), excerpt(".candidate .excerpt"),
          ...Array.from(document.querySelectorAll("#comparison .gold .excerpt"), element => element.textContent)]);
      }
      choices.selectedIndex = 0;
      choices.dispatchEvent(new Event("change"));
      return cases;
    });
    assert.deepEqual(details, expected.map(r =>
      [r.query_text, r.top_doc_snippet, ...r.gold_doc_snippets.map(doc => doc.text_prefix_400)]));
  }
  assert.equal(await page.locator("#review-choice option").count(), shared.length);
  await verifyPreviews(shared);
  const panes = await page.locator("#comparison .preview > section").evaluateAll(nodes =>
    nodes.map(n => ({x: n.getBoundingClientRect().x, y: n.getBoundingClientRect().y, length: n.querySelector(".excerpt").textContent.length})));
  assert.equal(panes.length, 3);
  assert(panes.every(p => p.length > 0));
  if (width > 730) {
    assert(panes.every(p => p.y === panes[0].y));
    assert(panes[0].x < panes[1].x && panes[1].x < panes[2].x);
  } else {
    assert(panes[0].y < panes[1].y && panes[1].y < panes[2].y);
  }
  await page.fill("#review-search", "no_actual_match_8675");
  assert.equal(await page.locator("#review-choice option").count(), 0);
  await click("#review-reset");
  const candidate = shared.find(r => r.clue_labels.length) || shared[0];
  await select("review-task", candidate.task);
  if (candidate.clue_labels.length) await select("review-clue", candidate.clue_labels[0]);
  await page.fill("#review-search", candidate.query_id);
  assert((await text("#comparison")).includes(candidate.query_text));
  async function exported(selector) {
    if (embedded) {
      await click(selector);
      await page.waitForSelector("#copy-panel[open]");
      const content = await page.locator("#copy-text").evaluate(el => {
        if (el.selectionStart !== 0 || el.selectionEnd !== el.value.length) throw new Error("Content not selected");
        return el.value;
      });
      await click("#copy-close");
      return content;
    }
    const [file] = await Promise.all([host.waitForEvent("download"), click(selector)]);
    return fs.readFileSync(await file.path(), "utf8");
  }
  const exportText = await exported("#export");
  assert(exportText.includes("人工判断") && exportText.includes(candidate.query_id));
  await click("#review-reset");
  await select("review-set", "zero");
  assert.equal(await page.locator("#review-choice option").count(), nZero);
  await verifyPreviews(h.question_index.filter(r => r.all_model_zero_hit_tiers.length));
  await select("review-set", "sampled");
  await page.fill("#review-search", "15935");
  assert.match(await text("#comparison"), /d004042/);
  assert.match(await text("#comparison"), /d003761/);
  assert.match(await text("#comparison"), /疑似重复文档/);
  for (const name of ["report.md", "manifest.json", "overview.json", "coverage.json"]) {
    const content = await exported('[data-file="' + name + '"]');
    assert.equal(content, fs.readFileSync(path.join(root, name), "utf8"), name);
  }
  await click("#back-top");
  assert.equal(await page.evaluate(() => scrollY), 0);
  assert(await page.locator("#review").isVisible());
  await click("#brand");
  await page.waitForSelector("#overview:visible");
  await page.locator("#summary a").first().press("Enter");
  await page.waitForSelector("#leaderboard:visible");
  await open("overview");
  await click("#window-link");
  await page.waitForSelector("#window:visible");
  if (embedded) {
    assert.equal(page.url(), "about:srcdoc");
    assert.equal(host.url(), "about:blank");
    assert.deepEqual(requests, []);
  } else {
    await page.goto(origin.href + "#trajectories");
    await page.waitForSelector("#trajectories:visible");
    await host.reload();
    await page.waitForSelector('#trajectories[data-ready="true"]');
    assert.equal(await page.locator("nav a[aria-current]").getAttribute("href"), "#trajectories");
  }
  assert.deepEqual(errors, []);
  console.log(embedded ? "sandbox srcdoc" : offline ? "file (offline)" : "HTTP (loopback)", width,
    "5 views · 8 charts · zoom · quality/cost " + (fields.length * models.length),
    "cells · sort/filter · 4 caps · 3 components · step 15 · review " + shared.length + "/" + nZero,
    "· CSV + 4 files · navigation · no overflow · errors", errors.length);
  await host.close();
}

async function inspectReading(browser, source, width, name) {
  const host = await browser.newPage({viewport: {width, height: 900}, offline: true});
  const errors = [];
  host.on("request", r => errors.push(r.url()));
  host.on("pageerror", e => errors.push(e.message));
  const frame = await mount(host, source, "", false);
  assert.equal(await frame.locator("nav:visible, button:visible, a[href]:visible").count(), 0);
  assert.equal(await frame.locator("#static-board tbody tr").count(), models.length);
  assert.equal(await frame.locator("#summary article").count(), 7 + highlights.length);
  assert.equal(await frame.locator("#static-charts details").count(), 8);
  if (hasToolIntents && source === reader) assert(await frame.locator("#tool-intents svg").isVisible());
  for (const chart of await frame.locator("#static-charts details").all()) {
    await chart.locator("summary").click();
    assert(await chart.locator("svg").isVisible());
  }
  assert(await frame.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  assert.deepEqual(errors, []);
  console.log(name, width, "script-free · main table ·", await frame.locator("svg").count(), "charts · findings · no requests or overflow");
  await host.close();
}

async function run() {
  checkBytes();
  const browser = await chromium.launch({executablePath: process.env.CHROMIUM_PATH, args: ["--no-sandbox", "--disable-gpu"]});
  const isolated = fs.mkdtempSync(path.join(os.tmpdir(), "dci-single-"));
  const standalone = path.join(isolated, "index.html");
  fs.writeFileSync(standalone, html);
  const server = http.createServer((req, res) => {
    if (req.url !== "/index.html") return res.writeHead(404).end();
    res.setHeader("Content-Type", "text/html; charset=utf-8");
    res.end(html);
  });
  try {
    for (const width of [1280, 768]) await inspect(browser, pathToFileURL(standalone), width);
    await new Promise(resolve => server.listen(0, "127.0.0.1", resolve));
    const url = new URL("http://127.0.0.1:" + server.address().port + "/index.html");
    for (const width of [1280, 768]) await inspect(browser, url, width);
    for (const width of [1280, 768, 390]) await inspect(browser, null, width);
    await inspectReading(browser, html, 768, "sandbox without scripts");
    await inspectReading(browser, reader, 390, "reader.html");
  } finally {
    server.close();
    await browser.close();
    fs.unlinkSync(standalone);
    fs.rmdirSync(isolated);
  }
}
run().catch(error => { console.error(error); process.exitCode = 1; });
