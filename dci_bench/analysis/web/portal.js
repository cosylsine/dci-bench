"use strict";

const el = id => document.getElementById(id);
const data = JSON.parse(el("portal-config").textContent);
const modelLabel = key => data.modelLabels[key] ?? key;
const embedded = window.self !== window.top || location.protocol === "about:";
const blocks = new Map();
const tierNames = {all: "全部档位", lite: "Lite · 200 篇", full: "Full · 1,000 篇"};
const languages = {all: "全部", en: "英文 EN", zh: "中文 ZH"};
const buckets = {all: "全部篇数", "1": "1 篇", "2-3": "2–3 篇", "4-5": "4–5 篇", "6+": "6 篇以上", "4+": "至少 4 篇"};
const taskNames = Object.fromEntries(data.tasks.map(t => [t.id, t.label]));
const fmt = (v, digits = 2) => v == null ? "—" : v.toLocaleString("zh-CN", {minimumFractionDigits: digits, maximumFractionDigits: digits});
const count = v => fmt(v, 0);
const pct = (v, digits = 2) => v == null ? "—" : fmt(v * 100, digits) + "%";
const pp = v => v == null ? "—" : (v > 0 ? "+" : "") + fmt(100 * v);
const sum = (rows, key) => rows.reduce((s, row) => s + (row[key] ?? 0), 0);
const value = id => el(id).value;

function node(tag, text, className) {
  const item = document.createElement(tag);
  if (text != null) item.textContent = text;
  if (className) item.className = className;
  return item;
}

function options(id, entries, selected) {
  const select = el(id);
  select.replaceChildren(...Object.entries(entries).map(([key, label]) => new Option(label, key)));
  if (selected != null && Object.hasOwn(entries, selected)) select.value = selected;
}

function segments(id, labels, selected, onChange) {
  const buttons = Object.entries(labels).map(([key, label]) => {
    const button = node("button", label);
    button.dataset.key = key;
    button.setAttribute("aria-pressed", String(key === selected));
    button.onclick = () => {
      for (const item of buttons) item.setAttribute("aria-pressed", String(item === button));
      onChange(key);
    };
    return button;
  });
  el(id).replaceChildren(...buttons);
}

function showKpis(id, items) {
  el(id).replaceChildren(...items.map(([name, number, note]) => {
    const card = node("div", null, "kpi");
    card.append(node("span", name), node("strong", number), node("small", note));
    return card;
  }));
}

function table(target, labels, rows) {
  const header = node("thead");
  const titles = header.insertRow();
  for (const text of labels) titles.append(node("th", text));
  const body = node("tbody");
  for (const values of rows) {
    const row = body.insertRow();
    for (const text of values) row.append(node("td", text));
  }
  target.replaceChildren(header, body);
  return body;
}

function selectTask(id, language, all = true) {
  const tasks = data.tasks.filter(t => language === "all" || language === t.language);
  const choices = all ? {all: "全部任务"} : {};
  for (const task of tasks) choices[task.id] = task.label;
  options(id, choices, value(id));
}

// Decode only the selected task, chart set or question. No fetch, external scripts or eval.
async function unpack(key) {
  const raw = atob(el("block-" + key).textContent);
  const bytes = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
  return new Response(stream).text();
}

function load(key) {
  if (!blocks.has(key)) blocks.set(key, unpack(key).then(JSON.parse));
  return blocks.get(key);
}

function showError(error) {
  el("alert").hidden = false;
  el("alert").textContent = error.message;
  el("loading").hidden = true;
}

function updateProgress() {
  const height = document.documentElement.scrollHeight - innerHeight;
  const fraction = height > 0 ? Math.min(1, Math.max(0, scrollY / height)) : 0;
  el("progress").style.transform = "scaleX(" + fraction + ")";
  document.querySelector("header").classList.toggle("scrolled", scrollY > 4);
}
window.addEventListener("scroll", updateProgress, {passive: true});
window.addEventListener("resize", updateProgress);

const chartTitles = {
  "leaderboard-fair.svg": "截短前后", "pr.svg": "查准与召回", "task-heatmap.svg": "任务热力图",
  "returned-k.svg": "返回篇数", "lite-full-forest.svg": "规模变化", "pareto-efficiency.svg": "得分与开销",
  "intents-compare.svg": "工具用途", "intent-transitions.svg": "下一步",
};
let figure = "leaderboard-fair.svg";
let zoom = 100;

async function drawChart() {
  const lang = value("chart-language");
  const tier = value("chart-tier");
  const key = lang + "-" + tier;
  const source = document.querySelector(`[data-figure="${figure}"]`);
  el("chart-guide").textContent = source.querySelector(".chart-guide").textContent;
  if (!data.slices.includes(key)) {
    el("chart").replaceChildren();
    el("chart-scope").textContent = "该范围没有观测。";
    el("zoom-open").disabled = true;
    return;
  }
  const chart = el("chart");
  if (key === "all-all") {
    const svg = source.querySelector("svg");
    chart.replaceChildren(svg.cloneNode(true));
  } else {
    const charts = await load("charts-" + key);
    if (key !== value("chart-language") + "-" + value("chart-tier")) return;
    // Only markup from the repository's SVG renderer enters the chart canvas.
    chart.innerHTML = charts[figure];
  }
  chart.scrollLeft = 0;
  const label = figure === "lite-full-forest.svg" ? "两档配对" : tierNames[tier];
  el("chart-scope").textContent = languages[lang] + " · " + label;
  el("zoom-open").disabled = !el("chart").firstElementChild;
  updateProgress();
}

function setZoom(amount) {
  zoom = Math.max(10, Math.min(350, amount));
  const intrinsic = el("zoom-figure").firstElementChild.viewBox.baseVal.width;
  el("zoom-figure").style.width = intrinsic * zoom / 100 + "px";
  el("zoom-value").textContent = zoom + "%";
  el("zoom-in").disabled = zoom === 350;
  el("zoom-out").disabled = zoom === 10;
}

function overview() {
  for (const item of el("summary").querySelectorAll("article")) {
    const heading = item.querySelector("h3");
    const link = node("a", heading.textContent + " →");
    link.href = "#" + item.dataset.view;
    heading.replaceChildren(link);
  }
  options("chart-tier", tierNames);
  options("chart-language", languages);
  el("chart-controls").onchange = () => drawChart().catch(showError);
  segments("chart-tabs", chartTitles, figure, key => {
    figure = key;
    drawChart().catch(showError);
  });
  el("zoom-open").onclick = () => {
    el("zoom-figure").replaceChildren(el("chart").firstElementChild.cloneNode(true));
    openDialog("zoom");
    setZoom(100);
    el("zoom-figure").parentElement.scrollTo(0, 0);
  };
  el("zoom-fit").onclick = () => {
    const canvas = el("zoom-figure");
    setZoom(Math.floor(100 * canvas.parentElement.clientWidth / canvas.firstElementChild.viewBox.baseVal.width));
  };
  el("zoom-out").onclick = () => setZoom(zoom - 25);
  el("zoom-in").onclick = () => setZoom(zoom + 25);
  el("zoom-close").onclick = () => closeDialog("zoom");
  return drawChart();
}

// Task shards share a column dictionary. Expand them only for the two quantitative views.
let executions;
async function loadScores() {
  if (executions) return;
  const scores = await Promise.all(data.tasks.map(t => load(t.shard)));
  executions = [];
  for (const [index, task] of data.tasks.entries()) {
    blocks.delete(task.shard);
    for (const values of scores[index]) {
      const row = {task: task.id, language: task.language};
      data.columns.forEach((key, i) => { row[key] = values[i]; });
      row.model = data.models[row.model].model;
      if (row.pair) data.pairColumns.forEach((key, i) => { row[key] = row.pair[i]; });
      row.one = row.valid ? Number(row.valid_k === 1) : null;
      row.ten = row.valid ? Number(row.valid_k === 10) : null;
      executions.push(row);
    }
  }
}

function inBucket(k, bucket) {
  return bucket === "all" || (bucket === "1" && k === 1) || (bucket === "2-3" && k >= 2 && k <= 3)
    || (bucket === "4-5" && k >= 4 && k <= 5) || (bucket === "6+" && k >= 6) || (bucket === "4+" && k >= 4);
}

function groupBy(rows, field) {
  const grouped = new Map();
  for (const row of rows) {
    if (!grouped.has(row[field])) grouped.set(row[field], []);
    grouped.get(row[field]).push(row);
  }
  return grouped;
}

function macro(rows, fields) {
  const result = {};
  const groups = groupBy(rows, "task");
  for (const key of fields) {
    let total = 0, tasks = 0;
    for (const group of groups.values()) {
      let value = 0, n = 0;
      for (const row of group) {
        if (row[key] != null) { value += row[key]; n++; }
      }
      if (n) { total += value / n; tasks++; }
    }
    result[key] = tasks ? total / tasks : null;
  }
  return result;
}

const boardViews = {
  quality: ["检索质量", ["validity", "f1_at_10", "f1_at_avg_k", "oracle_k_f1", "r_precision", "precision_at_10",
    "recall_at_10", "ndcg_at_10", "valid_mean_k", "avg_gold_k"]],
  selection: ["返回与漏选", ["f1_at_10", "valid_mean_k", "one", "ten", "seen", "unseen", "recall_at_10"]],
  efficiency: ["效率与工具", ["f1_at_10", "mean_calls", "read_share", "wall_seconds_mean", "request_input_tokens_mean",
    "request_output_tokens_mean", "trajectory_tokens_mean"]],
  cache: ["Cache 用量", ["f1_at_10", "cache_read_tokens_mean", "cache_write_tokens_mean",
    "non_cached_input_tokens_mean", "cache_hit_rate", "cache_paired_count"]],
};
const boardLabels = {
  ...data.metrics, f1_at_10: "综合分 F1@10", precision_at_10: "查准率", recall_at_10: "召回率",
  ndcg_at_10: "排序分 nDCG@10", valid_mean_k: "平均提交篇数", avg_gold_k: "平均参考篇数", wall_seconds_mean: "耗时（秒）",
  validity: "有效率", one: "只交 1 篇", ten: "交满 10 篇", seen: "出现过但漏选", unseen: "未出现且漏选",
  read_share: "read 占比", request_input_tokens_mean: "累计输入", request_output_tokens_mean: "累计输出",
  trajectory_tokens_mean: "轨迹 token", cache_read_tokens_mean: "读取 token", cache_write_tokens_mean: "写入 token",
  non_cached_input_tokens_mean: "未缓存输入", cache_hit_rate: "命中率", cache_paired_count: "可比执行",
};
const boardNotes = {
  quality: "分组默认按 F1@10 降序。高亮标出当前可见模型的各项最高质量分。平均提交篇数只统计有效清单。",
  selection: "仅统计有效清单的篇数与漏选。漏选按每次回答平均，按轨迹是否出现相应编号区分。输出截断可能使“未出现”偏高。",
  efficiency: "read 占比按全部可见调用计算。累计输入、输出为单次执行各轮请求合计的任务等权均值，轨迹 token 单列。",
  cache: "读写和未缓存输入为有记录时的单次执行均值。缺失或不可比的数据留空，缓存命中率按总量计算。",
};
const ratios = new Set(["f1_at_10", "f1_at_avg_k", "oracle_k_f1", "r_precision", "precision_at_10",
  "recall_at_10", "ndcg_at_10", "one", "ten", "validity", "read_share", "cache_hit_rate"]);
let boardView = "quality", sortKey = "f1_at_10", descending = true;

function modelRow(model, rows, full) {
  const means = macro(rows, ["valid", "valid_k", "gold_k", "one", "ten", "seen", "unseen",
    "f1_at_10", "f1_at_avg_k", "oracle_k_f1", "r_precision", "precision_at_10", "recall_at_10", "ndcg_at_10",
    "call_count", "wall_seconds", "request_input_tokens", "request_output_tokens", "trajectory_tokens",
    "cache_read_tokens", "cache_write_tokens", "non_cached_input_tokens"]);
  const paired = rows.filter(r => r.cache_paired_input_tokens != null);
  const input = sum(paired, "cache_paired_input_tokens");
  const calls = sum(rows, "call_count");
  const summary = {
    ...means, model: model.model, model_kind: model.model_kind, executions: rows.length, valid: sum(rows, "valid"),
    validity: means.valid, avg_gold_k: means.gold_k, valid_mean_k: means.valid_k, mean_calls: means.call_count,
    read_share: calls ? rows.reduce((s, r) => s + (r.call_count || 0) * (r.read_share || 0), 0) / calls : null,
    cache_paired_count: paired.length,
    cache_hit_rate: input && !paired.some(r => r.cache_pair_incompatible) ? sum(paired, "cache_read_tokens") / input : null,
  };
  for (const field of ["wall_seconds", "request_input_tokens", "request_output_tokens", "trajectory_tokens",
                       "cache_read_tokens", "cache_write_tokens", "non_cached_input_tokens"]) {
    summary[field + "_mean"] = means[field];
  }
  return full ? {...summary, ...model, display: data.formatted[data.models.indexOf(model)]} : summary;
}

function drawBoard() {
  const task = value("board-task"), tier = value("board-tier"), lang = value("board-language");
  const gold = value("board-gold"), kind = value("board-kind");
  const full = [task, tier, lang, gold].every(v => v === "all");
  const scope = executions.filter(r => (task === "all" || r.task === task) && (tier === "all" || r.tier === tier)
    && (lang === "all" || r.language === lang) && inBucket(r.gold_k, gold));
  const byModel = groupBy(scope, "model");
  const rows = data.models.filter(m => byModel.has(m.model) && (kind === "all" || kind === m.model_kind))
    .map(m => modelRow(m, byModel.get(m.model), full));
  const columns = boardViews[boardView][1];
  const grouped = value("board-group") === "group";
  const order = Object.keys(data.groups);
  rows.sort((a, b) => {
    if (grouped && a.model_kind !== b.model_kind) return order.indexOf(a.model_kind) - order.indexOf(b.model_kind);
    const x = a[sortKey], y = b[sortKey];
    if (x == null || y == null) return (x == null) - (y == null);
    const diff = typeof x === "string" ? x.localeCompare(y) : x - y;
    return diff * (descending ? -1 : 1);
  });
  el("board-count").textContent = `${rows.length} 个模型 · ${count(sum(rows, "executions"))} 次执行`;
  el("board-note").textContent = rows.length ? boardNotes[boardView] : "当前筛选没有可用执行。";
  const head = node("thead"), titles = head.insertRow(), body = node("tbody");
  for (const key of ["model", ...columns]) {
    const th = node("th");
    th.scope = "col";
    const arrow = sortKey === key ? (descending ? " ↓" : " ↑") : "";
    const button = node("button", (key === "model" ? "模型" : boardLabels[key]) + arrow);
    button.dataset.sort = key;
    if (sortKey === key) th.setAttribute("aria-sort", descending ? "descending" : "ascending");
    button.onclick = () => {
      descending = sortKey === key ? !descending : key !== "model";
      sortKey = key;
      el("board-metric").value = key;
      drawBoard();
    };
    th.append(button);
    titles.append(th);
  }
  let lastGroup;
  for (const row of rows) {
    if (grouped && lastGroup !== row.model_kind) {
      lastGroup = row.model_kind;
      const group = body.insertRow();
      group.className = "group";
      const title = node("th", data.groups[lastGroup]);
      title.colSpan = columns.length + 1;
      group.append(title);
    }
    const line = body.insertRow();
    line.dataset.model = row.model;
    line.dataset.kind = row.model_kind;
    line.append(node("td", modelLabel(row.model)));
    for (const key of columns) {
      const v = row[key];
      const text = row.display?.[key] ?? (ratios.has(key) ? pct(v) : fmt(v, key === "cache_paired_count" ? 0 : 2));
      const cell = node("td", text);
      cell.dataset.metric = key;
      if (v != null) cell.dataset.value = v;
      if (key === "validity") cell.title = count(row.valid) + " / " + count(row.executions);
      if (ratios.has(key) && key in data.metrics && v != null && rows.every(item => item[key] == null || item[key] <= v)) {
        cell.className = "best";
      }
      line.append(cell);
    }
  }
  el("board-table").replaceChildren(head, body);
}

function chooseBoardView(key) {
  boardView = key;
  const choices = {model: "模型名称"};
  for (const field of boardViews[key][1]) choices[field] = boardLabels[field];
  if (!(sortKey in choices)) { sortKey = "f1_at_10"; descending = true; }
  options("board-metric", choices, sortKey);
  drawBoard();
}

function resetBoard() {
  options("board-kind", {all: "全部模型", ...data.groups});
  options("board-language", languages);
  options("board-tier", tierNames);
  options("board-gold", buckets, "all");
  selectTask("board-task", "all");
  el("board-task").value = "all";
  el("board-group").value = "group";
  sortKey = "f1_at_10";
  descending = true;
  const tabs = Object.fromEntries(Object.entries(boardViews).map(([k, v]) => [k, v[0]]));
  segments("board-tabs", tabs, "quality", chooseBoardView);
  chooseBoardView("quality");
}

async function leaderboard() {
  await loadScores();
  el("board-reset").onclick = resetBoard;
  el("board-controls").onchange = event => {
    if (event.target.id === "board-language") selectTask("board-task", value("board-language"));
    if (event.target.id === "board-metric") {
      sortKey = value("board-metric");
      descending = sortKey !== "model";
    }
    drawBoard();
  };
  resetBoard();
}

function simulate(rows, cap) {
  const scores = [];
  let lost = 0, allLost = 0, better = 0, worse = 0;
  for (const r of rows) {
    const k = Math.min(r.valid_k || 0, cap), hits = r["hits_at_" + cap];
    const f1 = hits ? 2 * hits / (k + r.gold_k) : 0;
    const delta = Math.abs(f1 - r.f1_at_10) < 1e-12 ? 0 : f1 - r.f1_at_10;
    scores.push({task: r.task, f1, k: r.valid ? k : null, precision: k ? hits / k : 0,
      recall: r.gold_k ? hits / r.gold_k : 0, delta});
    lost += r.hits_at_10 - hits;
    if (r.hits_at_10 && !hits) allLost++;
    if (delta > 0) better++;
    if (delta < 0) worse++;
  }
  return {...macro(scores, ["f1", "k", "precision", "recall", "delta"]), lost, allLost, better, worse,
    unchanged: rows.length - better - worse};
}

function drawDecomposition(pairs) {
  el("scale-count").textContent = count(pairs.length) + " 对原始回答 · 单位为百分点";
  const bars = el("scale-bars"), notes = el("scale-text");
  bars.replaceChildren();
  notes.replaceChildren();
  if (!pairs.length) {
    bars.textContent = "当前范围没有可比的两档配对。";
    return;
  }
  const keys = data.pairColumns.slice(0, 3);
  const values = Object.values(macro(pairs, keys));
  const combined = values.reduce((a, b) => a + b);
  const limit = Math.max(.001, ...values.map(Math.abs), Math.abs(combined));
  ["命中数变化", "同命中下长度变化", "有效性变化", "总分差"].forEach((label, index) => {
    const v = index === 3 ? combined : values[index];
    const line = node("div", null, "scale-row " + (v < 0 ? "negative" : "positive"));
    const bar = node("div", null, "bar"), mark = node("i");
    mark.style.width = (50 * Math.abs(v) / limit) + "%";
    mark.style.left = (50 + Math.min(0, 50 * v / limit)) + "%";
    bar.append(mark);
    line.dataset.delta = v;
    line.append(node("span", label), bar, node("b", pp(v)));
    bars.append(line);
  });
  const lost = pairs.filter(r => r.lost_all);
  const extra = lost.filter(r => r.selected_new_candidate === true).length;
  const old = lost.filter(r => r.selected_new_candidate === false).length;
  notes.append(node("h3", "两档均有效的回答"),
    node("p", `扩大候选池后，${count(lost.length)} 对失去全部命中，${count(sum(pairs, "gained_from_zero"))} 对从零变为有命中。`),
    node("p", `失去全部命中的回答中，${count(extra)} 次提交了新增候选，${count(old)} 次只提交原有候选。`));
}

function drawWindow() {
  const task = value("window-task"), tier = value("window-tier"), model = value("window-model");
  const cap = Number(value("window-cap")), gold = value("window-gold");
  const agents = new Set(data.models.filter(r => r.model_kind === "llm_agent").map(r => r.model));
  const scope = executions.filter(r => (task === "all" || r.task === task) && inBucket(r.gold_k, gold)
    && (model === "all" || (model === "agents" ? agents.has(r.model) : r.model === model)));
  const rows = scope.filter(r => tier === "all" || r.tier === tier);
  el("window-count").textContent = `${count(rows.length)} 次执行 · 上限 ${cap} 篇`;
  const limits = [1, 3, 5, 10];
  const values = limits.map(k => simulate(rows, k));
  const active = values[limits.indexOf(cap)];
  showKpis("window-kpis", [
    ["截短后 F1", pct(active.f1), "分差 " + pp(active.delta) + " 个百分点"],
    ["召回率", pct(active.recall), "原清单 " + pct(values[3].recall)],
    ["失去全部命中", count(active.allLost), "回答数"],
    ["丢失命中", count(active.lost), "相关文档篇次"],
  ]);
  const body = table(el("caps-table"), ["保留上限", "平均保留篇数", "F1", "F1 分差（百分点）", "查准率", "召回率", "改善", "变差", "不变"],
    values.map((r, i) => [limits[i] + " 篇", fmt(r.k), pct(r.f1), pp(r.delta), pct(r.precision), pct(r.recall),
      count(r.better), count(r.worse), count(r.unchanged)]));
  body.rows[limits.indexOf(cap)].className = "active";
  drawDecomposition(scope.filter(r => r.pair));
  const tasks = [];
  for (const [key, group] of groupBy(rows, "task")) {
    const s = simulate(group, cap);
    tasks.push([taskNames[key], count(group.length), pct(s.f1), pp(s.delta), pct(s.recall),
      count(s.lost), count(s.allLost), count(s.better), count(s.worse)]);
  }
  table(el("window-tasks"), ["任务", "执行", "F1", "F1 分差（百分点）", "召回率", "丢失篇次", "全部丢失", "改善", "变差"], tasks);
}

async function windowView() {
  await loadScores();
  function reset() {
    const models = Object.fromEntries(data.models.map(m => [m.model, modelLabel(m.model)]));
    const agents = data.models.some(m => m.model_kind === "llm_agent") ? {agents: "全部 Agent"} : {};
    options("window-model", {...agents, all: "全部模型", ...models});
    selectTask("window-task", "all");
    el("window-task").value = "all";
    options("window-tier", tierNames);
    options("window-gold", buckets, "all");
    options("window-cap", {1: "前 1 篇", 3: "前 3 篇", 5: "前 5 篇", 10: "原样保留"}, "3");
    drawWindow();
  }
  el("window-controls").onchange = drawWindow;
  el("window-reset").onclick = reset;
  reset();
}

function tag(label, kind = "") {
  return node("span", label, "tag " + kind);
}

function stepBadges(item, call) {
  const list = node("div", null, "tags");
  list.append(tag(item.reviewed ? "已独立复核" : "未独立复核"), tag(item.adjudicated ? "已裁定" : "未裁定"));
  if (call?.amended) list.append(tag("本步已勘误", "amended"));
  if (call && !call.amended) list.append(tag("本步无勘误"));
  if (!call && item.amended) list.append(tag("含勘误", "amended"));
  return list;
}

function drawStep(item, call, button) {
  for (const step of el("steps").children) step.setAttribute("aria-pressed", String(step === button));
  const pane = el("step-detail");
  const intent = data.intents[call.intent]?.[0] || "未标注";
  pane.replaceChildren(node("h3", `第 ${call.step} 步 · ${call.tool} · ${intent}（${call.intent || "—"}）`),
    stepBadges(item, call));
  const amend = data.amendments[item.sample_id + "/" + call.call_id];
  if (call.amended && amend) {
    pane.append(node("p", `${amend.old} → ${call.intent}　${amend.reason}　复核人 ${amend.reviewer}`, "amendment"));
  }
  for (const [key, label] of [["first_gold", "首次出现 Gold"], ["read", "Read 凭据"], ["bash_full", "Bash 完整正文"],
                             ["bash_snippet", "Bash 正文片段"]]) {
    if (call[key].length) pane.append(node("p", label + "　" + call[key].join("、"), "small"));
  }
  if (call.bash_full.length || call.bash_snippet.length) {
    pane.append(node("p", "Bash 正文依据原始轨迹的可见输出判定。下方仅展示盲标包中的内容。", "small"));
  }
  const command = typeof call.args === "string" ? call.args : JSON.stringify(call.args, null, 2);
  const excerpt = call.excerpt_truncated ? "盲标包输出节选 · 最多 1,000 字符" : "盲标包工具输出";
  pane.append(node("p", "命令与参数"), node("pre", command || "无参数"),
    node("p", excerpt + (call.output_truncated ? " · 行为缓存另有截断" : "")), node("pre", call.output || "未记录可见输出"),
    node("p", "调用编号　" + call.call_id, "small mono"));
}

function showBehavior(behaviors) {
  const panel = el("behavior");
  panel.replaceChildren(node("h3", "可复算的行为"));
  for (const [name, field, format] of [
    ["核对占比", "inspect_share", pct], ["read 占比", "read_tool_share", pct],
    ["核对占多数", "inspect_majority"], ["read 占多数", "read_tool_majority"],
    ["核对后回搜", "iterative_check_then_find_count", count], ["Bash 核对", "bash_inspect_count", count],
    ["出错后恢复", "error_then_recovery"], ["显式比较", "compare_rank_used"], ["脚本计算", "scripted_compute_used"],
  ]) {
    const line = node("p", name), v = behaviors[field];
    const text = v == null ? "—" : format ? format(v) : (v ? "是" : "否");
    line.append(node("b", text));
    panel.append(line);
  }
}

function showReliability() {
  const panel = el("reliability");
  const scores = node("table");
  const scope = data.reliability.filter(r => r.selection === "random" && r.denominator);
  table(scores, ["工具", "一致率", "κ", "α"], scope.map(r => [
    r.tool === "all" ? "全部" : r.tool, pct(r.raw_agreement, 1), fmt(r.cohen_kappa, 3), fmt(r.krippendorff_alpha, 3),
  ]));
  panel.replaceChildren(node("h3", "随机复核信度"), scores);
  panel.append(node("p", "κ 为 Cohen's κ，α 为名义 Krippendorff's α。三级策略仅供探索。", "footnote"));
  for (const [key, label] of Object.entries(data.tiers)) {
    const details = node("details");
    const rows = data.strategies.filter(r => r.reliability_tier === key);
    details.append(node("summary", `${label}（${rows.length}）`));
    for (const r of rows) details.append(node("p", `${r.strategy_tag}　Jaccard ${pct(r.jaccard, 1)} · κ ${fmt(r.cohen_kappa, 3)}`));
    panel.append(details);
  }
}

function pagination(prefix, draw) {
  const select = el(prefix + "-choice");
  el(prefix + "-prev").disabled = select.selectedIndex <= 0;
  el(prefix + "-next").disabled = select.selectedIndex >= select.options.length - 1;
  for (const [name, offset] of [["prev", -1], ["next", 1]]) {
    el(prefix + "-" + name).onclick = () => {
      select.selectedIndex += offset;
      draw();
    };
  }
  select.onchange = draw;
}

let selectedTraces = [];
async function drawTrace() {
  pagination("trace", () => drawTrace().catch(showError));
  const item = selectedTraces[el("trace-choice").selectedIndex];
  for (const id of ["trace-heading", "trace-legend", "steps", "step-detail", "behavior"]) el(id).replaceChildren();
  const heading = el("trace-heading");
  if (!item) {
    heading.textContent = "当前范围没有已标注轨迹。";
    return;
  }
  heading.append(node("h2", item.query_text), node("p", `${modelLabel(item.model)} · ${taskNames[item.task]} · ${item.query_id} · ${tierNames[item.tier]} · F1 ${pct(item.f1_at_10)}`),
    stepBadges(item));
  const {lines, details} = await load(item.shard);
  if (value("trace-choice") !== item.sample_id) return;
  const detail = details[item.sample_id];
  for (const call of detail.calls) {
    if (Array.isArray(call.output)) call.output = call.output.map(i => lines[i]).join("\n");
  }
  heading.append(node("p", "Gold　" + detail.gold.join("、"), "small"),
    node("p", "最终提交　" + (item.valid ? detail.ranked.join(" → ") : "无效回答"), "small"));
  showBehavior(detail.behaviors);
  const legend = el("trace-legend");
  for (const intent of new Set(detail.calls.map(c => c.intent))) {
    const [label, color] = data.intents[intent] || ["未标注", "#8a929b"];
    const key = node("span"), swatch = node("i");
    swatch.style.background = color;
    key.append(swatch, label);
    legend.append(key);
  }
  const steps = el("steps");
  let start;
  for (const call of detail.calls) {
    const [label, color] = data.intents[call.intent] || ["未标注", "#8a929b"];
    const button = node("button", String(call.step), "step");
    button.dataset.step = call.step;
    button.dataset.intent = call.intent;
    button.style.backgroundColor = color;
    if (!["inspect_verify", "discover_candidates", "narrow_candidates", "recover_control"].includes(call.intent)) {
      button.style.color = "#10231e";
    }
    const marks = [];
    if (call.first_gold.length) marks.push("首现");
    if (call.read.length) marks.push("读");
    if (call.bash_full.length) marks.push("全文");
    if (call.bash_snippet.length) marks.push("片段");
    if (call.amended) { marks.push("勘误"); button.classList.add("amended"); }
    if (marks.length) button.append(node("small", marks.join("·")));
    button.title = `第 ${call.step} 步 · ${label} · ${call.tool} ${marks.join("、")}`;
    button.setAttribute("aria-label", button.title);
    button.onclick = () => drawStep(item, call, button);
    steps.append(button);
    if (!start || call.amended) start = button;
  }
  if (start) start.click();
  else el("step-detail").textContent = "本条轨迹没有可展示的工具步骤。";
  updateProgress();
}

async function trajectories() {
  const index = await load("trajectories");
  const amended = index.filter(r => r.amended);
  const tasks = new Set(index.map(r => r.task));
  const models = [...new Set(index.map(r => r.model))].sort();
  el("trace-count").textContent = `${count(index.length)} 条轨迹　·　${count(sum(index, "steps"))} 次调用`;
  options("trace-task", {all: "全部任务", ...Object.fromEntries([...tasks].map(t => [t, taskNames[t]]))});
  options("trace-model", {all: "全部模型", ...Object.fromEntries(models.map(m => [m, modelLabel(m)]))});
  options("trace-tier", tierNames);
  showReliability();
  const questionKey = r => r.task + "/" + r.query_id;
  function questions(current) {
    const task = value("trace-task"), entries = {all: "全部题目"};
    for (const item of index) {
      if (task === "all" || task === item.task) entries[questionKey(item)] = item.query_id + " · " + item.query_text;
    }
    options("trace-question", entries, current || "all");
  }
  function filterTrace(selected) {
    const task = value("trace-task"), model = value("trace-model"), question = value("trace-question"), tier = value("trace-tier");
    selectedTraces = index.filter(r => (task === "all" || r.task === task) && (question === "all" || questionKey(r) === question)
      && (model === "all" || r.model === model) && (tier === "all" || r.tier === tier));
    const order = value("trace-sort") === "desc" ? -1 : 1;
    selectedTraces.sort((a, b) => order * (a.f1_at_10 - b.f1_at_10));
    const choices = selectedTraces.map((r, i) => [r.sample_id,
      `${i + 1}/${selectedTraces.length}　${modelLabel(r.model)} · ${r.query_id} · ${tierNames[r.tier]} · F1 ${pct(r.f1_at_10)}${r.amended ? " · 已勘误" : ""}`]);
    options("trace-choice", Object.fromEntries(choices), selected);
    return drawTrace();
  }
  el("trace-controls").onchange = event => {
    if (event.target.id === "trace-task") questions();
    filterTrace().catch(showError);
  };
  el("trace-amended").disabled = !amended.length;
  el("trace-amended").onclick = () => {
    const i = amended.findIndex(r => r.sample_id === value("trace-choice"));
    const target = amended[(i + 1) % amended.length];
    el("trace-task").value = target.task;
    el("trace-model").value = target.model;
    el("trace-tier").value = target.tier;
    questions(questionKey(target));
    filterTrace(target.sample_id).catch(showError);
  };
  questions();
  await filterTrace();
}

const clueLabels = {
  likely_duplicate_doc: "疑似重复文档",
  likely_ambiguous_or_underspecified_query: "疑似残缺问句",
  likely_qrels_gap: "疑似漏标",
};
let reviewRows = [], reviewData;

function previewDocument(doc) {
  const card = node("div", null, "document");
  if (!doc) {
    card.textContent = "没有可展示的文档摘要。";
    return card;
  }
  const overlap = doc.ngram_overlap == null ? "" : " · 重合度 " + pct(doc.ngram_overlap);
  card.append(node("p", doc.doc_id + overlap, "small mono"));
  if (doc.title && !doc.text_prefix_400.trimStart().replace(/^#+\s*/, "").startsWith(doc.title)) {
    card.append(node("h4", doc.title));
  }
  card.append(node("p", doc.text_prefix_400, "excerpt"));
  return card;
}

function compareDocuments() {
  pagination("review", compareDocuments);
  const r = reviewRows[el("review-choice").selectedIndex];
  const output = el("comparison");
  output.replaceChildren();
  if (!r) {
    output.append(node("p", "没有匹配题目。可切换复查范围或重置筛选。"));
    return;
  }
  const header = node("div", null, "choice-meta");
  const tags = node("div", null, "tags");
  if (r.both_tiers_majority) tags.append(tag("两档分别过半"));
  if (r.all_valid_agree) tags.append(tag("有效回答一致"));
  for (const key of r.clue_labels) tags.append(tag(clueLabels[key], "warn"));
  for (const tier of r.all_model_zero_hit_tiers) tags.append(tag(tierNames[tier] + " 全员零命中", "warn"));
  header.append(node("b", taskNames[r.task] + "　" + r.query_id), tags);
  const panels = node("div", null, "preview");
  const question = node("section", null, "panel question");
  question.append(node("h3", "问题全文"), node("p", r.query_text, "excerpt"),
    node("p", `首选票数　${r.first_doc_vote_count} / ${r.valid_answer_count} 份有效回答，覆盖 ${r.models_agreeing} 个模型。`, "small"));
  if (!r.first_doc_is_relevant && r.first_doc) {
    question.append(node("p", `其中 ${r.first_then_later_hit} 次后来命中，${r.no_hit_with_first} 次最终未命中。`, "small"));
  }
  for (const hit of reviewData.zeros.filter(v => v.task === r.task && v.query_id === r.query_id)) {
    question.append(node("p", `${tierNames[hit.tier]}　${hit.valid_model_count}/${hit.expected_model_count} 个模型有效，${hit.evidence_body_model_count} 个模型可见相关全文，${hit.evidence_snippet_model_count} 个仅见片段，${hit.evidence_id_only_model_count} 个仅见编号，${hit.evidence_no_id_model_count} 个未见编号，${hit.evidence_unknown_model_count} 个未知。`, "small"));
  }
  const candidate = node("section", null, "panel candidate");
  const label = !r.first_doc ? "首选文档" : r.first_doc_is_relevant ? "最高票首选 · 已计分" : "最高票首选 · 未计分";
  candidate.append(node("h3", label), previewDocument(r.top_doc_summary),
    node("p", "与计分文档最高重合度　" + pct(r.max_ngram_overlap_with_gold), "footnote"));
  const gold = node("section", null, "panel gold");
  gold.append(node("h3", `计分 Gold 文档 · ${r.gold_count} 篇`));
  for (const doc of r.gold_doc_snippets) gold.append(previewDocument(doc));
  if (!r.gold_doc_snippets.length) gold.append(previewDocument(null));
  panels.append(question, candidate, gold);
  output.append(header, panels);
  updateProgress();
}

function downloadReview() {
  const rows = [["任务", "题号", "问题全文", "首选文档", "首选票数", "有效回答", "首选计分", "两档过半", "未命中档位",
    "线索", "最高重合度", "首选文档摘要", "计分文档编号", "计分文档摘要", "人工判断", "复核说明"]];
  for (const r of reviewRows) {
    rows.push([r.task, r.query_id, r.query_text, r.first_doc, r.first_doc_vote_count, r.valid_answer_count,
      r.first_doc_is_relevant, r.both_tiers_majority, r.all_model_zero_hit_tiers.join("、"),
      r.clue_labels.map(k => clueLabels[k]).join("、"), r.max_ngram_overlap_with_gold, r.top_doc_snippet,
      r.gold_doc_ids.join("、"), r.gold_doc_snippets.map(d => d.doc_id + " " + d.text_prefix_400).join("\n"), "", ""]);
  }
  const field = v => '"' + String(v ?? "").replaceAll('"', '""') + '"';
  const csv = rows.map(row => row.map(field).join(",")).join("\r\n");
  exportText("DCI-Bench-待复审-" + reviewRows.length + ".csv", "\ufeff" + csv, "text/csv");
}

function openDialog(id) {
  const panel = el(id);
  if (panel.showModal) panel.showModal();
  else panel.setAttribute("open", "");
}

function closeDialog(id) {
  const panel = el(id);
  if (panel.close) panel.close();
  else panel.removeAttribute("open");
}

function exportText(name, text, type) {
  // A sandbox that allows scripts can still block downloads and the clipboard API.
  if (embedded) {
    el("copy-name").textContent = name;
    el("copy-text").value = text;
    openDialog("copy-panel");
    el("copy-text").focus();
    el("copy-text").select();
    return;
  }
  const url = URL.createObjectURL(new Blob([text], {type: type + ";charset=utf-8"}));
  const link = node("a");
  link.download = name;
  link.href = url;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function review() {
  reviewData = await load("review");
  const all = reviewData.questions;
  const cohorts = {
    shared: all.filter(r => r.shared_uncredited_first),
    zero: all.filter(r => r.all_model_zero_hit_tiers.length),
    union: all.filter(r => r.shared_uncredited_first || r.all_model_zero_hit_tiers.length),
    sampled: all.filter(r => r.sampled),
  };
  const keywords = new Map(all.map(r => [r, [r.task, r.query_id, r.query_text, r.first_doc, r.top_doc_snippet,
    r.top_doc_summary?.title, ...r.gold_doc_snippets.flatMap(d => [d.doc_id, d.title, d.text_prefix_400])].join(" ").toLowerCase()]));
  function filter() {
    const current = cohorts[value("review-set")], keyword = value("review-search").trim().toLowerCase();
    const task = value("review-task"), clue = value("review-clue");
    reviewRows = current.filter(r => (task === "all" || r.task === task) && (clue === "all" || r[clue])
      && (!keyword || keywords.get(r).includes(keyword)));
    el("review-count").textContent = `${reviewRows.length} / ${current.length} 道题`;
    el("export").disabled = !reviewRows.length;
    el("review-choice").replaceChildren(...reviewRows.map((r, i) => new Option(
      `${i + 1}　${taskNames[r.task]} · ${r.query_id}　${r.query_text}`, i)));
    compareDocuments();
  }
  function reset() {
    options("review-set", {shared: `多数首选未计分（${cohorts.shared.length}）`, zero: `全员零命中（${cohorts.zero.length}）`,
      union: `合并去重（${cohorts.union.length}）`, sampled: `轨迹抽样题（${cohorts.sampled.length}）`});
    selectTask("review-task", "all");
    el("review-task").value = "all";
    options("review-clue", {all: "全部线索", ...clueLabels});
    el("review-search").value = "";
    filter();
  }
  el("review-controls").onchange = filter;
  el("review-search").oninput = filter;
  el("review-reset").onclick = reset;
  if (embedded) el("export").textContent = "查看并复制 CSV";
  el("export").onclick = downloadReview;
  reset();
}

const views = {overview, leaderboard, window: windowView, trajectories, review};
const ready = new Map();
async function navigate(hash, focus = false) {
  const page = Object.hasOwn(views, hash) ? hash : "overview";
  for (const id of Object.keys(views)) el(id).hidden = id !== page;
  for (const link of document.querySelectorAll("nav a")) {
    if (link.getAttribute("href") === "#" + page) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  document.title = el(page).querySelector("h1").textContent + " · DCI-Bench";
  if (focus) el(page).focus({preventScroll: true});
  window.scrollTo(0, 0);
  if (!ready.has(page)) {
    ready.set(page, Promise.resolve(views[page]()));
  }
  el("loading").hidden = page === "overview" || !!el(page).dataset.ready;
  await ready.get(page);
  el(page).dataset.ready = "true";
  if (el(page).hidden) return;
  el("loading").hidden = true;
  updateProgress();
}

function start() {
  el("brand").href = "#overview";
  if (el("window-link")) el("window-link").href = "#window";
  el("snapshot").title = data.snapshot;
  el("reading").hidden = true;
  document.documentElement.classList.add("enhanced");
  if (!data.complete) {
    el("alert").textContent = "当前为部分报告，尚未满足全部覆盖要求。请结合覆盖清单阅读。";
    el("alert").hidden = false;
  }
  // A srcdoc frame inherits its host's base URL. Never let fragment links
  // navigate the frame to that page, including links in the findings.
  document.addEventListener("click", event => {
    const link = event.target.closest('a[href^="#"]');
    if (!link) return;
    const hash = link.getAttribute("href").slice(1);
    if (!Object.hasOwn(views, hash)) return;
    if (!embedded && !document.querySelector("base[href]") && location.hash !== "#" + hash) return;
    event.preventDefault();
    navigate(hash, true).catch(showError);
  }, true);
  window.addEventListener("hashchange", () => navigate(location.hash.slice(1), true).catch(showError));
  el("back-top").onclick = () => {
    document.querySelector("main > section:not([hidden])").focus({preventScroll: true});
    window.scrollTo(0, 0);
  };
  el("copy-close").onclick = () => closeDialog("copy-panel");
  if (embedded) el("export-action").textContent = "查看并复制";
  for (const button of document.querySelectorAll("[data-file]")) {
    const name = button.dataset.file;
    button.title = (embedded ? "查看并复制 " : "下载 ") + name;
    button.onclick = () => unpack(name).then(text =>
      exportText(name, text, name.endsWith(".json") ? "application/json" : "text/markdown")
    ).catch(showError);
  }
  navigate(location.hash.slice(1)).catch(showError);
}

// Leave the printed report visible if the host disallows scripts or gzip streams.
if ("DecompressionStream" in window && el("block-manifest.json")) start();
