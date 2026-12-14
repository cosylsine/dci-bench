"""Read-only acceptance checks for the sealed test16 release.

PYTHONPATH=. python tests/analysis/verify_release.py results/analysis/test16-20261212
"""

from base64 import b64decode
from collections import Counter, defaultdict
import csv
import gzip
import json
from math import isclose
from pathlib import Path
import re
from statistics import fmean
import sys
from urllib.parse import unquote
from xml.etree import ElementTree

from dci_bench.analysis.charts import CHART_TITLES
from dci_bench.analysis.common import file_hash, implementation_hash, read_json, read_jsonl, read_sealed_json
from dci_bench.analysis.findings import load_findings
from dci_bench.analysis.narrative import METRICS, leaderboard
from dci_bench.scoring.retrieval import f1_at_avg_k, score_query, zero_metrics


def independent_scores(directory):
    """Recompute the board directly from frozen executions, without calling the analysis tables."""
    cells = defaultdict(list)
    metrics = ("f1_at_10", "precision_at_10", "recall_at_10", "ndcg_at_10", "oracle_k_f1", "r_precision")
    with (directory / "samples.jsonl").open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            qrels = row["qrels"]
            if row["valid"]:
                scores = score_query(row["ranked_doc_ids"], qrels, k=10)
                assert scores["valid_output"] and scores["returned_k"] == row["returned_k"]
            else:
                scores = zero_metrics([10], gold_k=sum(x > 0 for x in qrels.values()))
            for field in (*metrics, "gold_k"):
                assert isclose(scores[field], row["metrics"][field], abs_tol=1e-12, rel_tol=0), (row["sample_id"], field)
            cells[row["model"], row["task"], row["tier"]].append({
                "metrics": scores, "qrels": qrels, "ranked_doc_ids": row["ranked_doc_ids"],
                "returned_k": row["returned_k"], "valid": row["valid"],
            })
    assert len(cells) == 640 and all(len(rows) == 50 for rows in cells.values())
    for model in sorted({key[0] for key in cells}):
        chosen = {(task, tier): rows for (name, task, tier), rows in cells.items() if name == model}
        all_rows = [r for rows in chosen.values() for r in rows]
        lengths = defaultdict(list)
        average_f1 = []
        for (task, _), rows in chosen.items():
            qrels = {i: r["qrels"] for i, r in enumerate(rows)}
            predictions = {i: r["ranked_doc_ids"] for i, r in enumerate(rows) if r["valid"]}
            average_f1.append(f1_at_avg_k(predictions, qrels)["f1"])
            lengths[task].extend(r["returned_k"] for r in rows if r["valid"])
        assert len(chosen) == 40
        # Every cell has 50 executions, so its all-execution mean has the same weight.
        values = {k: fmean(r["metrics"][k] for r in all_rows) for k in metrics}
        values.update(f1_at_avg_k=fmean(average_f1), valid=sum(r["valid"] for r in all_rows),
                      executions=len(all_rows), avg_gold_k=fmean(r["metrics"]["gold_k"] for r in all_rows),
                      valid_mean_k=fmean(fmean(group) for group in lengths.values() if group),
                      valid_micro_mean_k=fmean(r["returned_k"] for r in all_rows if r["valid"]))
        yield model, values


def check_links(path):
    text = path.read_text(encoding="utf-8")
    assert "/mnt/afs" not in text
    assert not re.search(r'(\{\s*"[^"]+"\s*:|["\[][\da-f]{64}"|78\s*/\s*1,800)', text), path
    links = re.findall(r"\]\(([^)]+)\)", text)
    for href in links:
        link = unquote(href.split("#")[0])
        assert not Path(link).is_absolute() and (path.parent / link).exists(), (path, link)
    return len(links)


def unpack(payload):
    return gzip.decompress(b64decode(payload, validate=True))


def check_trajectories(blocks, amendment):
    index = json.loads(unpack(blocks["trajectories"]))
    assert len(index) == 1800 and len({r["sample_id"] for r in index}) == 1800
    assert [sum(bool(r[key]) for r in index) for key in ("reviewed", "adjudicated", "amended")] == [715, 674, 1]
    shards = defaultdict(dict)
    for row in index:
        shards[row["shard"]][row["sample_id"]] = row
    assert len(shards) == 100
    intents, amended = Counter(), []
    for key, entries in shards.items():
        raw = unpack(blocks[key])
        assert b"/mnt/afs" not in raw
        block = json.loads(raw)
        payload = block["details"]
        assert payload.keys() == entries.keys() and len(entries) == 18
        for sid, detail in payload.items():
            calls = detail["calls"]
            assert len(calls) == entries[sid]["steps"]
            assert len({step["call_id"] for step in calls}) == len(calls)
            for step in calls:
                if step["output"] is not None:
                    assert all(0 <= i < len(block["lines"]) for i in step["output"])
                intents[step["intent"]] += 1
                if step["amended"]:
                    amended.append((sid, step["call_id"], step["step"], step["intent"]))
    assert amended == [(amendment["target_sample_id"], amendment["target_call_id"], 15, "inspect_verify")]
    assert intents.total() == 44738 and intents["inspect_verify"] == 27195 and None not in intents
    print("Portal trajectories: 100 shards, 1800 records, 44738 labeled calls, 27195 inspect, one amended step 15")


def verify(directory):
    output = directory / "reports/latest"
    assert output.is_symlink() and not output.readlink().is_absolute()
    manifest = read_json(output / "manifest.json")
    assert output.readlink() == Path(manifest["report_id"])
    assert manifest["seed"] == 42 and manifest["replicates"] == 2000
    assert not manifest["multiple_comparisons_adjusted"]
    plan = read_sealed_json(directory / "work-plan.json")
    assert implementation_hash("behavior.py") == plan["parser_version"]
    assert [job["analysis_id"] for job in plan["jobs"]] == list("ABCDEFG")
    changes = read_json(output / "changes.json")
    assert (changes["retained_samples"], changes["added_samples"], changes["removed_or_changed_samples"]) == (1200, 30800, 0)
    matched = [r for r in changes["metric_changes"] if r["scope"] == "matched_data" and r["before_n"]]
    assert len(matched) == 16 and all(r["before_n"] == r["after_n"] and r["delta"] == 0 for r in matched)
    coverage = read_json(output / "coverage.json")
    assert coverage["complete"] and coverage["original_inputs_checked"] and coverage["plan_extended"]
    assert coverage["completed_jobs"] == 8 and coverage["samples"] == 32000
    assert [job["analysis_id"] for job in coverage["jobs"] if job.get("plan_extended")] == ["H"]
    for job in manifest["job_inputs"]:
        assert job["root"] == "analysis-dir" and not Path(job["path"]).is_absolute()
        assert file_hash(directory / job["path"]) == job["sha256"]
    counts = coverage["annotation_summary"]
    assert [counts[k] for k in ("annotations", "reviews", "adjudications", "amendments",
                                 "accepted_calls", "inspect_verify")] == [1800, 715, 674, 1, 44738, 27195]
    correction = read_sealed_json(directory / "rounds/01-english/corrected/correction.json")
    amendment = read_sealed_json(directory / "amendments/enterprise-en-step-15.json")
    assert amendment["prior_record_sha256"] == correction["previous_decision_sha256"]
    assert amendment["target_call_id"] == correction["call_id"]
    print("Plan, jobs and amendments OK", coverage["snapshot_id"], plan["parser_version"], counts)
    html = (output / "index.html").read_text(encoding="utf-8")
    reader = (output / "reader.html").read_text(encoding="utf-8")
    blocks = dict(re.findall(r'<script id="block-([^"]+)" type="application/octet-stream">([^<]+)</script>', html))
    for name in ("report.md", "coverage.json", "manifest.json", "overview.json"):
        assert unpack(blocks[name]) == (output / name).read_bytes(), name
    assert "<script" not in reader
    for page in (html, reader):
        assert not re.search(r'\bsrc\s*=|href="(?!#|data:)', page)
    assert html.count("<svg ") == 8 and reader.count("<svg ") == 9
    comparison = (output / "figures/tool-intents.svg").read_text(encoding="utf-8")
    assert comparison in reader and not re.search("[一-龥]", comparison)
    # Display names use spaces in “GPT-6 Luna” and “GPT-6.1 Terra”.
    labels = {node.text.lower().replace(" ", "-")
              for node in ElementTree.fromstring(comparison).findall("{*}text") if node.text}
    board = read_json(output / "overview.json")
    agents = {row["model"].lower() for row in board if row["model_kind"] == "llm_agent"}
    assert len(agents) == 9 and agents <= labels
    check_trajectories(blocks, amendment)

    by_model = {row["model"]: row for row in board}
    assert len(by_model) == 16 and sum(row["valid"] for row in board) == 31458
    checked = 0
    for model, values in independent_scores(directory):
        for key, expected in values.items():
            assert isclose(by_model[model][key], expected, abs_tol=1e-12, rel_tol=0), (model, key)
            checked += 1
    print("Frozen cells: 640, per-execution scores: 32000 x 6, pilot matches: 1200, independent scoreboard checks:", checked)
    report = (output / "report.md").read_text(encoding="utf-8")
    markdown = leaderboard(board)
    intro = (directory.parent / "README.md", directory / "README.md", output / "report.md")
    for path in intro:
        assert path.read_text(encoding="utf-8").count(markdown) == 1
    portal = json.loads(re.search(r'<script id="portal-config" type="application/json">([^<]+)</script>', html)[1])
    assert portal["models"] == board
    assert len(portal["tasks"]) == 20
    assert all(len(json.loads(unpack(blocks[t["shard"]]))) == 1600 for t in portal["tasks"])
    for row, display in zip(board, portal["formatted"]):
        line, = [line for line in markdown.splitlines() if line.startswith("| " + row["model"] + " |")]
        columns = [cell.strip().replace("**", "") for cell in line.strip("|").split("|")]
        assert columns[2:] == [display[k] for k in METRICS]
        static_row = "".join(f"<td>{cell}</td>" for cell in columns[2:])
        assert static_row in reader and static_row in html
    links = {str(path): check_links(path) for path in intro}
    print("Identical Markdown and portal metrics:", len(board) * len(METRICS), "links:", links)
    assert set(r.name for r in output.glob("*.svg")) == set(CHART_TITLES)
    for name, title in CHART_TITLES.items():
        svg = ElementTree.parse(output / name).getroot()
        assert svg.tag.endswith("}svg") and len(svg) > 10
        assert svg.find("{*}title").text == title
        assert f"![{title}]({name})" in report

    findings = load_findings(directory, coverage["snapshot_id"])
    assert read_jsonl(output / "findings.jsonl") == findings
    current = [r for r in findings if r["scope_level"] == "cohort_final" and not r.get("superseded_by")]
    assert {c["analysis_id"] for c in current} == set("ABCDEFGH")
    assert len(current) == 13 and len(findings) - len(current) == 36
    assert all(e["root"] == "analysis-dir" and not Path(e["path"]).is_absolute()
               for card in findings for e in card["evidence"])
    print("SVG: 8 shared + 1 reader, findings:", len(findings), "current:", len(current),
          "resolved evidence pointers:", sum(len(r["evidence"]) for r in findings))
    csv.field_size_limit(2**30)
    n_tables = 0
    gold_contributions = {}
    for key in "ABCDEFGH":
        result = read_json(output / (key + ".json"))
        assert result["status"] == "complete" and result["snapshot_id"] == manifest["snapshot_id"]
        assert all(re.search("[一-龥]", text) and text in report for text in result["limitations"])
        for table, rows in result["tables"].items():
            path = output / f"{key}-{table}.csv"
            assert f"]({path.name})" in report
            with path.open(encoding="utf-8", newline="") as stream:
                assert sum(1 for _ in csv.reader(stream)) == len(rows) + 1, path.name
            n_tables += 1
        tables = result["tables"]
        if key == "A":
            assert len(tables["execution_scores"]) == 32000
            cap, = (r for r in tables["capped_prefix_metrics"] if r["model"] == "all_agents"
                    and r["k"] == 3 and r["task"] == r["tier"] == "all")
            assert (cap["executions"], cap["lost_hits"], cap["lost_all_count"]) == (18000, 6490, 998)
            for r in tables["capped_prefix_metrics"]:
                assert r["better_count"] + r["worse_count"] + r["unchanged_count"] == r["executions"]
                if r["k"] == 10:
                    assert r["lost_hits"] == r["lost_all_count"] == r["better_count"] == r["worse_count"] == 0
        if key == "B":
            assert sum(r["call_count"] for r in tables["tool_micro"]) == 427916
        if key == "C":
            independent = next(r for r in tables["reliability"] if r["tool"] == "all" and r["selection"] == "random")
            assert independent["matched"] == 8209 and independent["denominator"] == 9433
            assert isclose(independent["cohen_kappa"], .7787974762663571)
            assert isclose(independent["krippendorff_alpha"], .7787965743739083)
            assert tables["intent_summary"][0]["missed_by_read_count"] == 477
            assert len(tables["deterministic_behaviors"]) == 18000
            assert sum(r["semantic_observed"] for r in tables["deterministic_behaviors"]) == 1800
            random = [r for r in tables["reviewed_packets"] if r["random_review"]]
            assert len(random) == 360 and sum(r["strategy_set_agrees"] for r in random) == 91
            for r in tables["strategy_reliability"]:
                jaccard, kappa = r["jaccard"] or 0, r["cohen_kappa"] or 0
                expected = ("tier1_primary" if jaccard >= .7 or kappa >= .6 else
                            "tier2_secondary" if jaccard >= .4 else "tier3_exploratory_only")
                assert r["reliability_tier"] == expected
        if key == "D":
            summary = tables["selected_without_observed_exposure"]
            assert len(summary) == 9 and sum(r["valid"] for r in summary) == 17458
            assert sum(r["selected"] for r in summary) == 102801
            print("Bash full without read, snippet only, submitted without observed ID:",
                  *(sum(r[field] for r in summary) for field in ("gold_bash_full_text_without_read_count",
                    "gold_snippet_only_count", "selected_without_any_exposure_count")))
        if key == "E":
            assert len(tables["lite_full_pairs"]) == 16000
            assert all(isclose(r["f1_delta"], r["f1_delta_components_sum"], abs_tol=1e-12)
                       for r in tables["lite_full_decomposition"])
            assert {(r["source_task"], r["translated_task"]) for r in tables["translation_pairs"]} == {
                ("enterprise_en", "enterprise_zh")}
            bands = [r for r in tables["profiles"] if r["dimension"] == "gold_mean_bytes_band"]
            assert bands and all(r["all_mean_f1_at_10"] is not None for r in bands)
            for r in bands:
                for field in ("f1_at_10", "precision_at_10", "recall_at_10", "ndcg_at_10", "oracle_k_f1", "r_precision"):
                    assert r["all_observed_" + field] >= r["valid_observed_" + field]
                    assert r["mean_" + field] == r["valid_mean_" + field]
            buckets = defaultdict(dict)
            for r in tables["gold_k_comparison"]:
                buckets[r["model_right"], r["model_left"]][r["gold_k_bucket"]] = r
            assert len(buckets) == 120
            for pair, rows in buckets.items():
                total = rows.pop("all")
                assert set(rows) == {"1", "2-3", "4-5", "6+"}
                assert sum(v["pairs"] for v in rows.values()) == total["pairs"] == 2000
                delta = sum(v["f1_delta_contribution"] for v in rows.values())
                assert isclose(delta, total["f1_delta"], abs_tol=1e-12, rel_tol=0)
                gold_contributions[pair] = delta
        if key == "F":
            assert len(tables["pareto_frontier"]) == 80
            assert sum(row["count"] for row in tables["failure_breakdown"]) == 542
            for r in tables["tokens"]:
                for name in ("cache_read_tokens", "cache_write_tokens", "non_cached_input_tokens"):
                    n = r[name + "_observed"]
                    if n:
                        assert isclose(r[name + "_mean"], r[name + "_sum"] / n)
                    else:
                        assert r[name + "_mean"] is None and r[name + "_sum"] is None
                assert r["cache_hit_rate"] is None or 0 <= r["cache_hit_rate"] <= 1
        if key == "G":
            assert len(tables["overlap"]) == 120
            assert all(row["mean_rrf_top10_k"] <= 10 and row["mean_rrf_avg_k_k"] <= 10 for row in tables["overlap"])
            overall = {(r["model_a"], r["model_b"]): r["estimate"]
                       for r in tables["performance_delta"] if r["metric"] == "f1_at_10"}
            assert overall.keys() == gold_contributions.keys()
            assert all(isclose(overall[pair], delta, abs_tol=1e-12, rel_tol=0)
                       for pair, delta in gold_contributions.items())
            print("E/G: all 120 pairs reconcile, four gold-count strata per pair")
        if key == "H":
            shared = tables["shared_uncredited_first"]
            assert len(tables["first_choice_votes"]) == 1000 and len(shared) == 141
            assert all(r["first_doc_vote_count"] * 2 > r["valid_answer_count"] and not r["first_doc_is_relevant"]
                       for r in shared)
            assert sum(r["both_tiers_majority"] for r in shared) == 113 and sum(r["all_valid_agree"] for r in shared) == 9
            assert sum(r["first_then_later_hit"] for r in shared) == 966 and sum(r["no_hit_with_first"] for r in shared) == 826
            assert Counter(r["cohort"] for r in tables["all_model_zero_hits"]) == {
                "all_zero": 63, "llm_only": 52, "baseline_only": 56}
            assert all(r["query_text"] and r["top_doc_snippet"] and len(r["gold_doc_snippets"]) == r["gold_count"]
                       for r in tables["question_index"] if r["shared_uncredited_first"] or r["all_model_zero_hit_tiers"])
            zero = Counter((r["task"], r["query_id"]) for r in tables["all_model_zero_hits"] if r["all_model_zero_hit"])
            assert len(zero) == 38 and Counter(zero.values()) == {1: 13, 2: 25}
            review = json.loads(unpack(blocks["review"]))
            assert review["questions"] == tables["question_index"]
            assert review["zeros"] == [r for r in tables["all_model_zero_hits"] if r["all_model_zero_hit"]]
        print(key, "tables", len(tables), "rows", sum(map(len, tables.values())))
    files = [p for p in output.rglob("*") if p.is_file()]
    for path in files:
        with path.open("rb") as stream:
            assert not any(b"/mnt/afs" in line for line in stream), path
    print("No absolute archive paths:", len(files), "files. All CSV/JSON row counts agree:", n_tables)
    print("PASS", manifest["report_id"])


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
