"""The offline chart set must render on minimal installations and escape source text."""

from xml.etree import ElementTree

from dci_bench.analysis.charts import CHART_TITLES, chart_svgs


def test_charts_are_deterministic_chinese_standalone_vectors():
    model = "A&B <小模型>"
    row = {"model": model, "model_kind": "llm_agent", "f1_at_10": 0.5, "valid_mean_k": 2,
           "precision_at_10": 0.5, "recall_at_10": 0.5, "ndcg_at_10": 0.52}
    score = {"model": model, "task": "software_zh", "query_id": "q", "gold_k": 1,
             "language": "zh", "f1_at_10": 0.5, "valid_k": 2}
    tables = {"A": {"execution_scores": [score]}, "C": {"transitions": [
        {"from_intent": "inspect_verify", "to_intent": "discover_candidates",
         "conditional_probability": 0.25, "count": 10}]}}
    charts = chart_svgs([row], tables)
    names = list(charts)
    assert len(names) == len(set(names)) == 8
    second = chart_svgs([row], tables)
    for name in names:
        svg = charts[name]
        assert svg == second[name]
        root = ElementTree.fromstring(svg)
        assert root.tag == "{http://www.w3.org/2000/svg}svg"
        assert root.find("{*}title").text == CHART_TITLES[name]
        assert root.get("viewBox") and root.findall("{*}text")
        assert not any(el.tag.endswith(("script", "image", "foreignObject")) for el in root.iter())
        assert "nan" not in svg.lower().replace("dominant-baseline", "")
    assert "A&amp;B &lt;小模型&gt;" in second["leaderboard-fair.svg"]
    assert "25.00%" in second["intent-transitions.svg"]
    assert "无可用配对区间" in second["lite-full-forest.svg"]


def test_empty_slices_keep_legal_charts_without_an_external_renderer():
    for svg in chart_svgs([], {}).values():
        assert ElementTree.fromstring(svg).get("role") == "img"


def test_baseline_pr_curve_uses_scoring_and_keeps_invalid_denominator():
    from dci_bench.analysis.statistics import analyze
    base = {"model": "bm25", "model_kind": "bm25", "task": "web_en", "tier": "lite",
            "split": "test", "language": "en", "qrels": {"d": 1}, "valid": True}
    rows = [dict(base, sample_id="a", query_id="a", ranked_doc_ids=["d", "x"]),
            dict(base, sample_id="b", query_id="b", ranked_doc_ids=None, valid=False)]
    a = analyze("A", rows, replicates=0)["tables"]
    curve = a["baseline_pr_curve"]
    assert len(curve) == 10
    assert curve[0]["precision"] == curve[0]["recall"] == 0.5
    assert curve[1]["precision"] == 0.25
    pr = chart_svgs(a["baseline_fair_comparison"], {"A": a})["pr.svg"]
    assert "bm25 · 前 2 篇 · P 25.00% · R 50.00%" in pr
