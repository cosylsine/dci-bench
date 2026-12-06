"""Tests for the MTEB-style DocumentTask registry."""

import json
from pathlib import Path
import tempfile
import unittest

from dci_bench.tasks.document import (
    DEFAULT_DATA_ROOT,
    DOCUMENT_TASK_IDS,
    DOCUMENT_TASKS,
    DocumentTask,
    get_task,
    register_task,
    resolve_tasks,
)


class TaskRegistryTest(unittest.TestCase):
    def test_twenty_tasks_registered_with_en10_zh10(self):
        self.assertEqual(len(DOCUMENT_TASKS), 20)
        self.assertEqual(len(DOCUMENT_TASK_IDS), 20)
        en = [t for t in DOCUMENT_TASKS.values() if t.language == "en"]
        zh = [t for t in DOCUMENT_TASKS.values() if t.language == "zh"]
        self.assertEqual(len(en), 10)
        self.assertEqual(len(zh), 10)
        self.assertTrue(DOCUMENT_TASKS["enterprise_zh"].translated)
        self.assertTrue(DOCUMENT_TASKS["scientific_zh"].translated)

    def test_resolve_tasks_supports_aliases_groups_and_filters(self):
        self.assertEqual([t.name for t in resolve_tasks("en")], sorted(t for t in DOCUMENT_TASK_IDS if t.endswith("_en")))
        self.assertEqual([t.name for t in resolve_tasks("zh")], sorted(t for t in DOCUMENT_TASK_IDS if t.endswith("_zh")))
        self.assertEqual([t.name for t in resolve_tasks(["scientific_zh, enterprise_zh", "scientific_zh"])], ["enterprise_zh", "scientific_zh"])
        self.assertEqual(len(resolve_tasks("all")), 20)
        with self.assertRaises(ValueError):
            resolve_tasks("unknown_task")

    def test_document_task_resolves_paths_and_splits_from_custom_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tdir = root / "tasks" / "scientific_zh"
            (tdir / "corpus").mkdir(parents=True)
            (tdir / "corpus" / "d000001.md").write_text("# Doc\nBody\n", encoding="utf-8")
            (tdir / "splits.json").write_text(
                json.dumps(
                    {
                        "task": "scientific_zh",
                        "query_ids": {"smoke": ["q1"], "dev": ["q1"], "test": ["q1", "q2"]},
                        "query_groups": {"q1": "g1", "q2": "g2"},
                    }
                ),
                encoding="utf-8",
            )
            meta = tdir / "lite" / "metadata" / "scientific_zh"
            meta.mkdir(parents=True)
            (meta / "queries.jsonl").write_text('{"_id":"q1","text":"query one"}\n', encoding="utf-8")
            (meta / "qrels.json").write_text('{"q1":{"d000001":3}}', encoding="utf-8")
            (meta / "candidate_pools.json").write_text('{"pools":{"q1":{"candidate_doc_ids":["d000001"]}}}', encoding="utf-8")

            task = get_task("scientific_zh", data_root=root)
            self.assertEqual(task.corpus_dir(), tdir / "corpus")
            self.assertEqual(task.query_ids("test"), ["q1", "q2"])
            self.assertEqual(task.load_queries("lite"), {"q1": "query one"})
            self.assertEqual(task.load_candidates("lite", split="smoke"), {"q1": ["d000001"]})

    def test_register_task_adds_custom_task(self):
        custom = DocumentTask(name="custom_demo_en", domain="demo", language="en", dataset="demo")
        try:
            register_task(custom)
            self.assertEqual(get_task("custom_demo_en").domain, "demo")
        finally:
            DOCUMENT_TASKS.pop("custom_demo_en", None)
        self.assertTrue(str(DEFAULT_DATA_ROOT).endswith("dci_bench_v1"))
