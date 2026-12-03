#!/usr/bin/env python3
"""Exercise the real per-query workspace materializer for every cap5 pool."""
from concurrent.futures import ThreadPoolExecutor
import json
import tempfile

from build_cap5_pilot import FROZEN, RESULTS, TASK, write_json
from dci_bench.data.document_pools import shared_pool_corpus
from dci_bench.data.document_runtime import materialize_query_workspace


def main():
    manifest = json.loads((FROZEN / "benchmark-manifest.json").read_text())
    selections = json.loads((RESULTS / "positive_selection.json").read_text())
    temporary = RESULTS / "runtime_tmp"
    temporary.mkdir(exist_ok=True)
    tempfile.tempdir = str(temporary)
    checked = {}
    for tier, capacity in (("lite", 200), ("full", 1000)):
        pool_root = FROZEN / "tasks" / TASK / tier
        metadata = pool_root / "metadata" / TASK
        pool = json.loads((metadata / "candidate_pools.json").read_text())
        source_ids = json.loads((metadata / "source_doc_ids.json").read_text())
        mapping = {doc: alias for alias, doc in source_ids.items()}
        pool["_runtime_documents"] = {
            row["alias"]: row for row in json.loads((metadata / "file_inventory.json").read_text()).values()
        }
        pool["_runtime_corpus"] = str(shared_pool_corpus(pool_root, TASK))

        def check_query(qid):
            removed = {mapping[d] for d in selections[qid]["excluded"]}
            kept = {mapping[d] for d in selections[qid]["kept"]}
            expected = set(pool["pools"][qid]["candidate_doc_ids"])
            with materialize_query_workspace(pool_root / "workspaces" / TASK, qid, pool) as workspace:
                assert {p.name for p in workspace.iterdir()} == {"corpus"}
                files = list((workspace / "corpus").iterdir())
                actual = {p.stem for p in files}
                assert actual == expected and len(files) == capacity
                assert actual.isdisjoint(removed) and kept <= actual
                assert all(p.suffix == ".md" and p.is_file() and not p.is_symlink() for p in files)
                return qid, dict(files=len(files), excluded_positive_overlap=0,
                                 retained_positive_coverage=1.0, host_metadata_visible=False)

        checked[tier] = {}
        with ThreadPoolExecutor(max_workers=4) as executor:
            for index, (qid, result) in enumerate(executor.map(check_query, sorted(pool["pools"])), 1):
                checked[tier][qid] = result
                if index % 10 == 0:
                    print(f"[runtime visibility] {tier}: {index}/60", flush=True)
    assert not any(temporary.iterdir())
    write_json(RESULTS / "runtime_visibility.json", dict(
        suite=str(FROZEN), checked_instances=sum(len(v) for v in checked.values()),
        splits=manifest["tasks"][TASK]["query_ids"], results=checked, all_passed=True,
        boundary="real per-query materialization and content hashes; no sandbox or model launched"))
    print("All 120 query/tier workspaces exclude removed positives and host metadata.", flush=True)


if __name__ == "__main__":
    main()
