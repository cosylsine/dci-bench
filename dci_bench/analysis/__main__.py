"""Run with ``python -m dci_bench.analysis --help``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dci_bench.analysis import workflow
from dci_bench.tasks.document import DEFAULT_DATA_ROOT


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DCI-Bench 离线分析。只读取封存输入，不启动评测。")
    commands = parser.add_subparsers(dest="command", required=True)
    snapshot = commands.add_parser("snapshot", help="核验封存结果并冻结输入清单")
    snapshot.add_argument("--results-root", type=Path, default=Path("results/runs"))
    snapshot.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    snapshot.add_argument("--out", type=Path, required=True)
    snapshot.add_argument("--cache-dir", type=Path, default=Path("results/analysis/_cache"))
    snapshot.add_argument("--models", nargs="+")
    snapshot.add_argument("--tasks", nargs="+")
    snapshot.add_argument("--split", choices=("smoke", "dev", "test"), default="test")
    for name in ("plan", "run", "resume", "status", "merge", "validate", "export-portal",
                 "import-annotation", "import-finding", "import-amendment", "reuse-annotations"):
        sub = commands.add_parser(name)
        sub.add_argument("--analysis-dir", type=Path, required=True)
        if name in ("run", "resume", "status", "merge", "export-portal", "validate"):
            sub.add_argument("--replicates", type=int, default=2000)
        if name in ("plan", "run", "resume"):
            sub.add_argument("--workers", type=int, default=1)
        if name in ("run", "resume"):
            sub.add_argument("--work-id")
        if name == "plan":
            sub.add_argument("--sample-queries", type=int, default=5)
            sub.add_argument("--seed", type=int, default=42)
        if name in ("merge", "export-portal"):
            sub.add_argument("--allow-partial", action="store_true")
            sub.add_argument("--previous", type=Path)
        if name == "reuse-annotations":
            sub.add_argument("--previous", type=Path, required=True)
        if name in ("import-annotation", "import-finding", "import-amendment"):
            sub.add_argument("--file", type=Path, required=True)
        if name == "import-annotation":
            sub.add_argument("--kind", choices=("annotation", "review", "adjudication"), default="annotation")
    args = parser.parse_args(argv)
    if args.command == "snapshot":
        output = workflow.snapshot(args.results_root, args.data_root, args.out,
                                   models=args.models, tasks=args.tasks, split=args.split, cache=args.cache_dir)
    elif args.command == "plan":
        plan = workflow.prepare(args.analysis_dir, workers=args.workers, sample_queries=args.sample_queries, seed=args.seed)
        output = {"analysis_jobs": len(plan["jobs"]), "annotation_jobs": len(plan["annotations"]),
                  "required_random_reviews": sum(j["review_required"] for j in plan["annotations"]),
                  "plan": str(args.analysis_dir / "work-plan.json")}
    elif args.command in ("run", "resume"):
        execute = workflow.resume if args.command == "resume" else workflow.run
        output = execute(args.analysis_dir, work_id=args.work_id, workers=args.workers, replicates=args.replicates)
        output = {"jobs": output["jobs"], "annotation_states": {
            state: sum(row["status"] == state for row in output["annotations"])
            for state in sorted({row["status"] for row in output["annotations"]})}}
    elif args.command == "import-annotation":
        output = workflow.import_annotation(args.analysis_dir, args.file, kind=args.kind)
    elif args.command == "import-amendment":
        output = workflow.import_amendment(args.analysis_dir, args.file)
    elif args.command == "reuse-annotations":
        output = workflow.reuse_annotations(args.analysis_dir, args.previous)
    elif args.command in ("merge", "export-portal", "import-finding"):
        from dci_bench.analysis.report import import_finding, merge
        if args.command in ("merge", "export-portal"):
            output = merge(args.analysis_dir, replicates=args.replicates,
                           allow_partial=args.allow_partial, previous=args.previous)
        else:
            output = import_finding(args.analysis_dir, args.file)
    else:
        output = workflow.status(args.analysis_dir, replicates=args.replicates, verify=args.command == "validate")
        latest = args.analysis_dir / "reports/latest"
        if args.command == "validate" and latest.is_symlink():
            from dci_bench.analysis.report import validate_report
            output["report"] = validate_report(latest, output["snapshot_id"])
        output["annotations"] = [{key: row.get(key) for key in ("work_id", "status", "reviewed", "adjudicated", "amended")}
                                 for row in output["annotations"]]
        output["jobs"] = [{key: row.get(key) for key in ("work_id", "status", "reason", "plan_extended")}
                          for row in output["jobs"]]
    print(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False))
    if args.command == "validate" and not output["complete"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
