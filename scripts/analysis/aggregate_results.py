#!/usr/bin/env python3
"""Aggregate completed DCI-Bench cell results into Markdown, JSON, and PR+Iso-F1 SVGs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from dci_bench.runner import DEFAULT_REPORT_DIR, DEFAULT_RESULTS_ROOT, aggregate_reports
from dci_bench.tasks.document import resolve_tasks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--split", choices=("smoke", "dev", "test"), default="test")
    parser.add_argument("--tasks", nargs="+", help="Optional subset of tasks to aggregate")
    args = parser.parse_args(argv)

    tasks = [t.name for t in resolve_tasks(args.tasks)] if args.tasks else None
    summary = aggregate_reports(
        output_root=args.output_root,
        report_dir=args.report_dir,
        split=args.split,
        tasks=tasks,
    )
    print(json.dumps({"report_dir": str(args.report_dir.resolve()), "charts": summary["charts"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
