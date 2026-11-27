"""Task discovery and selection for the frozen document benchmark."""
from __future__ import annotations

from collections.abc import Sequence
import json
from pathlib import Path
import subprocess
import sys

from dci_bench.data.benchmark_v2 import TASK_IDS


def get_tasks(tasks: str | Sequence[str] | None = None) -> list[str]:
    """Return sorted task IDs, accepting a name, list, or comma-separated names.

    Omitting ``tasks`` selects the complete benchmark. Repeated names execute
    once; an empty selection or an unknown name is an error.
    """

    if tasks is None:
        return sorted(TASK_IDS)
    values = [tasks] if isinstance(tasks, str) else tasks
    selected = set()
    for value in values:
        if not isinstance(value, str):
            raise ValueError('task names must be strings')
        names = [name.strip() for name in value.split(',')]
        if any(not name for name in names):
            raise ValueError('task names must not be empty')
        selected.update(names)
    if not selected:
        raise ValueError('select at least one task')
    unknown = selected.difference(TASK_IDS)
    if unknown:
        raise ValueError('unknown tasks: ' + ', '.join(sorted(unknown))
                         + '; available tasks: ' + ', '.join(sorted(TASK_IDS)))
    return sorted(selected)


class DCIBench:
    """Evaluate model keys on a fixed list of frozen document tasks.

    Local presets use the established serving scripts. Any other model uses
    an existing service described by ``backend_manifest``. Evaluation requires
    this repository checkout and its benchmark/runtime dependencies.
    """

    def __init__(self, tasks: str | Sequence[str] | None = None, *, suite: str | Path | None = None):
        self.tasks = get_tasks(tasks)
        self.suite = Path(suite).resolve() if suite is not None else None

    def run(self, model: str, *, output_folder: str | Path, split: str = 'test',
            backend_manifest: str | Path | None = None, prices: str | Path | None = None,
            concurrency: int = 4, preflight_concurrency: int = 4,
            runtime_config: str | Path | None = None, resume: bool = False) -> dict:
        """Execute evaluation and return its summary; preserve existing output.

        Set ``resume=True`` to reuse the same directory with identical model,
        tasks, split and runtime. This method starts real model evaluation.
        """

        root = Path(__file__).resolve().parents[1]
        output = Path(output_folder).resolve()
        command = [sys.executable, '-m', 'dci_bench', '--model', model,
                   '--tasks', *self.tasks, '--split', split, '--execute',
                   '--output', str(output), '--concurrency', str(concurrency),
                   '--preflight-concurrency', str(preflight_concurrency)]
        for option, value in (('--suite', self.suite), ('--backend-manifest', backend_manifest),
                              ('--prices', prices), ('--runtime-config', runtime_config)):
            if value is not None:
                command.extend([option, str(Path(value).resolve())])
        if resume:
            command.append('--resume')
        subprocess.run(command, cwd=root, check=True)
        summary = output / 'summary.json' if backend_manifest is not None else output / split / 'summary.json'
        return json.loads(summary.read_text(encoding='utf-8'))
