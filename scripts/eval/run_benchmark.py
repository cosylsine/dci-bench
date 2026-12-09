#!/usr/bin/env python3
"""Plan, CPU-preflight, or execute a frozen Lite/Full suite against one running service.

Default is a non-inference plan. ``--execute`` starts batches under the canonical
unbudgeted document execution policy.  A model context window remains a backend
constraint; it is not a cumulative trajectory-token budget.
"""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from typing import TYPE_CHECKING

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from dci_bench.results.summary import (
    TIERS,
    PriceQuote,
    fingerprint,
    summarize,
)
from dci_bench.results.protocol import (
    sha256_file,
    sha256_json,
    sample_directory_name,
    validate_run_manifest,
    validate_sample_result,
    validate_task_result,
    verify_artifact_record,
    write_json_atomic,
)
from dci_bench.results.hardware import execution_hardware
from dci_bench.evaluation import get_tasks

if TYPE_CHECKING:
    from dci_bench.runtime import VerifiedRuntime


UNBUDGETED_CONTRACT_VERSION = "dci-document-pool-v3-unbudgeted"


def _ensure_document_pool_profile() -> None:
    """Select the document-pool profile before importing the Inspect runner."""

    os.environ.setdefault('DCI_PROTOCOL_PROFILE', 'document-pool-v2-lite')


def _document_runner_module():
    previous_profile = os.environ.get('DCI_PROTOCOL_PROFILE')
    _ensure_document_pool_profile()
    try:
        from dci_bench.results import document_runner
    finally:
        if previous_profile is None:
            os.environ.pop('DCI_PROTOCOL_PROFILE', None)
    return document_runner


def _load_backend_manifest(path: Path) -> dict:
    previous_profile = os.environ.get('DCI_PROTOCOL_PROFILE')
    _ensure_document_pool_profile()
    try:
        from dci_bench.backends.manifest import load_backend_manifest
        return load_backend_manifest(path)
    finally:
        if previous_profile is None:
            os.environ.pop('DCI_PROTOCOL_PROFILE', None)


def runtime_identity_payload(agent_runtime):
    return _document_runner_module().runtime_identity_payload(agent_runtime)


def verify_runtime_config(config_path):
    return _document_runner_module().verify_runtime_config(config_path)


def canonical_execution_policy() -> dict:
    """Read and validate the policy from the canonical document-pool metadata."""

    if os.environ.get("DCI_DOCUMENT_TOKEN_BUDGET") is not None:
        raise ValueError("DCI_DOCUMENT_TOKEN_BUDGET was removed for unbudgeted document evaluation")
    from dci_bench.protocol.document_pools import get_tier

    policy = get_tier("lite").get("execution_policy")
    if not isinstance(policy, dict) or policy.get("mode") != "unbudgeted":
        raise ValueError("canonical document-pool tier has no unbudgeted execution_policy")
    max_trajectory_tokens = policy.get("max_trajectory_tokens")
    sample_timeout_seconds = policy.get("sample_timeout_seconds")
    if (isinstance(max_trajectory_tokens, bool) or not isinstance(max_trajectory_tokens, int)
            or max_trajectory_tokens <= 0):
        raise ValueError("execution_policy.max_trajectory_tokens must be a positive integer")
    if (isinstance(sample_timeout_seconds, bool) or not isinstance(sample_timeout_seconds, int)
            or sample_timeout_seconds <= 0):
        raise ValueError("execution_policy.sample_timeout_seconds must be a positive integer")
    guardrails = policy.get("guardrails")
    if not isinstance(guardrails, dict) or guardrails.get("version") != "neutral-guardrails-v1":
        raise ValueError("execution_policy.guardrails must declare version neutral-guardrails-v1")
    return json.loads(json.dumps(policy, ensure_ascii=False, sort_keys=True))


def _cost_report(price: PriceQuote, samples: list[dict]) -> dict:
    """Report actual usage cost without turning missing provider usage into zero."""

    entries = [price.cost(sample.get('usage', {})) for sample in samples]
    known = [entry['cost_cny'] for entry in entries if entry.get('cost_cny') is not None]
    complete = bool(entries) and len(known) == len(entries)
    return {
        'availability': 'complete' if complete else 'incomplete',
        'sample_count': len(entries),
        'available_samples': len(known),
        'cost_cny': sum(known) if complete else None,
        'basis': sorted({entry.get('basis', 'unknown') for entry in entries}),
    }


def _record_cost_report(ledger: dict, batch: str, report: dict) -> None:
    attempts = [attempt for attempt in ledger.get('attempts', [])
                if isinstance(attempt, dict) and attempt.get('batch') == batch]
    if attempts:
        attempts[-1]['cost_reporting'] = report
        attempts[-1].pop('accounted_cost_cny', None)


def source_fingerprint() -> str:
    paths = [*ROOT.joinpath('dci_bench').rglob('*.py'), *ROOT.joinpath('dci_bench/protocol').glob('*.json'),
             ROOT / 'pi-dci/scripts/dci-run.ts', ROOT / 'scripts/eval/run_document_pool.py',
             ROOT / 'scripts/eval/run_task.py', ROOT / 'scripts/eval/inspect_local_runtime.py',
             ROOT / 'pi-dci/scripts/dci-runtime.ts',
             *ROOT.joinpath('pi-dci/scripts/adapters').rglob('*.ts'), Path(__file__).resolve()]
    return fingerprint({str(path.relative_to(ROOT)): sha256_file(path)
                        for path in sorted(paths) if path.is_file()})


def _strict_source_check_enabled() -> bool:
    return os.environ.get('DCI_STRICT_SOURCE_CHECK', '').strip().lower() in ('1', 'true', 'yes')


def _resume_plan_key(plan: Mapping) -> dict:
    if _strict_source_check_enabled():
        return dict(plan)
    return {k: v for k, v in plan.items() if k not in ('source_fingerprint', 'fingerprint')}


def resume_plan_matches(previous: Mapping, current: Mapping) -> bool:
    return _resume_plan_key(previous) == _resume_plan_key(current)


def _runtime_record(agent_runtime: VerifiedRuntime | Mapping | None) -> dict | None:
    if agent_runtime is None:
        return None
    if isinstance(agent_runtime, Mapping):
        return dict(agent_runtime)
    return runtime_identity_payload(agent_runtime)


def build_plan(suite: Path, *, split: str, concurrency: int,
               backend_path: Path | None, allow_partial: bool = False,
               agent_runtime: VerifiedRuntime | Mapping | None = None,
               execution_policy: Mapping | None = None,
               token_budget: int | None = None,
               tasks: str | Sequence[str] | None = None,
               model_key: str | None = None,
               tiers: Sequence[str] | None = None,
               max_queries: int | None = None) -> dict:
    from dci_bench.data.suite import audit_suite
    selected_tasks = get_tasks(tasks)
    if tiers is None:
        selected_tiers = tuple(TIERS)
    else:
        selected_tiers = tuple(dict.fromkeys(tiers))
        if not selected_tiers or any(t not in TIERS for t in selected_tiers):
            raise ValueError(f'tiers must be a subset of {tuple(TIERS)}')
    if max_queries is not None and (
        isinstance(max_queries, bool) or not isinstance(max_queries, int) or max_queries < 1
    ):
        raise ValueError('--max-queries must be a positive integer')
    if model_key is not None and not re.fullmatch(r'[A-Za-z0-9._-]+', model_key):
        raise ValueError('model key must contain only letters, digits, dots, underscores or hyphens')
    if tasks is None:
        audit_suite(suite)
    else:
        audit_suite(suite, task_ids=selected_tasks)
    selection = json.loads((suite / 'benchmark-manifest.json').read_text())
    if split not in ('smoke', 'dev', 'test') or concurrency not in (1, 2, 4, 8, 16):
        raise ValueError('split must be smoke/dev/test and concurrency must be 1/2/4/8/16')
    if token_budget is not None:
        raise ValueError('--token-budget was removed for unbudgeted document evaluation')
    policy = canonical_execution_policy() if execution_policy is None else dict(execution_policy)
    if policy != canonical_execution_policy():
        raise ValueError('execution_policy differs from the canonical document-pool policy')
    if split == 'test' and tasks is None and max_queries is None and set(selected_tiers) == set(TIERS) and not selection['ready_for_formal']:
        raise ValueError('formal evaluation requires all 20 tasks ready; missing cells cannot be skipped')
    blocked = [task for task in selected_tasks if selection['tasks'][task]['status'] != 'ready']
    if split == 'test' and blocked:
        raise ValueError('test evaluation requires every selected task ready: ' + ', '.join(blocked))
    if blocked and not allow_partial:
        raise ValueError('incomplete suite; only smoke/dev can use --allow-partial: ' + ', '.join(blocked))
    runtime_record = _runtime_record(agent_runtime)
    jobs = []
    backend = json.loads(backend_path.read_text()) if backend_path else None
    expected_model_key = backend['model']['model_key'] if backend else model_key
    if model_key is not None and expected_model_key != model_key:
        raise ValueError('--model differs from backend manifest model_key')
    expected_backend_sha256 = sha256_file(backend_path) if backend_path else None
    for task_id in selected_tasks:
        row = selection['tasks'][task_id]
        if row['status'] != 'ready':
            continue
        ids = row['query_ids'][split]
        if len(ids) != {'smoke': 1, 'dev': 10, 'test': 50}[split]:
            raise ValueError(f'{task_id}: invalid {split} count')
        if max_queries is not None:
            if max_queries > len(ids):
                raise ValueError(
                    f'{task_id}: --max-queries {max_queries} exceeds {split} split size ({len(ids)}); '
                    'use --split dev (10) or --split test (50)'
                )
            ids = ids[:max_queries]
        for tier in selected_tiers:
            capacity = TIERS[tier]
            pool = (suite / row['pools'][tier]['suite']).resolve()
            if not pool.is_relative_to(suite.resolve()):
                raise ValueError('prepared pool is outside the frozen suite')
            pool_manifest_path = pool / 'metadata' / task_id / 'manifest.json'
            pool_manifest = json.loads(pool_manifest_path.read_text())
            if not isinstance(pool_manifest, dict):
                raise ValueError(f'{task_id}/{tier}: frozen pool manifest must be an object')
            source_manifest_sha256 = pool_manifest.get('source_manifest_sha256')
            if (not isinstance(source_manifest_sha256, str) or len(source_manifest_sha256) != 64
                    or any(character not in '0123456789abcdef' for character in source_manifest_sha256)):
                raise ValueError(f'{task_id}/{tier}: frozen pool source_manifest_sha256 is invalid')
            if row.get('source_manifest_sha256') not in (None, source_manifest_sha256):
                raise ValueError(f'{task_id}/{tier}: task and pool source manifests differ')
            pool_manifest_sha256 = sha256_file(pool_manifest_path)
            expected_profile = row['pools'][tier].get('profile', f'document-pool-v2-{tier}')
            job = {'task_id': task_id, 'tier': tier, 'capacity': capacity,
                         'suite': str(pool), 'query_ids': ids,
                         'groups': {qid: row['query_groups'][qid] for qid in ids},
                         'expected_profile': expected_profile,
                         'expected_execution_policy': policy,
                         'expected_contract_version': UNBUDGETED_CONTRACT_VERSION,
                         'expected_model_key': expected_model_key,
                         'expected_backend_sha256': expected_backend_sha256,
                         'source_manifest_sha256': source_manifest_sha256,
                         'pool_manifest_sha256': pool_manifest_sha256}
            if runtime_record is not None:
                job['expected_agent_runtime'] = runtime_record
            jobs.append(job)
    if not jobs:
        raise ValueError('no runnable tasks')
    excluded_tasks = sorted(set(selection['tasks']).difference(selected_tasks))
    tier_subset = tiers is not None and set(selected_tiers) != set(TIERS)
    plan = {'schema_version': 'dci-benchmark-v2-launch', 'split': split, 'concurrency': concurrency,
            'benchmark_contract_version': UNBUDGETED_CONTRACT_VERSION,
            'execution_policy': policy,
            'selection_sha256': sha256_file(suite / 'benchmark-manifest.json'),
            'source_fingerprint': source_fingerprint(), 'backend_sha256': expected_backend_sha256,
            'model_key': expected_model_key,
            'mode': 'api' if backend and backend['backend']['kind'] == 'remote_api' else 'local',
            'jobs': jobs, 'blocked_tasks': blocked,
            'complete_scope': not blocked and not excluded_tasks and not tier_subset and max_queries is None,
            'execution_count': sum(len(job['query_ids']) for job in jobs),
            'expected_tasks': selected_tasks,
            'selected_tasks': selected_tasks, 'excluded_tasks': excluded_tasks}
    if tier_subset:
        plan['selected_tiers'] = list(selected_tiers)
    if max_queries is not None:
        plan['max_queries'] = max_queries
        plan['debug_subset'] = True
    if runtime_record is not None:
        plan['agent_runtime'] = runtime_record
    return plan


def command_for(job: dict, args: argparse.Namespace, model_key: str | None, *, preflight: bool = False) -> list[str]:
    prefix = [sys.executable, str(ROOT / 'scripts/eval/run_document_pool.py')]
    if not preflight and (args.output / 'inspect-tools/_READY.json').exists():
        prefix = [sys.executable, str(ROOT / 'scripts/eval/inspect_local_runtime.py'),
                  '--tools-directory', str(args.output / 'inspect-tools'),
                  '--runner', str(ROOT / 'scripts/eval/run_document_pool.py'), '--']
    command = [*prefix, '--task', job['task_id'],
               '--metadata-root', str(Path(job['suite']) / 'metadata'),
               '--workspace-root', str(Path(job['suite']) / 'workspaces'),
               '--query-ids', *job['query_ids'], '--max-concurrency', str(args.concurrency)]
    runtime_config = getattr(args, 'runtime_config', None)
    if runtime_config is not None:
        command.extend(['--runtime-config', str(runtime_config)])
    if preflight:
        return [*command, '--preflight-only']
    run_id = args.split + '-' + job['tier']
    task_run = args.output / 'evaluation' / model_key / job['task_id'] / 'runs' / run_id
    return [*command, '--model-key', model_key, '--backend-manifest', str(args.backend_manifest),
            '--results-root', str(args.output / 'evaluation'), '--bridge-port', str(args.bridge_port),
            '--resume-run' if task_run.exists() else '--run-id', run_id]


def completed_samples(
    run: Path,
    job: dict,
    *,
    expected_agent_runtime: Mapping | None = None,
) -> list[dict]:
    expected_runtime = _runtime_record(
        job.get('expected_agent_runtime') if expected_agent_runtime is None else expected_agent_runtime
    )
    marker = json.loads((run / '_COMPLETE').read_text())
    result = json.loads((run / 'task-result.json').read_text())
    if marker.get('task_result_sha256') != sha256_json(result):
        raise ValueError('completed batch result hash mismatch')
    result_query_ids = result.get('query_ids')
    if (not isinstance(result_query_ids, list) or any(not isinstance(value, str) for value in result_query_ids)
            or set(result_query_ids) != set(job['query_ids'])):
        raise ValueError('completed batch query selection changed')
    manifest_path = run / 'run-manifest.json'
    if not manifest_path.is_file():
        raise ValueError('completed batch run-manifest.json is missing')
    manifest = json.loads(manifest_path.read_text())
    validate_run_manifest(manifest)
    validate_task_result(result)
    manifest_runtime = manifest.get('code', {}).get('agent_runtime')
    result_runtime = result.get('code', {}).get('agent_runtime')
    if expected_runtime is None:
        if manifest_runtime is not None or result_runtime is not None:
            raise ValueError('host completed batch cannot consume Frozen runtime results')
    elif manifest_runtime != expected_runtime or result_runtime != expected_runtime:
        raise ValueError('completed batch agent_runtime mismatch')
    if marker.get('schema_version') != 'dci-run-complete-v1':
        raise ValueError('completed batch marker schema mismatch')
    if marker.get('run_id') != manifest.get('run_id'):
        raise ValueError('completed batch marker run identity mismatch')
    if marker.get('run_fingerprint') != manifest.get('run_fingerprint'):
        raise ValueError('completed batch marker run fingerprint mismatch')
    if result.get('run_id') != manifest.get('run_id'):
        raise ValueError('completed batch task result run identity mismatch')
    task_id = job.get('task_id')
    if task_id is not None:
        if manifest.get('task') != task_id or result.get('task') != task_id:
            raise ValueError('completed batch task identity mismatch')
    if manifest.get('model_key') != manifest.get('model', {}).get('model_key'):
        raise ValueError('completed batch run manifest model identity mismatch')
    if result.get('task') != manifest.get('task'):
        raise ValueError('completed batch task result task identity mismatch')
    if list(manifest.get('query_ids', [])) != list(result.get('query_ids', [])):
        raise ValueError('completed batch manifest/task query IDs differ')
    if list(result.get('query_ids', [])) != list(job['query_ids']):
        raise ValueError('completed batch query ID order changed')

    expected_profile = job.get('expected_profile')
    is_v2 = isinstance(expected_profile, str) and expected_profile.startswith('document-pool-v2-')
    contract = manifest.get('benchmark_contract', {})
    if is_v2:
        if contract.get('protocol_profile') != expected_profile:
            raise ValueError('completed batch protocol profile mismatch')
        expected_policy = job.get('expected_execution_policy')
        expected_version = job.get('expected_contract_version')
        if expected_policy is not None:
            if contract.get('benchmark_contract_version') != (expected_version or UNBUDGETED_CONTRACT_VERSION):
                raise ValueError('completed batch benchmark contract mismatch')
            actual_policy = manifest.get('execution_policy')
            if actual_policy is None:
                actual_policy = contract.get('execution_policy')
            if actual_policy != expected_policy:
                raise ValueError('completed batch execution policy mismatch')
        else:
            if contract.get('benchmark_contract_version') != 'dci-document-pool-v2':
                raise ValueError('completed batch benchmark contract mismatch')
            expected_budget = job.get('expected_budget')
            if expected_budget is not None and manifest.get('budgets', {}).get('max_total_model_tokens') != expected_budget:
                raise ValueError('completed batch token budget mismatch')
    expected_model = job.get('expected_model_key')
    if expected_model is not None:
        if manifest.get('model_key') != expected_model or manifest.get('model', {}).get('model_key') != expected_model:
            raise ValueError('completed batch model identity mismatch')
        if result.get('model', {}).get('model_key') != expected_model:
            raise ValueError('completed batch task result model identity mismatch')

    expected_backend_sha256 = job.get('expected_backend_sha256')
    if expected_backend_sha256 is not None:
        backend_copy = run / 'artifacts' / 'backend' / 'backend-manifest.json'
        if not backend_copy.is_file() or sha256_file(backend_copy) != expected_backend_sha256:
            raise ValueError('completed batch backend artifact hash mismatch')
        backend_record = result.get('integrity', {}).get('backend_manifest')
        if not isinstance(backend_record, dict):
            raise ValueError('completed batch backend artifact record is missing')
        verify_artifact_record(backend_record, root=run)
        if backend_record.get('sha256') != expected_backend_sha256:
            raise ValueError('completed batch task backend artifact hash mismatch')

    pool_manifest_sha256 = job.get('pool_manifest_sha256')
    if pool_manifest_sha256 is not None:
        data = manifest.get('data', {})
        if data.get('source_manifest_sha256') != pool_manifest_sha256:
            raise ValueError('completed batch frozen pool manifest hash mismatch')
        if result.get('data', {}).get('source_manifest_sha256') != pool_manifest_sha256:
            raise ValueError('completed batch task frozen pool manifest hash mismatch')
    source_manifest_sha256 = job.get('source_manifest_sha256')
    if source_manifest_sha256 is not None:
        if task_id is None:
            raise ValueError('completed batch source manifest binding requires task identity')
        pool_manifest_path = Path(job['suite']) / 'metadata' / task_id / 'manifest.json'
        pool_manifest = json.loads(pool_manifest_path.read_text())
        if pool_manifest.get('source_manifest_sha256') != source_manifest_sha256:
            raise ValueError('completed batch source manifest identity mismatch')

    groups = job.get('groups', {})
    samples = []
    seen_query_ids = set()
    for entry in result['samples']:
        if not isinstance(entry, dict) or entry.get('query_id') in seen_query_ids:
            raise ValueError('completed batch sample IDs/count mismatch')
        query_id = entry.get('query_id')
        if query_id not in job['query_ids']:
            raise ValueError('completed batch sample query identity mismatch')
        seen_query_ids.add(query_id)
        sample_path = (run / entry['result']['path']).resolve()
        if not sample_path.is_relative_to(run.resolve()):
            raise ValueError('completed sample path escapes run')
        if not sample_path.is_file():
            raise ValueError('completed sample result is missing')
        sample = json.loads(sample_path.read_text())
        if entry['result']['sha256'] != sha256_json(sample):
            raise ValueError('completed sample result hash mismatch')
        validate_sample_result(sample)
        sample_runtime = sample.get('provenance', {}).get('agent_runtime')
        if expected_runtime is None:
            if sample_runtime is not None:
                raise ValueError('host completed sample cannot consume Frozen runtime results')
        elif sample_runtime != expected_runtime:
            raise ValueError('completed sample agent_runtime provenance mismatch')
        if sample.get('run_id') != manifest.get('run_id') or sample.get('task') != manifest.get('task'):
            raise ValueError('completed sample run/task identity mismatch')
        if sample.get('query_id') != query_id:
            raise ValueError('completed sample query identity mismatch')
        if entry.get('status') != sample.get('status') or entry.get('valid_output') != sample.get('valid_output'):
            raise ValueError('completed sample index identity mismatch')
        for artifact in sample['artifacts'].values():
            verify_artifact_record(artifact, root=run)
        seal_path = sample_path.parent / '_COMPLETE'
        if seal_path.is_file():
            seal = json.loads(seal_path.read_text())
            # Document-pool v2 changes the required presence of this seal; its
            # wire schema remains the canonical phase-4 v1 marker.
            if seal.get('schema_version') != 'dci-query-result-complete-v1':
                raise ValueError('completed sample seal schema mismatch')
            if seal.get('query_id') != query_id:
                raise ValueError('completed sample seal query identity mismatch')
            if seal.get('run_id') is not None and seal.get('run_id') != manifest.get('run_id'):
                raise ValueError('completed sample seal run identity mismatch')
            if seal.get('task') is not None and seal.get('task') != manifest.get('task'):
                raise ValueError('completed sample seal task identity mismatch')
            if seal.get('result_sha256') != sha256_json(sample):
                raise ValueError('completed sample seal hash mismatch')
        elif is_v2:
            raise ValueError('completed v2 batch is missing per-query completion seal')
        timing_artifact = sample['artifacts'].get('runtime_timing')
        stage_timing = json.loads((run / timing_artifact['path']).read_text()) if timing_artifact else {}
        final_artifact = sample['artifacts'].get('final')
        trace_artifact = sample['artifacts'].get('trace')
        if expected_runtime is not None and (final_artifact is None or trace_artifact is None):
            raise ValueError('Frozen completed sample final/trace artifact is missing')
        if final_artifact:
            final = json.loads((run / final_artifact['path']).read_text())
            final_runtime = final.get('agent_runtime')
            if expected_runtime is None:
                if final_runtime is not None:
                    raise ValueError('host completed sample cannot consume Frozen final artifact')
            elif final_runtime != expected_runtime:
                raise ValueError('completed sample final agent_runtime mismatch')
            stage_timing.update(final.get('stage_timing', {}))
        if trace_artifact:
            trace = json.loads((run / trace_artifact['path']).read_text())
            trace_runtime = trace.get('agent_runtime')
            if expected_runtime is None:
                if trace_runtime is not None:
                    raise ValueError('host completed sample cannot consume Frozen trace artifact')
            elif trace_runtime != expected_runtime:
                raise ValueError('completed sample trace agent_runtime mismatch')
        normalized_sample = {
            'task_id': job['task_id'], 'query_id': sample['query_id'], 'tier': job['tier'],
            'group_id': groups.get(sample['query_id'], sample['query_id']), 'valid': sample['valid_output'],
            'metrics': sample['metrics'], 'usage': sample['usage'],
            'wall_seconds': sample['timing']['wall_time_seconds'], 'failure': sample['failure'],
            'stage_timing': stage_timing,
            'result_path': str(run / entry['result']['path']),
        }
        for field in ('trajectory_tokens', 'trajectory_token_method'):
            if field in sample:
                normalized_sample[field] = sample[field]
        if expected_runtime is not None:
            normalized_sample['agent_runtime'] = expected_runtime
        samples.append(normalized_sample)
    if (len(samples) != len(job['query_ids']) or
            {sample['query_id'] for sample in samples} != set(job['query_ids'])):
        raise ValueError('completed batch sample IDs/count mismatch')
    return samples


def terminate_child(child: subprocess.Popen) -> None:
    if child.poll() is None:
        os.killpg(child.pid, signal.SIGTERM)
        try:
            child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()


def partial_batch_progress(run: Path, query_ids: Sequence[str]) -> dict:
    """Read published query results for telemetry while a batch is running.

    Unsealed files are still being written and must not count as completed.
    The normal completed-batch reader performs the final integrity validation.
    """
    completed = valid = 0
    failures = Counter()
    last_completed_at = None
    for query_id in query_ids:
        directory = run / sample_directory_name(query_id)
        marker = directory / '_COMPLETE'
        if not marker.is_file():
            continue
        result = json.loads((directory / 'result.json').read_text())
        completed += 1
        valid += result['valid_output']
        if not result['valid_output']:
            failures[result['status']] += 1
        ended = marker.stat().st_mtime
        last_completed_at = ended if last_completed_at is None else max(last_completed_at, ended)
    return {'batch_completed': completed, 'batch_planned': len(query_ids),
            'batch_valid': valid, 'batch_invalid': completed - valid,
            'failures': dict(failures), 'last_completed_at': last_completed_at}


def run_child(command: list[str], *, env: dict, log: Path, timeout: float | None,
              progress: Callable[[], dict] | None = None, progress_interval: float = 30) -> int:
    with log.open('w') as handle:
        child = subprocess.Popen(command, env=env, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            started = time.monotonic()
            next_progress = started
            while child.poll() is None:
                now = time.monotonic()
                if progress is not None and now >= next_progress:
                    print(json.dumps(progress()), flush=True)
                    next_progress = now + progress_interval
                if timeout is not None and now - started >= timeout:
                    raise subprocess.TimeoutExpired(command, timeout)
                time.sleep(0.25)
            return child.returncode
        finally:
            terminate_child(child)


def run_data_preflight(jobs: list[dict], args: argparse.Namespace, *, env: dict,
                       timeout: float = 600) -> None:
    """Bound independent data-check processes; stop all in-flight work on failure."""
    pending = iter(jobs)
    active = {}
    completed = 0
    try:
        while True:
            for name, (child, started, log) in list(active.items()):
                code = child.poll()
                if code is not None:
                    if code:
                        raise RuntimeError(f'CPU data preflight failed: {name} (exit {code}); log: {log}')
                    del active[name]
                    completed += 1
                    print(json.dumps({'preflight': name, 'completed': completed,
                                      'planned': len(jobs)}), flush=True)
                elif time.monotonic() - started >= timeout:
                    raise RuntimeError(f'CPU data preflight timed out: {name} ({timeout}s); log: {log}')
            while len(active) < args.preflight_concurrency:
                job = next(pending, None)
                if job is None:
                    break
                name = job['task_id'] + '-' + job['tier']
                log = args.output / 'logs' / (name + '.log')
                child_env = dict(env, DCI_PROTOCOL_PROFILE='document-pool-v2-' + job['tier'])
                with log.open('w') as handle:
                    child = subprocess.Popen(command_for(job, args, None, preflight=True),
                                             env=child_env, stdout=handle, stderr=subprocess.STDOUT,
                                             start_new_session=True)
                active[name] = (child, time.monotonic(), log)
            if not active:
                return
            time.sleep(0.1)
    finally:
        for child, _, _ in active.values():
            terminate_child(child)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', type=Path)
    parser.add_argument('--model', '--model-key', dest='model_key',
                        help='model audit key; must match --backend-manifest when supplied')
    parser.add_argument('--tasks', '--task', nargs='+', action='extend',
                        help='task IDs separated by spaces or commas; repeatable; default: all tasks')
    parser.add_argument('--list-tasks', action='store_true', help='list task IDs without loading data or a model')
    split = parser.add_mutually_exclusive_group()
    split.add_argument('--split', choices=['smoke', 'dev', 'test'], default='smoke')
    split.add_argument('--test-split', dest='split', action='store_const', const='test',
                       help='alias for --split test; compatible with --tasks')
    parser.add_argument('--tiers', nargs='+', choices=tuple(TIERS), default=None,
                        help='candidate pool tiers to run (default: lite full)')
    parser.add_argument('--max-queries', '--limit', dest='max_queries', type=int, default=None,
                        help='limit each task to the first N queries for debugging')
    parser.add_argument('--concurrency', type=int, choices=[1, 2, 4, 8, 16], default=4)
    parser.add_argument('--preflight-concurrency', type=int, choices=[1, 2, 4, 8, 16], default=4,
                        help='parallel CPU data checks (default: 4); independent of model concurrency')
    # Keep a parseable legacy flag so callers receive an actionable error rather
    # than argparse's generic "unrecognized argument" message.  It must never
    # enter a new plan or resume path.
    parser.add_argument('--token-budget', dest='legacy_token_budget')
    parser.add_argument('--backend-manifest', type=Path)
    parser.add_argument('--runtime-config', type=Path,
                        help='verified Frozen RootFS runtime configuration')
    parser.add_argument('--calibration', type=Path)
    parser.add_argument('--budget-selection', type=Path)
    parser.add_argument('--fixed-budget-reason')
    parser.add_argument('--prices', type=Path)
    parser.add_argument('--budget-cny', type=float,
                        help='removed legacy execution budget option')
    parser.add_argument('--wall-time-limit-hours', type=float,
                        help='optional operational run limit; default: no wall-time limit')
    parser.add_argument('--allow-partial', action='store_true')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--bridge-port', type=int, default=28100)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--preflight-only', action='store_true')
    action.add_argument('--execute', action='store_true')
    args = parser.parse_args(argv)
    if args.list_tasks:
        print(json.dumps(get_tasks(args.tasks), ensure_ascii=False, indent=2))
        return 0
    if args.suite is None:
        parser.error('--suite is required unless --list-tasks is used')
    if args.legacy_token_budget is not None:
        raise ValueError('--token-budget was removed for unbudgeted document evaluation')
    if args.fixed_budget_reason is not None or args.calibration is not None or args.budget_selection is not None:
        raise ValueError('calibration and fixed token-budget options were removed for unbudgeted document evaluation')
    if args.budget_cny is not None:
        raise ValueError('--budget-cny was removed; unbudgeted evaluation has no execution spending guard')
    if args.max_queries is not None and args.max_queries < 1:
        raise ValueError('--max-queries must be a positive integer')
    if args.wall_time_limit_hours is not None and (
            not math.isfinite(args.wall_time_limit_hours) or args.wall_time_limit_hours <= 0):
        raise ValueError('--wall-time-limit-hours must be finite and positive')
    args.suite = args.suite.resolve()
    if args.backend_manifest:
        args.backend_manifest = args.backend_manifest.resolve()
    if args.runtime_config:
        args.runtime_config = args.runtime_config.resolve()
    if args.output:
        args.output = args.output.resolve()
    profile_was_set = 'DCI_PROTOCOL_PROFILE' in os.environ
    _ensure_document_pool_profile()
    try:
        verified_runtime = verify_runtime_config(args.runtime_config)
    finally:
        if not profile_was_set:
            os.environ.pop('DCI_PROTOCOL_PROFILE', None)
    runtime_identity = runtime_identity_payload(verified_runtime)
    plan_kwargs = {
        'split': args.split,
        'concurrency': args.concurrency,
        'backend_path': args.backend_manifest,
        'allow_partial': args.allow_partial,
    }
    if runtime_identity is not None:
        plan_kwargs['agent_runtime'] = verified_runtime
    if args.tasks is not None:
        plan_kwargs['tasks'] = args.tasks
    if args.model_key is not None:
        plan_kwargs['model_key'] = args.model_key
    if args.tiers is not None:
        plan_kwargs['tiers'] = args.tiers
    if args.max_queries is not None:
        plan_kwargs['max_queries'] = args.max_queries
    plan = build_plan(args.suite, **plan_kwargs)
    plan['wall_time_limit_hours'] = args.wall_time_limit_hours
    if not args.execute and not args.preflight_only:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0
    if args.output is None:
        raise ValueError('--output required for preflight/execute')
    if args.resume and not args.output.is_dir():
        raise FileNotFoundError('--resume requires an existing output directory')
    if args.execute and args.backend_manifest is None:
        raise ValueError('--backend-manifest required for execute')
    price = PriceQuote.from_dict(json.loads(args.prices.read_text())) if args.prices else None
    if plan['mode'] == 'api' and args.execute and price is not None and price.model_key != plan['model_key']:
        raise ValueError('API execution requires a matching pinned --prices quote')
    if args.execute:
        backend = _load_backend_manifest(args.backend_manifest)
        context_length = backend['backend'].get('context_length')
        if isinstance(context_length, bool) or not isinstance(context_length, int) or context_length <= 0:
            raise ValueError('backend context_length must be a positive integer')
        max_seqs = backend['backend'].get('max_num_seqs', backend['backend'].get('max_running_requests'))
        if max_seqs is not None and max_seqs < args.concurrency:
            raise ValueError('backend max_num_seqs must cover concurrency')
    plan['price_quote'] = json.loads(args.prices.read_text()) if args.prices else None
    plan['preflight_only'] = args.preflight_only
    if args.preflight_only:
        plan['preflight_concurrency'] = args.preflight_concurrency
    plan['fingerprint'] = fingerprint(plan)
    launch_fingerprint = plan['fingerprint']
    initial_source_fingerprint = plan['source_fingerprint']
    if args.output.exists():
        if not args.resume:
            raise FileExistsError('output exists; use --resume for identical configuration')
        previous = json.loads((args.output / 'launch.json').read_text())
        if 'token_budget' in previous or 'budget_policy' in previous:
            raise ValueError('legacy budgeted run cannot be resumed by an unbudgeted launch')
        if 'execution_policy' not in previous:
            raise ValueError('resume launch has no execution_policy; preserve it as a legacy artifact')
        if not resume_plan_matches(previous, plan):
            raise ValueError('resume launch fingerprint/configuration differs')
        launch_fingerprint = previous.get('fingerprint', plan['fingerprint'])
        initial_source_fingerprint = previous.get('source_fingerprint', plan['source_fingerprint'])
        if previous.get('source_fingerprint') != plan.get('source_fingerprint'):
            print(
                '[run_benchmark] warning: repository source changed since initial launch; continuing resume '
                '(set DCI_STRICT_SOURCE_CHECK=1 to enforce exact source hash).',
                file=sys.stderr,
            )
        if (args.output / '_COMPLETE').exists():
            marker = json.loads((args.output / '_COMPLETE').read_text())
            if marker['summary_sha256'] != sha256_file(args.output / 'summary.json'):
                raise ValueError('completed suite summary changed')
            if marker.get('launch_fingerprint') != launch_fingerprint:
                raise ValueError('completed suite launch fingerprint changed')
            summary = json.loads((args.output / 'summary.json').read_text())
            summary_runtime = summary.get('agent_runtime')
            if runtime_identity is None:
                if summary_runtime is not None:
                    raise ValueError('host launch cannot consume Frozen summary')
            elif summary_runtime != runtime_identity:
                raise ValueError('completed suite summary agent_runtime mismatch')
            summary_samples = summary.get('samples', [])
            if runtime_identity is None:
                if any(sample.get('agent_runtime') is not None for sample in summary_samples):
                    raise ValueError('host launch cannot consume Frozen summary samples')
            elif any(sample.get('agent_runtime') != runtime_identity for sample in summary_samples):
                raise ValueError('completed suite summary sample agent_runtime mismatch')
            for job in plan['jobs']:
                run = args.output / 'evaluation' / plan['model_key'] / job['task_id'] / 'runs' / (args.split + '-' + job['tier'])
                completed_samples(run, job)
            print('Already complete; artifact hashes verified, no model calls.')
            return 0
    else:
        args.output.mkdir(parents=True)
        write_json_atomic(args.output / 'launch.json', plan)
    env = dict(os.environ,
               DCI_WORKSPACE_PREFETCH='1', DCI_WORKSPACE_PREFETCH_BATCH_SIZE=str(args.concurrency))
    env.pop('DCI_DOCUMENT_TOKEN_BUDGET', None)
    # Inspect's local HTTP bridge and local model endpoints must bypass proxies.
    no_proxy = ','.join(filter(None, (env.get('NO_PROXY'), env.get('no_proxy'), 'localhost,127.0.0.1,::1')))
    env['NO_PROXY'] = env['no_proxy'] = no_proxy
    env.pop('DCI_PROTOCOL_PROFILE', None)
    ledger_path = args.output / 'ledger.json'
    ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else {'attempts': []}
    if ledger.get('reservations'):
        raise ValueError('legacy budgeted ledger cannot be resumed by an unbudgeted launch')
    samples = []
    started = time.monotonic()
    prior_elapsed = ledger.get('elapsed_seconds', 0)
    if ledger.get('active_session_started_at') is not None:
        # A hard kill cannot run finally. Charge the unclosed interval, including
        # any downtime, conservatively instead of resetting an optional run guard.
        prior_elapsed += max(0, time.time() - ledger['active_session_started_at'])
        ledger['elapsed_recovery_basis'] = 'conservative_unclosed_interval_including_downtime'
    ledger['elapsed_seconds'] = prior_elapsed
    ledger['active_session_started_at'] = time.time()
    if args.execute:
        hardware_session = len(ledger.setdefault('hardware_sessions', []))
        ledger['hardware_sessions'].append(execution_hardware(backend['backend'], args.concurrency))
    write_json_atomic(ledger_path, ledger)
    (args.output / 'logs').mkdir(exist_ok=True)
    if args.execute:
        from scripts.eval.inspect_local_runtime import prepare
        if not (args.output / 'inspect-tools').exists():
            prepare(args.output / 'inspect-tools')
    telemetry = None
    telemetry_handle = None
    if args.execute and plan['mode'] == 'local':
        import shutil
        if shutil.which('nvidia-smi'):
            telemetry_handle = (args.output / 'gpu.csv').open('a')
            telemetry = subprocess.Popen(['nvidia-smi', '--query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total',
                                           '--format=csv,noheader,nounits', '-l', '1'], stdout=telemetry_handle, stderr=subprocess.DEVNULL)
    try:
        if args.preflight_only:
            run_data_preflight(plan['jobs'], args, env=env)
            write_json_atomic(args.output / 'preflight.json', {
                'status': 'data_preflight_passed', 'jobs': len(plan['jobs']),
                'preflight_concurrency': args.preflight_concurrency,
                'elapsed_seconds': time.monotonic() - started,
                'model_calls': 0, 'sandbox_verified': False,
            })
            return 0
        source_drift_warned = False
        for job in plan['jobs']:
            if args.execute and source_fingerprint() != plan['source_fingerprint']:
                if _strict_source_check_enabled():
                    raise ValueError('source changed after launch; stop before dispatching another batch')
                if not source_drift_warned:
                    print(
                        '[run_benchmark] warning: repository source changed after launch; continuing '
                        '(set DCI_STRICT_SOURCE_CHECK=1 to abort on source drift).',
                        file=sys.stderr,
                    )
                    source_drift_warned = True
            name = job['task_id'] + '-' + job['tier']
            env['DCI_PROTOCOL_PROFILE'] = 'document-pool-v2-' + job['tier']
            run = args.output / 'evaluation' / plan['model_key'] / job['task_id'] / 'runs' / (args.split + '-' + job['tier'])
            if not (run / '_COMPLETE').exists():
                attempt = len(ledger['attempts'])
                ledger['attempts'].append({'batch': name, 'attempt': attempt, 'status': 'started',
                                           'hardware_session': hardware_session})
                write_json_atomic(ledger_path, ledger)
                remaining = (args.wall_time_limit_hours * 3600 - prior_elapsed - (time.monotonic() - started)
                             if args.wall_time_limit_hours is not None else None)
                if remaining is not None and remaining <= 0:
                    raise ValueError('run wall-time limit reached')
                batch_started = time.monotonic()

                def report_progress():
                    current = partial_batch_progress(run, job['query_ids'])
                    last_completed = current.pop('last_completed_at')
                    elapsed = time.monotonic() - batch_started
                    return {'event': 'batch_progress', 'batch': name, **current,
                            'completed': len(samples) + current['batch_completed'],
                            'planned': plan['execution_count'],
                            'elapsed_seconds': round(elapsed, 1),
                            'seconds_since_last_completion': round(
                                time.time() - last_completed if last_completed is not None else elapsed, 1)}

                code = run_child(command_for(job, args, plan['model_key']), env=env,
                                 log=args.output / 'logs' / f'{name}-{attempt}.log', timeout=remaining,
                                 progress=report_progress)
                ledger['attempts'][-1].update(exit_code=code, elapsed_seconds=time.monotonic() - batch_started,
                                            tier=job['tier'], status='complete' if (run / '_COMPLETE').exists() else 'interrupted')
                if source_fingerprint() != plan['source_fingerprint']:
                    if _strict_source_check_enabled():
                        raise ValueError('source changed during batch; artifacts retained without suite completion')
                    if not source_drift_warned:
                        print(
                            '[run_benchmark] warning: repository source changed during batch; continuing '
                            '(set DCI_STRICT_SOURCE_CHECK=1 to abort on source drift).',
                            file=sys.stderr,
                        )
                        source_drift_warned = True
                if not (run / '_COMPLETE').exists():
                    write_json_atomic(ledger_path, ledger)
                    raise RuntimeError('batch interrupted; preserve artifacts and resume: ' + name)
                batch_samples = completed_samples(run, job)
                if price:
                    _record_cost_report(ledger, name, _cost_report(price, batch_samples))
                write_json_atomic(ledger_path, ledger)
            restored = completed_samples(run, job)
            if price:
                _record_cost_report(ledger, name, _cost_report(price, restored))
            samples.extend(restored)
            batch_valid = sum(sample['valid'] for sample in restored)
            batch_failures = Counter(sample['failure']['kind'] for sample in restored if not sample['valid'])
            print(json.dumps({'batch': name, 'completed': len(samples), 'planned': plan['execution_count'],
                              'batch_valid': batch_valid, 'batch_invalid': len(restored) - batch_valid,
                              'failures': dict(batch_failures)}), flush=True)
        elapsed = prior_elapsed + time.monotonic() - started
        summary = (
            summarize(samples, expected_tasks=plan['expected_tasks'], elapsed_seconds=elapsed, price=price)
            if runtime_identity is None
            else summarize(
                samples,
                expected_tasks=plan['expected_tasks'],
                elapsed_seconds=elapsed,
                price=price,
                agent_runtime=runtime_identity,
            )
        )
        summary['hardware_sessions'] = ledger.get('hardware_sessions', [])
        summary['task_executions'] = ledger['attempts']
        summary['wall_time_limit_hours'] = args.wall_time_limit_hours
        summary['timing_interpretation'] = (
            'Reference measurements on the recorded hardware; not a quality cutoff. '
            'Parallel query durations are not additive wall time. '
            'After an unclean interruption, total elapsed may include downtime.')
        summary.update({key: plan[key] for key in ('split', 'selection_sha256', 'source_fingerprint', 'backend_sha256',
                                                  'concurrency', 'execution_policy', 'benchmark_contract_version',
                                                  'complete_scope', 'model_key', 'mode')})
        if initial_source_fingerprint != plan['source_fingerprint']:
            summary['initial_source_fingerprint'] = initial_source_fingerprint
        summary.update({key: plan[key] for key in ('selected_tasks', 'excluded_tasks', 'expected_tasks', 'blocked_tasks')})
        for optional_key in ('max_queries', 'debug_subset', 'selected_tiers'):
            if optional_key in plan:
                summary[optional_key] = plan[optional_key]
        if runtime_identity is not None:
            summary['agent_runtime'] = runtime_identity
        for tier in TIERS:
            attempts = [row for row in ledger['attempts'] if row.get('tier') == tier]
            summary['tiers'][tier]['recorded_batch_seconds'] = sum(row.get('elapsed_seconds', 0) for row in attempts)
        summary['gpu_telemetry'] = {'path': 'gpu.csv', 'scope': 'physical_gpu_driver_metric; MIG may be unavailable'} if telemetry else None
        if telemetry:
            telemetry_handle.flush()
            utilization = []
            for line in (args.output / 'gpu.csv').read_text().splitlines():
                columns = line.split(',')
                if len(columns) == 5 and columns[2].strip().replace('.', '', 1).isdigit():
                    utilization.append(float(columns[2]))
            summary['gpu_utilization'] = (sum(utilization) / len(utilization)) if utilization else None
            summary['gpu_telemetry']['numeric_samples'] = len(utilization)
        cost_reports = []
        if price:
            for attempt in ledger['attempts']:
                if not isinstance(attempt, dict):
                    continue
                report = attempt.get('cost_reporting')
                if report is None and 'accounted_cost_cny' in attempt:
                    # Preserve an older unbudgeted ledger's measured cost while
                    # making its availability explicit for future resumes.
                    report = {
                        'availability': 'complete',
                        'sample_count': None,
                        'available_samples': None,
                        'cost_cny': attempt['accounted_cost_cny'],
                        'basis': ['legacy_accounted_usage'],
                    }
                    attempt['cost_reporting'] = report
                    attempt.pop('accounted_cost_cny', None)
                elif report is None:
                    report = {
                        'availability': 'incomplete',
                        'sample_count': None,
                        'available_samples': None,
                        'cost_cny': None,
                        'basis': ['usage_unavailable'],
                    }
                    attempt['cost_reporting'] = report
                cost_reports.append(report)
        all_costs_available = bool(price) and bool(cost_reports) and all(
            report.get('availability') == 'complete' and report.get('cost_cny') is not None
            for report in cost_reports
        )
        summary['cost_reporting'] = {
            'mode': 'usage-only',
            'price_quote': plan.get('price_quote'),
            'availability': ('complete' if all_costs_available else 'incomplete') if price else 'not_requested',
            'accounted_cost_cny': (sum(report['cost_cny'] for report in cost_reports)
                                   if all_costs_available else None),
            'attempts': len(ledger['attempts']),
            'incomplete_attempts': sum(report.get('availability') != 'complete' for report in cost_reports),
            'ledger': 'ledger.json',
        }
        write_json_atomic(args.output / 'summary.json', summary)
        write_json_atomic(args.output / '_COMPLETE', {'summary_sha256': sha256_file(args.output / 'summary.json'),
                                                      'launch_fingerprint': launch_fingerprint})
        return 0
    finally:
        ledger['elapsed_seconds'] = prior_elapsed + time.monotonic() - started
        ledger.pop('active_session_started_at', None)
        write_json_atomic(ledger_path, ledger)
        if telemetry:
            telemetry.terminate()
            telemetry.wait(timeout=10)
            telemetry_handle.close()


if __name__ == '__main__':
    def interrupted(signum, _frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, interrupted)
    try:
        raise SystemExit(main())
    except (ValueError, OSError, RuntimeError, subprocess.TimeoutExpired) as error:
        print(f'[run_benchmark] {error}', file=sys.stderr)
        raise SystemExit(2)
