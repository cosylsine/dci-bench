#!/usr/bin/env python3
"""Check a served model through the real document harness before a benchmark.

The corpus is synthetic. No benchmark query or relevance label is loaded. The
model must search, read, receive both tool results, and submit a valid ranking.
This checks the serving/harness boundary; it does not measure retrieval quality.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import secrets
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def tool_output_roundtrip(sample: object, proof: str) -> tuple[dict[str, bool], int]:
    """Count model requests and confirm bash/read outputs reached subsequent turns."""
    from inspect_ai.log import EvalSample, resolve_sample_attachments

    resolved = resolve_sample_attachments(sample) if isinstance(sample, EvalSample) else sample
    forwarded = {'bash': False, 'read': False}
    model_requests = 0
    for event in getattr(resolved, 'events', ()):
        if getattr(event, 'event', None) != 'model':
            continue
        model_requests += 1
        for message in getattr(event, 'input', ()):
            if (
                getattr(message, 'role', None) == 'tool'
                and getattr(message, 'function', None) in forwarded
                and proof in message.text
            ):
                forwarded[message.function] = True
    return forwarded, model_requests


def _message_has_reasoning(message: object) -> bool:
    """Return True if an assistant message includes non-empty reasoning content."""
    if getattr(message, 'role', None) != 'assistant':
        return False
    reasoning = getattr(message, 'reasoning', None)
    if isinstance(reasoning, str) and reasoning.strip():
        return True
    content = getattr(message, 'content', None)
    if isinstance(content, list):
        for part in content:
            if getattr(part, 'type', None) == 'reasoning':
                part_text = getattr(part, 'reasoning', None)
                if isinstance(part_text, str) and part_text.strip():
                    return True
    return False


def reasoning_roundtrip_verified(sample: object) -> bool:
    """Return True if at least one Turn 2+ model request includes prior assistant reasoning."""
    from inspect_ai.log import EvalSample, resolve_sample_attachments

    resolved = resolve_sample_attachments(sample) if isinstance(sample, EvalSample) else sample
    model_idx = 0
    for event in getattr(resolved, 'events', ()):
        if getattr(event, 'event', None) != 'model':
            continue
        if model_idx >= 1 and any(_message_has_reasoning(msg) for msg in getattr(event, 'input', ())):
            return True
        model_idx += 1
    return False


def run_probe(args: argparse.Namespace) -> dict:
    from inspect_ai import Task, eval as evaluate
    from inspect_ai.dataset import Sample

    from dci_bench.backends.adapters import inspect_model_kwargs
    from dci_bench.backends.manifest import inspect_generation_kwargs, load_backend_manifest
    from dci_bench.data.document_runtime import WorkspacePrefetcher, workspace_prefetch_config
    from dci_bench.results.protocol import sha256_file
    from dci_bench.results.document_runner import inspect_usage
    from dci_bench.runtime import verify_runtime
    from dci_bench.tasks.mteb_llm_retrieval import (
        BridgePortPool, pi_dci_solver, workspace_prefetch_lifecycle,
    )
    from scripts.eval.inspect_local_runtime import activate, prepare

    manifest = load_backend_manifest(args.backend_manifest)
    backend = manifest['backend']
    capacity = backend.get('max_num_seqs', backend.get('max_running_requests'))
    if capacity is not None and args.concurrency > capacity:
        raise ValueError('model harness concurrency exceeds backend sequence capacity')
    runtime = verify_runtime(args.runtime_config) if args.runtime_config else None
    tools = args.output / 'inspect-tools'
    prepare(tools)
    activate(tools)

    workspace = args.output / 'workspace'
    corpus = workspace / 'corpus'
    corpus.mkdir(parents=True)
    proof = secrets.token_hex(16)
    body = f'Synthetic harness document.\nharness-proof={proof}\n'.encode()
    (corpus / 'd000001.md').write_bytes(body)
    query_ids = [f'probe-{index}' for index in range(args.concurrency)]
    pool = {
        '_runtime_corpus': str(corpus),
        '_runtime_documents': {'d000001': {'bytes': len(body), 'sha256': hashlib.sha256(body).hexdigest()}},
        'pools': {query: {'candidate_doc_ids': ['d000001']} for query in query_ids},
    }
    config = workspace_prefetch_config(args.concurrency, environ={
        **os.environ, 'DCI_WORKSPACE_PREFETCH': '1',
        'DCI_WORKSPACE_PREFETCH_BATCH_SIZE': str(args.concurrency),
    })
    prefetcher = WorkspacePrefetcher(workspace, query_ids, pool, config)
    query = (
        'Synthetic harness acceptance, not a retrieval benchmark. '
        "First call bash with command=rg -n 'harness-proof' /workspace/corpus/d000001.md. "
        'Then call read with path=/workspace/corpus/d000001.md. '
        'After both tools, submit only {"ranked_doc_ids":["d000001"]}. '
        'Do not call a tool repeatedly after it succeeds.'
    )
    samples = [Sample(id=query_id, input=query, metadata={
        'task': 'model_harness_probe', 'query_id': query_id, 'workspace': str(workspace),
    }, sandbox='local') for query_id in query_ids]
    task = Task(
        dataset=samples,
        solver=pi_dci_solver(
            output_dir=str(args.output / 'samples'),
            bridge_port_pool=BridgePortPool(args.bridge_port, args.concurrency),
            model_context_window=backend['context_length'], candidate_pool=pool,
            workspace_prefetcher=prefetcher, agent_runtime=runtime,
        ),
        sandbox='local', time_limit=args.sample_timeout_seconds, token_limit=None,
    )
    setattr(task, '_dci_workspace_prefetcher', prefetcher)
    started = time.monotonic()
    with workspace_prefetch_lifecycle(task):
        logs = evaluate(
            task, **inspect_model_kwargs(backend, manifest['model'],
                                         api_key=args.api_key, disable_retries=True),
            **inspect_generation_kwargs(backend), max_samples=args.concurrency,
            max_connections=args.concurrency, max_retries=0, retry_on_error=0,
            fail_on_error=False, log_dir=str(args.output / 'inspect'), display='none',
        )
    if len(logs) != 1 or logs[0].status != 'success' or len(logs[0].samples or []) != args.concurrency:
        raise RuntimeError('model harness probe did not complete; inspect the retained Inspect log')

    gen_cfg = backend.get('generation_config') or {}
    require_preserved_reasoning = bool(
        gen_cfg.get('enable_thinking') is True and gen_cfg.get('preserve_thinking') is True
    )
    records = []
    for sample in logs[0].samples:
        if sample.error or sample.limit is not None or not sample.output.completion.strip():
            raise RuntimeError(f'model harness sample {sample.id} failed or reached its time limit')
        result = json.loads(sample.output.completion)
        if not result['valid_output'] or result['ranked_doc_ids'] != ['d000001']:
            raise RuntimeError(f'model harness sample {sample.id}: {result.get("failure_reason")}')
        # Inspect records the provider-facing messages. A tool merely executing
        # on the host is insufficient: its unpredictable body must reach a
        # subsequent model request, with its tool identity intact.
        # Inspect >=0.3.260 condenses large tool messages into attachment://<id>
        # references inside EvalSample.events; resolve attachments before scanning.
        forwarded, model_requests = tool_output_roundtrip(sample, proof)
        if not all(forwarded.values()):
            raise RuntimeError(f'model harness sample {sample.id}: tool output missing from model requests: {forwarded}')
        has_reasoning_roundtrip = reasoning_roundtrip_verified(sample)
        if require_preserved_reasoning and (model_requests < 2 or not has_reasoning_roundtrip):
            raise RuntimeError(
                f'model harness sample {sample.id}: preserved thinking missing from subsequent model requests'
            )
        usage = inspect_usage(sample)
        pi_usage = result['usage_summary']
        comparable_usage = usage['available'] and pi_usage['available']
        if comparable_usage and usage['total_tokens'] != pi_usage['total_tokens']:
            raise RuntimeError(f'model harness sample {sample.id}: Pi and Inspect usage disagree')
        records.append({
            'query_id': sample.id, 'valid_output': True,
            'bash_output_roundtrip_verified': forwarded['bash'],
            'read_output_roundtrip_verified': forwarded['read'],
            'reasoning_roundtrip_verified': has_reasoning_roundtrip,
            'model_requests': model_requests,
            'usage_available': comparable_usage,
            'usage_cross_check': True if comparable_usage else None,
            'final_output_adapter': result.get('final_output_adapter'),
        })
    return {
        'schema_version': 'dci-model-harness-probe-v1', 'success': True, 'synthetic': True,
        'model_key': manifest['model']['model_key'],
        'backend_manifest_sha256': sha256_file(args.backend_manifest),
        'generation_config': dict(gen_cfg),
        'harness_source_sha256': {str(path.relative_to(ROOT)): sha256_file(path) for path in (
            ROOT / 'pi-dci/scripts/dci-run.ts', ROOT / 'pi-dci/scripts/adapters/inspect-bridge.ts',
            ROOT / 'dci_bench/tasks/mteb_llm_retrieval.py',
            ROOT / 'scripts/eval/inspect_local_runtime.py', Path(__file__).resolve())},
        'concurrency': args.concurrency, 'sample_timeout_seconds': args.sample_timeout_seconds,
        'elapsed_seconds': time.monotonic() - started,
        'model_requests': sum(record['model_requests'] for record in records),
        'retrieval_quality_measured': False,
        'agent_runtime': runtime.identity if runtime else None, 'samples': records,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend-manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--runtime-config', type=Path)
    parser.add_argument('--concurrency', type=int, default=4, choices=range(1, 17))
    parser.add_argument('--bridge-port', type=int, default=29331)
    parser.add_argument('--sample-timeout-seconds', type=int, default=600)
    parser.add_argument('--api-key', default=os.environ.get('DCI_API_KEY') or os.environ.get('OPENAI_API_KEY') or 'inspect')
    args = parser.parse_args(argv)
    if args.sample_timeout_seconds <= 0:
        parser.error('--sample-timeout-seconds must be positive')
    if os.environ.get('DCI_PROTOCOL_PROFILE') not in (None, 'document-pool-v2-lite'):
        parser.error('model harness probe requires document-pool-v2-lite')
    # Set the profile before importing either Python generation settings or Pi.
    os.environ['DCI_PROTOCOL_PROFILE'] = 'document-pool-v2-lite'
    os.environ['DCI_EVALUATION_TRACK'] = 'document'
    no_proxy = ','.join(filter(None, (os.environ.get('NO_PROXY'), os.environ.get('no_proxy'),
                                    'localhost,127.0.0.1,::1')))
    os.environ['NO_PROXY'] = os.environ['no_proxy'] = no_proxy
    args.output = args.output.resolve()
    args.backend_manifest = args.backend_manifest.resolve()
    if args.runtime_config is not None:
        args.runtime_config = args.runtime_config.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    # Synthetic acceptance needs no repository Git inventory. The benchmark
    # separately binds the complete source fingerprint before dispatch.
    os.chdir(args.output)
    from dci_bench.results.protocol import write_json_atomic
    try:
        result = run_probe(args)
    except (RuntimeError, ValueError, OSError) as error:
        result = {'schema_version': 'dci-model-harness-probe-v1', 'success': False,
                  'synthetic': True, 'retrieval_quality_measured': False,
                  'error': {'kind': type(error).__name__, 'message': str(error)}}
        write_json_atomic(args.output / 'result.json', result)
        print(json.dumps(result), flush=True)
        return 2
    write_json_atomic(args.output / 'result.json', result)
    print(json.dumps(result), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
