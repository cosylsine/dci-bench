#!/usr/bin/env python3
"""Seal the accepted suite and verify protected sources after cleanup."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path

from build_suite import DEFAULT_OUTPUT, EVIDENCE, REPO, read, write, sha256_file


def main():
    suite = DEFAULT_OUTPUT
    build = read(EVIDENCE / 'build.json')
    validation = read(EVIDENCE / 'suite-validation.json')
    preflight = read(EVIDENCE / 'data-preflight/preflight.json')
    launch = read(EVIDENCE / 'data-preflight/launch.json')
    cleanup = read(EVIDENCE / 'cleanup-result.json')
    assert validation['status'] == 'passed' and cleanup['status'] == 'completed'
    assert len(build['audit']['ready_tasks']) == 20
    assert preflight['status'] == 'data_preflight_passed' and preflight['jobs'] == 40
    assert preflight['model_calls'] == 0 and not preflight['sandbox_verified']
    assert len(launch['jobs']) == 40 and sum(len(job['query_ids']) for job in launch['jobs']) == 2000
    assert read(REPO / 'configs/benchmark_v2.json') == read(suite / 'config.json')
    assert all(not Path(path).exists() for path in cleanup['deleted'])

    # Recheck every referenced candidate filename after the removals.
    available = {}
    checked_files = 0
    for row in validation['tiers']:
        corpus = Path(row['corpus'])
        if str(corpus) not in available:
            available[str(corpus)] = {entry.name for entry in os.scandir(corpus)
                                      if entry.is_file(follow_symlinks=False)}
        metadata = suite / 'tasks' / row['task'] / row['tier'] / 'metadata' / row['task']
        inventory = read(metadata / 'file_inventory.json')
        assert {Path(path).name for path in inventory} <= available[str(corpus)]
        checked_files += len(inventory)

    before = read(EVIDENCE / 'protected-before.json')
    with ThreadPoolExecutor(max_workers=8) as executor:
        actual = dict(zip(before, executor.map(lambda name: sha256_file(Path(name)), before)))
    assert actual == before, 'A protected source or report changed'
    for name, digest in read(EVIDENCE / 'download-source-verified.json')['files'].items():
        assert sha256_file(Path(name)) == digest, name
    write(EVIDENCE / 'protected-after.json', {
        'status': 'unchanged', 'file_count': len(actual),
        'baseline_sha256': sha256_file(EVIDENCE / 'protected-before.json'),
        'hashes': actual,
    })

    seal = suite / 'SHA256SUMS'
    assert not seal.exists(), 'Do not reseal an accepted suite'
    paths = sorted(path for path in suite.rglob('*') if path.is_file())
    with ThreadPoolExecutor(max_workers=8) as executor:
        hashes = list(executor.map(sha256_file, paths))
    seal.write_text(''.join(f'{digest}  {path.relative_to(suite).as_posix()}\n'
                            for path, digest in zip(paths, hashes)))
    write(EVIDENCE / 'integration-complete.json', {
        'status': 'accepted', 'suite': str(suite), 'task_count': 20,
        'languages': {'en': 10, 'zh': 10}, 'dev_queries_per_task': 10, 'test_queries_per_task': 50,
        'tiers': {'lite': 200, 'full': 1000}, 'test_executions_per_model': 2000,
        'translated_tasks': ['scientific_zh', 'enterprise_zh'],
        'suite_manifest_sha256': sha256_file(suite / 'manifest.json'),
        'preflight_launch_sha256': sha256_file(EVIDENCE / 'data-preflight/launch.json'),
        'evaluation_source_fingerprint': launch['source_fingerprint'],
        'suite_seal_sha256': sha256_file(seal), 'sealed_files': len(paths),
        'protected_files_unchanged': len(actual), 'post_cleanup_candidate_file_checks': checked_files,
        'completed_download_files_unchanged': 35,
        'runtime_workspaces_verified': 40, 'runtime_body_copies_hash_verified': 24000,
        'cpu_preflight': preflight, 'code_regression': read(EVIDENCE / 'entrypoint-review.json')['code_regression'],
        'cleanup': cleanup, 'model_calls': 0, 'sandbox_verified': False,
        'model_results_produced': False,
        'quality_boundary': 'All enterprise queries and positive documents reviewed; not a sentence-by-sentence review of every corpus document.',
    })
    print({'status': 'accepted', 'protected_files': len(actual), 'sealed_files': len(paths)})


if __name__ == '__main__':
    main()
