#!/usr/bin/env python3
"""Remove the reviewed redundant artifacts after suite acceptance, with receipts."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess

from build_suite import DATA, DEFAULT_OUTPUT, EVIDENCE, REPO, read, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    completed_download = DATA.parent / 'raw_data/nlpcc2026_task10_science_20261123/79246231d1d7463424634ac3629c2dc56ae64de8'
    targets = {
        DATA / 'enterprise_zh_hymt3_20261202/prepared-invalid-token-count': 'Rejected preparation superseded by prepared/',
        DATA / 'enterprise_zh_hymt3_20261202/runtime-cache': 'Regenerable Triton and compiled kernel cache',
        DATA / 'neuclirtech_zh_pilot_20261201/kalm_embedding_cache': 'Regenerable embedding cache; ranking results retained',
        DATA / '.benchmark_v2_20261203_20tasks_v1-sw4i1a3v': 'This run failed staging audit; corrected build supersedes it',
        completed_download / '.download_parts': 'Completed download range fragments; all 35 final files hash-verified',
    }
    empty_dirs = [DATA / path for path in (
        'benchmark_gapfill_20261031_v1/source/.staging', 'dci_expansion_20261014_v1/.staging',
        'pipeline_caches', 'pipeline_dci_v1/.staging', 'pipeline_pool_runs')]
    protected = [Path(path) for path in read(EVIDENCE / 'protected-before.json')]
    previous = read(REPO / 'results/maintenance/eval-data-cleanup-20261202-hy-mt3/protected-before.json')
    protected += [Path(path) for path in previous['corpora']]
    protected += [DEFAULT_OUTPUT]
    if (EVIDENCE / 'suite-validation.json').exists():
        protected += [Path(path) for path in read(EVIDENCE / 'suite-validation.json')['corpus_locations']]
    rows = []
    for path, reason in targets.items():
        assert path.is_relative_to(DATA.parent) and path != DATA.parent and not path.is_symlink(), path
        assert not any(p == path or p.is_relative_to(path) or path.is_relative_to(p) for p in protected), path
        assert path.is_dir(), path
        files = []
        for item in sorted(path.rglob('*')):
            assert not item.is_symlink(), item
            if item.is_file():
                info = item.stat()
                files.append({'path': str(item), 'bytes': info.st_size, 'allocated_bytes': info.st_blocks * 512,
                              'mtime_ns': info.st_mtime_ns, 'nlink': info.st_nlink})
        rows.append({'path': str(path), 'reason': reason, 'files': files,
                     'logical_bytes': sum(f['bytes'] for f in files),
                     'allocated_bytes': sum(f['allocated_bytes'] for f in files)})
    plan_path = EVIDENCE / 'cleanup-plan.json'
    if not args.apply:
        assert not plan_path.exists(), 'Keep the reviewed plan immutable'
        write(plan_path, {'targets': rows, 'empty_dirs': [str(p) for p in empty_dirs],
                         'disk_free_before': shutil.disk_usage(DATA).free})
        print({row['path']: row['logical_bytes'] for row in rows})
        return

    plan = read(plan_path)
    assert rows == plan['targets'], 'Targets changed since review'
    assert read(EVIDENCE / 'suite-validation.json')['status'] == 'passed'
    assert read(EVIDENCE / 'download-source-verified.json')['status'] == 'passed'
    assert len(read(EVIDENCE / 'build.json')['audit']['ready_tasks']) == 20
    # A process can exit between listing /proc and reading its descriptors.
    readers = []
    for process in Path('/proc').iterdir():
        if not process.name.isdecimal():
            continue
        links = [process / 'cwd', *list((process / 'fd').glob('*'))]
        for link in links:
            try:
                destination = Path(os.readlink(link))
            except (FileNotFoundError, ProcessLookupError, PermissionError):
                continue
            if any(destination == target or destination.is_relative_to(target) for target in targets):
                readers.append({'pid': process.name, 'path': str(destination)})
    assert not readers, readers
    receipts = EVIDENCE / 'removed-artifact-receipts'
    receipts.mkdir(parents=True, exist_ok=True)
    shutil.copy2(completed_download / 'download_receipt.json', receipts / 'nlpcc-download-receipt.json')
    for row in rows:
        path = Path(row['path'])
        for name in ('REJECTED.json', 'manifest.json', 'benchmark-manifest.json', 'assembly_inputs.json', 'config.json'):
            if (path / name).is_file():
                destination = receipts / path.name / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path / name, destination)
    processes = subprocess.run(['ps', '-eo', 'pid,etime,args'], text=True, capture_output=True, check=True)
    (EVIDENCE / 'cleanup-process-snapshot.txt').write_text(processes.stdout)
    deleted = []
    for row in rows:
        shutil.rmtree(row['path'])
        deleted.append(row['path'])
        write(EVIDENCE / 'cleanup-progress.json', {'deleted': deleted})
    removed_empty = []
    for path in empty_dirs:
        if path.is_dir() and not any(path.iterdir()):
            path.rmdir()
            removed_empty.append(str(path))
    write(EVIDENCE / 'cleanup-result.json', {
        'status': 'completed', 'deleted': deleted, 'empty_dirs_removed': removed_empty,
        'file_count': sum(len(row['files']) for row in rows),
        'logical_bytes_removed': sum(row['logical_bytes'] for row in rows),
        'allocated_file_bytes_removed': sum(row['allocated_bytes'] for row in rows),
        'disk_free_after': shutil.disk_usage(DATA).free,
        'open_readers_at_deletion': readers,
        'boundary': 'File-accounted removal; shared filesystem free-space changes also include other users. Cache recomputation is required for future reruns.'})
    print(read(EVIDENCE / 'cleanup-result.json'))


if __name__ == '__main__':
    main()
