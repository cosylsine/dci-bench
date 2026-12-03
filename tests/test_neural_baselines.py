"""Regressions for pool isolation, full scoring, temporary indexes, and resume."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import run_neural_baselines as baseline


@pytest.fixture
def pool_job(tmp_path):
    pool = tmp_path / 'suite'
    metadata = pool / 'metadata' / 'argumentation_en'
    corpus = pool / 'workspaces' / 'argumentation_en' / 'corpus'
    metadata.mkdir(parents=True)
    corpus.mkdir(parents=True)
    ids = [f'd{i:06d}' for i in range(201)]
    inventory = {}
    files = {}
    for i, doc in enumerate(ids):
        text = f'# Title {i}\n\nFull document body {i}.\n'.encode()
        (corpus / f'{doc}.md').write_bytes(text)
        inventory[f'{doc}.md'] = dict(alias=doc, bytes=len(text), sha256=hashlib.sha256(text).hexdigest())
        files[doc] = f'{doc}.md'
    candidates = {'q0': {'candidate_doc_ids': ids[:200]}, 'q1': {'candidate_doc_ids': ids[1:]}}
    for name, value in [('candidate_pools.json', {'pools': candidates}),
                        ('file_inventory.json', inventory), ('doc_id_files.json', files),
                        ('qrels.json', {'q0': {ids[0]: 1}, 'q1': {ids[-1]: 2}})]:
        (metadata / name).write_text(json.dumps(value))
    (metadata / 'queries.jsonl').write_text('\n'.join(json.dumps(dict(_id=q, text=q)) for q in candidates))
    return dict(task_id='argumentation_en', tier='lite', pool=str(pool), capacity=200,
                query_ids=['q0', 'q1'], task_instruction='Retrieve counterarguments to the query argument.')


class RecordingBackend:
    def __init__(self, fail_query=None):
        self.indexes = []
        self.scored = []
        self.released = 0
        self.fail_query = fail_query
        self.last_query_stats = {'truncated': False}

    def index_documents(self, documents, directory, count):
        self.indexes.append(list(documents))
        assert len(self.indexes[-1]) == count
        (directory / 'temporary-index').write_bytes(b'large index placeholder')
        return {'documents': count}

    def score(self, query, ids, instruction):
        assert instruction == 'Retrieve counterarguments to the query argument.'
        if query == self.fail_query:
            raise RuntimeError('specific regression fixture failure')
        self.scored.append((query, list(ids)))
        return [float(int(alias[1:])) for alias in ids]

    def release_index(self):
        self.released += 1


def test_union_preencoding_with_independent_full_pool_scores(pool_job, tmp_path):
    backend = RecordingBackend()
    result = baseline.evaluate_job(pool_job, backend=backend, output=tmp_path / 'out',
                                   identity='identity', cache_root=tmp_path / 'cache')
    assert len(backend.indexes) == 1
    assert len(backend.indexes[0]) == 201
    assert '# Title' in backend.indexes[0][0][1]
    assert [len(ids) for _, ids in backend.scored] == [200, 200]
    assert result['results'][0]['ranked_doc_ids'][0] == 'd000199'
    assert result['results'][1]['ranked_doc_ids'][0] == 'd000200'
    assert all(len(row['ranked_doc_ids']) == 10 for row in result['results'])
    assert result['results'][0]['metrics']['recall_at_10'] == 0
    assert result['results'][1]['metrics']['f1_at_10'] == pytest.approx(2 / 11)
    assert backend.released == 1
    assert list((tmp_path / 'cache').iterdir()) == []


def test_resume_skips_saved_queries_and_keeps_completed_samples(pool_job, tmp_path):
    output = tmp_path / 'out'
    cache = tmp_path / 'cache'
    first = RecordingBackend(fail_query='q1')
    with pytest.raises(RuntimeError, match='specific regression'):
        baseline.evaluate_job(pool_job, backend=first, output=output, identity='same', cache_root=cache)
    assert first.released == 1
    assert list(cache.iterdir()) == []
    saved = list((output / 'samples').rglob('*.json'))
    assert len(saved) == 1
    before = saved[0].read_bytes()
    second = RecordingBackend()
    result = baseline.evaluate_job(pool_job, backend=second, output=output, identity='same', cache_root=cache)
    assert [query for query, _ in second.scored] == ['q1']
    assert len(second.indexes[0]) == 200
    assert saved[0].read_bytes() == before
    assert len(result['results']) == 2
    third = RecordingBackend()
    baseline.evaluate_job(pool_job, backend=third, output=output, identity='same', cache_root=cache)
    assert third.indexes == []
    assert third.scored == []


def test_resume_rejects_changed_identity(pool_job, tmp_path):
    output = tmp_path / 'out'
    baseline.evaluate_job(pool_job, backend=RecordingBackend(), output=output,
                          identity='old', cache_root=tmp_path / 'cache')
    with pytest.raises(ValueError, match='identity/hash'):
        baseline.evaluate_job(pool_job, backend=RecordingBackend(), output=output,
                              identity='new', cache_root=tmp_path / 'cache')


def test_corpus_content_is_verified_before_encoding(pool_job, tmp_path):
    path = Path(pool_job['pool']) / 'workspaces/argumentation_en/corpus/d000000.md'
    path.write_text('modified user data')
    backend = RecordingBackend()
    with pytest.raises(ValueError, match='Candidate content mismatch'):
        baseline.evaluate_job(pool_job, backend=backend, output=tmp_path / 'out',
                              identity='id', cache_root=tmp_path / 'cache')
    assert backend.scored == []
    assert backend.released == 1
    assert list((tmp_path / 'cache').iterdir()) == []


@pytest.mark.parametrize('scores', [[1.0], [float('nan')] * 12, [float('inf')] * 12])
def test_incomplete_or_nonfinite_scores_are_rejected(scores):
    with pytest.raises(ValueError, match='every candidate'):
        baseline.rank_top10([f'd{i:02}' for i in range(12)], scores)


def test_top10_ties_use_document_alias():
    ids = [f'd{i:02}' for i in reversed(range(15))]
    ranking, values = baseline.rank_top10(ids, [0] * 15)
    assert ranking == sorted(ids)[:10]
    assert values == [0] * 10


def test_macro_aggregation_weights_task_tier_cells_equally():
    rows = [dict(task_id=task, tier='lite', metrics={name: score for name in baseline.METRICS})
            for task, count, score in [('argumentation_en', 10, 1.0), ('finance_zh', 1, 0.0)]
            for _ in range(count)]
    assert baseline.aggregate(rows)['f1_at_10'] == .5


def test_published_scope_is_18_tasks_en10_zh8():
    assert len(baseline.TASKS18) == 18
    assert sum(task.endswith('_en') for task in baseline.TASKS18) == 10
    assert sum(task.endswith('_zh') for task in baseline.TASKS18) == 8


def test_controller_seals_and_resumes_each_model_independently(pool_job, tmp_path, monkeypatch):
    """Exercise the complete controller with a CPU worker, including final seals."""
    calls = []

    def cpu_worker(plan, model_name, worker_id, output, identity):
        calls.append(model_name)
        baseline.evaluate_job(pool_job, backend=RecordingBackend(), output=output,
                              identity=identity, cache_root=output / 'cache' / str(worker_id))

    class InlineProcess:
        def __init__(self, target, args):
            self.target, self.args = target, args
            self.exitcode = None
            self.pid = None

        def start(self):
            self.pid = 1
            self.target(*self.args)
            self.exitcode = 0

        def is_alive(self):
            return False

        def join(self, timeout=None):
            pass

    monkeypatch.setattr(baseline, 'gpu_worker', cpu_worker)
    monkeypatch.setattr(baseline.multiprocessing, 'get_context',
                        lambda _: SimpleNamespace(Process=InlineProcess))
    pool_job['estimated_work'] = {name: 100 for name in baseline.MODELS}
    plan = dict(jobs=[pool_job], models={name: {'config': {'name': name}} for name in baseline.MODELS},
                gpu_ids=['0'], assignments={name: [['argumentation_en-lite']] for name in baseline.MODELS},
                selected_tasks=['argumentation_en'], tiers=['lite'], split='test',
                selection_sha256='frozen', execution_count_per_model=2)
    output = tmp_path / 'run'
    summary = baseline.execute_model(plan, baseline.MODELS[0], output, resume=False)
    assert summary['execution_count'] == 2
    assert summary['overall']['f1_at_10'] == pytest.approx(1 / 11)
    seal = json.loads((output / baseline.MODELS[0] / '_COMPLETE').read_text())
    assert any(path.startswith('index-audits/') for path in seal['artifacts_sha256'])
    # Switching from both-model launch to a single-model resume changes only scheduling.
    solo_plan = {**plan, 'models': {baseline.MODELS[0]: plan['models'][baseline.MODELS[0]]},
                 'jobs': [{**pool_job, 'estimated_work': {baseline.MODELS[0]: 999}}]}
    assert baseline.execute_model(solo_plan, baseline.MODELS[0], output, resume=True) == summary
    assert calls == [baseline.MODELS[0]]
    with pytest.raises(ValueError, match='Existing output'):
        baseline.execute_model(plan, baseline.MODELS[0], output, resume=False)
    seal_path = output / baseline.MODELS[0] / '_COMPLETE'
    broken_seal = {**seal, 'artifacts_sha256': {}}
    seal_path.write_text(json.dumps(broken_seal))
    with pytest.raises(ValueError, match='Incomplete completion seal'):
        baseline.execute_model(plan, baseline.MODELS[0], output, resume=True)
    seal_path.write_text(json.dumps(seal))
    predictions = output / baseline.MODELS[0] / 'predictions.jsonl'
    predictions.write_text('tampered')
    with pytest.raises(ValueError, match='artifact hash mismatch'):
        baseline.execute_model(plan, baseline.MODELS[0], output, resume=True)
