"""Cost gates and paired statistics for the bilingual Lite/Full benchmark.

This module has no model/backend imports. Missing usage is never free usage.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
import math
import random
from statistics import mean

from dci_bench.data.benchmark_v2 import TASK_IDS

TIERS = {'lite': 200, 'full': 1000}
METRICS = ('recall_at_10', 'precision_at_10', 'f1_at_10', 'ndcg_at_10', 'r_precision', 'oracle_k_f1')


def fingerprint(value: object) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _runtime_record(value: Mapping | None) -> dict | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError('agent_runtime must be an object')
    return dict(value)


def _expected_report_runtime(reports: Mapping[int, dict], expected: Mapping | None) -> dict | None:
    normalized = _runtime_record(expected)
    if normalized is not None:
        return normalized
    records = [report.get('agent_runtime') for report in reports.values()]
    if not any(record is not None for record in records):
        return None
    if any(not isinstance(record, Mapping) for record in records):
        raise ValueError('calibration reports have inconsistent agent_runtime identities')
    baseline = dict(records[0])
    if any(dict(record) != baseline for record in records[1:]):
        raise ValueError('calibration reports have inconsistent agent_runtime identities')
    return baseline


def _validate_report_runtime(
    report: Mapping,
    expected: Mapping | None,
    *,
    label: str,
) -> dict | None:
    """Validate the report identity and every normalized sample identity."""

    report_runtime = report.get('agent_runtime')
    if report_runtime is not None and not isinstance(report_runtime, Mapping):
        raise ValueError(f'{label} agent_runtime must be an object')
    report_runtime = _runtime_record(report_runtime)
    if expected is not None:
        if report_runtime != dict(expected):
            raise ValueError(f'{label} agent_runtime mismatch')
        expected_runtime = dict(expected)
    else:
        expected_runtime = report_runtime
    for sample in report.get('samples', []):
        sample_runtime = sample.get('agent_runtime')
        if sample_runtime is not None and not isinstance(sample_runtime, Mapping):
            raise ValueError(f'{label} sample agent_runtime must be an object')
        sample_runtime = _runtime_record(sample_runtime)
        if expected_runtime is None:
            if sample_runtime is not None:
                raise ValueError(f'{label} sample agent_runtime has no report identity')
        elif sample_runtime != expected_runtime:
            raise ValueError(f'{label} sample agent_runtime mismatch')
    return expected_runtime


@dataclass(frozen=True)
class PriceQuote:
    model_key: str
    as_of: str
    source: str
    input_per_million: float
    output_per_million: float
    cache_read_per_million: float
    cache_write_per_million: float

    @classmethod
    def from_dict(cls, value: dict) -> 'PriceQuote':
        if value.get('currency') != 'CNY':
            raise ValueError('price quote must use CNY (record the FX conversion in source)')
        for key in ('model_key', 'as_of', 'source'):
            if not isinstance(value.get(key), str) or not value[key].strip():
                raise ValueError(f'price quote requires {key}')
        fields = ('input_per_million', 'output_per_million', 'cache_read_per_million', 'cache_write_per_million')
        for key in fields:
            if type(value.get(key)) not in (float, int) or not math.isfinite(value[key]) or value[key] < 0:
                raise ValueError(f'price quote requires a finite nonnegative {key}')
        return cls(**{key: value[key] for key in ('model_key', 'as_of', 'source', *fields)})

    def cost(self, usage: dict) -> dict:
        if usage.get('available') is not True:
            return {'cost_cny': None, 'basis': 'usage_unavailable'}
        for key in ('input_tokens', 'output_tokens'):
            if type(usage.get(key)) is not int or usage[key] < 0:
                raise ValueError(f'usage requires nonnegative integer {key}')
        cached = usage.get('cache_read_tokens')
        written = usage.get('cache_write_tokens')
        if cached is None or written is None:
            rate = max(self.input_per_million, self.cache_read_per_million, self.cache_write_per_million)
            value = usage['input_tokens'] * rate + usage['output_tokens'] * self.output_per_million
            return {'cost_cny': value / 1_000_000, 'basis': 'upper_bound_cache_breakdown_unavailable'}
        if any(type(v) is not int or v < 0 for v in (cached, written)) or cached + written > usage['input_tokens']:
            raise ValueError('cache usage must be a nonnegative subset of input tokens')
        value = ((usage['input_tokens'] - cached - written) * self.input_per_million +
                 cached * self.cache_read_per_million + written * self.cache_write_per_million +
                 usage['output_tokens'] * self.output_per_million)
        return {'cost_cny': value / 1_000_000, 'basis': 'provider_usage_times_pinned_quote'}

    def reservation(self, count: int, token_budget: int) -> float:
        """Conservative batch reservation; retries are disabled by the v2 runner."""
        return count * token_budget * max(self.input_per_million, self.output_per_million,
                                         self.cache_read_per_million, self.cache_write_per_million) / 1_000_000


def cost_gate(*, execution_count: int, calibration: dict | None, mode: str,
              price: PriceQuote | None = None, budget_cny: float = 1000,
              hours: float | None = None, reserve_fraction: float = .2) -> dict:
    if mode not in ('local', 'api') or execution_count <= 0:
        raise ValueError('invalid cost gate mode or execution count')
    if (not 0 <= reserve_fraction < 1 or not math.isfinite(budget_cny)
            or budget_cny <= 0 or (hours is not None and (not math.isfinite(hours) or hours <= 0))):
        raise ValueError('invalid cost limits')
    failures = []
    projections = {}
    if not calibration or calibration.get('measured') is not True:
        failures.append('measured calibration required')
    elif mode == 'local':
        throughput = calibration.get('queries_per_hour')
        if type(throughput) not in (int, float) or not math.isfinite(throughput) or throughput <= 0:
            failures.append('positive measured throughput required')
        else:
            projected = execution_count / throughput / (1 - reserve_fraction)
            projections['wall_hours_with_reserve'] = projected
            if hours is not None and projected > hours:
                failures.append('projected wall time exceeds limit')
    else:
        if price is None:
            failures.append('pinned price quote required')
        else:
            estimate = price.cost(calibration.get('mean_usage', {}))
            if estimate['cost_cny'] is None:
                failures.append('measured token usage required')
            else:
                projected = execution_count * estimate['cost_cny']
                projections.update(formal_cost_cny=projected, basis=estimate['basis'])
                if projected > budget_cny * (1 - reserve_fraction):
                    failures.append('projected cost exceeds formal allocation')
    return {'passed': not failures, 'failures': failures, 'projections': projections,
            'execution_count': execution_count, 'limits': {'hours': hours, 'budget_cny': budget_cny,
                                                         'reserve_fraction': reserve_fraction}}


def _metric(sample: dict, metric: str) -> float:
    if not sample['valid']:
        return 0.0
    value = sample['metrics'][metric]
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f'invalid {metric}')
    return float(value)


def _available_metrics(samples: list[dict]) -> tuple[str, ...]:
    if not samples:
        return ()
    return tuple(
        metric for metric in METRICS
        if all(isinstance(sample.get('metrics'), Mapping) and metric in sample['metrics']
               for sample in samples)
    )


def _trajectory_stats(samples: list[dict]) -> dict:
    values = [sample.get('trajectory_tokens') for sample in samples]
    if any(value is not None and (type(value) is not int or value < 0) for value in values):
        raise ValueError('trajectory_tokens must be a nonnegative integer or null')
    available = [value for value in values if value is not None]
    ordered = sorted(available)
    percentile = lambda probability: (
        ordered[min(len(ordered) - 1, math.ceil(probability * len(ordered)) - 1)]
        if ordered else None
    )
    return {
        'available_count': len(available),
        'missing_count': len(values) - len(available),
        'sum': sum(available) if available else None,
        'mean': mean(available) if available else None,
        'min': min(available) if available else None,
        'p50': percentile(.50),
        'p95': percentile(.95),
        'max': max(available) if available else None,
    }


def _trajectory_method(samples: list[dict]) -> str | None:
    methods = set()
    for sample in samples:
        tokens = sample.get('trajectory_tokens')
        method = sample.get('trajectory_token_method')
        if tokens is None:
            if method is not None:
                raise ValueError('trajectory_token_method requires trajectory_tokens')
            continue
        if method != 'final_request_input_plus_output':
            raise ValueError('trajectory_token_method is unsupported')
        methods.add(method)
    if len(methods) > 1:
        raise ValueError('samples use inconsistent trajectory token methods')
    return next(iter(methods), None)


def paired_interval(left: list[dict], right: list[dict] | None, *, metric: str,
                    replicates: int = 2000, seed: int = 42) -> dict:
    """Equal-task macro bootstrap; shared group weights preserve query pairing.

    Positive exponential cluster weights avoid empty cells when a family spans
    tasks/languages. Tiers are evaluated separately, never counted as new queries.
    """
    key = lambda row: (row['task_id'], row['query_id'], row['tier'])
    lhs = {key(row): row for row in left}
    rhs = {key(row): row for row in right} if right is not None else None
    if len(lhs) != len(left) or (rhs is not None and (len(rhs) != len(right) or set(lhs) != set(rhs))):
        raise ValueError('paired statistics require unique identical query/task/tier IDs')
    if not lhs or replicates < 100 or len({row['tier'] for row in left}) != 1:
        raise ValueError('bootstrap requires one nonempty tier and at least 100 replicates')
    cells = defaultdict(list)
    for identity, sample in lhs.items():
        group = sample['group_id']
        if rhs is not None and rhs[identity]['group_id'] != group:
            raise ValueError('paired query groups differ')
        difference = _metric(sample, metric) - (_metric(rhs[identity], metric) if rhs is not None else 0)
        cells[sample['task_id']].append((group, difference))
    groups = sorted({group for rows in cells.values() for group, _ in rows})
    rng = random.Random(seed)
    estimates = []
    for _ in range(replicates):
        weights = {group: rng.expovariate(1) for group in groups}
        estimates.append(mean(sum(weights[g] * v for g, v in rows) / sum(weights[g] for g, _ in rows)
                              for rows in cells.values()))
    estimates.sort()
    return {'estimate': mean(mean(value for _, value in rows) for rows in cells.values()),
            'interval_95': [estimates[int(.025 * replicates)], estimates[min(replicates - 1, int(.975 * replicates))]],
            'method': 'paired_cluster_multiplier_bootstrap', 'replicates': replicates,
            'seed': seed, 'groups': len(groups), 'cells': len(cells)}


def summarize(samples: list[dict], *, expected_tasks: list[str], elapsed_seconds: float,
              price: PriceQuote | None = None,
              agent_runtime: Mapping | None = None) -> dict:
    identities = [(row['task_id'], row['tier'], row['query_id']) for row in samples]
    if len(set(identities)) != len(identities):
        raise ValueError('duplicate executed sample')
    tiers = {}
    for tier in TIERS:
        selected = [row for row in samples if row['tier'] == tier]
        present = {row['task_id'] for row in selected}
        complete = present == set(expected_tasks)
        available_metrics = _available_metrics(selected)
        tiers[tier] = {'samples': len(selected), 'represented_tasks': len(present), 'coverage_complete': complete,
                       'macro': {metric: paired_interval(selected, None, metric=metric) for metric in available_metrics}
                       if complete and selected else None}
        tier_costs = [price.cost(row['usage'])['cost_cny'] for row in selected] if price else []
        durations = sorted(row['wall_seconds'] for row in selected if row.get('wall_seconds') is not None)
        valid_rows = [row for row in selected if row.get('valid')]
        returned_ks = [
            float(row['metrics']['returned_k'])
            for row in valid_rows
            if isinstance(row.get('metrics'), Mapping) and 'returned_k' in row['metrics']
        ]
        gold_ks = [
            float(row['metrics']['gold_k'])
            for row in selected
            if isinstance(row.get('metrics'), Mapping) and 'gold_k' in row['metrics']
        ]
        tiers[tier].update(
            valid=sum(row['valid'] for row in selected),
            failure_rate=mean(not row['valid'] for row in selected) if selected else None,
            avg_k=mean(returned_ks) if returned_ks else None,
            avg_gold_k=mean(gold_ks) if gold_ks else None,
            cost_cny=sum(tier_costs) if tier_costs and all(cost is not None for cost in tier_costs) else None,
            trajectory_tokens=_trajectory_stats(selected),
            trajectory_token_method=_trajectory_method(selected),
            total_query_seconds=sum(durations), mean_query_seconds=mean(durations) if durations else None,
            p95_query_seconds=durations[min(len(durations) - 1, math.ceil(.95 * len(durations)) - 1)] if durations else None)
        task_scores = {task: {metric: mean(_metric(row, metric) for row in selected if row['task_id'] == task)
                              for metric in available_metrics} for task in sorted(present)}
        tiers[tier]['task_diagnostics'] = task_scores
        for dimension, component in (('domain', 0), ('language', 1)):
            groups = defaultdict(list)
            for task, scores in task_scores.items():
                groups[task.rsplit('_', 1)[component]].append(scores)
            tiers[tier][dimension + '_diagnostics'] = {
                group: {metric: mean(scores[metric] for scores in values) for metric in available_metrics}
                for group, values in sorted(groups.items())}
    costs = [price.cost(row['usage']) for row in samples] if price else []
    times = sorted(row['wall_seconds'] for row in samples if row.get('wall_seconds') is not None)
    available = bool(samples) and all(row['usage'].get('available') is True for row in samples)
    mean_usage = {'available': available}
    if available:
        # Preserve integer units for the pricing interface; round up projections.
        for name in ('input_tokens', 'output_tokens', 'cache_read_tokens', 'cache_write_tokens'):
            values = [row['usage'].get(name) for row in samples]
            mean_usage[name] = math.ceil(mean(values)) if all(value is not None for value in values) else None
        if mean_usage['cache_read_tokens'] is not None and mean_usage['cache_write_tokens'] is not None:
            mean_usage['input_tokens'] = max(mean_usage['input_tokens'],
                                            mean_usage['cache_read_tokens'] + mean_usage['cache_write_tokens'])
    stages = defaultdict(list)
    for row in samples:
        for name, value in row.get('stage_timing', {}).items():
            if name.endswith('_seconds') and type(value) in (int, float):
                stages[name].append(value)
    summary = {'schema_version': 'dci-benchmark-v2-summary', 'samples': samples, 'tiers': tiers,
            'completed': len(samples), 'valid': sum(row['valid'] for row in samples),
            'failure_rate': mean(not row['valid'] for row in samples) if samples else None,
            'measured': bool(samples) and elapsed_seconds > 0,
            'elapsed_seconds': elapsed_seconds,
            'queries_per_hour': len(samples) * 3600 / elapsed_seconds if elapsed_seconds > 0 else None,
            'p50_seconds': times[len(times) // 2] if times else None,
            'p95_seconds': times[min(len(times) - 1, math.ceil(.95 * len(times)) - 1)] if times else None,
            'mean_usage': mean_usage,
            'cost_cny': sum(row['cost_cny'] for row in costs) if costs and all(row['cost_cny'] is not None for row in costs) else None,
            'cost_basis': sorted({row['basis'] for row in costs}),
            'trajectory_tokens': _trajectory_stats(samples),
            'trajectory_token_method': _trajectory_method(samples),
            'stage_seconds': {name: {'mean': mean(values), 'total': sum(values), 'samples': len(values)}
                              for name, values in sorted(stages.items())},
            'gpu_utilization': None}
    runtime_record = _runtime_record(agent_runtime)
    if runtime_record is not None:
        if any(row.get('agent_runtime') != runtime_record for row in samples):
            raise ValueError('summary samples have inconsistent agent_runtime identities')
        summary['agent_runtime'] = runtime_record
    return summary


def validate_complete_report(
    report: dict,
    *,
    split: str,
    expected_agent_runtime: Mapping | None = None,
) -> None:
    """Validate the query matrix at the report ingestion boundary."""
    _validate_report_runtime(report, expected_agent_runtime, label=f'{split} report')
    size = {'dev': 10, 'test': 50}[split]
    samples = report['samples']
    cells = defaultdict(set)
    for sample in samples:
        cells[(sample['task_id'], sample['tier'])].add(sample['query_id'])
    tasks = {task for task, _ in cells}
    if (report.get('split') != split or report.get('complete_scope') is not True
            or len(samples) != 40 * size or report.get('completed') != len(samples)
            or tasks != set(TASK_IDS) or len(cells) != 40
            or any(len(ids) != size for ids in cells.values())
            or {tier for _, tier in cells} != set(TIERS)
            or any(cells[(task, 'lite')] != cells[(task, 'full')] for task in tasks)
            or report.get('valid') != sum(sample['valid'] for sample in samples)):
        raise ValueError(f'{split} report must cover 20 tasks x 2 tiers x {size} paired queries')


def select_budget(reports: dict[int, dict], *, agent_runtime: Mapping | None = None) -> dict:
    if set(reports) != {32000, 64000, 96000}:
        raise ValueError('calibration requires 32k, 64k and 96k reports')
    baseline = reports[96000]
    if any(report['completed'] != 400 or report.get('split') != 'dev'
           or report.get('measured') is not True for report in reports.values()):
        raise ValueError('each calibration arm requires the complete measured 400-execution dev set')
    expected_runtime = _expected_report_runtime(reports, agent_runtime)
    for budget, report in reports.items():
        if report.get('token_budget') != budget or report.get('complete_scope') is not True:
            raise ValueError('calibration budget/scope mismatch')
        validate_complete_report(report, split='dev', expected_agent_runtime=expected_runtime)
    for field in ('selection_sha256', 'backend_sha256', 'source_fingerprint', 'concurrency'):
        if not baseline.get(field) or any(report.get(field) != baseline[field] for report in reports.values()):
            raise ValueError(f'calibration {field} mismatch')
    candidates = []
    for budget in (32000, 64000, 96000):
        report = reports[budget]
        deltas = {}
        for tier in TIERS:
            left = [row for row in report['samples'] if row['tier'] == tier]
            right = [row for row in baseline['samples'] if row['tier'] == tier]
            deltas[tier] = paired_interval(left, right, metric='recall_at_10')
        passed = (report['valid'] / report['completed'] >= .99
                  and all(d['estimate'] >= -.02 for d in deltas.values()))
        candidates.append({'budget': budget, 'passed': passed, 'recall_deltas': deltas})
    chosen = next((row['budget'] for row in candidates if row['passed']), None)
    result = {
        'selected_budget': chosen,
        'candidates': candidates,
        'interpretation': 'Development selection only; intervals do not establish equivalence.',
    }
    if expected_runtime is not None:
        result['agent_runtime'] = expected_runtime
    return result


def compare_concurrency(reports: dict[int, dict], *, agent_runtime: Mapping | None = None) -> dict:
    """Rank measured 4/8/16 trials; expose utilization instead of inventing a target."""
    if set(reports) != {4, 8, 16}:
        raise ValueError('concurrency comparison requires 4, 8 and 16 reports')
    baseline = reports[4]
    expected_runtime = _expected_report_runtime(reports, agent_runtime)
    identities = {(s['task_id'], s['tier'], s['query_id']) for s in baseline['samples']}
    candidates = []
    for concurrency, report in sorted(reports.items()):
        _validate_report_runtime(report, expected_runtime, label='concurrency report')
        for field in ('selection_sha256', 'backend_sha256', 'source_fingerprint', 'token_budget', 'split'):
            if not baseline.get(field) or report.get(field) != baseline[field]:
                raise ValueError('concurrency trials differ in ' + field)
        if (report.get('split') != 'dev' or report.get('concurrency') != concurrency
                or report.get('measured') is not True or report.get('completed') != len(identities)
                or {(s['task_id'], s['tier'], s['query_id']) for s in report['samples']} != identities):
            raise ValueError('concurrency trials require matching measured dev samples')
        throughput, p95 = report['queries_per_hour'], report['p95_seconds']
        eligible = report['failure_rate'] <= .01 and throughput is not None and throughput > 0
        candidates.append({'concurrency': concurrency, 'eligible': eligible,
                           'queries_per_hour': throughput, 'p95_seconds': p95,
                           'failure_rate': report['failure_rate'], 'gpu_utilization': report['gpu_utilization']})
    eligible = [row for row in candidates if row['eligible']]
    chosen = max(eligible, key=lambda row: (row['queries_per_hour'], -row['concurrency'])) if eligible else None
    result = {
        'selected_concurrency': chosen['concurrency'] if chosen else None,
        'candidates': candidates,
        'complete_scope': all(report.get('complete_scope') is True for report in reports.values()),
        'interpretation': 'Highest observed completion throughput among trials with <=1% failures. P95 is descriptive only. '
                          'GPU values describe the driver metric; inspect sharing/MIG before interpreting them.',
    }
    if expected_runtime is not None:
        result['agent_runtime'] = expected_runtime
    return result
