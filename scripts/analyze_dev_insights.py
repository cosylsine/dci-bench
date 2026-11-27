#!/usr/bin/env python3
"""Paired dev analysis: BM25 vs Qwen3.8-27B (64k/96k) vs MiniCPM5-2B (64k).

Writes docs/project-progress-20261028/dev-insights.json. Invalid LLM samples score zero;
confidence intervals are task-cluster bootstrap (20 tasks resampled, 2000 draws, seed 0).
"""
import glob, json, os, random, re, statistics as st
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    'qwen-64000': 'results/Qwen3.8-27B/benchmark-v2-full-runs/20261116T084745Z-m3OzZS/dev-64000',
    'qwen-96000': 'results/Qwen3.8-27B/benchmark-v2-full-runs/20261116T084745Z-m3OzZS/dev-96000',
    'minicpm-64000': 'results/MiniCPM5-2B/benchmark-v2-dev-64k-runs/dev64k-pos10-20261118/dev',
}
BM25 = 'results/BM25/benchmark-v2-dev-runs/20261118-pos10-default-cpu8/predictions.jsonl'
OUT = ROOT / 'docs/project-progress-20261028/dev-insights.json'
METRICS = ('recall_at_10', 'ndcg_at_10')


def load_llm(rel):
    out = {}
    for f in glob.glob(str(ROOT / rel / 'evaluation/*/*/runs/dev-*/*/result.json')):
        r = json.load(open(f))
        tier = f.split('/')[-3].removeprefix('dev-')
        fin = json.load(open(os.path.join(os.path.dirname(f), 'final.json')))
        out[(r['task'], tier, r['query_id'])] = {'result': r, 'final': fin}
    return out


def main():
    bm = {}
    for line in open(ROOT / BM25):
        r = json.loads(line)
        bm[(r['task_id'], r['tier'], r['query_id'])] = r['metrics']
    llm = {k: load_llm(v) for k, v in RUNS.items()}
    for k, d in llm.items():
        assert set(d) == set(bm), k
    tasks = sorted({k[0] for k in bm})
    rng = random.Random(0)

    paired = {}
    for name, d in llm.items():
        for tier in ('lite', 'full'):
            keys = [k for k in bm if k[1] == tier]
            for m in METRICS:
                by_task = defaultdict(list)
                for k in keys:
                    by_task[k[0]].append(d[k]['result']['metrics'][m] - bm[k][m])
                deltas = [x for t in tasks for x in by_task[t]]
                boots = sorted(st.mean([x for t in rng.choices(tasks, k=len(tasks)) for x in by_task[t]])
                               for _ in range(2000))
                paired[f'{name}/{tier}/{m}'] = {
                    'delta': st.mean(deltas), 'ci95': [boots[50], boots[1949]],
                    'win': sum(x > 1e-9 for x in deltas), 'loss': sum(x < -1e-9 for x in deltas),
                    'tie': sum(abs(x) <= 1e-9 for x in deltas)}

    per_task = {}
    for t in tasks:
        keys = [k for k in bm if k[0] == t]
        row = {'bm25': {m: st.mean(bm[k][m] for k in keys) for m in METRICS}}
        for name, d in llm.items():
            row[name] = {m: st.mean(d[k]['result']['metrics'][m] for k in keys) for m in METRICS}
            row[name]['valid'] = sum(d[k]['result']['status'] == 'success' for k in keys)
        per_task[t] = row

    mini = llm['minicpm-64000']
    failures = Counter()
    for k, x in mini.items():
        r = x['result']
        if r['status'] == 'success':
            continue
        text = (x['final'].get('raw_final_text') or '').strip()
        msg = (r.get('failure') or {}).get('message', '')
        if r['status'] == 'tool_failure':
            kind = 'missing_read_receipt'
        elif msg.startswith('Unknown document IDs'):
            kind = 'unknown_doc_id'
        elif re.search(r'name="(bash|read)"|<tool_call|<function|CDATA|\[toolCall', text):
            kind = 'tool_call_markup'
        elif '"ranked_doc_ids"' in text:
            kind = 'malformed_json_extractable' if re.search(r'd\d{6}', text) else 'malformed_json'
        else:
            kind = 'other'
        failures[f'{kind}/{k[1]}'] += 1

    def last_input(fin):
        checks = fin.get('token_checks') or []
        return checks[-1]['actual_input'] if checks else 0
    buckets = defaultdict(lambda: [0, 0])
    for x in mini.values():
        b = '<5k' if last_input(x['final']) < 5000 else ('5-10k' if last_input(x['final']) < 10000 else '>=10k')
        buckets[b][0] += 1
        buckets[b][1] += x['result']['status'] == 'success'

    valid_keys = {tier: [k for k in mini if k[1] == tier and mini[k]['result']['status'] == 'success']
                  for tier in ('lite', 'full')}
    valid_subset = {tier: {
        'count': len(ks),
        'minicpm': {m: st.mean(mini[k]['result']['metrics'][m] for k in ks) for m in METRICS},
        'bm25': {m: st.mean(bm[k][m] for k in ks) for m in METRICS},
        'qwen-64000': {m: st.mean(llm['qwen-64000'][k]['result']['metrics'][m] for k in ks) for m in METRICS},
    } for tier, ks in valid_keys.items()}

    budget = {}
    for name in ('qwen-64000', 'minicpm-64000'):
        d = llm[name]
        fin_turns, reasons = Counter(), Counter()
        for x in d.values():
            ev = [e for e in x['final'].get('control_events') or [] if e.get('action') == 'finalize']
            fin_turns[ev[0]['turn'] if ev else None] += 1
            for e in ev:
                reasons[e['reason']] += 1
        tokens = [x['final']['usage']['total_tokens'] for x in d.values()]
        budget[name] = {
            'mean_total_tokens': st.mean(tokens), 'max_total_tokens': max(tokens),
            'mean_search_turns': st.mean(x['final'].get('search_turns') or 0 for x in d.values()),
            'finalize_reasons': dict(reasons),
            'finalize_by_turn_le5': sum(v for t, v in fin_turns.items() if t is not None and t <= 5),
            'returned_len_counter': dict(Counter(len(x['result']['ranked_doc_ids']) for x in d.values()
                                                 if x['result']['status'] == 'success').most_common(5)),
        }

    OUT.write_text(json.dumps({
        'schema_version': 'dci-dev-insights-v1',
        'runs': {**RUNS, 'bm25': BM25},
        'method': 'all-query macro, invalid=0; per-query delta vs BM25; task-cluster bootstrap 2000 draws seed 0',
        'paired_vs_bm25': paired, 'per_task': per_task,
        'minicpm_failures': dict(sorted(failures.items())),
        'minicpm_validity_by_final_prompt': {b: {'n': n, 'valid': v} for b, (n, v) in buckets.items()},
        'minicpm_valid_subset': valid_subset, 'budget': budget,
    }, ensure_ascii=False, indent=1))
    print(OUT)


if __name__ == '__main__':
    main()
