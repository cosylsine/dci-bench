#!/usr/bin/env python3
"""Draft Chinese research needs from frozen NeuCLIR/CSL; stdlib only.

Default: save requests without network access. --execute calls a Chat Completions
compatible endpoint. Reusing a run directory resumes saved responses.
"""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
RAW = Path('/mnt/afs2/202611/embedding_models/dci-bench/raw_data/neuclirtech_zh_20261119')
CORPUS_SHA = '749c758e11b7e4d14f3e0d0a1e2cde4ac876fb155e8cdb8f72d2861398b0814e'
KINDS = ('method_selection', 'condition_effect', 'mechanism_evidence')


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def record_error(run_dir, index, detail, key):
    """Preserve failed attempts without treating them as resumable responses."""
    error_dir = run_dir / 'errors'
    error_dir.mkdir(exist_ok=True)
    path = error_dir / f'{index:04d}-{time.time_ns()}.json'
    with path.open('x', encoding='utf-8') as out:
        out.write(encode(detail).replace(key, '[REDACTED]') + '\n')
    return path


def parse_response(body):
    """Validate the HTTP payload once, before caching or reading model content."""
    if not body.strip():
        raise ValueError('Empty HTTP body; check the full /v1/chat/completions endpoint')
    try:
        response = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise ValueError('HTTP body is not JSON; check endpoint, proxy and response content-type') from None
    if not isinstance(response, dict):
        raise ValueError('Expected a Chat Completions JSON object')
    choices = response.get('choices')
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ValueError('JSON is not a Chat Completions response: missing nonempty choices')
    choice = choices[0]
    message = choice.get('message')
    if not isinstance(message, dict) or not isinstance(message.get('content'), str) or not message['content'].strip():
        raise ValueError('Chat Completions response has no nonempty message.content')
    return response


def sample_documents(corpus, count, seed):
    """Bounded per-discipline reservoir, then round-robin across disciplines."""
    rng = random.Random(seed)
    groups, seen = defaultdict(list), defaultdict(int)
    total = excluded = 0
    with gzip.open(corpus, 'rt', encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            total += 1
            if not row['title'].strip() or not 120 <= len(row['abstract']) <= 5000 or len(re.findall(r'[\u4e00-\u9fff]', row['abstract'])) < 40:
                excluded += 1
                continue
            # English translations and original benchmark topics never enter prompts.
            doc = {k: row[k] for k in ('doc_id', 'title', 'abstract', 'keywords', 'category', 'discipline')}
            group = doc['discipline']
            seen[group] += 1
            if len(groups[group]) < count:
                groups[group].append(doc)
            else:
                slot = rng.randrange(seen[group])
                if slot < count:
                    groups[group][slot] = doc
    names = sorted(groups)
    rng.shuffle(names)
    for docs in groups.values():
        rng.shuffle(docs)
    selected = []
    for index in range(count):
        for name in names:
            if index < len(groups[name]):
                selected.append(groups[name][index])
                if len(selected) == count:
                    return selected, {'source_rows': total, 'excluded_from_drafting': excluded, 'eligible_disciplines': len(names)}
    raise ValueError('Not enough eligible documents for requested count')


def validate_draft(draft, doc):
    """Mechanical checks only; scientific quality still requires human review."""
    if not isinstance(draft, dict):
        raise ValueError('Response must be a JSON object')
    if draft.get('status') == 'skip':
        if set(draft) != {'status', 'reason'} or not isinstance(draft['reason'], str) or not draft['reason'].strip():
            raise ValueError('skip requires a reason')
        return
    if set(draft) != {'status', 'need_type', 'query', 'requirements', 'inclusion_criteria', 'exclusion_criteria'} or draft['status'] != 'ok':
        raise ValueError('Unexpected draft schema')
    if draft['need_type'] not in KINDS:
        raise ValueError('Invalid selected need_type')
    query = draft['query']
    if not isinstance(query, str) or not 40 <= len(query) <= 180 or len(re.findall(r'[\u4e00-\u9fff]', query)) < 20:
        length = len(query) if isinstance(query, str) else None
        chinese = len(re.findall(r'[\u4e00-\u9fff]', query)) if isinstance(query, str) else None
        raise ValueError(f'Query must be Chinese, 40–180 characters; got length={length}, Chinese characters={chinese} (minimum 20)')
    if doc['title'] in query or doc['doc_id'] in query:
        raise ValueError('Query leaks full title or document ID')
    for field in ('inclusion_criteria', 'exclusion_criteria'):
        items = draft[field]
        if not isinstance(items, list) or not items or any(not isinstance(x, str) or not x.strip() for x in items):
            raise ValueError(f'{field} must be a nonempty string list')
    requirements = draft['requirements']
    if not isinstance(requirements, list) or not 2 <= len(requirements) <= 3:
        raise ValueError('Two or three grounded requirements are required')
    conditions = set()
    for item in requirements:
        if not isinstance(item, dict) or set(item) != {'condition', 'evidence_quote'}:
            raise ValueError('Invalid requirement schema')
        condition, quote = item['condition'], item['evidence_quote']
        if not isinstance(condition, str) or not condition.strip() or condition not in query or not isinstance(quote, str) or len(quote.strip()) < 6 or quote not in doc['abstract']:
            raise ValueError('Each requirement needs a real verbatim abstract quote')
        conditions.add(condition.strip())
    if len(conditions) < 2:
        raise ValueError('Requirements must be distinct')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir', type=Path, default=RAW)
    parser.add_argument('--prompt', type=Path, default=ROOT / 'docs/neuclir_zh_authoring_prompt.txt')
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--count', type=int, default=20, help='Number of attempts, not guaranteed accepted queries')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--model', default=os.environ.get('LLM_MODEL', 'YOUR_MODEL_NAME'))
    parser.add_argument('--api-url', default=os.environ.get('LLM_API_URL', 'https://YOUR_HOST/v1/chat/completions'))
    parser.add_argument('--api-key-env', default='LLM_API_KEY')
    parser.add_argument('--timeout', type=float, default=180)
    parser.add_argument('--execute', action='store_true', help='Actually call API; otherwise only prepare requests')
    parser.add_argument('--continue-on-invalid', action='store_true', help='Record invalid model outputs in rejected.jsonl and continue without retrying them')
    parser.add_argument('--reuse-responses-from', type=Path, help='Copy cached responses from an otherwise identical run into a new run; preserve the source')
    args = parser.parse_args()
    endpoint = urllib.parse.urlsplit(args.api_url)
    if endpoint.scheme not in ('http', 'https') or not endpoint.hostname:
        parser.error('api-url must be an HTTP(S) URL')
    path = endpoint.path.rstrip('/')
    if not path or path.endswith('/v1'):
        path = (path or '/v1') + '/chat/completions'
        args.api_url = urllib.parse.urlunsplit(endpoint._replace(path=path))
        print(f'Expanded API base URL to endpoint path: {path}', flush=True)
    if args.count < 1 or args.timeout <= 0:
        parser.error('count and timeout must be positive')
    key = os.environ.get(args.api_key_env, '')
    if args.execute and (not key or key == 'YOUR_API_KEY' or 'YOUR_' in args.api_url or args.model == 'YOUR_MODEL_NAME'):
        parser.error('Set API URL, model and the API key environment variable before --execute')

    corpus = args.raw_dir / 'csl/data/csl.jsonl.gz'
    with corpus.open('rb') as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    if digest.hexdigest() != CORPUS_SHA:
        raise ValueError('Corpus hash differs from the pinned official snapshot')
    prompt = args.prompt.read_text(encoding='utf-8')
    docs, stats = sample_documents(corpus, args.count, args.seed)
    requests = []
    for doc in docs:
        content = {'need_type': 'auto', 'reference_document': doc}
        requests.append({'model': args.model, 'messages': [{'role': 'system', 'content': prompt}, {'role': 'user', 'content': encode(content)}], 'temperature': 0.7, 'max_tokens': 2048})
    request_text = ''.join(encode(r) + '\n' for r in requests)
    manifest = {'schema_version': 'neuclir-zh-authoring-v2', 'corpus_sha256': CORPUS_SHA,
                'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
                'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'requests_sha256': hashlib.sha256(request_text.encode()).hexdigest(),
                'seed': args.seed, 'count': args.count, 'model': args.model, 'api_url': args.api_url,
                'sampling': stats, 'query_origin': 'llm_authored_zh_from_native_zh_corpus',
                'review_status': 'pending', 'qrels_status': 'not_created'}
    manifest['invalid_output_policy'] = 'reject_and_continue' if args.continue_on_invalid else 'stop'
    cached_responses = []
    if args.reuse_responses_from:
        source = args.reuse_responses_from.resolve()
        if source == args.run_dir.resolve():
            raise ValueError('Reuse requires a different destination run directory')
        source_manifest_bytes = (source / 'manifest.json').read_bytes()
        source_manifest = json.loads(source_manifest_bytes)
        # A code/policy fix may reuse paid responses only when the experiment and
        # exact request bytes are unchanged. Never rewrite the source manifest.
        for field, value in manifest.items():
            if field not in ('script_sha256', 'invalid_output_policy') and source_manifest.get(field) != value:
                raise ValueError(f'Reuse source {field} differs; cannot reuse responses')
        if (source / 'requests.jsonl').read_bytes() != request_text.encode():
            raise ValueError('Reuse source requests.jsonl differs; cannot reuse responses')
        for i in range(len(requests)):
            path = source / 'responses' / f'{i:04d}.json'
            if path.exists():
                cached_responses.append((path.name, path.read_bytes()))
        manifest['reused_responses'] = {
            'source_run': str(source),
            'source_manifest_sha256': hashlib.sha256(source_manifest_bytes).hexdigest(),
            'response_sha256': {name: hashlib.sha256(body).hexdigest() for name, body in cached_responses}}
    args.run_dir.mkdir(parents=True, exist_ok=True)
    for name, content in [('manifest.json', encode(manifest) + '\n'), ('requests.jsonl', request_text)]:
        path = args.run_dir / name
        if path.exists():
            if path.read_text(encoding='utf-8') != content:
                raise ValueError(f'{name} changed; use a new run directory')
        else:
            with path.open('x', encoding='utf-8') as out:
                out.write(content)
    if cached_responses:
        response_dir = args.run_dir / 'responses'
        response_dir.mkdir(exist_ok=True)
        for name, body in cached_responses:
            path = response_dir / name
            if path.exists():
                if path.read_bytes() != body:
                    raise ValueError(f'{path}: differs from reused response')
            else:
                with path.open('xb') as out:
                    out.write(body)
        print(f'Reused {len(cached_responses)} cached responses; source unchanged.', flush=True)
    if not args.execute:
        print(f'Prepared {len(requests)} requests at {args.run_dir}; no API called.')
        return

    response_dir = args.run_dir / 'responses'
    response_dir.mkdir(exist_ok=True)
    results, queries, rejected = [], set(), []
    for i, (request, doc) in enumerate(zip(requests, docs)):
        response_path = response_dir / f'{i:04d}.json'
        detail = {'request_index': i, 'source': 'cached_response', 'response_file': str(response_path)}
        if not response_path.exists():
            req = urllib.request.Request(args.api_url, data=encode(request).encode(), headers={
                'Content-Type': 'application/json', 'Authorization': f'Bearer {key}',
                'User-Agent': 'dci-bench-neuclir-authoring/1.0', 'Accept': 'application/json'}, method='POST')
            try:
                with urllib.request.urlopen(req, timeout=args.timeout) as response:
                    body = response.read()
                    detail = {'request_index': i, 'source': 'http_response', 'status': response.status,
                              'headers': {name: response.headers.get(name) for name in
                                          ('server', 'content-type', 'cf-ray', 'cf-mitigated', 'x-request-id')}}
            except urllib.error.HTTPError as error:
                with error:
                    detail = {'status': error.code, 'request_index': i,
                              'headers': {name: error.headers.get(name) for name in
                                          ('server', 'content-type', 'cf-ray', 'cf-mitigated', 'x-request-id')},
                              'body_excerpt': error.read(16384).decode('utf-8', errors='replace')}
                error_path = record_error(args.run_dir, i, detail, key)
                raise SystemExit(f'HTTP {error.code}; details saved to {error_path}. No automatic retry.') from None
        else:
            body = response_path.read_bytes()
        try:
            response = parse_response(body)
        except ValueError as error:
            detail.update({'error': str(error), 'body_bytes': len(body),
                           'body_excerpt': body[:16384].decode('utf-8', errors='replace')})
            error_path = record_error(args.run_dir, i, detail, key)
            raise SystemExit(f'{error}; details saved to {error_path}. No automatic retry.') from None
        # Cache only valid API envelopes; malformed model content remains auditable.
        if not response_path.exists():
            with response_path.open('xb') as out:
                out.write(body)
        choice = response['choices'][0]
        try:
            if choice.get('finish_reason') != 'stop':
                raise ValueError('incomplete response; inspect before a new run')
            draft = json.loads(choice['message']['content'])
            validate_draft(draft, doc)
            if draft['status'] == 'ok':
                normalized = re.sub(r'\W+', '', draft['query'])
                if normalized in queries:
                    raise ValueError('duplicate query; inspect before a new run')
                queries.add(normalized)
        except ValueError as error:
            if not args.continue_on_invalid:
                raise ValueError(f'{response_path}: {error}. Cached response retained; rerunning will revalidate it. Use --continue-on-invalid to reject it without retrying.') from None
            rejected.append({'request_index': i, 'seed_doc_ids': [doc['doc_id']],
                             'validation_status': 'rejected', 'error': str(error),
                             'response_file': str(response_path.relative_to(args.run_dir)),
                             'returned_model': response.get('model'), 'usage': response.get('usage')})
            # Persist each rejection even if a later network request interrupts the batch.
            (args.run_dir / 'rejected.jsonl').write_text(
                ''.join(encode(row) + '\n' for row in rejected), encoding='utf-8')
            print(f'{i + 1}/{len(requests)} rejected: {error}', flush=True)
            continue
        results.append({'id': f'nctzh-{manifest["requests_sha256"][:12]}-{i:04d}', 'draft': draft, 'seed_doc_ids': [doc['doc_id']],
                        'need_type': draft.get('need_type'), 'discipline': doc['discipline'],
                        'query_origin': manifest['query_origin'], 'review_status': 'pending',
                        'qrels_status': 'not_created', 'response_file': str(response_path.relative_to(args.run_dir)),
                        'returned_model': response.get('model'), 'usage': response.get('usage')})
        print(f'{i + 1}/{len(requests)} {draft["status"]}', flush=True)
    output = args.run_dir / 'drafts.jsonl'
    content = ''.join(encode(row) + '\n' for row in results)
    if output.exists():
        if output.read_text(encoding='utf-8') != content:
            raise ValueError('Existing drafts.jsonl differs; use a new run directory')
    else:
        with output.open('x', encoding='utf-8') as out:
            out.write(content)
    print(f'Saved {len(queries)} candidates, {len(results) - len(queries)} skips, {len(rejected)} rejected; candidates pending review.')


if __name__ == '__main__':
    main()
