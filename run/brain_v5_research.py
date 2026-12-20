"""Build economically reviewed variants and prioritize distinct research families."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

from brain_formula_preflight import inspect_request


def read(path, default=None):
    return json.loads(path.read_text(encoding='utf-8-sig')) if path.is_file() else default


def condition(parent, context, *, version, mode, weight=None, settings=None):
    """Adjust exposure using a lag-compatible observation, retaining the parent hypothesis."""
    factors = {
        'tilt': '(0.2+cx)',
        'concentrate': '(0.12+cx*cx*cx)',
        'event': 'if_else(cx>0.65,1,0)',
        'persist': 'ts_mean(if_else(cx>0.65,1,0),20)',
        'complement': 'if_else(cx<=0.65,1,0)',
    }
    source, sep, last = parent['formula'].rstrip('; ').rpartition(';')
    observation = context['formula']
    if weight is not None:
        if not 0 < weight < 1 or not last.startswith('add(') or not all(
                term in last for term in ('zscore(legx)', 'zscore(legy)')):
            raise ValueError('Reweighting requires two standardized legs')
        last = f'add({weight:g}*zscore(legx),{1-weight:g}*zscore(legy),filter=true)'
    code = f'{source}{sep}cx={observation};outv={last};outv*{factors[mode]}'
    new_settings = {**parent['settings'], **(settings or {})}
    items = {k: parent[k] for k in ('family', 'title', 'source', 'legs') if k in parent}
    items.update(id=version, role='control' if mode == 'complement' else 'candidate',
                 parent=parent['id'], formula=code, settings=new_settings,
                 prediction=parent['prediction'] + ' ' + context['prediction'],
                 test=f"{parent['id']} / {context['name']} / {mode}",
                 context=context['name'], exposure=mode,
                 designReview=context['review'], formulaReview=context['formulaReview'])
    return items


def outcome(row):
    if row.get('state') != 'complete':
        return row.get('state')
    a = row.get('admission') or {}
    if a.get('status') == 'rejected' and a.get('issues'):
        return 'conflict'
    if a.get('status') == 'pending':
        return 'waiting_prod' if a.get('coexistenceChecked') else 'waiting_local'
    return a.get('status', 'waiting_local')


def revisit_waiting(jobs, addition):
    """Flag stale local verdicts before starting another production check."""
    from brain_parallel_reserve import coexistence_pair
    revisited = []
    for row in jobs:
        if (outcome(row) != 'waiting_prod' or row.get('prodStarted') is not None
                or (row.get('checkHistory') and row.get('advisorStarted') is None)):
            continue
        pair, reverse = coexistence_pair(row, addition, 'reserve')
        if pair['r'] is None or (not pair['allowed'] and not reverse):
            row['admission'] = dict(status='pending', alpha=row['alpha'],
                                    reason='复核新增储备 ' + addition['alpha'])
            row['checkDue'] = 0
            revisited.append(row['id'])
    return revisited


def families(rows):
    groups = {}
    for row in rows:
        groups.setdefault(row['family'], []).append(row)
    return groups


def choose_parents(rows, *, limit):
    """One direct contrast per family. Avoid further variants of confirmed discoveries."""
    candidates = []
    for group in families(rows).values():
        states = {outcome(r) for r in group}
        if states & {'admitted', 'waiting_prod', 'waiting_local', 'running', 'planned', 'deferred', 'sending', 'uncertain',
                     'unresolved', 'awaiting_detail', 'throttled'}:
            continue
        tried = {r.get('parent') for r in group}
        for r in group:
            if r['id'] in tried or r.get('exposure') or r.get('context') or not r.get('detail'):
                continue
            if outcome(r) not in {'conflict', 'prod_review'}:
                continue
            metrics = r['detail']['is']
            if metrics['sharpe'] < 1.58 or metrics['fitness'] < 1:
                continue
            a = r['admission']
            corr = a.get('prodMax')
            if corr is None:
                if not a.get('pairs'):
                    continue
                corr = max(p['r'] for p in a['pairs'])
            candidates.append((corr, -metrics['sharpe'], r['id'], r))
    chosen, seen = [], set()
    for _, _, _, r in sorted(candidates):
        if r['family'] not in seen and len(chosen) < limit:
            chosen.append(r)
            seen.add(r['family'])
    return chosen


def precheck(ideas, completed, base):
    """Validate an entire wave before publication. Campaign checks the account history again."""
    used = {r['id'] for r in completed}
    requests = {(r['formula'], tuple(sorted((base | r['settings']).items()))) for r in completed}
    counts = Counter(r['family'] for r in completed)
    parents = {r['id']: r for r in completed if r['state'] == 'complete'}
    for r in ideas:
        if r['id'] in used:
            raise ValueError('Existing version: ' + r['id'])
        used.add(r['id'])
        if counts[r['family']] >= 30:
            raise ValueError('Review family before extending it: ' + r['family'])
        counts[r['family']] += 1
        if r.get('parent'):
            p = parents.get(r['parent'])
            if not p or r['family'] != p['family']:
                raise ValueError('Missing measured parent in this family')
        for key in ('prediction', 'test', 'source', 'designReview', 'formulaReview'):
            if not r.get(key, '').strip():
                raise ValueError(f"{r['id']} missing {key}")
        if set(r['settings']) - {'neutralization', 'decay', 'truncation'}:
            raise ValueError('Only trading controls may vary')
        settings = base | r['settings']
        request = dict(type='REGULAR', regular=r['formula'], settings=settings)
        key = (request['regular'], tuple(sorted(settings.items())))
        if key in requests:
            raise ValueError('Repeated formula and settings')
        requests.add(key)
        check = inspect_request(request)
        if check['errors']:
            raise ValueError((r['id'], check['errors']))


def read_wave(paths):
    """Only combine files the executor explicitly selected, in review order."""
    rows = []
    for path in paths:
        batch = read(path)
        if not isinstance(batch, list) or not batch:
            raise ValueError(f'Expected a non-empty proposal list: {path}')
        rows.extend(batch)
    return rows


def stage(folder, tag, ideas):
    from brain_v5_session import worker
    from brain_v5_runtime import require_executor
    binding = require_executor(folder, 'stage')
    if not ideas:
        raise ValueError('Empty research wave')
    api = worker(folder)
    if api.load('slot-allocation.json', {}).get('pipeline') != 'V5':
        raise ValueError('Choose a dedicated V5 session')
    target = folder / f'batch-{tag}.json'
    if target.exists() or target.parent != folder:
        raise ValueError('Use a new batch name')
    rows = api.load('results-state.json', [])
    known = {r['id']: r for r in rows}
    for path in folder.glob('batch-*.json'):
        for item in read(path):
            if item['id'] not in known:
                known[item['id']] = {**item, 'state': 'queued'}
    from brain_v5_selection import register
    register(ideas)
    for row in ideas:
        row['binding'] = binding
    precheck(ideas, list(known.values()), api.research.BASE_SETTINGS)
    tmp = target.with_suffix('.tmp')
    tmp.write_text(json.dumps(ideas, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.rename(target)
    print(datetime.now(timezone.utc).isoformat(), target.name, len(ideas))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('tag')
    parser.add_argument('proposals', type=Path, nargs='+')
    args = parser.parse_args()
    stage(args.folder.resolve(), args.tag, read_wave(args.proposals))
