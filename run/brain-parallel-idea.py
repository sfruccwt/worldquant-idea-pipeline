"""Transport shared by current Idea research and the November 29 enhancement trial."""
import argparse
import errno
import json
import random
import re
import secrets
import sys
import time
from datetime import datetime, timezone
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import brain_parallel_reserve as shared
from brain_formula_preflight import operator_count, validate_request

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output'
DEFAULT_WORKDIR = OUT / 'alpha-idea-enhancement-parallel-20261129-live'
MATERIALS = OUT / 'level1-materials/inventory.json'
BANK = OUT / 'alpha-submit-ready-40-20261121'
TARGET = 40
QUALITY = {'EXCELLENT', 'SPECTACULAR'}
GROUPS = ('level1', 'reserve_or_submitted', 'conflict')
INFLIGHT = {'sending', 'uncertain', 'running', 'awaiting_detail', 'unresolved'}
ACTIVE = INFLIGHT | {'planned', 'throttled'}


def read(path, default=None):
    return json.loads(path.read_text(encoding='utf-8-sig')) if path.exists() else default


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    shared.policy().write(path, value)


def reserve_operation(operation, *args):
    for attempt in range(3):
        try:
            return operation(*args)
        except OSError as error:
            if error.errno != errno.EDEADLK or attempt == 2:
                raise


def paths(workdir):
    files = {workdir / 'results-state.json', BANK / 'results-state.json',
             OUT / 'alpha-combo-nomination-20261126/checkpoint.json'}
    for pattern in ('alpha-idea-*/results-state.json', 'idea-enhancement-*/results-state.json',
                    'idea-news-two-rounds-*/round-*-job.json', 'alpha-combo-parallel-*/checkpoint.json',
                    'alpha-combo-*/results-state.json', 'combo-alpha-search-*/results-state.json',
                    'idea-alpha-search-*/results-state.json'):
        files.update(OUT.glob(pattern))
    return sorted(path for path in files if path.is_file())


def research_rows(path):
    content = read(path)
    if isinstance(content, list):
        return content
    return content.get('resolved', content.get('results', [content]))


def catalog(workdir):
    submitted, reserve = reserve_operation(shared.reference)
    live = {job['alpha'] for job in reserve} | {row['id'] for row in submitted}
    items = {}

    def record(alpha, request, detail, path, **extra):
        regular = detail.get('regular') or {}
        formula = regular.get('code') or request.get('regular')
        settings = detail.get('settings') or request.get('settings')
        if not alpha or not formula or not settings:
            return
        entry = items.setdefault(alpha, {})
        entry.update({key: value for key, value in extra.items() if value is not None})
        entry.update(alpha=alpha, formula=formula, settings=settings,
                     grade=detail.get('grade') or entry.get('grade'),
                     metrics={name: value for name, value in
                              (detail.get('is') or entry.get('metrics') or {}).items()
                              if name in {'sharpe', 'fitness', 'turnover', 'returns', 'longCount', 'shortCount'}},
                     operatorCount=regular.get('operatorCount', entry.get('operatorCount')),
                     dateSubmitted=detail.get('dateSubmitted') or entry.get('dateSubmitted'))
        warnings = [check for check in (detail.get('is') or {}).get('checks', [])
                    if check.get('result') == 'WARNING']
        if warnings:
            entry['simulationWarnings'] = warnings
        source = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
        if source not in entry.setdefault('sources', []):
            entry['sources'].append(source)

    def mark_conflict(alpha, other, pair, source):
        if alpha in live or other not in live or alpha not in items or items[alpha]['grade'] not in QUALITY:
            return
        r = pair.get('r')
        if isinstance(r, (int, float)) and r >= .7:
            info = {'against': other, 'r': r, 'days': pair.get('days'), 'source': source}
            conflicts = items[alpha].setdefault('conflicts', [])
            if info not in conflicts:
                conflicts.append(info)

    def mark_platform_conflicts(alpha, receipt, source):
        body = (receipt or {}).get('body')
        checks = body.get('is', {}) if isinstance(body, dict) else {}
        if not any(row['name'] == 'SELF_CORRELATION' and row['result'] == 'FAIL'
                   for row in checks.get('checks', [])):
            return
        table = checks.get('selfCorrelated') or {}
        columns = [column['name'] for column in table.get('schema', {}).get('properties', [])]
        for values in table.get('records', []):
            pair = dict(zip(columns, values))
            mark_conflict(alpha, pair.get('id'), {'r': pair.get('correlation')}, source)

    materials = read(MATERIALS)['materials']
    for material in materials.values():
        record(material['alpha'], material['request'],
               {'regular': {'code': material.get('testedFormula')}, 'settings': material.get('settingsReturned'),
                'grade': material.get('grade'), 'is': material.get('metrics')},
               MATERIALS, title=material.get('title'), category=material.get('category'),
               fields=material.get('fields'), prediction=material.get('prediction'),
               pnlFile=material.get('pnlFile'), materialId=material['id'])

    history = paths(workdir)
    for path in history:
        for job in research_rows(path):
            alpha, detail = job.get('alpha'), job.get('detail') or {}
            request = job.get('request') or {}
            if not alpha or not detail:
                continue
            record(alpha, request, detail, path, family=job.get('family'),
                   title=job.get('theme') or job.get('title'), prediction=job.get('prediction'),
                   members=job.get('members') or job.get('factors'), weights=job.get('weights'),
                   fields=job.get('fields'))
            source = str(path)
            for pair in job.get('coexistencePairs') or []:
                if pair.get('allowed') is False:
                    mark_conflict(alpha, pair.get('alpha'), pair, source)
            decision = job.get('admission')
            if isinstance(decision, dict) and decision.get('status') == 'rejected':
                for pair in decision.get('pairs', []):
                    if pair.get('allowed') is False:
                        mark_conflict(alpha, pair.get('against') or pair.get('alpha'), pair, source)
                mark_platform_conflicts(alpha, decision.get('fullCheck'), source)
            mark_platform_conflicts(alpha, job.get('fullCheck'), source)

    selection = OUT / 'alpha-idea-20261126/selection.json'
    for alpha, result in read(selection, {}).get('evidence', {}).items():
        if result.get('outcome') == 'correlation':
            for pair in result.get('pairs', []):
                if pair.get('compatible') is False:
                    mark_conflict(alpha, pair.get('against'), pair, str(selection))
    unified = BANK / 'unified-reserve.json'
    report = read(unified, {})
    rejected = {row['alpha']: row for row in report.get('decisions', [])
                if row['outcome'] in ('duplicate_or_batch_conflict', 'submitted_sharpe_exception_failed')}
    for alpha, result in rejected.items():
        for pair in result.get('exceptions', []):
            if pair.get('allowed') is False:
                mark_conflict(alpha, pair.get('alpha'), pair, str(unified))
    for pair in report.get('batchPairs', []):
        if pair.get('compatible') is False and not pair.get('hardReason'):
            for alpha, other in (('left', 'right'), ('right', 'left')):
                if pair[alpha] in rejected:
                    mark_conflict(pair[alpha], pair[other], pair, str(unified))
    for job in reserve:
        record(job['alpha'], job.get('request') or {}, job['detail'], BANK / 'representatives.json',
               family=job.get('family'), members=job.get('members') or job.get('factors'),
               weights=job.get('weights'), status='reserve')
    for row in submitted:
        record(row['id'], {}, row, BANK / 'submitted-current.json', status='submitted')

    groups = {group: [] for group in GROUPS}
    for alpha, row in sorted(items.items()):
        group = ('reserve_or_submitted' if alpha in live else 'conflict' if row.get('conflicts')
                 else 'level1' if row.get('materialId') else 'other_research')
        row['source'] = group
        if group in groups:
            groups[group].append(alpha)
    return {'at': datetime.now(timezone.utc).isoformat(), 'materials': str(MATERIALS),
            'research': [str(p) for p in history], 'groups': groups, 'items': items}


def snapshot(workdir):
    data = catalog(workdir)
    write(workdir / 'catalog.json', data)
    return data


def active(jobs):
    return next((job for job in jobs if job['state'] in ACTIVE), None)


def status(jobs):
    submitted, reserve = reserve_operation(shared.reference)
    active_ids = {row['id'] for row in submitted} | {row['alpha'] for row in reserve}
    added, upgrades = {}, []
    for job in jobs:
        decision = job.get('admission') or {}
        if decision.get('status') != 'admitted':
            continue
        alpha = job['alpha']
        if decision.get('action') == 'new':
            added[alpha] = job
        elif decision.get('action') == 'upgrade':
            replaces = set(decision['replaces'])
            if replaces & added.keys():
                for replacement in replaces:
                    added.pop(replacement, None)
                added[alpha] = job
            upgrades.append({'alpha': alpha, 'replaces': decision['replaces']})
    additions = {job['family']: job for alpha, job in added.items() if alpha in active_ids}
    counts = {grade: sum(job['detail']['grade'] == grade for job in additions.values()) for grade in sorted(QUALITY)}
    current = active(jobs) or {}
    phase = current.get('state')
    return {'target': TARGET, 'new': len(additions), 'newByGrade': counts, 'upgrades': upgrades,
            'admittedIds': [job['alpha'] for job in additions.values()],
            'goalMet': len(additions) >= TARGET,
            'accepted': sum((job.get('dispatch') or {}).get('status') == 201 or
                            bool(job.get('alpha') and (job.get('reconciliation') or {}).get('matches'))
                            for job in jobs),
            'completed': sum(job['state'] == 'complete' for job in jobs),
            'queued': current.get('id') if phase in {'planned', 'throttled'} else None,
            'inflight': current.get('id') if phase in INFLIGHT else None,
            'pendingAdmissions': [job['alpha'] for job in jobs if job['state'] == 'complete'
                                  and (job.get('admission') or {}).get('status') in (None, 'pending')]}


def load_transport(workdir):
    sys.dont_write_bytecode = True
    research = shared.policy().tools.evidence.research
    transport = OUT / 'alpha-idea-independent-20261122/dispatch.py'
    spec = spec_from_file_location('brain_idea_transport', transport)
    dispatch = module_from_spec(spec)
    spec.loader.exec_module(dispatch)
    research.HERE = dispatch.HERE = workdir
    dispatch.STATE = workdir / 'results-state.json'
    dispatch.OWN_STOP = workdir / 'quota-stop.json'
    dispatch.PEER_STOP = OUT / 'alpha-combo-parallel-20261129-live/quota-stop.json'
    return dispatch, research, operator_count


def stage(workdir, proposal, draws, jobs):
    if not draws or draws[-1].get('closed'):
        raise ValueError('Draw an A before staging a proposal')
    if active(jobs):
        raise ValueError('Advance the active proposal first')
    required = ('id', 'parent', 'family', 'basis', 'prediction', 'formula')
    if any(not isinstance(proposal.get(key), str) or not proposal[key].strip() for key in required):
        raise ValueError('Proposal requires id, parent, family, basis, prediction and formula')
    names = re.findall(r'(?:^|;)\s*([A-Za-z_]\w*)\s*=(?!=)', proposal['formula'])
    if len(names) != len(set(names)):
        raise ValueError('FastExpr variables may be assigned only once per formula')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', proposal['id']):
        raise ValueError('Use an alphanumeric proposal ID with optional dash or underscore')
    if any(job['id'] == proposal['id'] for job in jobs):
        raise ValueError('Proposal ID already exists')
    line = draws[-1]
    if proposal['parent'] == line['alpha']:
        parent = line['startingAlpha']
    else:
        job = next((job for job in jobs if job.get('alpha') == proposal['parent']
                    and job['root'] == line['alpha'] and job['state'] == 'complete'), None)
        if not job:
            raise ValueError('The chosen parent does not have a completed result on this research line')
        parent = job['detail']
    data = snapshot(workdir)
    partner = proposal.get('partner')
    if partner:
        selected = next((row for row in data['items'].values()
                           if partner in (row['alpha'], row.get('materialId'))), None)
        if not selected or selected['alpha'] == proposal['parent']:
            raise ValueError('Select a distinct partner from the current full catalog')
        proposal['partner'] = selected['alpha']
        proposal['partnerAlpha'] = selected
    _, research, _ = load_transport(workdir)
    overrides = proposal.get('settings', {})
    if not isinstance(overrides, dict) or overrides.keys() - research.BASE_SETTINGS.keys():
        raise ValueError('Proposal settings must use supported research settings')
    settings = {key: val for key, val in parent['settings'].items() if key in research.BASE_SETTINGS}
    request = {'type': 'REGULAR', 'regular': proposal['formula'], 'settings': settings | overrides}
    count = validate_request(request)
    proposed = research.request_key(request)
    for path in paths(workdir):
        for job in research_rows(path):
            previous = job.get('request') or {}
            accepted = job.get('alpha') or (job.get('dispatch') or {}).get('status') == 201
            if not accepted or not previous.get('regular') or not previous.get('settings'):
                continue
            if research.request_key(previous) == proposed:
                raise ValueError(f'Same formula and settings already measured as {job.get("alpha") or job["id"]}')
    for row in data['items'].values():
        comparable = {'regular': row['formula'], 'settings': {k: v for k, v in row['settings'].items()
                                                             if k in research.BASE_SETTINGS}}
        if research.request_key(comparable) == proposed:
            raise ValueError(f'Same formula and settings already in catalog as {row["alpha"]}')
    job = {**proposal, 'root': line['alpha'], 'drawSource': line['source'], 'state': 'planned',
           'operatorCount': count, 'request': request, 'catalogAt': data['at']}
    jobs.append(job)
    write(workdir / 'results-state.json', jobs)
    return job


def advance(workdir, job, jobs, *, allow_dispatch, wait=0):
    dispatch, research, _ = load_transport(workdir)
    if job['state'] in {'planned', 'throttled'}:
        if not allow_dispatch or dispatch.stopped() or status(jobs)['goalMet']:
            return
        if job['state'] == 'throttled' and job['dispatchDue'] > time.time():
            return
        current = research.get('/users/self')['body']['id']
        submitted, reserve = reserve_operation(shared.reference)
        known = {row.get('author') for row in submitted}
        known.update(row['detail'].get('author') for row in reserve)
        if known != {current}:
            raise RuntimeError('BRAIN account differs from the shared reserve')
        reserve_operation(shared.refresh_submitted, research.get)
        dispatch.send(job, jobs)
    elif job['state'] in {'sending', 'uncertain'}:
        dispatch.reconcile(job, jobs)
    elif job['state'] in {'running', 'awaiting_detail', 'unresolved'}:
        deadline = time.monotonic() + wait
        while job['state'] in {'running', 'awaiting_detail', 'unresolved'}:
            remaining = 0 if job['state'] == 'awaiting_detail' else research.brain.simulation_poll_wait(job)
            if remaining > max(0, deadline - time.monotonic()):
                break
            if remaining > 0:
                time.sleep(remaining)
            if job['state'] == 'unresolved':
                job['state'] = 'running'
            dispatch.receive(job, jobs)
            if job['state'] == 'unresolved' or time.monotonic() >= deadline:
                break
    if job['state'] == 'complete':
        check_path = f"/alphas/{job['alpha']}/check"

        def get(endpoint):
            if endpoint == check_path:
                return research.get(endpoint, attempts=1)
            return research.get(endpoint)

        try:
            job['admission'] = reserve_operation(shared.admit, job, get, workdir)
        except RuntimeError as error:
            if str(error) != f'{check_path}: response still pending':
                raise
            job['admission'] = {'status': 'pending', 'alpha': job['alpha'], 'reason': '等待完整检查'}
        write(workdir / 'results-state.json', jobs)


def print_json(value):
    print(json.dumps(value, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workdir', type=Path, default=DEFAULT_WORKDIR)
    commands = parser.add_subparsers(dest='action', required=True)
    for action in ('catalog', 'draw', 'status'):
        commands.add_parser(action)
    commands.add_parser('stage').add_argument('proposal', type=Path)
    commands.add_parser('close').add_argument('reason')
    step = commands.add_parser('advance')
    step.add_argument('--dispatch', action='store_true')
    step.add_argument('--wait', type=int, choices=range(0, 61), default=0, metavar='SECONDS')
    args = parser.parse_args()
    workdir = args.workdir.resolve()
    draws = read(workdir / 'draws.json', [])
    jobs = read(workdir / 'results-state.json', [])
    if args.action == 'status':
        print_json(status(jobs))
    elif args.action == 'catalog':
        data = snapshot(workdir)
        print_json({'path': str(workdir / 'catalog.json'), 'alphas': len(data['items']),
                    'groups': {k: len(v) for k, v in data['groups'].items()}})
    elif args.action == 'draw':
        if status(jobs)['goalMet']:
            raise ValueError('The current reserve and submitted list already satisfy the target')
        if draws and not draws[-1].get('closed'):
            print_json(draws[-1])
            return
        data = snapshot(workdir)
        used = {draw['alpha'] for draw in draws} | {job.get('alpha') for job in jobs}
        available = {group: sorted(set(ids) - used) for group, ids in data['groups'].items()}
        open_groups = [group for group, ids in available.items() if ids]
        if not open_groups:
            raise ValueError('No unused A is available')
        seed = secrets.randbits(64)
        rng = random.Random(seed)
        group = rng.choice(open_groups)
        alpha = rng.choice(available[group])
        draw = {'line': len(draws) + 1, 'at': data['at'], 'seed': str(seed), 'alpha': alpha, 'source': group,
                'poolSizes': {k: len(v) for k, v in available.items()}, 'startingAlpha': data['items'][alpha],
                'catalog': str(workdir / 'catalog.json')}
        draws.append(draw)
        write(workdir / 'draws.json', draws)
        print_json(draw)
    elif args.action == 'stage':
        if status(jobs)['goalMet']:
            raise ValueError('The current reserve and submitted list already satisfy the target')
        proposal = read(args.proposal)
        if not isinstance(proposal, dict):
            raise ValueError('The proposal file must contain a JSON object')
        print_json(stage(workdir, proposal, draws, jobs))
    elif args.action == 'close':
        job = active(jobs)
        if not draws or draws[-1].get('closed') or job and job['state'] in INFLIGHT:
            raise ValueError('An open research line with no accepted or unconfirmed simulation is required')
        if job:
            job.update(state='cancelled', disposition=args.reason)
            write(workdir / 'results-state.json', jobs)
        draws[-1]['closed'] = args.reason
        write(workdir / 'draws.json', draws)
    elif args.action == 'advance':
        job = active(jobs) or next((job for job in jobs if job['state'] == 'complete'
                                   and (job.get('admission') or {}).get('status') in (None, 'pending')), None)
        if job:
            advance(workdir, job, jobs, allow_dispatch=args.dispatch, wait=args.wait)
            progress = (job.get('progress') or {}).get('body')
            print_json({'id': job['id'], 'state': job['state'], 'alpha': job.get('alpha'),
                        'grade': (job.get('detail') or {}).get('grade'),
                        'progress': {k: v for k, v in progress.items() if k in {'progress', 'status', 'message'}}
                                    if isinstance(progress, dict) else None,
                        'admission': {k: v for k, v in (job.get('admission') or {}).items()
                                      if k in {'status', 'action', 'reason', 'replaces'}}})


if __name__ == '__main__':
    main()
