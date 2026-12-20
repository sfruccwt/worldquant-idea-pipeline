"""Collect released Alpha endpoints and reconcile the daily submission reserve."""
import argparse
import copy
import importlib.util
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

from brain_reserve_categories import write_categories
from brain_correlation import correlation_allowed, required_sharpe

from brain_data import ROOT
OUT = ROOT / 'output'
BANK = OUT / 'alpha-submit-ready-40-20261121'
TARGET = BANK / 'representatives.json'
REPORT = BANK / 'unified-reserve.json'
QUALITY = {'SPECTACULAR', 'EXCELLENT'}
sys.path.insert(0, str(BANK))
spec = importlib.util.spec_from_file_location('reserve_tools', BANK / 'reconcile-two-lines-20261123.py')
tools = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tools)
brain = tools.daily.brain
read, write = brain.read, brain.write


def collect():
    jobs, origins, finals, scans = {}, defaultdict(set), defaultdict(set), []

    def register(path):
        data = read(path)
        rows = data.get('resolved', data.get('results', [])) if isinstance(data, dict) else data
        count = 0
        for job in rows:
            if not isinstance(job, dict) or not job.get('alpha'):
                continue
            alpha = job['alpha']
            jobs[alpha] = {**jobs.get(alpha, {}), **copy.deepcopy(job)}
            origins[alpha].add(str(path.relative_to(ROOT)).replace('\\', '/'))
            count += 1
        scans.append({'source': str(path.relative_to(ROOT)).replace('\\', '/'), 'alphaRecords': count})
        return rows

    def released(path, values):
        for value in values:
            alpha = value.get('alpha') if isinstance(value, dict) else value
            if alpha:
                finals[alpha].add(str(path.relative_to(ROOT)).replace('\\', '/'))

    folders = ('brain-profitability-20261113', 'brain-factor-library-20261114',
               'brain-factor-library-20261114-round2', 'brain-factor-library-20261114-round3',
               'alphagen-pool-20261116-round2', 'single-factor-wsgp-20261116',
               'single-factor-wsgp-20261116-round2', 'combo-alpha-search-20261118',
               'combo-alpha-search-20261119', 'idea-alpha-search-20261118',
               'idea-alpha-search-20261119', 'alpha-submit-ready-40-20261121',
               'alpha-combo-beam4-20261122', 'alpha-idea-independent-20261122')
    for folder in folders:
        path = OUT / folder / 'results-state.json'
        if path.exists():
            register(path)
    for pattern in ('alpha-combo-parallel-*/checkpoint.json',
                    'alpha-idea-enhancement-parallel-*/results-state.json'):
        for path in sorted(OUT.glob(pattern)):
            register(path)
    for name in ('execution-state.json', 'optimization-state.json'):
        rows = register(OUT / 'alphagen-pool-20261116' / name)
        groups = defaultdict(list)
        for job in rows:
            if job.get('alpha') and (job.get('detail') or {}).get('grade') in QUALITY:
                groups[tuple(sorted(job.get('members') or []))].append(job)
        for group in groups.values():
            best = max(group, key=lambda j: ((j['detail']['grade'] == 'SPECTACULAR'),
                                             j['detail']['is']['fitness'], j['detail']['is']['sharpe']))
            released(OUT / 'alphagen-pool-20261116' / name, [best])

    for folder, name, key in (
        ('brain-factor-library-20261114', 'selection.json', None),
        ('brain-factor-library-20261114-round2', 'pipeline-expansion10.json', 'selected'),
        ('brain-factor-library-20261114-round3', 'pipeline-expansion10.json', 'selected'),
        ('alphagen-pool-20261116-round2', 'research-candidates.json', 'candidates'),
        ('single-factor-wsgp-20261116-round2', 'discovered-candidates.json', 'candidates'),
        ('combo-alpha-search-20261118', 'progress.json', 'selected'),
        ('combo-alpha-search-20261119', 'selection.json', 'gradeFitnessFirst'),
        ('idea-alpha-search-20261118', 'progress.json', 'selected'),
        ('idea-alpha-search-20261119', 'selection.json', 'selected'),
        ('alpha-submit-ready-40-20261121', 'existing-80-review.json', 'localRepresentatives'),
        ('alpha-combo-beam4-20261122', 'representatives.json', None),
        ('alpha-idea-independent-20261122', 'selection.json', 'representatives')):
        path = OUT / folder / name
        data = read(path)
        released(path, data[key] if key else data)

    current_idea = OUT / 'alpha-idea-20261126'
    selection = current_idea / 'selection.json'
    if selection.exists():
        chosen = read(selection)['representatives']
        if chosen:
            register(current_idea / 'results-state.json')
            released(selection, chosen)
    register(TARGET)
    registered_ids = {j['alpha'] for j in read(TARGET)}
    released(TARGET, read(TARGET))
    handoff = BANK / 'two-line-admission-20261123.json'
    previous = read(handoff)
    released(handoff, previous['originalIds'] + previous['newIds'])
    fixed_path = BANK / '每日提交候选交接41条.md'
    fixed = set(re.findall(r'^\| \S+ \| `(\w+)` \|', fixed_path.read_text(encoding='utf-8'), re.M))
    released(fixed_path, fixed)
    launch = BANK / 'reserve-at-launch.json'
    released(launch, [alpha for alpha, row in read(launch)['alphas'].items() if not row.get('dateSubmitted')])
    prior_inventory = OUT / 'brain-daily-submission/2026-11-21-inventory/提交储备盘点.md'
    section = prior_inventory.read_text(encoding='utf-8').split('## 基础检查通过的储备')[1].split('\n## ')[0]
    released(prior_inventory, re.findall(r'^\| (\w{8}) \|', section, re.M))

    account_file = max((OUT / 'brain-daily-submission').glob('????-??-??/account-latest.json'))
    account = read(account_file)
    details = {row['id']: row for row in account}
    for path in sorted(OUT.glob('brain-alpha-*/result.json')) + sorted(OUT.glob('brain-alpha-v*/result.json')):
        data = read(path)
        if data.get('alpha_id'):
            released(path, [data['alpha_id']])
        scans.append({'source': str(path.relative_to(ROOT)).replace('\\', '/'),
                      'alphaRecords': len(data.get('experiments', [])), 'releaseReview': True})
    for alpha in finals:
        job = jobs.setdefault(alpha, {'alpha': alpha})
        detail = job.get('detail') or details.get(alpha)
        if detail:
            job['detail'] = detail
            job['metrics'] = detail.get('is') or job.get('metrics') or {}
            job.setdefault('request', {'type': detail['type'], 'regular': detail['regular']['code'],
                                       'settings': detail['settings']})
            job.setdefault('state', 'complete')
    # A published final release replaces its older, unregistered prototype.
    by_id = defaultdict(set)
    for alpha, job in jobs.items():
        if job.get('id'):
            by_id[job['id']].add(alpha)
    ancestors = defaultdict(set)
    for alpha in finals:
        job = jobs[alpha]
        # Released combinations are evaluated alongside their parent on realized PnL.
        if job.get('members') or job.get('factors'):
            continue
        references = [job.get(k) for k in ('parent', 'parentIdea', 'sourceTrial', 'priorAlpha')]
        if isinstance(job.get('priorPrototype'), dict):
            references += [job['priorPrototype'].get('alpha'), job['priorPrototype'].get('id')]
        for ref in references:
            if not isinstance(ref, str):
                continue
            resolved = {ref} if ref in jobs else by_id.get(ref, set())
            if len(resolved) == 1:
                parent = next(iter(resolved))
                published_final = any(Path(source).name in ('selection.json', 'representatives.json')
                                      for source in finals[alpha])
                if parent != alpha and parent in finals and parent not in registered_ids and published_final:
                    ancestors[parent].add(alpha)
    return jobs, origins, finals, fixed, scans, ancestors


def hard_reason(one, other):
    if one['alpha'] == other['alpha']:
        return 'same_id'
    if tools.exact_key(one) is not None and tools.exact_key(one) == tools.exact_key(other):
        return 'same_formula_settings'
    by_alpha = one.get('reserveByAlpha') or other.get('reserveByAlpha')
    if not by_alpha and one.get('family') and one['family'] == other.get('family'):
        return 'same_idea_family'
    if one.get('seed_id') and one['seed_id'] == other.get('seed_id'):
        return 'same_wsgp_seed'
    family = tools.daily.family(one)
    if family == tools.daily.family(other) and not (by_alpha and family[0] == 'idea'):
        return 'same_family_key'
    return None


def exception(candidate, other, pair):
    a, b = candidate['detail'], other['detail']
    comparable = brain.comparable_sharpe(a, b)
    first, second = a['is'].get('sharpe'), b['is'].get('sharpe')
    limit = required_sharpe(second)
    return {**pair, 'candidateSharpe': first, 'counterpartSharpe': second,
            'comparable': comparable, 'requiredSharpe': float(limit) if limit is not None else None,
            'allowed': correlation_allowed(pair['r'], first, second, comparable)}


def build(apply=False):
    if apply:
        from brain_parallel_reserve import reserve_transaction

        with reserve_transaction():
            return select_reserve(apply=True)
    return select_reserve(apply=False)


def mechanism_retirements(active):
    """Retain the old-combination decision when published endpoints are reselected."""
    retired = {
        replacement['alpha']: job['alpha']
        for job in active
        for replacement in job.get('reserveAdmission', {}).get('mechanismReplacements', [])
    }
    for review in OUT.glob('alpha-idea-*/mechanism-reviews.json'):
        for job in read(review.with_name('results-state.json')):
            admission = job.get('admission', {})
            if admission.get('status') == 'admitted':
                for replacement in admission.get('mechanismReplacements', []):
                    retired[replacement['alpha']] = job['alpha']
    return retired


def select_reserve(apply):
    jobs, origins, finals, fixed, scans, ancestors = collect()
    retired = mechanism_retirements(read(TARGET))
    snapshot = read(BANK / 'submitted-current.json')
    submitted = {row['id']: row for row in snapshot['body']['results']}
    for alpha, detail in submitted.items():
        jobs[alpha] = {**jobs.get(alpha, {}), 'alpha': alpha, 'detail': detail}
    decisions, candidates = {}, []
    for alpha, sources in sorted(finals.items()):
        job = jobs[alpha]
        decision = {'alpha': alpha, 'sources': sorted(sources), 'recordSources': sorted(origins[alpha]),
                    'fromFixed41': alpha in fixed, 'exceptions': [], 'hardConflicts': []}
        decisions[alpha] = decision
        if alpha in submitted:
            decision['outcome'] = 'already_submitted'
        elif alpha in retired:
            decision.update(outcome='mechanism_replacement', replacedBy=retired[alpha])
        elif alpha in ancestors:
            decision.update(outcome='development_parent', finalDescendants=sorted(ancestors[alpha]))
        elif not job.get('detail') or not job.get('request'):
            decision['outcome'] = 'missing_finished_result'
        elif job['detail'].get('grade') not in QUALITY:
            decision['outcome'] = 'below_grade'
        else:
            qualification = tools.nonself(job)
            decision['qualification'] = qualification
            if not qualification['passed']:
                decision['outcome'] = 'nonself_check_not_passed'
            else:
                candidates.append(job)
    needed = set(submitted) | {j['alpha'] for j in candidates}
    missing = [alpha for alpha in needed if not tools.curve(alpha)]
    brain.OUT = BANK
    for alpha in missing:
        response = brain.ready('/alphas/' + alpha + '/recordsets/daily-pnl')
        if not tools.evidence.remember_curve(alpha, response):
            raise RuntimeError('Cannot read existing daily PnL: ' + alpha)
    for index, job in enumerate(candidates):
        alpha = job['alpha']
        decision = decisions[alpha]
        comparisons = []
        end = tools.evidence.pd.Timestamp(job['detail']['settings']['endDate'])
        start = end - tools.evidence.pd.DateOffset(years=4) + tools.evidence.pd.Timedelta(days=1)
        for other_id, detail in submitted.items():
            other = jobs[other_id]
            hard = hard_reason(job, other)
            if hard:
                decision['hardConflicts'].append({'alpha': other_id, 'reason': hard})
            checked = tools.evidence.pair(alpha, other_id, str(start.date()), str(end.date()))
            row = exception(job, other, {'alpha': other_id, **checked})
            comparisons.append(row)
            if checked['r'] is not None and checked['r'] >= .70:
                decision['exceptions'].append(row)
        decision['againstSubmitted'] = comparisons
        if decision['hardConflicts']:
            decision['outcome'] = 'same_source_as_submitted'
        elif any(row['r'] is None for row in comparisons):
            decision['outcome'] = 'insufficient_daily_pnl'
        elif not all(row['allowed'] for row in comparisons):
            decision['outcome'] = 'submitted_sharpe_exception_failed'
        else:
            decision['outcome'] = 'historically_qualified'
        if index % 20 == 0:
            print(json.dumps({'event': 'reserve_history', 'done': index + 1, 'total': len(candidates)}), flush=True)
    eligible = [j for j in candidates if decisions[j['alpha']]['outcome'] == 'historically_qualified']
    edges, pairs = [], []
    for one, other in combinations(eligible, 2):
        checked = tools.evidence.pair(*sorted((one['alpha'], other['alpha'])))
        hard = hard_reason(one, other)
        forward, reverse = exception(one, other, checked), exception(other, one, checked)
        compatible = not hard and checked['r'] is not None and (forward['allowed'] or reverse['allowed'])
        predecessor = None
        if compatible and checked['r'] >= .70:
            predecessor = other['alpha'] if forward['allowed'] else one['alpha']
        pairs.append({'left': one['alpha'], 'right': other['alpha'], **checked,
                      'hardReason': hard, 'compatible': compatible, 'submitFirst': predecessor,
                      'leftSharpe': forward['candidateSharpe'], 'rightSharpe': forward['counterpartSharpe'],
                      'comparable': forward['comparable']})
        if not compatible:
            edges.append((one['alpha'], other['alpha']))
    verified = {j['alpha'] for j in eligible if tools.evidence.passed(j.get('fullCheck') or {})}
    chosen = tools.review_existing.largest_compatible(eligible, edges, verified)
    chosen_ids = {j['alpha'] for j in chosen}
    dependencies = {alpha: set() for alpha in chosen_ids}
    for pair in pairs:
        a, b = pair['left'], pair['right']
        if a in chosen_ids and b in chosen_ids and pair['submitFirst']:
            first = pair['submitFirst']
            dependencies[b if first == a else a].add(first)
    order, pending = [], set(chosen_ids)
    ranked = [j['alpha'] for j in sorted(chosen, key=tools.review_existing.priority, reverse=True)]
    while pending:
        ready = next((a for a in ranked if a in pending and not (dependencies[a] & pending)), None)
        if ready is None:
            raise RuntimeError('Sharpe-improvement order has a cycle')
        order.append(ready)
        pending.remove(ready)
    rows = []
    for alpha in order:
        job = copy.deepcopy(jobs[alpha])
        for key in ('submission', 'submissionReceipt', 'submissionCompletion', 'submitAttempted', 'eligible'):
            job.pop(key, None)
        detail = job['detail']
        job['state'] = 'complete'
        job['metrics'] = detail['is']
        job['request'] = {'type': detail['type'], 'regular': detail['regular']['code'],
                          'settings': detail['settings']}
        job['reservePredecessors'] = sorted(dependencies[alpha])
        job['reserveOrder'] = order.index(alpha)
        job['reserveAdmission'] = {**job.get('reserveAdmission', {}),
                                  'active': True, 'asOf': datetime.now(timezone.utc).isoformat(),
                                  'submittedIds': sorted(submitted), 'sources': sorted(finals[alpha]),
                                  'report': REPORT.name, 'platformCheckRequired': True,
                                  'highCorrelationExceptions': decisions[alpha]['exceptions']}
        rows.append(job)
    for job in eligible:
        alpha = job['alpha']
        decisions[alpha]['outcome'] = 'reserve' if alpha in chosen_ids else 'duplicate_or_batch_conflict'
        if alpha not in chosen_ids:
            decisions[alpha]['keptConflicts'] = [p for p in pairs if not p['compatible']
                                                and alpha in (p['left'], p['right'])
                                                and ({p['left'], p['right']} - {alpha}) & chosen_ids]
    result = {'asOf': datetime.now(timezone.utc).isoformat(), 'applied': apply,
              'submittedSnapshotAt': snapshot['at'], 'submittedCount': len(submitted),
              'rawAlphaIds': len(jobs), 'releasedEndpointIds': len(finals), 'sourceScans': scans,
              'researchOnlyNonEndpoints': len(set(jobs) - set(finals) - set(submitted)),
              'outcomes': dict(Counter(d['outcome'] for d in decisions.values())),
              'reserveCount': len(rows), 'grades': dict(Counter(j['detail']['grade'] for j in rows)),
              'fixed41Outcomes': dict(Counter(decisions[a]['outcome'] for a in fixed)),
              'fixed41Remaining': sorted(fixed - set(submitted)),
              'fixed41Admitted': sorted(fixed & chosen_ids), 'submissionOrder': order,
              'dependencies': {a: sorted(v) for a, v in dependencies.items() if v},
              'decisions': list(decisions.values()), 'batchPairs': pairs, 'pnlSources': tools.PNL_SOURCES,
              'authoritativeLibrary': str(TARGET.relative_to(ROOT)).replace('\\', '/')}
    if apply:
        write(TARGET, rows)
        write_categories(BANK, rows, write)
    write(REPORT, result)
    print(json.dumps({k: result[k] for k in ('applied', 'submittedCount', 'rawAlphaIds', 'releasedEndpointIds',
                                           'researchOnlyNonEndpoints', 'reserveCount', 'grades',
                                           'fixed41Outcomes', 'outcomes', 'dependencies')}, ensure_ascii=False), flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--apply', action='store_true')
    build(parser.parse_args().apply)
