"""Reconcile measured V5 additions with both lists, original checks and elapsed time."""
import argparse
from collections import Counter
from datetime import datetime, timezone, timedelta
import json
from math import ceil
from pathlib import Path

import brain_consultant as consultant
import brain_parallel_reserve as reserve
import brain_prod_check as prod
from brain_reserve_categories import CURRENT_IDEA_FILE, category
from brain_v5_research import outcome, read


def time_of(at):
    return datetime.fromisoformat(at).astimezone(timezone.utc)


def windows(start, end, products):
    result = []
    if end <= start:
        raise ValueError('Empty timing interval')
    for index in range(ceil((end-start).total_seconds()/3600)):
        left = start + timedelta(hours=index)
        right = min(end, left + timedelta(hours=1))
        ids = [p['alpha'] for p in products if left <= time_of(p['at']) < right]
        result.append(dict(start=left.isoformat(), end=right.isoformat(), seconds=(right-left).total_seconds(),
                           added=len(ids), ids=ids))
    return result


def cohorts(start, end, products, accepted):
    """Separate the admission clock from the hour each simulation began."""
    hours = windows(start, end, products)
    for hour in hours:
        left, right = time_of(hour['start']), time_of(hour['end'])
        cohort = [r for r in products if left <= time_of(r['simulated']) < right]
        added = [r for r in products if r['alpha'] in hour['ids']]
        hour.update(accepted=sum(left <= time_of(j['dispatch']['at']) < right for j in accepted),
                    withoutException=sum(not r['exceptions'] for r in added),
                    carriedIn=sum(time_of(r['simulated']) < left for r in added),
                    cohortAdded=len(cohort),
                    carriedOut=sum(time_of(r['at']) >= right for r in cohort))
    return hours


def verify(row, job, report, request_key, actual_key):
    alpha = row['alpha']
    if (job['state'] != 'complete' or (job.get('dispatch') or {}).get('status') != 201
            or not job.get('simulation') or report.get('status') != 'admitted'
            or (job.get('admission') or {}).get('status') != 'admitted'):
        raise ValueError(f'{alpha}: missing new simulation or admission')
    detail = row['detail']
    pc = prod.value(report['prodCheck'], alpha)
    evidence = row['researchEvidence']
    if (pc is None or pc >= .70 or pc != evidence['prodMax'] or evidence['submissionVerified'] is not False
            or prod.value(row['prodCheck'], alpha) != pc or not any(
                prod.value(h['response'], alpha) == pc for h in job.get('checkHistory', []))):
        raise ValueError(f'{alpha}: production correlation')
    if {alpha, detail['id'], job['alpha'], job['detail']['id'], evidence['alpha'], report['alpha']} != {alpha}:
        raise ValueError(f'{alpha}: ID mismatch')
    key = request_key(job['request'])
    if (actual_key(detail) != key or actual_key(job['detail']) != key or request_key(row['request']) != key
            or detail['type'] != 'REGULAR' or not consultant.scope(detail['settings'])
            or consultant.decision(detail['is']['checks'], simulation=True) != 'passed'):
        raise ValueError(f'{alpha}: simulation mismatch')
    pairs = report['pairs']
    if not pairs or any(p['days'] < 500 or p['r'] is None or not p['allowed'] for p in pairs):
        raise ValueError(f'{alpha}: incomplete comparison')
    names = {p['against'] for p in pairs}
    if alpha in names or len(names) != len(pairs):
        raise ValueError(f'{alpha}: repeated comparison')
    submitted = {p['against'] for p in pairs if p['group'] == 'submitted'}
    if submitted != set(row['reserveAdmission']['submittedIds']) or len(submitted) != evidence['submittedCompared']:
        raise ValueError(f'{alpha}: submitted references')
    return dict(id=job['id'], alpha=alpha, family=job['family'], role=job['role'],
                title=job.get('title', job['family']), at=row['reserveAdmission']['asOf'],
                simulated=job['dispatch']['at'], sharpe=detail['is']['sharpe'], fitness=detail['is']['fitness'],
                turnover=detail['is']['turnover'], prod=pc, localSelf=evidence['localSelfMax'],
                localMax=max(p['r'] for p in pairs), submitted=len(submitted), reserve=len(pairs)-len(submitted),
                exceptions=sum(p['r'] >= .7 for p in pairs), report=row['reserveAdmission']['report'])


def simulation_counts(jobs, cutoff):
    accepted = [j for j in jobs if (j.get('dispatch') or {}).get('status') == 201
                and time_of(j['dispatch']['at']) < cutoff]
    if not accepted:
        raise ValueError('No accepted simulation before cutoff')
    measured = sum(j['state'] == 'complete' and time_of(j['completedAt']) < cutoff for j in accepted)
    return accepted, measured


def reconcile(folder, cutoff=None, *, jobs=None):
    now = cutoff or datetime.now(timezone.utc)
    baseline = read(folder/'baseline.json')
    if jobs is None:
        jobs = read(folder/'results-state.json')
    if not jobs:
        raise ValueError('No experiments')
    history = set(baseline['submitted'] + baseline['reserve'])
    with reserve.reserve_transaction():
        bank = {x['alpha']: x for x in read(reserve.BANK/'representatives.json')}
        latest = {x['alpha']: x for x in read(reserve.BANK/'分类'/CURRENT_IDEA_FILE)}
        active = {x['id'] for x in read(reserve.BANK/'submitted-current.json')['body']['results']}
    if set(latest) != {k for k, v in bank.items() if category(v) == CURRENT_IDEA_FILE}:
        raise ValueError('Reserve and category are out of sync')
    research = reserve.policy().tools.evidence.research
    accepted, measured = simulation_counts(jobs, now)
    start = min(time_of(j['dispatch']['at']) for j in accepted)
    products, historical, removed, issues = [], [], [], []
    seen, keys = set(), set()
    for j in jobs:
        if (j.get('admission') or {}).get('status') != 'admitted':
            continue
        alpha = j['alpha']
        if alpha in history or j.get('state') == 'duplicate' or j.get('dispatch', {}).get('status') != 201:
            historical.append(alpha)
            continue
        if alpha not in latest:
            removed.append(alpha)
            continue
        entry = latest[alpha]
        if entry != bank[alpha]:
            raise ValueError(f'{alpha}: classified record differs')
        report = read(folder/f'admission-{alpha}.json')
        info = verify(entry, j, report, research.request_key, research.actual_key)
        if time_of(info['at']) >= now:
            continue
        key = research.request_key(j['request'])
        if alpha in seen or key in keys:
            raise ValueError(f'{alpha}: duplicate addition')
        products.append(info)
        seen.add(alpha)
        keys.add(key)
    products.sort(key=lambda x: x['at'])
    prior = {k for k in latest if k in history}
    constant = active == set(baseline['submitted']) and not removed and not historical
    for p in products:
        pairs = read(folder/f"admission-{p['alpha']}.json")['pairs']
        names = {r['against'] for r in pairs if r['group'] == 'reserve'}
        if constant and {r['against'] for r in pairs if r['group'] == 'submitted'} != active:
            raise ValueError(f"Submitted reference coverage: {p['alpha']}")
        if constant and names != prior:
            issues.append(dict(alpha=p['alpha'], missing=sorted(prior-names), extra=sorted(names-prior)))
        prior.add(p['alpha'])
    if constant and issues:
        raise ValueError(f'Reserve reference coverage: {issues[:2]}')
    elapsed = (now-start).total_seconds()
    if elapsed <= 0:
        raise ValueError('Empty timing interval')
    return dict(start=start.isoformat(), asOf=now.isoformat(), seconds=elapsed,
                accepted=len(accepted), measured=measured,
                distinctSimulations=len({j['simulation'] for j in accepted}),
                outcomes=dict(Counter(outcome(j) for j in jobs)), additions=len(products),
                withoutException=sum(p['exceptions'] == 0 for p in products),
                perHour=len(products)*3600/elapsed, historical=historical, missingFromLatest=removed,
                stableBaseline=constant, submitted=len(active), reserve=len(latest),
                hours=cohorts(start, now, products, accepted), products=products)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('--end', type=time_of)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    summary = reconcile(args.folder.resolve(), args.end)
    if args.out:
        args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print({k: v for k, v in summary.items() if k not in {'products', 'hours'}})
    print([(x['seconds'], x['added']) for x in summary['hours']])
