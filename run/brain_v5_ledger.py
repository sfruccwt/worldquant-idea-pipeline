"""Reconcile advisor-ready receipts and preserve the earlier research-stage accounting."""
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


def windows(start, end, products, *, minutes=60):
    result = []
    if minutes <= 0 or end <= start:
        raise ValueError('Empty timing interval')
    span = timedelta(minutes=minutes)
    for index in range(ceil((end-start)/span)):
        left = start + index*span
        right = min(end, left + span)
        ids = [p['alpha'] for p in products if left <= time_of(p['at']) < right]
        result.append(dict(start=left.isoformat(), end=right.isoformat(), seconds=(right-left).total_seconds(),
                           added=len(ids), ids=ids))
    return result


def cohorts(start, end, products, accepted, *, minutes=60):
    """Separate the admission clock from the hour each simulation began."""
    hours = windows(start, end, products, minutes=minutes)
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


def repeats(ledgers, target, *, late=()):
    """Summarize consecutive cold starts, keeping both handoffs and each queue's tail."""
    if not ledgers or target <= 0:
        raise ValueError('Provide measured trials and a positive hourly target')
    start = time_of(ledgers[0]['start'])
    previous = start
    seen, formulas, batches = set(), set(), []
    for info in ledgers:
        left, right = time_of(info['start']), time_of(info['asOf'])
        if left < previous or left >= right:
            raise ValueError('Overlapping or unordered trial clocks')
        for p in info['products']:
            if p['alpha'] in seen or not left <= time_of(p['simulated']) <= time_of(p['at']) < right:
                raise ValueError('Duplicate or carried-in product')
            key = p.get('formulaSettings')
            if not key or key in formulas:
                raise ValueError('Missing or duplicate full formula and settings')
            formulas.add(key)
            seen.add(p['alpha'])
        if len(info['products']) != info['additions']:
            raise ValueError('Mismatched product count')
        first = info['hours'][0]
        complete = [w for w in info['twentyMinutes'] if w['seconds'] == 1200]
        seconds = (right-left).total_seconds()
        batches.append(dict(start=info['start'], end=info['asOf'], added=info['additions'],
                            gap=(left-previous).total_seconds(), seconds=seconds,
                            perHour=3600*info['additions']/seconds,
                            firstHour=first['added'] if first['seconds']==3600 else None,
                            fullBlocks=len(complete), blocksOnPace=sum(3*w['added']>=target for w in complete),
                            emptyBlocks=sum(not w['added'] for w in complete)))
        previous = right
    elapsed = (previous-start).total_seconds()
    products = [p for r in ledgers for p in r['products']]
    delayed = 0
    for p in late:
        created, readback = time_of(p['simulated']), time_of(p['at'])
        if not any(time_of(b['start']) <= created < time_of(b['end']) <= readback < previous
                   for b in batches):
            raise ValueError('Late readback outside its measured trials')
        key = p.get('formulaSettings')
        if p['alpha'] in seen or not key or key in formulas:
            raise ValueError('Repeated late product or incomplete formula')
        formulas.add(key)
        seen.add(p['alpha'])
        products.append(p)
        delayed += 1
    hours = windows(start, previous, products)
    blocks = windows(start, previous, products, minutes=20)
    return dict(target=target, batches=batches, seconds=elapsed, additions=len(seen),
                delayed=delayed, hours=hours, twentyMinutes=blocks,
                wallHoursOnPace=sum(w['added']>=target and w['seconds']==3600 for w in hours),
                wallBlocksOnPace=sum(3*w['added']>=target and w['seconds']==1200 for w in blocks),
                fullWindows=sum(len([w for w in r['hours'] if w['seconds']==3600]) for r in ledgers),
                perHour=len(seen)*3600/elapsed,
                runsOnPace=sum(b['perHour']>=target for b in batches),
                firstHoursOnPace=sum(b['firstHour'] is not None and b['firstHour']>=target for b in batches))


def verify(row, job, report, request_key, actual_key):
    alpha = row['alpha']
    if (job['state'] != 'complete' or (job.get('dispatch') or {}).get('status') != 201
            or not job.get('simulation') or report.get('status') != 'admitted'
            or (job.get('admission') or {}).get('status') != 'admitted'):
        raise ValueError(f'{alpha}: missing new simulation or admission')
    detail = row['detail']
    pc = prod.value(report['prodCheck'], alpha)
    evidence = report.get('researchEvidence') or row['researchEvidence']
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
    if any(j.get('thesis') for j in jobs):
        return consultant_receipts(folder, cutoff)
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
                hours=cohorts(start, now, products, accepted),
                twentyMinutes=cohorts(start, now, products, accepted, minutes=20), products=products)


def source_outcomes(jobs, baseline, aliases, products):
    """Compare observed outcomes by the pre-registered reference, using the launch inventory."""
    prior = set(baseline['submitted']) | set(baseline['reserve'])
    ready = {r['alpha'] for r in products}
    groups = {k:Counter() for k in ('inBank', 'outside', 'unspecified')}
    for job in jobs:
        if (job.get('role') != 'candidate' or job['state'] != 'complete'
                or (job.get('dispatch') or {}).get('status') != 201):
            continue
        ref = job.get('referenceId')
        references = {ref, aliases.get(ref)} - {None}
        group = 'unspecified' if not ref else 'inBank' if references & prior else 'outside'
        stats = groups[group]
        stats['measured'] += 1
        if consultant.decision(job['detail']['is']['checks'], simulation=True) != 'passed':
            continue
        stats['simulation'] += 1
        result = job.get('admission') or {}
        if any(not pair['allowed'] and pair['against'] in references for pair in result.get('pairs', [])):
            stats['conflictWithReference'] += 1
        if (result.get('coexistenceChecked') or job.get('checkHistory') or
                result.get('status') in ('economic_rejected', 'admitted')):
            stats['coexistence'] += 1
        if (job.get('economicReview') or {}).get('retain'):
            stats['retained'] += 1
        if job['alpha'] in ready:
            stats['added'] += 1
    return groups


def consultant_receipts(folder, cutoff=None, *, late_only=False):
    """Time the first proven daily shortlist readback. Keep previously submitted receipts."""
    from brain_v5_advisor import assess, identity, verified, readback, record
    from brain_v5_selection import comparison_id, require_contrast, reviewed, validate
    from brain_consultant import pyramids
    now = cutoff or datetime.now(timezone.utc)
    jobs = read(folder/'results-state.json')
    accepted, measured = simulation_counts(jobs,now)
    proof_folder = folder
    if late_only:
        from brain_v5_late import recovered
        updates = recovered(folder, jobs)
        proof_folder = folder / 'late'
    baseline = read(folder/'baseline.json')
    historical = set(baseline['submitted'] + baseline['reserve'])
    first = min(time_of(j['dispatch']['at']) for j in accepted)
    origin = read(folder/'trial-start.json',{}) or read(folder/'worker.json',{})
    start = min(first,time_of(origin['startedAt'])) if origin else first
    registered = {j['id']:j for path in folder.glob('batch-*.json') for j in read(path)}
    legacy = read(folder/'advisor-audit/audit.json',{})
    with reserve.reserve_transaction():
        live = {r['id'] for r in read(reserve.BANK/'submitted-current.json')['body']['results']}
        master = {r['alpha']:r for r in read(reserve.BANK/'representatives.json')}
        latest = {r['alpha']:r for r in read(reserve.BANK/'分类'/CURRENT_IDEA_FILE)}
        selected = readback(read,set(latest))
    research = reserve.policy().tools.evidence.research
    products, seen, keys, omitted = [], set(), set(), []
    for j in accepted:
        a = j.get('alpha')
        if not a or a in historical or j['state']!='complete' or j.get('role')!='candidate':
            continue
        if late_only:
            if a not in updates:
                continue
            j = updates[a]
        receipt=read(proof_folder/f'advisor-{a}.json')
        if not receipt or time_of(receipt['readbackAt'])>=now:
            continue
        if a not in live and (a not in selected or a not in master or latest[a]!=master[a]):
            omitted.append(a)
            continue
        if (not j.get('simulation') or receipt['id']!=j['id'] or receipt['alpha']!=a
                or not identity(j,receipt['detail']) or not identity(j,j['detail'])
                or any(j[k]!=v for k,v in registered[j['id']].items())
                or time_of(j['registeredAt'])>time_of(j['requestStartedAt'])
                or time_of(j['dispatch']['at'])>time_of(receipt['readbackAt'])):
            raise ValueError('Missing economic registration or measurement: '+a)
        history=j.get('checkHistory',[])
        if j.get('thesis'):
            validate(j)
            other = comparison_id(j['thesis'])
            if other:
                controls = {row['id']:row for row in accepted if row['id']==other}
                if other not in controls or any(controls[other][k] != v for k,v in registered[other].items()):
                    raise ValueError('Unverified matched control: '+a)
                require_contrast(j, controls, j['economicReview'])
            if (not reviewed(j) or receipt.get('economicReview') != j['economicReview']
                    or time_of(j['economicReview']['reviewedAt']) > time_of(receipt['readbackAt'])):
                raise ValueError('Invalid result interpretation: '+a)
        else:
            if not receipt.get('review') or a not in legacy:
                raise ValueError('Missing economic review: '+a)
            history=history+legacy[a]['checkHistory']
        proof=assess(a,[e['response'] for e in history])
        if not verified(a,proof) or proof!=receipt['proof']:
            raise ValueError('Platform proof mismatch: '+a)
        report=read(proof_folder/f'admission-{a}.json')
        if report['status']!='admitted' or report['alpha']!=a:
            raise ValueError('Admission mismatch: '+a)
        pairs=receipt.get('pairs',report['pairs'])
        evidence=record(a,proof,pairs)
        if a not in live and (master[a].get('advisorEvidence')!=proof
                              or master[a]['researchEvidence']!=evidence):
            raise ValueError('Candidate evidence mismatch: '+a)
        group={p['against'] for p in pairs}
        # Historical reserves participate in identity deduplication only.
        original_ideas = set(baseline['reserve']) & (set(latest) | live)
        references = set(baseline['submitted']) | original_ideas
        if len(group)!=len(pairs) or a in group or not references <= group:
            raise ValueError('Incomplete reference comparison: '+a)
        key=research.request_key(j['request'])
        if a in seen or key in keys or research.actual_key(receipt['detail'])!=key:
            raise ValueError('Duplicate or mismatched candidate: '+a)
        seen.add(a)
        keys.add(key)
        metrics=j['detail']['is']
        products.append(dict(id=j['id'],alpha=a,family=j['family'],title=j['title'],
                    formulaSettings=json.dumps(key,ensure_ascii=False,separators=(',',':')),
                    at=receipt['readbackAt'],simulated=j['dispatch']['at'],mode=proof['source'],
                    sharpe=metrics['sharpe'],fitness=metrics['fitness'],turnover=metrics['turnover'],
                    self=evidence['selfMax'],prod=evidence['prodMax'],dataDiversity='PASS',
                    eligiblePyramids=pyramids(proof['fullCheck']['body']['is']['checks']),
                    submitted=evidence['submittedCompared'],reserve=len(pairs)-evidence['submittedCompared'],
                    exceptions=sum(p['r']>=.70 for p in pairs),alreadySubmitted=a in live))
    products.sort(key=lambda x:x['at'])
    elapsed=(now-start).total_seconds()
    if elapsed<=0:
        raise ValueError('Empty trial interval')
    return dict(start=start.isoformat(),asOf=now.isoformat(),seconds=elapsed,accepted=len(accepted),
                measured=measured,additions=len(products),perHour=len(products)*3600/elapsed,
                simulationsInProgress=sum(j['state'] in ('running','sending','awaiting_detail') for j in jobs),
                outcomes=dict(Counter(outcome(j) for j in jobs)),omitted=omitted,
                hours=cohorts(start,now,products,accepted),
                twentyMinutes=cohorts(start,now,products,accepted,minutes=20),products=products)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('--end', type=time_of)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    summary = consultant_receipts(args.folder.resolve(), args.end)
    if args.out:
        args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print({k: v for k, v in summary.items() if k not in {'products', 'hours', 'twentyMinutes'}})
    print([(x['seconds'], x['added']) for x in summary['hours']])
