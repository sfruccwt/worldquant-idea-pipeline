"""Read-only V4 simulation, admission and correlation-check observations."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from statistics import median

from brain_consultant import decision, pyramids, scope
from brain_reserve_categories import CURRENT_IDEA_FILE
from brain_simulation_usage import in_flight_time

PC = 'PROD_CORRELATION'
SC = 'SELF_CORRELATION'


def read(path, default):
    return json.loads(path.read_text(encoding='utf-8-sig')) if path.is_file() else default


def seconds(start, end):
    return (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds()


def distribution(values):
    timed = [x for x in values if x is not None]
    if not timed:
        return {'n': 0}
    return dict(n=len(timed), min=min(timed), median=median(timed),
                max=max(timed), total=round(sum(timed), 6))


def measured(job):
    """A duplicate can carry an archived result only after the worker has matched it."""
    detail = job.get('detail') or {}
    if job['state'] not in ('complete', 'duplicate', 'platform_reused'):
        return None
    if detail.get('type') == 'REGULAR' and scope(detail.get('settings', {})):
        return detail
    return None


def checks_from(receipt):
    body = receipt.get('body')
    return (body.get('is') or {}).get('checks', []) if isinstance(body, dict) else []


def check_observation(job, until):
    """The same HTTP response can report both correlations. Count its elapsed time once."""
    admission = job.get('admission') or {}
    final = admission.get('fullCheck') or {}
    history = list(job.get('checkHistory') or [])
    if not history and final:
        history.append(dict(at=final.get('at'), status=final.get('status'),
                            elapsedSeconds=final.get('elapsedSeconds'),
                            verdicts={c['name']: c['result'] for c in checks_from(final)
                                      if c['name'] in (SC, PC)}))
    status = admission.get('status')
    if not history and status not in ('pending', 'deferred'):
        return None
    completed = job.get('completedAt')
    first = history[0].get('at') if history else None
    last = history[-1].get('at') if history else None
    ended = status in ('admitted', 'rejected') and bool(final)
    result = dict(version=job['id'], state=status, attempts=len(history),
                  httpSeconds=[r.get('elapsedSeconds') for r in history],
                  httpStatus=[r.get('status') for r in history],
                  firstAt=first, lastAt=last,
                  verdicts=[{k: (r.get('verdicts') or {}).get(k, 'MISSING') for k in (SC, PC)}
                            for r in history])
    if completed:
        if first:
            result['toFirstReceipt'] = seconds(completed, first)
        if ended and last:
            result['toFinalReceipt'] = seconds(completed, last)
        elif status in ('pending', 'deferred'):
            result['openSeconds'] = seconds(completed, until)
    return result


def check_report(jobs, until):
    rows = [item for job in jobs if (item := check_observation(job, until))]
    attempts = [record for row in rows for record in row['verdicts']]
    latest = [row['verdicts'][-1] for row in rows if row['verdicts']]
    def summary(records):
        return {k: dict(Counter(v[k] for v in records)) for k in (SC, PC)}
    return dict(requests=len(attempts), versions=len(latest),
                responses=summary(attempts), lastByVersion=summary(latest),
                errorResponses=sum('ERROR' in v.values() for v in attempts),
                status=dict(Counter(str(code) for item in rows for code in item['httpStatus'])),
                elapsedSeconds=distribution(s for r in rows for s in r['httpSeconds']),
                toFirstReceipt=distribution(r.get('toFirstReceipt') for r in rows),
                toFinalReceipt=distribution(r.get('toFinalReceipt') for r in rows),
                openSeconds=distribution(r.get('openSeconds') for r in rows), rows=rows)


def outcome(job):
    admission = job.get('admission') or {}
    status = admission.get('status')
    detail = measured(job)
    if not detail:
        return job['state']
    if status == 'admitted':
        return 'admitted'
    if status in ('pending', 'deferred'):
        return status
    sim = decision(detail['is'].get('checks', []), simulation=True)
    if sim == 'rejected':
        return 'simulationRejected'
    if status != 'rejected':
        return 'awaitingAdmission'
    if admission.get('fullCheck'):
        return 'fullRejected'
    if any(not p['allowed'] for p in admission.get('pairs', [])):
        return 'correlationConflict'
    return 'localRejected'


def identity(detail):
    code = detail['regular']['code']
    formula = ''.join(re.findall(r'"[^"]*"|\x27[^\x27]*\x27|[^\s]', code))
    settings = dict(detail['settings'])
    settings['testPeriod'] = re.sub(r'0[MD]', '', settings.get('testPeriod') or 'P0Y')
    return formula, json.dumps(settings, sort_keys=True)


def accepted_jobs(jobs):
    seen = set()
    for job in jobs:
        if (job.get('dispatch') or {}).get('status') != 201:
            continue
        key = job.get('simulation') or job['id']
        if key not in seen:
            seen.add(key)
            yield job


def products(jobs, baseline, current, submitted):
    """Keep historical admissions distinct from those still held or already submitted."""
    original = set(baseline['reserve']) | set(baseline['submitted'])
    seen, formulas = set(), set()
    result = []
    for job in jobs:
        entry = job.get('admission') or {}
        if entry.get('status') != 'admitted':
            continue
        detail = measured(job)
        if not detail:
            raise ValueError(f"{job['id']}: missing consultant receipt for admission")
        alpha = detail['id']
        key = identity(detail)
        duplicate = alpha in seen or key in formulas
        seen.add(alpha)
        formulas.add(key)
        if duplicate or alpha in original:
            continue
        info = entry.get('consultantProfile') or job.get('consultantProfile') or {}
        checks = checks_from(entry.get('fullCheck') or {})
        state = 'submitted' if alpha in submitted else 'current' if alpha in current else 'outside'
        result.append(dict(version=job['id'], alpha=alpha, family=job['family'], location=state,
                           fresh=job['state']=='complete' and (job.get('dispatch') or {}).get('status')==201,
                           fullVerdict=decision(checks), pyramids=pyramids(checks),
                           **{k: info.get(k) for k in ('deltaSharpe','commonDays','baseSize','prod','self')}))
    return result


def stages(jobs):
    regular = Counter()
    causes = Counter()
    labels = Counter()
    towers = Counter()
    for job in jobs:
        labels[outcome(job)] += 1
        detail = measured(job)
        if not detail:
            continue
        checks = detail['is'].get('checks', [])
        regular[decision(checks, simulation=True)] += 1
        towers.update(pyramids(checks))
        failed = {c['name'] for c in checks if c.get('result') == 'FAIL'}
        failed.update(c['name'] for c in (job.get('admission') or {}).get('failedChecks', []))
        causes.update(sorted(failed - {'REGULAR_SUBMISSION'}))
    return dict(count=len(jobs), measured=sum(regular.values()), regular=dict(regular),
                outcomes=dict(labels), failures=dict(causes), potentialCategories=dict(towers))


def snapshot(jobs, baseline, checkpoint, current, submitted, until, slots=None):
    accepted = list(accepted_jobs(jobs))
    fresh = [j for j in accepted if j['state']=='complete']
    archived = [j for j in jobs if j['state'] in ('duplicate', 'platform_reused') and measured(j)]
    entries = products(jobs, baseline, current, submitted)
    held = [r for r in entries if r['location'] != 'outside']
    n = len(accepted)
    groups = defaultdict(list)
    for job in accepted:
        groups[job.get('openingSource', 'unclassified')].append(job)
    def per_hundred(count):
        return 100*count/n if n else None
    report = dict(asOf=until, checkpointAt=checkpoint.get('at'), phase=checkpoint.get('phase'),
                  activeIdea=checkpoint.get('activeIdea'), registered=len(jobs),
                  states=dict(Counter(job['state'] for job in jobs)), checkpointAccepted=checkpoint.get('accepted'),
                  accepted=stages(accepted), newlyMeasured=stages(fresh), archived=stages(archived),
                  bySource={k:stages(v) for k,v in groups.items()}, checks=check_report(jobs,until),
                  products=entries, admitted=len(entries), retained=len(held),
                  admittedPer100=per_hundred(len(entries)), retainedPer100=per_hundred(len(held)),
                  freshAdmittedPer100=per_hundred(sum(r['fresh'] for r in entries)),
                  categories=dict(Counter(k for r in entries for k in r['pyramids'])),
                  countable=sum(bool(r['pyramids']) for r in entries),
                  checkpointOnly=sorted(set(checkpoint.get('admitted',{}))-{r['alpha'] for r in held}),
                  receiptsOnly=sorted({r['alpha'] for r in held}-set(checkpoint.get('admitted',{}))))
    if n and slots:
        try:
            clock = in_flight_time(accepted, slots, until)
        except ValueError as error:
            report['timingUnavailable'] = str(error)
        else:
            report['timing'] = clock
            report['admittedPerHour'] = 3600*len(entries)/clock['seconds']
    return report


def observe(directory, bank, slots=None):
    jobs = read(directory/'results-state.json', [])
    baseline = read(directory/'baseline.json', None)
    checkpoint = read(directory/'checkpoint.json', {})
    if baseline is None:
        raise ValueError('A production baseline is required to identify new admissions')
    current = read(bank/'分类'/CURRENT_IDEA_FILE, None)
    submitted = read(bank/'submitted-current.json', None)
    if current is None or submitted is None:
        raise ValueError('Need both the current Idea list and submitted snapshot')
    until = (checkpoint['at'] if checkpoint.get('phase') in ('completed','paused')
             else datetime.now(timezone.utc).isoformat())
    return snapshot(jobs,baseline,checkpoint,{r['alpha'] for r in current},
                    {r['id'] for r in submitted['body']['results']},until,slots)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, help='V4 production directory')
    parser.add_argument('--bank', type=Path, help='Unified reserve directory')
    parser.add_argument('--slots', type=int, help='Use only for a fixed allocation')
    args = parser.parse_args()
    bank = args.bank or args.directory.parent/'alpha-submit-ready-40-20261121'
    print(json.dumps(observe(args.directory,bank,args.slots),ensure_ascii=False,indent=2))
