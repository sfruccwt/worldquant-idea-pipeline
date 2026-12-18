"""Read-only V4 simulation, admission and correlation-check observations."""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
from statistics import median

from brain_consultant import BASIC, LABELS, MANDATORY, TIME_TEST, decision, pyramids, scope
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


def warning_review(rows, *, simulation):
    """Identify unclassified WARNINGs without treating a required test as a label."""
    warnings = {r['name'] for r in rows if r.get('result')=='WARNING'}
    unknown = warnings - LABELS - BASIC - MANDATORY - TIME_TEST
    if not unknown:
        return [],False
    kept = [r for r in rows if r['name'] not in unknown or r.get('result')!='WARNING']
    pending_only = (decision(rows,simulation=simulation)=='pending'
                    and decision(kept,simulation=simulation)=='passed')
    return sorted(unknown),pending_only


def check_history(job):
    admission = job.get('admission') or {}
    final = admission.get('fullCheck') or {}
    history = list(job.get('checkHistory') or [])
    if not history and final:
        history.append(dict(at=final.get('at'), status=final.get('status'),
                            elapsedSeconds=final.get('elapsedSeconds'),
                            verdicts={c['name']: c['result'] for c in checks_from(final)
                                      if c['name'] in (SC, PC)}))
    if history and final and 'values' not in history[-1]:
        latest = {r['name']:r['value'] for r in checks_from(final)
                  if r['name'] in (SC, PC) and r.get('value') is not None}
        history[-1] = {**history[-1], 'values':latest}
    if history and final and 'retryAfter' not in history[-1]:
        retry = (final.get('headers') or {}).get('retry-after')
        history[-1] = {**history[-1], 'retryAfter':retry}
    return history


def check_progress(history, final):
    """Separate the latest HTTP response from the best evidence ever received."""
    if not history:
        return 'unrequested', 'unrequested'
    last = history[-1]
    response = last.get('response') or final
    code = last.get('status')
    if code is None:
        latest = 'transportError'
    elif code != 200:
        latest = f'http{code}'
    elif last.get('verdicts') or checks_from(response):
        latest = 'checks'
    elif response.get('body') == '':
        latest = 'emptyString'
    else:
        latest = 'noDetails'
    ok = [r for r in history if r.get('status') == 200]
    if not ok:
        limited = all(r.get('status') == 429 for r in history)
        return latest, 'throttledOnly' if limited else 'no200'
    if any(both_correlations(r) for r in ok):
        return latest, 'paired'
    seen = {(name, value) for r in ok for name, value in (r.get('verdicts') or {}).items()
            if name in (SC, PC)}
    judged = {name for name, value in seen if value in ('PASS', 'FAIL')}
    if len(judged) == 2:
        return latest, 'separateOnly'
    if judged:
        return latest, 'selfOnly' if SC in judged else 'prodOnly'
    return latest, 'unresolved' if seen else 'noCorrelation'


def last_pending_detail(job):
    """Use a single saved check. Empty and throttled responses contain no new verdicts."""
    admission = job.get('admission') or {}
    if admission.get('status') not in ('pending', 'deferred'):
        return None
    history = check_history(job)
    for i in range(len(history)-1, -1, -1):
        h = history[i]
        if h.get('status') != 200:
            continue
        receipt = h.get('response') or (admission.get('fullCheck') if i == len(history)-1 else None)
        rows = checks_from(receipt or {})
        if rows:
            return i+1, h.get('at'), rows
        if h.get('verdicts'):
            return None


def check_blockers(jobs):
    """Distinguish unresolved correlations from warnings that would still prevent approval."""
    warnings, correlations_only, both = {}, {}, {}
    for job in jobs:
        detail = last_pending_detail(job)
        if not detail:
            continue
        attempt, at, rows = detail
        names, only = warning_review(rows, simulation=False)
        if only:
            warnings[job['id']] = names
            continue
        correlations = {r['name']: r.get('result') for r in rows if r['name'] in (SC, PC)}
        if (set(correlations) != {SC, PC} or not set(correlations.values()) <= {'PASS','ERROR','PENDING'}
                or all(v == 'PASS' for v in correlations.values())):
            continue
        hypothetical = [dict(r, result='PASS') if r['name'] in (SC, PC)
                        and r.get('result') in ('ERROR','PENDING') else r for r in rows]
        evidence = dict(at=at, attempt=attempt, correlations=correlations)
        if decision(hypothetical) == 'passed':
            correlations_only[job['id']] = evidence
        elif warning_review(hypothetical, simulation=False)[1]:
            both[job['id']] = dict(evidence, warnings=names)
    return dict(pendingOnlyWarnings=warnings, pendingOnlyCorrelations=correlations_only,
                warningsIfCorrelationsPass=both)


def check_observation(job, until):
    """The same HTTP response can report both correlations. Count its elapsed time once."""
    admission = job.get('admission') or {}
    final = admission.get('fullCheck') or {}
    history = check_history(job)
    status = admission.get('status')
    if not history and status not in ('pending', 'deferred'):
        return None
    completed = job.get('completedAt')
    responses = [r for r in history if r.get('status') is not None]
    missing = [r for r in history if r.get('status') is None]
    first = responses[0].get('at') if responses else None
    last = responses[-1].get('at') if responses else None
    ended = status in ('admitted', 'rejected') and bool(final)
    successful = [r for r in responses if r['status'] == 200]
    judged = next((r for r in successful if both_correlations(r)), None)
    waiting = None
    if status in ('pending', 'deferred'):
        if not history:
            waiting = 'firstCheck' if admission.get('coexistenceChecked') else 'local'
        elif not successful:
            waiting = 'first200'
        elif judged:
            waiting = 'afterCorrelations'
        else:
            waiting = 'correlations'
    latest, evidence = check_progress(history, final)
    result = dict(version=job['id'], state=status, attempts=len(history),
                  waiting=waiting, latestResponse=latest, evidence=evidence,
                  numericHistory=[dict(at=r.get('at'), attempt=i, values=r['values'])
                                  for i,r in enumerate(history,1) if r.get('status') == 200 and r.get('values')],
                  httpSeconds=[r.get('elapsedSeconds') for r in responses],
                  httpStatus=[r.get('status') for r in responses],
                  transportErrors=[r.get('transportError','unknown') for r in missing],
                  unavailableSeconds=[r.get('elapsedSeconds') for r in missing],
                  firstAt=first, lastAt=last,
                  verdicts=[{k: ((r.get('verdicts') or {}).get(k, 'MISSING') if r['status'] == 200
                                 else f"HTTP_{r['status']}") for k in (SC, PC)}
                            for r in responses])
    if waiting and waiting != 'local' and job.get('checkDue') is not None:
        result['secondsPastDue'] = datetime.fromisoformat(until).timestamp() - job['checkDue']
    if completed:
        if first:
            result['toFirstReceipt'] = seconds(completed, first)
        if successful and successful[0].get('at'):
            result['toFirst200'] = seconds(completed, successful[0]['at'])
        for label, key in ((SC, 'toFirstSC'), (PC, 'toFirstPC')):
            verdict = next((r for r in successful
                            if (r.get('verdicts') or {}).get(label) in ('PASS', 'FAIL')), None)
            if verdict and verdict.get('at'):
                result[key] = seconds(completed, verdict['at'])
        if judged and judged.get('at'):
            result['toBothCorrelations'] = seconds(completed, judged['at'])
        if ended and last:
            result['toFinalReceipt'] = seconds(completed, last)
        elif status in ('pending', 'deferred'):
            result['openSeconds'] = seconds(completed, until)
    return result


def both_correlations(response):
    return all((response.get('verdicts') or {}).get(key) in ('PASS', 'FAIL') for key in (SC, PC))


def confirmed_empty(attempt):
    raw = attempt.get('response') or {}
    return (attempt.get('status') == raw.get('status') == 200 and raw.get('body') == ''
            and not attempt.get('verdicts') and float((raw.get('headers') or {}).get('retry-after') or 0) > 0)


def empty_rechecks(jobs):
    """Measure the immediate follow-up to a confirmed empty response with a positive Retry-After."""
    groups = defaultdict(Counter)
    for job in jobs:
        history = check_history(job)
        for prior, current in zip(history, history[1:]):
            if (not confirmed_empty(prior) or not prior.get('at') or not current.get('at')
                    or current.get('elapsedSeconds') is None):
                continue
            wait = seconds(prior['at'], current['at']) - current['elapsedSeconds']
            group = groups['under15' if wait < 900 else '15to30' if wait < 1800 else '30plus']
            group['requests'] += 1
            status = current.get('status')
            if status != 200:
                group['throttled' if status == 429 else 'unavailable'] += 1
                continue
            verdicts = current.get('verdicts') or {}
            if not all(verdicts.get(k) for k in (SC, PC)):
                group['missingFields'] += 1
                continue
            group['bothJudged' if both_correlations(current) else 'unresolved'] += 1
    return {key: dict(counts) for key, counts in groups.items()}


def after_three_empty(jobs):
    """Describe requests following three other recent empty responses. This does not set a rate limit."""
    events = []
    for job in jobs:
        history = check_history(job)
        latest = (job.get('admission') or {}).get('fullCheck')
        if history and latest and 'response' not in history[-1]:
            history[-1] = {**history[-1], 'response': latest}
        for i, h in enumerate(history, 1):
            if h.get('at'):
                events.append((datetime.fromisoformat(h['at']).timestamp(), job['id'], i, h))
    starts, previous, last_ok = {}, {}, {}
    counts = defaultdict(Counter)
    for end, version, _, h in sorted(events):
        elapsed = h.get('elapsedSeconds')
        start = end - (elapsed or 0)
        starts = {k: t for k, t in starts.items() if 0 <= start - t < 300}
        if len(starts) >= 3 and version not in starts and elapsed is not None:
            age = start - last_ok[version] if version in last_ok else None
            if age is None or age >= 1800:
                kind = 'noRecent200'
            elif age >= 900 and confirmed_empty(previous[version]):
                kind = 'timedRecheck'
            else:
                kind = 'other'
            group = counts[kind]
            group['requests'] += 1
            if h.get('status') == 429:
                group['throttled'] += 1
            elif h.get('status') == 200 and all((h.get('verdicts') or {}).get(k) for k in (SC, PC)):
                group['bothFields'] += 1
                if both_correlations(h):
                    group['bothJudged'] += 1
            else:
                group['other'] += 1
        if confirmed_empty(h):
            starts.setdefault(version, end)
        if h.get('status') == 200:
            last_ok[version] = end
        previous[version] = h
    return {key: dict(group) for key, group in counts.items()}


def check_throttles(jobs):
    """Distinguish the next HTTP success from a return of conclusive SC and PC results."""
    events = [(job['id'], i, h) for job in jobs for i,h in enumerate(check_history(job), 1)
              if h.get('at') and h.get('status') is not None]
    events.sort(key=lambda item: datetime.fromisoformat(item[2]['at']))
    later, ok, both = {}, {}, {}
    next_http = next_ok = next_both = None
    limits = []
    for version, i, h in reversed(events):
        if h['status'] == 429:
            def delay(at):
                return seconds(h['at'], at) if at else None
            limits.append(dict(version=version, attempt=i, at=h['at'], retryAfter=h.get('retryAfter'),
                               toNextReceipt=delay(next_http), toNext200=delay(next_ok),
                               toNextBoth=delay(next_both), toSameVersion=delay(later.get(version)),
                               toSame200=delay(ok.get(version)), toSameBoth=delay(both.get(version))))
        if h['status'] == 200:
            next_ok = ok[version] = h['at']
            if both_correlations(h):
                next_both = both[version] = h['at']
        next_http = later[version] = h['at']
    return list(reversed(limits))


def check_windows(jobs, until):
    """Count versions old enough to observe the whole window, including those still waiting."""
    windows = [dict(minutes=m, versions=0, attempted=0, http200=0, sc=0, pc=0, both=0,
                    errors=0, throttled=0) for m in (5,15,30,60)]
    for job in jobs:
        start = job.get('completedAt')
        history = check_history(job)
        if not start or not (history or (job.get('admission') or {}).get('coexistenceChecked')):
            continue
        age = seconds(start, until)
        dated = [(seconds(start, h['at']), h) for h in history if h.get('at')]
        for row in windows:
            limit = row['minutes'] * 60
            if age < limit:
                continue
            seen = [h for t,h in dated if 0 <= t <= limit]
            ok = [h for h in seen if h.get('status') == 200]
            row['versions'] += 1
            row['attempted'] += bool(seen)
            row['http200'] += bool(ok)
            for key, name in (('sc',SC),('pc',PC)):
                row[key] += any((r.get('verdicts') or {}).get(name) in ('PASS','FAIL') for r in ok)
            row['both'] += any(both_correlations(h) for h in ok)
            row['errors'] += any('ERROR' in (r.get('verdicts') or {}).values() for r in ok)
            row['throttled'] += any(r.get('status') == 429 for r in seen)
    return windows


def check_flow(jobs, until, minutes):
    """Reconcile new demand, first attempts, repeat checks and closures over (start, end]."""
    span = minutes * 60
    events = Counter()
    before, after = Counter(), Counter()
    skipped = []
    for job in jobs:
        history = check_history(job)
        admission = job.get('admission') or {}
        if not (history or admission.get('coexistenceChecked')):
            continue
        completed = job.get('completedAt')
        if not completed or any(not h.get('at') for h in history):
            skipped.append(job['id'])
            continue
        age = seconds(completed, until)
        if age < 0:
            continue
        dated = [(seconds(h['at'], until), h) for h in history]
        if dated and dated[0][0] > age:
            skipped.append(job['id'])
            continue
        closed = bool(dated and admission.get('fullCheck') and admission.get('status') in ('admitted','rejected'))
        if age < span:
            events['entered'] += 1
        if closed and 0 <= dated[-1][0] < span:
            events['closed'] += 1
        first = {}
        for n,(ago,h) in enumerate(dated, 1):
            if ago < 0:
                continue
            if ago < span:
                events['attempts'] += 1
                events['first' if n == 1 else 'secondToFourth' if n <= 4 else 'fifthOrLater'] += 1
                events['throttled'] += h.get('status') == 429
                events['http200'] += h.get('status') == 200
                events['errors'] += 'ERROR' in (h.get('verdicts') or {}).values()
            if h.get('status') == 200:
                first.setdefault('first200', ago)
                for name,key in ((SC,'firstSC'), (PC,'firstPC')):
                    if (h.get('verdicts') or {}).get(name) in ('PASS','FAIL'):
                        first.setdefault(key, ago)
        for key,ago in first.items():
            events[key] += ago < span
        for offset,queue in ((span,before), (0,after)):
            if age < offset or (closed and dated[-1][0] >= offset):
                continue
            queue['open'] += 1
            queue['noAttempt'] += not dated or dated[0][0] < offset
            queue['no200'] += first.get('first200', -1) < offset
            queue['noSC'] += first.get('firstSC', -1) < offset
            queue['noPC'] += first.get('firstPC', -1) < offset
    fields = ('open','noAttempt','no200','noSC','noPC')
    counts = ('entered','closed','attempts','first','secondToFourth','fifthOrLater',
              'http200','throttled','errors','first200','firstSC','firstPC')
    return dict(minutes=minutes, before={k:before[k] for k in fields},
                after={k:after[k] for k in fields}, excluded=skipped,
                **{k:events[k] for k in counts})


def check_contention(jobs, until):
    """Report the historical alternate-turn schedule as a comparison only."""
    end = datetime.fromisoformat(until).timestamp()
    events = []
    recent = []
    next_allowed = end
    waiting = []
    recorded = 0
    for job in jobs:
        history = check_history(job)
        for n, h in enumerate(history, 1):
            if not h.get('at'):
                continue
            finished = datetime.fromisoformat(h['at']).timestamp()
            if finished > end:
                continue
            # Only persisted attempts advance the worker's parity counter.
            if job.get('checkHistory'):
                recorded += 1
            next_allowed = max(next_allowed, finished + max(30, float(h.get('retryAfter') or 0)))
            if finished >= end-900:
                recent.append(finished)
            if h.get('elapsedSeconds') is not None:
                events.append((finished - h['elapsedSeconds'], job['id'], n))
        admission = job.get('admission') or {}
        due = job.get('checkDue')
        if (admission.get('status') in ('pending','deferred') and admission.get('coexistenceChecked')
                and due is not None and due <= end):
            waiting.append((due, job['id'], len(history)+1))

    def opportunities(start, exclude=None):
        turns = [(version, n) for t, version, n in events if t >= start and version != exclude]
        return dict(attempts=len(turns), versions=len({v for v, n in turns}),
                    first=sum(n == 1 for v,n in turns), fifthOrLater=sum(n >= 5 for v,n in turns))
    recent.sort()
    gaps = [b-a for a,b in zip(recent, recent[1:])]
    cadence = median(gaps) if gaps else None
    rows = []
    # Future arrivals and retries come after all versions already due. Each odd
    # request removes at least one such version from this pass through the queue.
    first_odd = recorded + 1 + recorded % 2
    for ahead,(due,k,n) in enumerate(sorted(waiting, key=lambda entry:entry[0])):
        estimate = None
        if cadence is not None:
            step = max(30, cadence)
            estimate = max(next_allowed, recent[-1]+step) - end + ahead*step
        rows.append(dict(version=k, nextAttempt=n, pastDue=end-due, **opportunities(due,k),
                         position=ahead+1, alternateTurnEstimate=first_odd+2*ahead,
                         spacingSeconds=next_allowed-end+ahead*30,
                         estimatedSeconds=estimate))
    return dict(last15Minutes=opportunities(end-900), overdue=rows, recordedRequests=recorded,
                recentIntervals=len(gaps), medianIntervalSeconds=cadence)


def correlation_paths(rows):
    """Record per-version evidence across retries while keeping paired verdicts on one receipt."""
    paths = {}
    for key in (SC, PC):
        group = dict(judged=[], unavailableOnLatest=[], errorAfterJudgment=[],
                     judgedAfterError=[], changedJudgment=[])
        for row in rows:
            series = [r[key] for r in row['verdicts']]
            judged = [i for i, value in enumerate(series) if value in ('PASS', 'FAIL')]
            if not judged:
                continue
            version = row['version']
            group['judged'].append(version)
            if judged[-1] != len(series) - 1:
                group['unavailableOnLatest'].append(version)
            if 'ERROR' in series[judged[0]+1:]:
                group['errorAfterJudgment'].append(version)
            if 'ERROR' in series[:judged[-1]]:
                group['judgedAfterError'].append(version)
            if len({series[i] for i in judged}) > 1:
                group['changedJudgment'].append(version)
        paths[key] = group
    separate = set(paths[SC]['judged']) & set(paths[PC]['judged'])
    paths['differentReceiptsOnly'] = [row['version'] for row in rows if row['version'] in separate
                                      and not any(all(v[k] in ('PASS', 'FAIL') for k in (SC, PC))
                                                  for v in row['verdicts'])]
    return paths


def warning_records(jobs):
    """Preserve both the platform wording and the numeric fields for each warning."""
    def warnings(rows):
        return [r for r in rows if r.get('result') == 'WARNING']
    result = {}
    for job in jobs:
        data = job.get('detail') or job.get('returnedDetail') or {}
        simulation = warnings((data.get('is') or {}).get('checks', []))
        receipts = [{'at': h.get('at'), 'warnings': items} for h in job.get('checkHistory', [])
                    if (items := warnings(checks_from(h.get('response') or {})))]
        if simulation or receipts:
            result[job['id']] = dict(alpha=job.get('alpha'), simulation=simulation, checks=receipts)
    return result


def check_report(jobs, until):
    rows = [item for job in jobs if (item := check_observation(job, until))]
    attempts = [record for row in rows for record in row['verdicts']]
    latest = [row['verdicts'][-1] for row in rows if row['verdicts']]
    def summary(records):
        return {k: dict(Counter(v[k] for v in records)) for k in (SC, PC)}
    numbers = {k:sum(any(k in r['values'] for r in row['numericHistory']) for row in rows)
               for k in (SC, PC)}
    waiting = defaultdict(list)
    open_evidence = {}
    for row in rows:
        if row['waiting']:
            waiting[row['waiting']].append(row)
            if row['waiting'] != 'local':
                group = open_evidence.setdefault(row['latestResponse'], {})
                group.setdefault(row['evidence'], []).append(row['version'])
    queues = {}
    for key, group in waiting.items():
        elapsed = [r['secondsPastDue'] for r in group if 'secondsPastDue' in r]
        queues[key] = dict(versions=[r['version'] for r in group],
                           openSeconds=distribution(r.get('openSeconds') for r in group),
                           pastDue=distribution(x for x in elapsed if x >= 0),
                           untilDue=distribution(-x for x in elapsed if x < 0))
    return dict(warnings=warning_records(jobs), requests=sum(r['attempts'] for r in rows), versions=sum(r['attempts']>0 for r in rows),
                throttled=check_throttles(jobs), windows=check_windows(jobs, until),
                emptyRechecks=empty_rechecks(jobs), afterThreeEmpty=after_three_empty(jobs),
                flow=[check_flow(jobs, until, m) for m in (15,30,60)],
                contention=check_contention(jobs, until),
                **check_blockers(jobs),
                waiting=queues, openEvidence=open_evidence, versionsWithValue=numbers,
                withoutCorrelation200=sum(code == 200 and all(v[k] == 'MISSING' for k in (SC, PC))
                                          for r in rows for code, v in zip(r['httpStatus'], r['verdicts'])),
                received=len(attempts),transportErrors=dict(Counter(k for r in rows for k in r['transportErrors'])),
                unavailableSeconds=distribution(s for r in rows for s in r['unavailableSeconds']),
                responses=summary(attempts), lastByVersion=summary(latest), paths=correlation_paths(rows),
                errorResponses=sum('ERROR' in v.values() for v in attempts),
                status=dict(Counter(str(code) for item in rows for code in item['httpStatus'])),
                elapsedSeconds=distribution(s for r in rows for s in r['httpSeconds']),
                toFirstReceipt=distribution(r.get('toFirstReceipt') for r in rows),
                toFirst200=distribution(r.get('toFirst200') for r in rows),
                toFirstSC=distribution(r.get('toFirstSC') for r in rows),
                toFirstPC=distribution(r.get('toFirstPC') for r in rows),
                toBothCorrelations=distribution(r.get('toBothCorrelations') for r in rows),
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


def curve_arrivals(jobs, directory, bank, until):
    """Measure the interval from completed simulation details to the saved daily PnL response."""
    rows = []
    for job in accepted_jobs(jobs):
        detail = measured(job)
        start = job.get('completedAt')
        if not start or not detail or job['state'] != 'complete':
            continue
        if decision(detail['is'].get('checks', []), simulation=True) == 'rejected':
            continue
        alpha = detail['id']
        for root in (directory, bank):
            receipt = read(root / 'daily-pnl' / f'{alpha}.json', {})
            at = receipt.get('at')
            if (receipt.get('status') == 200 and receipt.get('path') == f'/alphas/{alpha}/recordsets/daily-pnl'
                    and at and seconds(start, at) >= 0 and seconds(at, until) >= 0):
                rows.append(dict(version=job['id'], start=start, at=at, seconds=seconds(start, at)))
                break
    return rows


def capacity_breakdown(jobs, timing, arrivals=()):
    """Partition nominal slot seconds using the worker's own registration and request times."""
    stamp = datetime.fromisoformat
    parts = timing.get('segments', [timing])
    cutoff = stamp(timing['end'])
    change = defaultdict(Counter)

    def add(first, last, key):
        start = stamp(first)
        end = min(stamp(last), cutoff) if last else cutoff
        if end > start:
            change[start][key] += 1
            change[end][key] -= 1

    pool = list(accepted_jobs(jobs))
    pool.extend(j for j in jobs if (j.get('dispatch') or {}).get('status') != 201
                and j['state'] in ('planned', 'throttled', 'sending', 'uncertain', 'unresolved'))
    for j in pool:
        dispatch = j.get('dispatch') or {}
        registered = j.get('registeredAt')
        queued = j['state'] in ('planned', 'throttled')
        sent = None if queued else j.get('requestStartedAt')
        if not registered or (not queued and not sent):
            timing['capacityUnavailable'] = f"{j['id']}: missing registration or send time"
            return
        add(registered, sent, 'queue')
        if queued:
            continue
        accepted = dispatch.get('at') if dispatch.get('status') == 201 else None
        add(sent, accepted, 'sending')
        if not accepted:
            continue
        terminal = None
        if j['state'] not in ('running', 'sending', 'uncertain', 'unresolved'):
            terminal = (j.get('progress') or {}).get('at')
        add(accepted, terminal, 'active')
        detail = j.get('completedAt') or (j.get('detailResponse') or {}).get('at')
        if terminal and (detail or j['state'] == 'awaiting_detail'):
            add(terminal, detail, 'detail')

    for r in arrivals:
        add(r['start'], r['at'], 'toDailyPnl')
    for j in jobs:
        for h in check_history(j):
            if h.get('at') and h.get('elapsedSeconds') is not None:
                start = stamp(h['at']) - timedelta(seconds=h['elapsedSeconds'])
                add(start.isoformat(), h['at'], 'fullCheck')

    starts = [stamp(part['start']) for part in parts]
    counts = Counter()
    times = sorted(set(change) | set(starts) | {cutoff})
    for part in parts:
        part['slotSeconds'] = Counter()
        part['registeredOverlap'] = Counter()
    for left, right in zip(times, times[1:]):
        counts.update(change[left])
        if left < starts[0]:
            continue
        current = parts[bisect_right(starts, left)-1]
        totals = current['slotSeconds']
        width = (right - left).total_seconds()
        engaged = counts['active'] + counts['sending'] + counts['detail']
        room = max(0, current['slots'] - engaged)
        offered = min(room, counts['queue'])
        for key in ('active', 'sending', 'detail'):
            totals[key] += width * counts[key]
        totals['registeredWaiting'] += width * offered
        for key in ('toDailyPnl', 'fullCheck', 'sending', 'detail'):
            if counts[key]:
                current['registeredOverlap'][key] += width * offered
        totals['insufficientQueue'] += width * (room - offered)
        totals['overAllocation'] += width * max(0, engaged - current['slots'])


def allocation_time(jobs, changes, until):
    """Split occupied seconds at each actual capacity change, including running jobs."""
    jobs = list(accepted_jobs(jobs))
    stamp = datetime.fromisoformat
    cutoff = stamp(until)
    first = min(stamp(j['dispatch']['at']) for j in jobs)
    plan = sorted((stamp(r['asOf']), r['slots']) for r in changes if stamp(r['asOf']) <= cutoff)
    if not plan or plan[0][0] > first or any(n < 0 for _, n in plan):
        raise ValueError('Need nonnegative allocations from the first acceptance')
    if len({t for t,_ in plan}) != len(plan):
        raise ValueError('Multiple allocations at one timestamp')
    starts = [first] + [t for t, _ in plan if t > first]
    capacities = [n for _, n in plan][-len(starts):]
    cohorts = [[] for _ in starts]
    index = {}
    for job in jobs:
        start = stamp(job['dispatch']['at'])
        if start <= cutoff:
            cohorts[bisect_right(starts, start)-1].append(job)
            index[job['id']] = job
    # Differences of cumulative occupancy preserve carry-over and leading idle time.
    segments = []
    prior = Counter()
    capacity = busy = 0
    for left, right, slots, cohort in zip(starts, starts[1:]+[cutoff], capacities, cohorts):
        total = in_flight_time(jobs, len(jobs), right.isoformat())
        cumulative = Counter(total['byConcurrencySeconds'])
        times = cumulative - prior
        prior = cumulative
        elapsed = (right-left).total_seconds()
        occupied = sum(n*t for n,t in times.items())
        # Running simulations can outlive a reduction in allocated slots.
        assigned = sum(min(n, slots)*t for n,t in times.items())
        capacity += slots*elapsed
        busy += occupied
        cohort.sort(key=lambda j: stamp(j['dispatch']['at']))
        admitted = [stamp(j['dispatch']['at']) for j in cohort]

        def wait(job):
            progress = job.get('progress') or {}
            if job['state'] not in ('running','sending','uncertain','unresolved') and progress.get('at'):
                if stamp(progress['at']) <= cutoff:
                    return seconds(job['dispatch']['at'],progress['at'])
        durations = distribution(wait(j) for j in cohort)
        fill = None
        if slots and len(admitted)>=slots:
            finish = [stamp(j['progress']['at']) for j in cohort[:slots] if wait(j) is not None]
            if admitted[slots-1] < min([right]+finish):
                fill = (admitted[slots-1]-admitted[0]).total_seconds()
        segments.append(dict(start=left.isoformat(),end=right.isoformat(),slots=slots,
            seconds=elapsed,capacitySeconds=slots*elapsed,occupiedSeconds=occupied,
            allocatedOccupiedSeconds=assigned,excessInFlightSeconds=occupied-assigned,
            utilization=assigned/(slots*elapsed) if slots*elapsed else None,
            accepted=len(cohort),byConcurrencySeconds=dict(sorted(times.items())),
            waitForAcceptance=distribution(seconds(j['registeredAt'],j['dispatch']['at'])
                                           for j in cohort if j.get('registeredAt')),
            acceptedToProgress=durations,unfinished=len(cohort)-durations['n'],
            firstAcceptance=admitted[0].isoformat() if admitted else None,
            firstFillSeconds=fill,
            gapSeconds=Counter()))
    for gap in total['gaps']:
        a,b = index[gap['after']],index[gap['before']]
        left,right = stamp(a['progress']['at']),stamp(b['dispatch']['at'])
        if not (a.get('family') and b.get('family')):
            continue
        kind = 'sameFamily' if a['family']==b['family'] else 'changeFamily'
        for part in segments:
            duration = (min(right,stamp(part['end'])) - max(left,stamp(part['start']))).total_seconds()
            if duration > 0:
                part['gapSeconds'][kind] += duration
    allocated = [s for s in segments if s['slots']]
    assigned = sum(s['allocatedOccupiedSeconds'] for s in allocated)
    total.update(segments=segments,capacitySeconds=capacity,occupiedSeconds=busy,
                 allocatedOccupiedSeconds=assigned,excessInFlightSeconds=busy-assigned,
                 utilization=assigned/capacity if capacity else None,
                 unallocatedSeconds=sum(s['seconds'] for s in segments if not s['slots']),
                 allocatedSeconds=sum(s['seconds'] for s in allocated),
                 allocatedEmptySeconds=sum(s['byConcurrencySeconds'].get(0,0) for s in allocated),
                 allocatedGapSeconds=dict(sum((s['gapSeconds'] for s in allocated), Counter())))
    del total['slots']
    return total


def dispatch_report(directory, until, segments):
    """Count original POST receipts. A retry can overwrite the job's last response."""
    stamp = datetime.fromisoformat
    responses = []
    for path in directory.glob('dispatch-*.json'):
        r = read(path, {})
        if r.get('path') == '/simulations' and not r.get('localPreflight') and stamp(r['at']) <= stamp(until):
            responses.append(r)
    responses.sort(key=lambda r: stamp(r['at']))
    limits = []
    starts = [stamp(s['start']) for s in segments]
    for segment in segments:
        segment['postStatus'] = Counter()
    for i,r in enumerate(responses):
        if segments:
            k = bisect_right(starts,stamp(r['at']))-1
            if k >= 0:
                segments[k]['postStatus'][str(r.get('status'))] += 1
        if r.get('status') == 429:
            limits.append(dict(at=r['at'],retryAfter=(r.get('headers') or {}).get('retry-after'),
                               toNextReceipt=seconds(r['at'],responses[i+1]['at'])
                               if i+1<len(responses) else None))
    return dict(httpStatuses=dict(Counter(str(r.get('status')) for r in responses)),throttled=limits)


def poll_report(jobs, until, segments):
    """Assign each progress GET by receipt time and separate it from simulation POSTs."""
    stamp = datetime.fromisoformat
    cutoff = stamp(until)
    starts = [stamp(s['start']) for s in segments]
    for segment in segments:
        segment['pollStatus'] = Counter()
    codes = Counter()
    waits = []
    throttles = []
    unavailable = 0
    for job in jobs:
        polls = job.get('pollReceipts') or []
        if not polls and job.get('progress'):
            unavailable += 1
            polls = [job['progress']]
        for i,receipt in enumerate(polls):
            at = stamp(receipt['at'])
            if at > cutoff:
                continue
            code = str(receipt.get('status'))
            codes[code] += 1
            part = bisect_right(starts,at)-1
            if part >= 0:
                segments[part]['pollStatus'][code] += 1
            if receipt.get('status') == 429:
                throttles.append(dict(version=job['id'],at=receipt['at'],
                    retryAfter=(receipt.get('headers') or {}).get('retry-after')))
            if not i and job.get('pollReceipts') and job['dispatch'].get('at'):
                waits.append(seconds(job['dispatch']['at'],receipt['at']))
    return dict(httpStatuses=dict(codes),throttled=throttles,onlyLastAvailable=unavailable,
                toFirstPoll=distribution(waits))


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
    required = Counter()
    causes = Counter()
    labels = Counter()
    towers = Counter()
    warnings = Counter()
    unresolved = []
    empty = []
    for job in jobs:
        labels[outcome(job)] += 1
        detail = measured(job)
        if not detail:
            continue
        if all(detail['is'].get(key) == 0 for key in ('longCount','shortCount','turnover')):
            empty.append(job['id'])
        checks = detail['is'].get('checks', [])
        required[decision([r for r in checks if r['name'] in BASIC | TIME_TEST],simulation=True)] += 1
        names,only = warning_review(checks,simulation=True)
        warnings.update(names)
        if only:
            unresolved.append(job['id'])
        regular[decision(checks, simulation=True)] += 1
        towers.update(pyramids(checks))
        failed = {c['name'] for c in checks if c.get('result') == 'FAIL'}
        failed.update(c['name'] for c in (job.get('admission') or {}).get('failedChecks', []))
        causes.update(sorted(failed - {'REGULAR_SUBMISSION'}))
    return dict(count=len(jobs), measured=sum(regular.values()), regular=dict(regular),
                requiredSimulation=dict(required), noPositions=empty,
                unclassifiedWarnings=dict(warnings),pendingOnlyWarnings=unresolved,
                outcomes=dict(labels), failures=dict(causes), potentialCategories=dict(towers))


def snapshot(jobs, baseline, checkpoint, current, submitted, until, slots=None, *, arrivals=()):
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
            clock = (allocation_time(accepted, slots, until) if isinstance(slots, list)
                     else in_flight_time(accepted, slots, until))
        except ValueError as error:
            report['timingUnavailable'] = str(error)
        else:
            capacity_breakdown(jobs, clock, arrivals)
            report['timing'] = clock
            report['admittedPerHour'] = 3600*len(entries)/clock['seconds']
    report['polls'] = poll_report(accepted,until,report.get('timing',{}).get('segments',[]))
    return report


def observe(directory, bank, slots=None, *, jobs=None):
    if jobs is None:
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
    arrivals = curve_arrivals(jobs, directory, bank, until)
    summary = snapshot(jobs,baseline,checkpoint,{r['alpha'] for r in current},
                       {r['id'] for r in submitted['body']['results']},until,slots,arrivals=arrivals)
    summary['dailyPnl'] = dict(toReceipt=distribution(r['seconds'] for r in arrivals),rows=arrivals)
    summary['dispatches'] = dispatch_report(directory,until,summary.get('timing',{}).get('segments',[]))
    return summary


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, help='V4 production directory')
    parser.add_argument('--bank', type=Path, help='Unified reserve directory')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--slots', type=int, help='Use only for a fixed allocation')
    mode.add_argument('--allocations', type=Path, help='JSON list of asOf and slots at each change')
    args = parser.parse_args()
    bank = args.bank or args.directory.parent/'alpha-submit-ready-40-20261121'
    allocation = read(args.allocations, None) if args.allocations else args.slots
    print(json.dumps(observe(args.directory,bank,allocation),ensure_ascii=False,indent=2))
