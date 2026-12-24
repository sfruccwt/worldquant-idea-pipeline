"""Same-ID BRAIN evidence for consultant candidates. No submission operations."""
from datetime import datetime, timezone
from math import isfinite
from types import SimpleNamespace

import brain_consultant as consultant
import brain_consultant_daily as daily
import brain_prod_check as prod
from brain_v5_selection import reviewed, validate
from brain_v5_checks import PROD_LOOKS, blank_origin, production_retry

SC = 'SELF_CORRELATION'
PC = 'PROD_CORRELATION'
DD = 'DATA_DIVERSITY'
ENDPOINT = {SC:'self', PC:'prod'}
FULL_RETRY = 310
# Allow the first prod retry and its spare look before starting the full check.
SCREEN_WINDOW = 3 * prod.GAP
SPARE_PRIORITY = 4  # Lower than every regular check.


def path(alpha, test=None):
    return f'/alphas/{alpha}/' + ('check' if not test else 'correlations/' + ENDPOINT[test])


def rows_of(alpha, response):
    if response.get('path') != path(alpha) or response.get('status') != 200:
        return []
    body = response.get('body')
    if not isinstance(body, dict) or body.get('id', alpha) != alpha:
        return []
    return (body.get('is') or {}).get('checks') or []


def correlation(alpha, name, response):
    if response.get('status') != 200 or response.get('path') != path(alpha, name):
        return None
    body = response.get('body')
    if (not isinstance(body, dict) or body.get('id', alpha) != alpha or
            (body.get('schema') or {}).get('name') != ENDPOINT[name]+'Correlation'):
        return None
    number = body.get('max')
    if type(number) in (float, int) and isfinite(number) and -1 <= number <= 1:
        return number
    return None


def assess(alpha, responses):
    """Retain raw verdicts. A direct measurement can resolve a missing correlation only."""
    latest, singles = None, {}
    for response in responses:
        rows = rows_of(alpha, response)
        if rows:
            if consultant.decision(rows) == 'rejected':
                return dict(state='rejected', alpha=alpha, fullCheck=response)
            latest = response
        for name in ENDPOINT:
            if correlation(alpha, name, response) is not None:
                singles[name] = response
    pending = dict(state='pending', alpha=alpha, next=path(alpha))
    if not latest:
        return pending
    rows = rows_of(alpha, latest)
    by_name = {row['name']:row for row in rows}
    if len(by_name) != len(rows) or by_name.get(DD, {}).get('result') != 'PASS':
        return pending
    if consultant.decision(rows) == 'passed':
        return dict(state='passed', alpha=alpha, source='full', fullCheck=latest, direct={})
    # All tests outside the two independently measured correlations must already be final.
    basic = [row for row in rows if row['name'] not in ENDPOINT]
    if consultant.decision(basic, simulation=True) != 'passed':
        return pending
    used = {}
    for name in ENDPOINT:
        raw = by_name.get(name, {})
        if raw.get('result') == 'PASS':
            continue
        if raw.get('result') not in (None, 'PENDING', 'ERROR'):
            return pending
        single = singles.get(name)
        if not single or (raw.get('result') == 'ERROR' and single['at'] < latest['at']):
            return dict(pending, next=path(alpha, name))
        cap = raw.get('limit', .70)
        if not isinstance(cap, (float, int)) or correlation(alpha, name, single) >= min(cap, .70):
            return pending
        used[name] = single
    if not used:
        return pending
    return dict(state='passed', alpha=alpha, source='same_id', fullCheck=latest, direct=used)


def verified(alpha, proof):
    if proof.get('alpha') != alpha or proof.get('state') != 'passed':
        return False
    computed = assess(alpha, [proof['fullCheck'], *proof['direct'].values()])
    return computed == proof


def record(alpha, proof, pairs):
    """Snapshot the evidence for daily selection without changing any platform verdict."""
    if not verified(alpha, proof) or not pairs or any(
            p['r'] is None or p['days'] < 500 or not p['allowed'] for p in pairs):
        raise ValueError('Incomplete advisor evidence')
    verdicts = {r['name']:r for r in rows_of(alpha, proof['fullCheck'])}
    own = [p['r'] for p in pairs if p['group']=='submitted']
    def number(name):
        if name in proof['direct']:
            return correlation(alpha, name, proof['direct'][name])
        return verdicts[name].get('value')
    return dict(source=proof['source'], alpha=alpha, prodMax=number(PC), selfMax=number(SC),
                localSelfMax=max(own, default=None), submittedCompared=len(own),
                dataDiversity=verdicts[DD], submissionVerified=True)


def identity(job, detail):
    return (detail['id'] == job['alpha'] == job['detail']['id'] and not detail.get('dateSubmitted')
            and detail['author'] == job['detail']['author'] and daily.matches(job, detail)
            and detail['settings'] == job['detail']['settings']
            and consultant.decision(detail['is']['checks'], simulation=True) == 'passed')


def readback(read, wanted):
    sources = daily.candidates(SimpleNamespace(read=read))
    return {row['alpha'] for entry, row in sources
            if entry['alpha'] == row['alpha'] and row['alpha'] in wanted}


def latest_submission(submitted):
    stamps = [row.get('dateSubmitted') for row in submitted if row.get('dateSubmitted')]
    return max(stamps, key=datetime.fromisoformat, default=None)


def for_portfolio(proof, submitted_at):
    """Refresh the self check after a new submission, retaining the original platform history."""
    if not submitted_at or proof['state'] != 'passed':
        return proof
    receipt = proof['direct'].get(SC, proof['fullCheck'])
    if datetime.fromisoformat(receipt['at']) <= datetime.fromisoformat(submitted_at):
        return dict(state='pending', alpha=proof['alpha'], next=receipt['path'])
    return proof


def next_review(job, get):
    """Use one due request. A fresh complete check can resolve all required tests at once."""
    alpha = job['alpha']
    history = [x['response'] for x in job.get('checkHistory', [])]
    proof = for_portfolio(assess(alpha, history), job.get('selfAfter'))
    if proof['state'] != 'pending':
        return proof, None
    target = job.pop('advisorPath', None) or proof['next']
    if (job.get('finalRecovery') or {}).get('service') == 'full':
        target = path(alpha)
    response = get(target)
    return for_portfolio(assess(alpha, [*history, response]), job.get('selfAfter')), response


def validate_new(job):
    validate(job)
    return (job['role'] == 'candidate' and job.get('simulation') and
            (job.get('dispatch') or {}).get('status') == 201 and
            job.get('state') == 'complete' and identity(job, job['detail']))

def recovery_time(rows, alpha, endpoint):
    """Find an independent terminal receipt from the same service."""
    import brain_check_queue as checks
    name = next((k for k, v in ENDPOINT.items() if endpoint == v), None)
    latest = 0
    for row in rows:
        other = row.get('alpha')
        if not other or other == alpha:
            continue
        for event in reversed(row.get('checkHistory', [])):
            at = checks.seconds(event['at'])
            if at <= latest:
                break
            raw = event['response']
            verdicts = {c['name']: c['result'] for c in rows_of(other, raw)}
            if ((name and (correlation(other, name, raw) is not None or
                           verdicts.get(name) in ('PASS','FAIL'))) or
                    (endpoint == 'check' and verdicts.get(DD) in ('PASS','FAIL')) or
                    (endpoint == 'full' and verdicts.get(DD) == 'PASS'
                     and all(verdicts.get(k) in ('PASS','FAIL') for k in ENDPOINT))):
                latest = at
                break
    return latest


def recovery_endpoints(job):
    """The next unresolved check can mask a simultaneous timeout on the other service."""
    missing = {job['admission']['next'].split('/')[-1]}
    h = [e['response'] for e in job.get('checkHistory', [])]
    alpha = job['alpha']
    latest = next((x for x in reversed(h) if rows_of(alpha, x)), None)
    if not latest or missing == {'check'}:
        return missing
    statuses = {c['name']: c['result'] for c in rows_of(alpha, latest)}
    for name, endpoint in ENDPOINT.items():
        if statuses.get(name) not in ('PENDING', 'ERROR'):
            continue
        reads = [x for x in h if x.get('path') == path(alpha, name)]
        if reads and not any(correlation(alpha, name, x) is not None for x in reads):
            missing.add(endpoint)
    return missing


def blocked_measurement(alpha, history, *, require_report=False):
    """A high independent correlation still requires a platform decision on any exception."""
    responses = [h['response'] for h in history]
    latest = next((x for x in reversed(responses) if rows_of(alpha,x)), None)
    if not latest:
        if require_report:
            return None
        # A high direct value warrants review even before the first complete check.
        sample = next((x for x in reversed(responses) if correlation(alpha, PC, x) is not None), None)
        if sample and correlation(alpha, PC, sample) >= .70:
            return dict(test=PC, value=correlation(alpha, PC, sample), limit=.70,
                        response=sample, fullCheck=None)
        return None
    rows = {c['name']:c for c in rows_of(alpha,latest)}
    for name in ENDPOINT:
        check = rows.get(name, {})
        if check.get('result') not in ('PENDING','ERROR'):
            continue
        direct = next((x for x in reversed(responses) if correlation(alpha,name,x) is not None),None)
        if not direct or check['result']=='ERROR' and direct['at'] < latest['at']:
            continue
        limit = check.get('limit')
        threshold = min(.70,limit) if type(limit) in (int,float) else .70
        measured = correlation(alpha,name,direct)
        if measured >= threshold:
            return dict(test=name, value=measured, limit=threshold, response=direct, fullCheck=latest)
    return None


def screened_only(row):
    """Older screens that never received any formal production verdict or report."""
    if ((row.get('admission') or {}).get('status') != 'correlation_review'
            or row.get('advisorTimeout') or row.get('delayedRead') or row.get('finalRecovery')):
        return False
    conflict = blocked_measurement(row['alpha'],row.get('checkHistory',[]))
    return bool(conflict and conflict['test'] == PC and not conflict['fullCheck'])


def close_window(jobs, at, save):
    """Freeze the measured window without converting incomplete checks into admissions."""
    changed = []
    for row in jobs:
        if row['state'] in ('planned','throttled') and not row.get('simulation'):
            row.update(state='superseded',disposition='观察期结束，未受理',unsentAt=at)
        elif (row['state']=='complete' and row.get('role')=='candidate'
              and (row.get('admission') or {}).get('status')=='pending'
              and row['admission'].get('coexistenceChecked')):
            result = row['admission']
            if row.get('checkHistory') and row.get('advisorStarted') is not None and reviewed(row):
                result.update(status='advisor_deferred',reason='短实验截止，平台检查未决',expiredAt=at)
            else:
                result.update(status='window_pending',reason='截止时经济复核或平台首查未完成',expiredAt=at)
            save(f"admission-{row['alpha']}.json",result)
        else:
            continue
        changed.append(row['id'])
    return changed


def expire_checks(jobs, now):
    """Close elapsed consultant windows locally, even during a shared service cooldown."""
    expired = []
    for row in jobs:
        started = row.get('advisorStarted')
        if (started is None or now < started + prod.BUDGET
                or (row.get('admission') or {}).get('status') != 'pending'):
            continue
        history = row.get('checkHistory', [])
        if not history:
            continue
        alpha = row['alpha']
        proof = for_portfolio(assess(alpha, [h['response'] for h in history]), row.get('selfAfter'))
        if proof['state'] != 'pending' or blocked_measurement(alpha, history, require_report=True):
            continue
        row['admission'] = dict(status='advisor_deferred', alpha=alpha, next=proof['next'],
                                reason='单轮 25 分钟尚缺终判', expiredAt=started + prod.BUDGET)
        expired.append(row)
    return expired


def waiting_for_both(row):
    """A full check can answer both missing tests if the two direct reads have stalled."""
    import brain_check_queue as checks
    alpha = row['alpha']
    history = row['checkHistory']
    if row.get('delayedRead') or blocked_measurement(alpha, history):
        return False
    responses = [h['response'] for h in history]
    latest = next((r for r in reversed(responses) if rows_of(alpha, r)), None)
    if not latest or assess(alpha, responses)['state'] != 'pending':
        return False
    rows = rows_of(alpha, latest)
    tests = {r['name']: r['result'] for r in rows}
    basic = [r for r in rows if r['name'] not in ENDPOINT]
    return (tests.get(DD) == 'PASS' and len(tests) == len(rows)
            and consultant.decision(basic, simulation=True) == 'passed'
            and all(tests.get(name) in ('PENDING','ERROR')
                    and any(h['response']['path'] == path(alpha, name) and checks.blank(h)
                            for h in history)
                    and not any(correlation(alpha, name, r) is not None for r in responses)
                    for name in ENDPOINT))


def unspent(row, receipt):
    """A local conflict found before any request leaves the recovery opportunity available."""
    import brain_check_queue as checks
    local = row.get('admission') or {}
    return (local.get('status') == 'rejected' and bool(local.get('issues'))
            and not any(checks.seconds(e['at']) >= receipt['recoveredAt']
                        for e in row.get('checkHistory', [])))


def resume_after_recovery(jobs, previous=()):
    """Spend one independent result on one candidate lacking a reading on that service."""
    import brain_check_queue as checks
    rows = [*jobs, *previous]
    used = {(receipt.get('service'), receipt['recoveredAt'])
            for row in rows for key in ('advisorTimeout', 'finalRecovery')
            if (receipt := row.get(key)) and 'recoveredAt' in receipt and not unspent(row, receipt)}
    choices = []
    for row in jobs:
        admission = row.get('admission') or {}
        screen = screened_only(row)
        if (admission.get('status') != 'advisor_deferred' and not screen) or row.get('finalRecovery'):
            continue
        history = row['checkHistory']
        last = max(checks.seconds(history[-1]['at']), admission.get('expiredAt', 0))
        final = remaining_correlation(row)
        exhausted = bool(row.get('advisorTimeout'))
        if exhausted:
            if (final and final == admission.get('next') and not row.get('delayedRead')
                    and any(e['response']['path'] == final and checks.blank(e) for e in history)):
                services = [final.rsplit('/',1)[-1]]
            elif not final and waiting_for_both(row):
                services = ['full']
            else:
                continue
        else:
            services = ['check'] if screen else recovery_endpoints(row)
        for service in services:
            at = recovery_time(rows, row['alpha'], service)
            if (at <= last or (exhausted and at - last < 3600)
                    or (service, at) in used or (None, at) in used):
                continue
            choices.append((not final, exhausted, last, row['id'], -at, service, row))
    reopened = []
    for _, exhausted, last, _, neg, service, row in sorted(choices, key=lambda item:item[:-1]):
        at = -neg
        if (row['admission']['status'] not in ('advisor_deferred','correlation_review') or (service,at) in used
                or ('full',at) in used or (service == 'full' and any(t == at for _, t in used))):
            continue
        used.add((service,at))
        receipt = dict(start=row.pop('advisorStarted'), end=last, service=service,
                       admission=row['admission'], recoveredAt=at)
        if exhausted:
            row['finalRecovery'] = dict(receipt,index=len(row['checkHistory']))
        else:
            row['advisorTimeout'] = receipt
        row['admission'] = dict(status='pending', alpha=row['alpha'], reason='复核当前名单')
        row['checkDue'] = 0
        reopened.append(row['id'])
    return reopened


def recent_turnaround(rows, now):
    """A direct measurement on one endpoint says nothing about the other two."""
    import brain_check_queue as checks
    measured = set()
    for row in rows:
        for event in reversed(row.get('checkHistory', [])):
            if checks.seconds(event['at']) <= now - 600:
                break
            if event.get('status') == 200 and event.get('values'):
                measured.add(event['response']['path'].rsplit('/',1)[-1])
    return measured


def stalled_reports(rows, now):
    """Identify the last two distinct full reports when both correlations were inconclusive."""
    import brain_check_queue as checks
    latest = {}
    for row in rows:
        alpha = row.get('alpha')
        if not alpha:
            continue
        for event in reversed(row.get('checkHistory', [])):
            stamp = checks.seconds(event['at'])
            if stamp < now - 3600:
                break
            tests = rows_of(alpha, event['response'])
            if not tests:
                continue
            status = {t['name']:t['result'] for t in tests}
            stalled = (status.get(DD) == 'PASS' and status.get(SC) == 'ERROR'
                       and status.get(PC) == 'PENDING')
            if alpha not in latest or stamp > latest[alpha][0]:
                latest[alpha] = stamp, stalled
            break
    recent = sorted(latest, key=lambda a:latest[a][0], reverse=True)[:2]
    return recent if len(recent) == 2 and all(latest[a][1] for a in recent) else []


def production_leads(rows, now, recent=None):
    """Prefer an independent production screen while two recent full checks stalled."""
    import brain_check_queue as checks
    if recent is None:
        recent = stalled_reports(rows, now)
    if not recent:
        return False
    stalled_prod = set()
    for row in rows:
        alpha = row.get('alpha')
        if alpha not in recent:
            continue
        for event in reversed(row.get('checkHistory', [])):
            at = checks.seconds(event['at'])
            if at < now - 3600:
                break
            if event['response'].get('path') == path(alpha,PC):
                if correlation(alpha,PC,event['response']) is not None:
                    return True
                if checks.blank(event):
                    stalled_prod.add(alpha)
    return len(stalled_prod) < 2


def before_report(row, now, routes):
    """Start self once before the first report, leaving the regular production retries intact."""
    import brain_check_queue as checks
    alpha = row['alpha']
    history = row.get('checkHistory', [])
    if (not history or row.get('advisorTimeout') or row.get('finalRecovery')
            or routes != [path(alpha)]):
        return routes
    pc, sc = path(alpha, PC), path(alpha, SC)
    # Restrict the experiment to the first service interval with no rate-limit or retry override.
    first = checks.seconds(history[0]['at'])
    if (now >= first + 300 or any(h.get('status') != 200 or (h.get('retryAfter') or 0) > prod.GAP
                                 for h in history)):
        return routes
    sent = [h for h in history if h['response']['path'] == pc]
    if not sent:
        return routes
    value = correlation(alpha, PC, sent[-1]['response'])
    can_start = not any(h['response']['path'] == sc for h in history)
    if value is not None:
        return [sc] if can_start and value < .70 else routes
    if not checks.blank(sent[-1]):
        return routes
    if len(sent) == 1:
        return [pc]
    regular = first + PROD_LOOKS[-2]
    if checks.seconds(sent[-1]['at']) < regular:
        if can_start and now + prod.GAP < regular:
            return [sc]
        return [pc]
    return [sc] if can_start else routes


def route_options(row, now, responsive=(), lead=False, *, separate=False):
    """Collect an independent prod result during a slow full check or self check."""
    import brain_check_queue as checks
    alpha = row['alpha']
    history = row.get('checkHistory', [])
    responses = [h['response'] for h in history]
    proof = for_portfolio(assess(alpha, responses), row.get('selfAfter'))
    if proof['state'] != 'pending' or blocked_measurement(alpha, history, require_report=True):
        return [(0, 0, None)]
    routes = [proof['next']]
    pc = path(alpha, PC)
    primary = path(alpha)
    screening = (history[0]['response']['path'] == pc if history else lead)
    checks_sent = any(x['path'] == primary for x in responses)
    measured = any(correlation(alpha, PC, x) is not None for x in responses)
    screen_due = 0
    if screening and not checks_sent:
        window = SCREEN_WINDOW
        if history:
            last = history[-1]
            wait = max(120 if last.get('status') == 429 else prod.GAP,
                       last.get('retryAfter') or 0)
            screen_due = checks.seconds(last['at']) + wait
            # A server-delayed prod request keeps its original retry slot.
            if wait > prod.GAP:
                window = 300
        if not measured and (not history or now < checks.seconds(history[0]['at']) + window):
            routes = [pc]
        elif separate:
            routes = before_report(row, now, routes)
    checked = next((rows_of(alpha, x) for x in reversed(responses) if rows_of(alpha, x)), [])
    verdict = next((r.get('result') for r in checked if r['name'] == PC), None)
    if (pc not in routes and any(x['status'] == 200 and x['path'] == path(alpha) for x in responses)
            and verdict in (None, 'PENDING', 'ERROR')
            and not any(correlation(alpha, PC, x) is not None for x in responses)):
        routes.append(pc)
    full = [h for h in history if rows_of(alpha, h['response'])]
    if (len(full) == 1 and path(alpha) not in routes
            and now - checks.seconds(full[0]['at']) >= 720
            and all(any(x.get('path') == path(alpha, key) and x.get('body') == ''
                        for x in responses) for key in ENDPOINT)
            and not any(correlation(alpha, key, x) is not None for x in responses for key in ENDPOINT)):
        routes.append(path(alpha))
    followup = row.get('finalRecovery')
    if followup:
        routes = [primary if followup.get('service') == 'full' else proof['next']]
    service = (followup or row.get('advisorTimeout') or {}).get('service')
    if service in ENDPOINT.values() and routes[0] != primary:
        target = path(alpha, next(name for name, suffix in ENDPOINT.items() if suffix == service))
        if target in routes:
            routes = [target]
    options = []
    for url in routes:
        polls = [h for h in history if h['response'].get('path') == url]
        prior = [h for h in polls if h.get('status') == 200]
        due = max(row.get('checkDue', 0), screen_due)
        spare = False
        if polls:
            last = polls[-1]
            if last.get('status') == 429:
                delay = 120
            elif checks.blank(last):
                if url == pc and not followup:
                    delay, spare = production_retry(polls, now)
                elif url.rsplit('/',1)[-1] in responsive and len(prior) == 1:
                    delay = 40
                elif screening and not checks_sent and len(prior) == 1:
                    delay = 90
                else:
                    delay = FULL_RETRY if url == primary else (165 if len(prior) == 1 else 300)
                    if not followup and len(prior) == 2 and checks.blank(prior[0]):
                        # An early empty service probe must not restart the original waiting period.
                        normal = FULL_RETRY if url == primary else 165
                        elapsed = checks.seconds(last['at']) - checks.seconds(prior[0]['at'])
                        if elapsed < normal:
                            delay = max(prod.GAP, normal - elapsed)
            elif last.get('status') == 200:
                delay = 360
            else:
                delay = 90
            started = row.get('advisorStarted')
            if (started is not None and url == path(alpha,SC) and not followup
                    and checks.blank(last) and delay > 165):
                # Reserve one account slot before the budget expires for the sole missing result.
                remaining = started + prod.BUDGET - checks.seconds(last['at'])
                if (remaining - delay < prod.GAP and now < started + prod.BUDGET
                        and remaining_correlation(row) == url):
                    delay = max(165, remaining - 2 * prod.GAP)
            due = max(due, checks.seconds(last['at']) + max(delay, last.get('retryAfter') or 0))
        if due <= now:
            priority = 0 if prior or (screening and not checks_sent and url == primary) else 1 if checked else 2 if not history else 3
            options.append((SPARE_PRIORITY if spare else priority, due, url))
    return options


def active_routes(rows, now):
    """Outstanding calculations per endpoint and distinct IDs with recent empty replies."""
    from collections import Counter
    import brain_check_queue as checks
    active = Counter()
    pending = set()
    for row in rows:
        last = {}
        for event in row.get('checkHistory', []):
            if event.get('status') == 200:
                last[event['response']['path']] = event
        started = row.get('advisorStarted')
        elapsed = ((row.get('admission') or {}).get('status') == 'advisor_deferred'
                   and started is not None and now >= started + prod.BUDGET)
        for url, event in last.items():
            if not checks.blank(event):
                continue
            age = now - checks.seconds(event['at'])
            if age < 165:
                pending.add(row['alpha'])
            # A short window can close before the candidate's own deadline.
            lifetime = 300 if elapsed else 600
            if age < max(lifetime, event.get('retryAfter') or 0):
                active[url.split('/')[-1]] += 1
    return active, pending


def remaining_correlation(row):
    """Return a single missing correlation when all other required checks are settled."""
    alpha = row['alpha']
    responses = [e['response'] for e in row.get('checkHistory', [])]
    proof = for_portfolio(assess(alpha, responses), row.get('selfAfter'))
    if proof['state'] != 'pending' or proof['next'] == path(alpha):
        return None
    # The advisor examines self before production.
    if proof['next'] == path(alpha, PC):
        return proof['next']
    full = next((r for r in reversed(responses) if rows_of(alpha, r)), None)
    test = next((t for t in rows_of(alpha, full) if t['name'] == PC), {})
    if test.get('result') == 'PASS':
        return proof['next']
    if test.get('result') not in (None, 'PENDING', 'ERROR'):
        return None
    latest = next((r for r in reversed(responses) if correlation(alpha, PC, r) is not None), None)
    if latest and (test.get('result') != 'ERROR' or latest['at'] >= full['at']):
        limit = test.get('limit')
        if correlation(alpha, PC, latest) < (min(.70, limit) if type(limit) in (float,int) else .70):
            return proof['next']
    return None


def production_available(rows, active, now):
    """A cleanly finished single read can release the route for a new candidate."""
    import brain_check_queue as checks
    last = max((r for r in rows if r.get('checkHistory')),
               key=lambda r:checks.seconds(r['checkHistory'][-1]['at']), default=None)
    if not last:
        return True
    event = last['checkHistory'][-1]
    if checks.seconds(event['at']) <= now - 300:
        return True
    return not active and correlation(last.get('alpha'), PC, event['response']) is not None


def start_self_while_waiting(row, now, responsive):
    """Use an idle gap before the full report, preserving regular production lookups."""
    import brain_check_queue as checks
    alpha = row['alpha']
    if row.get('finalRecovery') or row.get('advisorTimeout'):
        return False
    history = row.get('checkHistory', [])
    full = [h for h in history if h['response'].get('path') == path(alpha)]
    if (len(full) != 1 or not checks.blank(full[0]) or 'check' in responsive
            or any(h['response'].get('path') == path(alpha,SC) for h in history)):
        return False
    last = history[-1]
    due = checks.seconds(last['at']) + max(prod.GAP, last.get('retryAfter') or 0)
    if now < due or now + prod.GAP >= checks.seconds(full[0]['at']) + FULL_RETRY:
        return False
    value = next((v for h in reversed(history)
                  if (v := correlation(alpha, PC, h['response'])) is not None), None)
    if value is not None:
        return value < .70
    # A blank production retry at or beyond 165 seconds leaves a gap before the next regular lookup.
    issued = [e for e in history if e['response'].get('path') == path(alpha,PC)]
    if not issued or not checks.blank(issued[-1]):
        return False
    latest = checks.seconds(issued[-1]['at'])
    if latest - blank_origin(issued) < PROD_LOOKS[-2]:
        return False
    gap, _ = production_retry(issued, now)
    return now + prod.GAP < latest + gap


def wait_to_start(row, now, pending):
    """Leave a bounded gap before another ID joins two recent unfinished checks."""
    import brain_check_queue as checks
    if len(pending) < 2 or row['alpha'] in pending:
        return False
    history = row.get('checkHistory', [])
    if history:
        since = next((h for h in history if rows_of(row['alpha'], h['response'])), history[0])
        return now - checks.seconds(since['at']) < 600
    approval = (row.get('economicReview') or {}).get('reviewedAt')
    return not approval or now - checks.seconds(approval) < 600


def quiet_deadline(events, began):
    """Do not restart a local quiet interval just to collect a previously requested partial report."""
    import brain_check_queue as checks
    waiting = {}
    last = 0
    for at, alpha, event, _ in events:
        response = event.get('response') or {}
        if response.get('path') == path(alpha):
            prior = waiting.pop(alpha, None)
            if checks.blank(event):
                waiting[alpha] = at
            elif prior is not None and at - prior < 1800:
                tests = {t['name']:t['result'] for t in rows_of(alpha, response)}
                if (tests.get(DD) == 'PASS' and tests.get(SC) == 'ERROR'
                        and tests.get(PC) == 'PENDING' and (event.get('retryAfter') or 0) <= prod.GAP):
                    continue
        if last and at > began and at - last >= 300:
            return 0
        last = at
    return last + 300


def correlation_pause(rows, now):
    """Recommend one quiet interval after sustained activity with neither correlation resolved."""
    import brain_check_queue as checks
    stopped = set()
    blanks = 0
    latest = previous = None
    events = checks.history_events(rows)
    for at, alpha, event, _ in reversed(events):
        if latest is None:
            latest = at
            if now - latest >= 600:
                return 0
        if previous is not None and previous - at >= 300:
            break
        previous = at
        raw = event.get('response') or {}
        if event.get('status') != 200:
            continue
        verdict = {t['name']:t['result'] for t in rows_of(alpha, raw)}
        if any(verdict.get(k) in ('PASS','FAIL') or correlation(alpha,k,raw) is not None
               for k in ENDPOINT):
            break
        if (verdict.get(DD)=='PASS' and verdict.get(SC)=='ERROR'
                and verdict.get(PC)=='PENDING'):
            stopped.add(alpha)
        if checks.blank(event) and raw.get('path') in (path(alpha,SC),path(alpha,PC)):
            blanks += 1
        if latest - at >= 900 and len(stopped) >= 3 and blanks >= 3:
            return quiet_deadline(events, at)
    return 0


def keep_poll(history, url):
    """Protect outstanding first reports and the agreed short-term correlation lookups."""
    import brain_check_queue as checks
    requests = [e for e in history if (e.get('response') or {}).get('path') == url]
    if not requests or not checks.blank(requests[-1]):
        return False
    if url.endswith('/check'):
        return True
    elapsed = checks.seconds(requests[-1]['at']) - blank_origin(requests)
    return elapsed < (PROD_LOOKS[-1] if url.endswith('/prod') else 165)


def due_choice(jobs, now, previous=()):
    """One request at a time, shared start limits for current and earlier cohorts."""
    import brain_check_queue as checks
    ready = [r for r in jobs if checks.can_probe(r)]
    if not ready:
        return None
    rows = [*previous, *jobs]
    state = checks.health(rows, now)
    if now < state['nextProbeAt']:
        return None
    pause = 0 if state['nextProbeAt'] else correlation_pause(rows, now)
    restart = bool(pause and now >= pause)
    active, pending = active_routes(rows, now)
    responsive = recent_turnaround(rows, now)
    available = (not any(r.get('checkHistory') for r in ready)
                 and production_available(rows, active, now))
    # During an outage the full check must keep the next five-minute probe.
    stalled = stalled_reports(rows, now)
    separate = bool(stalled and active['self'] < 2 and not state['nextProbeAt'] and not pause)
    lead = (not state['nextProbeAt'] and active['prod'] < 3
            and (restart or available or (separate and active['prod'] < 2)
                 or production_leads(rows, now, stalled)))
    choices = []
    imminent = False
    for r in ready:
        if r.get('checkDue', 0) > now:
            continue
        history = r.get('checkHistory', [])
        if checks.fresh(r, now) and state['recentStarts'] >= state['newLimit']:
            continue
        last_needed = remaining_correlation(r)
        initial_check = state['nextProbeAt'] and not any(
            rows_of(r['alpha'], e['response']) for e in history)
        if initial_check and history and checks.blank(history[-1]):
            event = history[-1]
            elapsed = now - checks.seconds(event['at'])
            # A probe at 300 seconds would otherwise postpone the full result another five minutes.
            if (event['response']['path'] == path(r['alpha']) and 300 <= elapsed < FULL_RETRY
                    and (event.get('retryAfter') or 0) <= FULL_RETRY):
                imminent = True
        options = route_options(r, now, responsive, lead, separate=separate)
        if (not options and not state['nextProbeAt'] and not active['self']
                and start_self_while_waiting(r, now, responsive)):
            options = [(SPARE_PRIORITY + 1, checks.seconds(history[0]['at']), path(r['alpha'], SC))]
        for priority, due, target in options:
            if target:
                if pause > now and target != last_needed and not keep_poll(history, target):
                    continue
                key = target.split('/')[-1]
                started = any(h.get('status') == 200 and h['response']['path'] == target for h in history)
                if (not started and target != last_needed and not state['nextProbeAt']
                        and wait_to_start(r, now, pending)):
                    continue
                if not started and active[key] >= 3:
                    # Keep a scarce first observation from waiting behind repeated empty polls.
                    first = next((h for h in history if rows_of(r['alpha'], h['response'])), None)
                    if (key == 'check' or active[key] >= 6 or not first
                            or now - checks.seconds(first['at']) < 600):
                        continue
                    priority, due = 0, checks.seconds(first['at'])
                if target == last_needed and priority != SPARE_PRIORITY:
                    priority = -2
                elif (key == 'prod' and started and len(history) == 1
                      and checks.blank(history[0]) and not state['nextProbeAt']):
                    priority = -1
                elif key == 'check' and started and not any(
                        rows_of(r['alpha'], h['response']) for h in history):
                    first = next(h for h in history if h['status']==200 and h['response']['path']==target)
                    # Early full retries yield to ordinary work, including an unstarted self check.
                    early = (not state['nextProbeAt'] and checks.blank(first)
                             and now < checks.seconds(first['at']) + FULL_RETRY)
                    priority = 2 if early else -1
                elif key in ('check','prod') and not history and not state['nextProbeAt']:
                    # Order a first request against due retries by actual time waiting.
                    approval = (r.get('economicReview') or {}).get('reviewedAt')
                    if approval:
                        priority, due = 0, max(due, checks.seconds(approval))
                    if restart and key == 'prod':
                        priority = -1
            choices.append((priority, due, r['id'], target or '', r))
    if choices:
        priority, due, _, url, row = min(choices)
        if imminent and priority >= 0:
            return None
        row['advisorPath'] = url
        row['advisorSchedule'] = dict(route=url, due=due or None, priority=priority, selected=now,
                                      waitingIds=len(pending), pauseUntil=pause or None)
        return row
    return None


def check_event(alpha, receipt, port, start):
    at=port.research.now()
    event=port.check_attempt(receipt,at)
    event.update(kind='advisor',selectedAt=datetime.fromtimestamp(start,timezone.utc).isoformat())
    event['verdicts'].update({x['name']:x['result'] for x in rows_of(alpha,receipt) if x['name']==DD})
    for key in ENDPOINT:
        number=correlation(alpha,key,receipt)
        if number is not None:
            event['values'][key]=number
    return event


def evaluate(job, get, port, allow):
    """Screen locally first and recheck the live reserve after platform approval."""
    import time
    import brain_parallel_reserve as reserve
    alpha=job['alpha']
    previous=job.get('admission') or {}
    def finish(status,reason,**more):
        result=dict(status=status,alpha=alpha,reason=reason,**more)
        port.save(f'admission-{alpha}.json',result)
        job['admission']=result
        return True

    if job['role']=='control':
        from brain_v5_late import read_control_curves
        finish('control','预先指定的机制对照')
        read_control_curves(port.HERE, [job], port.research, only=job['id'])
        return True
    if job['state']!='complete' or not job.get('simulation') or (job.get('dispatch') or {}).get('status')!=201:
        return finish('historical','历史回执不计新增')
    from brain_v5_runtime import current_trial
    trial = current_trial(getattr(port, 'HERE', '.'))
    if (trial or {}).get('kind') == 'study':
        return finish('study', '专项实验只保留测量结果')
    if not previous.get('coexistenceChecked'):
        if consultant.decision(job['detail']['is']['checks'],simulation=True)=='passed' and not validate_new(job):
            return finish('identity_review','核对回测身份及设置')
        result=reserve.admit(job, get, port.HERE, current_idea=True, allow_platform_check=False)
        if result.get('coexistenceChecked') and result['status'] == 'pending':
            result['reason'] = '等待顾问检查' if reviewed(job) else '等待经济预测复核'
        job.update(admission=result,checkDue=time.time()+(0 if result.get('coexistenceChecked') else 45))
        return True
    if not allow or not reviewed(job):
        return False
    conflict = not trial and blocked_measurement(alpha, job.get('checkHistory', []), require_report=True)
    if conflict:
        return finish('correlation_review','单项相关性达到限值，未确认平台例外',conflict=conflict)
    schedule=job.pop('advisorSchedule',None)
    start=time.time()
    if trial:
        from brain_idea_checks import next_review as trial_review
        proof,receipt=trial_review(job,get)
    else:
        proof,receipt=next_review(job,get)
    if receipt:
        event=check_event(alpha,receipt,port,start)
        if schedule and schedule['route']==receipt.get('path'):
            barrier=getattr(get,'checkAfter',None)
            if type(barrier) in (int,float):
                schedule['accountAfter']=barrier or None
            event['schedule']=schedule
        job.setdefault('checkHistory',[]).append(event)
        job.setdefault('advisorStarted',start)
    if proof['state']=='correlation_review':
        return finish('correlation_review','生产相关性未取得合格回执', conflict=proof)
    if proof['state']=='rejected':
        failed=[c for c in rows_of(alpha,proof['fullCheck'])
                if c['result']=='FAIL' and c['name']!='REGULAR_SUBMISSION']
        return finish('rejected','顾问检查未通过',failedChecks=failed,fullCheck=proof['fullCheck'])
    if proof['state']=='pending':
        conflict = not trial and blocked_measurement(alpha, job.get('checkHistory', []), require_report=True)
        if conflict:
            return finish('correlation_review','单项相关性达到限值，未确认平台例外',conflict=conflict)
        recovery = job.get('finalRecovery')
        if recovery:
            # A correlation first read normally starts the calculation and has no body.
            import brain_check_queue as checks
            if (len(job['checkHistory']) > recovery['index'] + 1
                    or not checks.blank(job['checkHistory'][-1])):
                return finish('advisor_deferred','恢复补查后仍缺终判',next=proof['next'])
        if time.time()-job['advisorStarted'] >= prod.BUDGET:
            return finish('advisor_deferred','单轮 25 分钟尚缺终判',next=proof['next'])
        job['checkDue'] = time.time() + max(60 if receipt.get('status') == 429 else 30,
                                            port.dispatch.retry(receipt))
        previous['reason'] = '等待顾问检查'
        previous['next']=proof['next']
        return True
    # Confirmation is read under the same login, before a second comparison with current holdings.
    detail=get('/alphas/'+alpha)['body']
    if not identity(job,detail):
        return finish('identity_review','候选身份或设置有变')
    job['admission']=reserve.admit(job,get,port.HERE,current_idea=True,allow_platform_check=False,
                                   advisor_proof=proof)
    if job['admission']['status']=='admitted':
        job['researchEvidence']=job['admission']['researchEvidence']
        job['advisorEvidence']=proof
        if alpha not in readback(port.research.read,{alpha}):
            raise ValueError('Daily candidate readback failed: '+alpha)
        job['advisorReadyAt']=port.research.now()
        port.save(f'advisor-{alpha}.json',dict(alpha=alpha,id=job['id'],proof=proof,detail=detail,
                                            readbackAt=job['advisorReadyAt'],
                                            economicReview=job['economicReview']))
    return True
