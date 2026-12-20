"""Select verified USA Idea simulations, reconciling every BRAIN receipt before the next POST."""
from datetime import datetime
import time

from brain_parallel_reserve import BANK, read_submitted, refresh_submitted
from brain_reserve_categories import CURRENT_IDEA_FILE

from brain_consultant import (ET, LIMIT, BASIC, TIME_TEST, MANDATORY, checks_pass, decision,
                              scope, profile, coverage, portfolio_change, priority)
from brain_parallel_reserve import policy

RESULTS = BANK.parent / 'idea-consultant-audit-20261218'


def matches(source, detail):
    request = source['request']
    settings = detail['settings']
    return (request['type'] == detail['type'] == 'REGULAR'
            and scope(settings)
            and request['regular'] == detail['regular']['code']
            and all(settings.get(k) == v for k, v in request['settings'].items()))


def verify_submission(job, detail, day, jobs, approved):
    check = job['fullCheck']
    if (not job.get('consultantIdea') or detail['id'] != job['alpha']
            or detail['author'] != job['detail']['author'] or not matches(job, detail)
            or detail['settings'] != job['detail']['settings']
            or datetime.now(ET).date().isoformat() != day
            or datetime.fromisoformat(check['at']).astimezone(ET).date().isoformat() != day
            or check['status'] != 200 or not approved(job, jobs)):
        raise RuntimeError('顾问提交前核验未通过')


def candidates(brain, current=()):
    queue = []
    for source in brain.read(BANK / '分类' / CURRENT_IDEA_FILE):
        # Split research evidence has no independent DATA_DIVERSITY verdict.
        if (source.get('researchEvidence') or {}).get('submissionVerified') is False:
            continue
        original = source['alpha']
        path = RESULTS / f'new-{original}.json'
        if path.exists():
            row = brain.read(path)
            if row.get('old') != original or not row.get('verified'):
                continue
        else:
            # Newly admitted consultant results can also enter directly.
            row = {'alpha': original, 'metrics': source['detail']['is'],
                   'settings': source['detail']['settings']}
        metrics = row['metrics']
        if (not scope(row['settings']) or source['request']['type'] != 'REGULAR'
                or decision(metrics.get('checks', []), simulation=True) != 'passed'):
            continue
        prior = row.get('check') or (((source.get('fullCheck') or {}).get('body') or {}).get('is') or {}).get('checks', [])
        if decision(prior) == 'rejected':
            continue
        queue.append((source, dict(row, check=prior)))
    return ranked(queue, current)


def ranked(queue, current):
    counts = coverage(current)
    if not queue:
        return []
    evidence = policy().tools.evidence
    ids = [x['id'] for x in current]
    base = [evidence.series(x) for x in ids] if ids and all(policy().tools.curve(x) for x in ids) else []

    def key(item):
        source, row = item
        metrics, prior = row['metrics'], row['check']
        info = profile(metrics, prior or metrics['checks'], counts)
        if base and policy().tools.curve(row['alpha']):
            info.update(portfolio_change(evidence.series(row['alpha']), base))
        row['ranking'] = info
        return (decision(prior) != 'passed', priority(info, metrics), source['alpha'])

    return sorted(queue, key=key)


def full_check(brain, alpha):
    start = time.monotonic()
    for attempt in range(5):
        started = time.monotonic()
        check = brain.api('/alphas/' + alpha + '/check')
        check['elapsedSeconds'] = round(time.monotonic() - started, 3)
        check['attempt'] = attempt + 1
        check['waitSeconds'] = round(time.monotonic() - start, 3)
        headers = check.get('headers', {})
        if check['status'] == 429:
            raise RuntimeError(f"提交检查限流，等待至少 {headers.get('retry-after') or 60} 秒后再查")
        if check['status'] != 200:
            raise RuntimeError(f"提交检查无法读取 {alpha}: {check['status']}")
        rows = (check['body'] or {}).get('is', {}).get('checks', [])
        if (decision(rows) == 'rejected' or checks_pass(rows)
                or any(x['name'] == 'REGULAR_SUBMISSION' and x['result'] == 'FAIL' for x in rows)):
            break
        if attempt < 4:
            time.sleep(max(30, float(headers.get('retry-after') or 0)))
    return check


def run_daily(brain, jobs, day, tz, submission_day, result, local_check, send):
    target = brain.OUT / 'account-latest.json'

    def account():
        all_rows = read_submitted(brain.ready)['body']['results']
        before = brain.read(BANK / 'submitted-current.json')['body']['results']
        if (not {a['id'] for a in before} <= {a['id'] for a in all_rows}
                or {a['author'] for a in all_rows} != {a['author'] for a in before}):
            raise RuntimeError('已交名单或账户不一致')
        brain.write(target, all_rows)
        return all_rows

    current = account()
    live = {a['id']: a for a in current}
    initial = {a['id'] for a in current if submission_day(a, tz) == day}
    for job in jobs:
        if not job.get('submitAttempted') or job.get('submissionReconciliation', {}).get('result') == 'not_accepted':
            continue
        if job['alpha'] in live:
            job['submission'] = {'status': 200, 'body': live[job['alpha']]}
        elif not (job.get('submission', {}).get('body') or {}).get('dateSubmitted'):
            raise RuntimeError('待对账的正式提交，禁止重发或追加 ' + job['alpha'])
    brain.save(jobs)
    if send and len(initial) < LIMIT:
        refresh_submitted(brain.ready)
    used = set()
    for file in brain.OUT.parent.glob('????-??-??/results-state.json'):
        for j in brain.read(file):
            if j.get('family') and j.get('alpha') in live:
                used.add(j['family'])
    prepared = []
    queue = candidates(brain, current) if len(initial) < LIMIT else []
    while queue:
        source, row = queue.pop(0)
        if len([a for a in current if submission_day(a, tz) == day]) >= LIMIT:
            break
        if datetime.now(tz).date().isoformat() != day:
            break
        alpha = row['alpha']
        if (alpha in live or source['alpha'] in live or source.get('family') in used
                or any(j.get('submitAttempted') and j['alpha'] == alpha for j in jobs)):
            continue
        detail = brain.ready('/alphas/' + alpha)['body']
        if (detail.get('id') != alpha or detail.get('dateSubmitted') or detail['author'] != source['detail']['author']
                or detail['author'] != current[0]['author'] or not matches(source, detail)
                or detail['settings'] != row['settings']):
            continue
        job = dict(alpha=alpha, consultantIdea=source['alpha'], family=source.get('family'),
                   detail=detail, metrics=detail['is'], request=source['request'],
                   state='complete', eligible=False, checkedSubmittedIds=sorted(live),
                   consultantProfile=row['ranking'])
        jobs[:] = [j for j in jobs if j['alpha'] != alpha]
        jobs.append(job)
        check = job['fullCheck'] = full_check(brain, alpha)
        brain.save(jobs)
        if not checks_pass((check['body'] or {}).get('is', {}).get('checks', [])):
            continue
        if not local_check(job, jobs):
            brain.save(jobs)
            continue
        prepared.append(alpha)
        if not send:
            if source.get('family'):
                used.add(source['family'])
            brain.save(jobs)
            if len(prepared) >= LIMIT - len(initial):
                break
            continue
        if set(live) != {a['id'] for a in account()}:
            raise RuntimeError('检查期间已交名单变化，重新对账后再执行')
        brain.save(jobs)
        brain.submit(alpha, consultant_day=day)
        jobs[:] = brain.read(brain.OUT / 'results-state.json')
        current = account()
        live = {a['id']: a for a in current}
        if alpha not in live or submission_day(live[alpha], tz) != day:
            raise RuntimeError('提交尚未确认，禁止重发 ' + alpha)
        if source.get('family'):
            used.add(source['family'])
        refresh_submitted(brain.ready)
        if len([a for a in current if submission_day(a, tz) == day]) < LIMIT:
            remaining = {x['alpha'] for x in brain.read(BANK / '分类' / CURRENT_IDEA_FILE)}
            queue = ranked([x for x in queue if x[0]['alpha'] in remaining], current)
    if send:
        result(current, day, initial, target.name, limit=LIMIT)
    else:
        brain.write(brain.OUT / 'consultant-review.json', {'platformDate': day, 'prepared': prepared})
