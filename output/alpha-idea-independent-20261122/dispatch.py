import json
import re
import time
from datetime import datetime, timedelta
from urllib.parse import urlparse

from bootstrap import HERE, OUTPUT, get, read, research, write
from brain_formula_preflight import FIELD_SCOPE, LITERALS, field_types, operator_names, tokens, validate_request

STATE = HERE / 'results-state.json'
PEER_STOP = OUTPUT / 'alpha-combo-beam4-20261122/quota-stop.json'
OWN_STOP = HERE / 'quota-stop.json'
BASE = research.BASE
ACTIVE = {'sending', 'uncertain', 'running', 'awaiting_detail'}
RETRYABLE = {200, 202, 429, 500, 502, 503, 504}
LIMIT = re.compile(
    r'(?:daily|per.day|(?:today|24 hours)).{0,100}(?:simulat|backtest|回测)'
    r'.{0,100}(?:limit|quota|maximum|exceed|reach|上限|额度)|'
    r'(?:daily|per.day).{0,100}(?:limit|quota|maximum).{0,100}(?:simulat|backtest)|'
    r'(?:simulat|backtest).{0,100}(?:daily|per.day).{0,100}(?:limit|quota|exceed|reach)|'
    r'(?:daily|per[ _-]day)[ _-]+(?:limit|quota)[ _-]+(?:reached|exceeded|exhausted)|'
    r'\bmax[ _-]+simulations[ _-]+per[ _-]+day\b|'
    r'too many (?:simulations|backtests).{0,50}(?:today|this day)|'
    r'(?:每日|今日).{0,25}(?:回测|模拟).{0,25}(?:上限|额度)', re.I)


def stopped():
    return OWN_STOP.exists() or PEER_STOP.exists()


def quota_stop(receipt):
    body = receipt.get('body')
    failed = receipt['status'] >= 400 or isinstance(body, dict) and body.get('status') in {'ERROR', 'FAIL', 'FAILED'}
    if failed and LIMIT.search(str(body or '')):
        try:
            with OWN_STOP.open('x', encoding='utf-8') as file:
                json.dump({'at': research.now(), 'reason': 'platform_daily_simulation_limit',
                           'evidence': receipt}, file, ensure_ascii=False, indent=2)
        except FileExistsError:
            pass
        print('QUOTA_STOP', receipt['status'], body, flush=True)
        return True
    return False


def save(jobs):
    from brain_idea_opening import write as save_state
    save_state(STATE, jobs, indent=None)


def verify(idea):
    request = {'type': 'REGULAR', 'settings': research.BASE_SETTINGS | idea.get('settings', {}),
               'regular': idea['formula']}
    validate_request(request)
    if all(request['settings'].get(k) == v for k, v in FIELD_SCOPE.items()):
        fields = field_types().keys()
        items = tokens(request['regular'])
        locals_ = {t[0] for i, t in enumerate(items) if t.lastgroup == 'name'
                   and (i == 0 or items[i-1][0] == ';') and i+1 < len(items) and items[i+1][0] == '='}
        refs = {t[0] for i, t in enumerate(items) if t.lastgroup == 'name'
                and (i+1 == len(items) or items[i+1][0] not in {'=', '('})}
        unknown = refs - fields - operator_names() - LITERALS - locals_
        if unknown or set(idea['fields']) != refs & fields:
            raise ValueError(f'{idea["id"]}: unused, undeclared, or unrecognized identifiers {unknown}')
    return request


def recognize(job, receipt):
    job['dispatch'] = receipt
    status = receipt['status']
    location = receipt.get('headers', {}).get('location')
    if status == 201 and location:
        job.update(state='running', simulation=urlparse(location).path.rstrip('/').rsplit('/', 1)[-1])
    elif quota_stop(receipt):
        job['state'] = 'quota_stop'
    elif status == 429:
        job['state'] = 'throttled'
        job['dispatchDue'] = time.time() + max(30, retry(receipt))
    elif status in (400, 401, 403, 422):
        job['state'] = 'rejected'
        if receipt.get('localPreflight'):
            job['disposition'] = receipt['body']['message']
    else:
        job['state'] = 'uncertain'


def retry(receipt):
    return float(receipt.get('headers', {}).get('retry-after') or 0)


def send(job, jobs):
    if HERE.name.startswith('alpha-idea-v5-') or job.get('id','').startswith('V5-'):
        from brain_v5_runtime import check_origin
        check_origin(HERE,job)
    if stopped():
        return
    job.update(state='sending', requestStartedAt=research.now(),
               dispatchCommand=f'dispatch-{job["id"]}-{time.time_ns()}')
    job.setdefault('attempts', []).append(job['dispatchCommand'])
    save(jobs)
    if stopped():
        job['state'] = 'planned'
        save(jobs)
        return
    try:
        receipt = research.api('/simulations', 'POST', job['request'], ident=job['dispatchCommand'])
    except RuntimeError as error:
        job.update(state='uncertain', dispatchError=str(error))
    else:
        recognize(job, receipt)
    save(jobs)
    if job['state'] == 'running':
        print('ACCEPTED', job['id'], job['simulation'], job['dispatchCommand'],
              job['dispatch']['at'], flush=True)
    else:
        print('DISPATCH', job['id'], job['state'], job.get('dispatch'), flush=True)


def reconcile(job, jobs):
    file = HERE / f'{job["dispatchCommand"]}.json'
    if file.exists():
        receipt = read(file)
        if 'status' in receipt and job.get('dispatch') != receipt:
            recognize(job, receipt)
    if job['state'] in {'sending', 'uncertain', 'running', 'unresolved'}:
        from brain_consultant import ET
        started = datetime.fromisoformat(job['requestStartedAt'])
        # Account pages are ordered by Eastern time and expose whole seconds.
        cutoff = started.astimezone(ET).isoformat(timespec='seconds')
        records = research.account(full=False, cutoff=cutoff)
        matches, same_second = [], []
        visible = []
        for row in records.values():
            created = datetime.fromisoformat(row['dateCreated'])
            visible.append(created)
            if created < started.replace(microsecond=0):
                continue
            if research.actual_key(row) == research.request_key(job['request']):
                # Whole-second timestamps cannot establish which request came first.
                (matches if created >= started else same_second).append(row['id'])
        job['reconciliation'] = {
            'at': research.now(), 'matches': matches, 'sameSecond': same_second,
            'cutoff': cutoff, 'rows': len(visible),
            'earliest': min(visible).isoformat() if visible else None,
            'latest': max(visible).isoformat() if visible else None,
        }
        if len(matches) == 1:
            job.update(state='awaiting_detail', alpha=matches[0])
        elif job['state'] == 'unresolved' and job.get('simulation') and not matches:
            job['state'] = 'running'
            job.pop('disposition', None)
    save(jobs)


def receive(job, jobs):
    if job['state'] == 'running':
        if research.brain.simulation_poll_wait(job):
            return
        result = research.api(f'/simulations/{job["simulation"]}')
        job['progress'] = result
        job.setdefault('pollReceipts', []).append(result)
        body = result['body'] if isinstance(result['body'], dict) else {}
        quota_stop(result)
        if body.get('alpha'):
            job.update(state='awaiting_detail', alpha=body['alpha'])
        elif body.get('status') in {'ERROR', 'FAIL', 'FAILED', 'CANCELLED'}:
            job.update(state='failed', disposition=body.get('message') or body['status'])
        save(jobs)
        delayed = (datetime.fromisoformat(result['at']).timestamp()
                   - datetime.fromisoformat(job['dispatch']['at']).timestamp()) >= 600
        last_match = job.get('reconciliation', {}).get('at')
        needs_reconciliation = delayed and (not last_match or
                               time.time() - datetime.fromisoformat(last_match).timestamp() >= 300)
        if job['state'] == 'running' and (result['status'] not in RETRYABLE
                or body.get('status') == 'COMPLETE' or needs_reconciliation):
            reconcile(job, jobs)
            if job['state'] == 'running' and result['status'] not in RETRYABLE:
                job.update(state='unresolved', disposition=f'Simulation read HTTP {result["status"]}')
                save(jobs)
            elif job['state'] == 'running' and body.get('status') == 'COMPLETE':
                job['progress'] = {**result, 'body': {**body, 'status': 'RECONCILING'}}
                save(jobs)
    if job['state'] == 'awaiting_detail':
        receipt = get(f'/alphas/{job["alpha"]}', attempts=2)
        detail = receipt['body']
        job['detailResponse'] = {k: v for k, v in receipt.items() if k != 'body'}
        started = datetime.fromisoformat(job['requestStartedAt'])
        created = datetime.fromisoformat(detail['dateCreated'])
        if created < started - timedelta(minutes=1):
            job.update(state='platform_reused', returnedDetail=detail, disposition='existing_alpha')
            save(jobs)
            print('RETURNED_EXISTING', job['id'], detail['id'], detail['dateCreated'], flush=True)
            return
        if research.actual_key(detail) != research.request_key(job['request']):
            job.update(state='receipt_mismatch', returnedDetail=detail, disposition='formula_or_settings_mismatch')
            save(jobs)
            print('FORMULA_MISMATCH', job['id'], detail['id'], flush=True)
            return
        job.update(state='complete', detail=detail, completedAt=research.now())
        save(jobs)
        stats = detail.get('is') or {}
        print('MEASURED', job['id'], job['alpha'], detail.get('grade'), stats.get('sharpe'),
              stats.get('fitness'), flush=True)


if __name__ == '__main__':
    jobs = read(STATE) if STATE.exists() else []
    if jobs:
        raise SystemExit('Resume the existing state using run_campaign.py.')
    if stopped():
        raise SystemExit('Daily stop file is present.')
    owner = get('/users/self', attempts=2)
    if {job['detail']['author'] for job in research.universe().values()} != {owner['body']['id']}:
        raise SystemExit('BRAIN account differs from the research library.')
    idea = read(HERE / 'ideas.json')[0]
    request = verify(idea)
    previous = read(OUTPUT / 'idea-alpha-search-20261119/results-state.json')
    if research.request_key(request) in {research.request_key(row['request']) for row in previous}:
        raise SystemExit('This formula and settings were already simulated.')
    job = {**idea, 'state': 'planned', 'request': request}
    send(job, [job])
