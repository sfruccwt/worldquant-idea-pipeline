import argparse
import json
import math
import re
import statistics
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import quote
sys.path.insert(0, str(Path(__file__).resolve().parent))
from brain_formula_preflight import local_rejection

OUT = Path(__file__).resolve().parents[1] / 'output/brain-factor-library-20261114'
PREFIX = str(time.time_ns())
seq = 0
last_request_at = 0.0
next_check_at = 0.0
cooldown_until = 0.0
SIMULATION_POLLING = json.loads(Path(__file__).with_name('brain-simulation-polling.json').read_text(encoding='utf-8'))


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def simulation_poll_wait(job, now=None, polling=None):
    polling = SIMULATION_POLLING if polling is None else polling
    dispatch = job['dispatch']
    progress = job.get('progress') or job.get('lastProgress')
    body = progress.get('body') if progress else None
    if isinstance(body, dict) and (body.get('alpha') or body.get('status') in ('COMPLETE', 'ERROR', 'FAIL', 'FAILED')):
        return 0
    previous = progress or dispatch
    at = datetime.fromisoformat(previous['at'].replace('Z', '+00:00')).timestamp()
    accepted = datetime.fromisoformat(dispatch['at'].replace('Z', '+00:00')).timestamp()
    if progress:
        interval = (polling['slow_poll_seconds'] if at - accepted >= polling['slow_after_seconds']
                    else polling['followup_seconds'])
    else:
        interval = polling['first_poll_seconds']
    headers = previous.get('headers', {})
    retry_after = float(headers.get('retry-after') or headers.get('retryAfter') or 0)
    return max(0, at + max(interval, retry_after) - (time.time() if now is None else now))


def write(path, obj, *, indent=2):
    temporary=path.with_suffix(path.suffix+'.tmp')
    text = json.dumps(obj, ensure_ascii=False, indent=indent,
                      separators=(',', ':') if indent is None else None)
    temporary.write_text(text, encoding='utf-8')
    for attempt in range(20):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt==19:
                raise
            time.sleep(.05)


def is_pass(job):
    required={'LOW_SHARPE','LOW_FITNESS','LOW_TURNOVER','HIGH_TURNOVER','CONCENTRATED_WEIGHT','LOW_SUB_UNIVERSE_SHARPE'}
    cs={c['name']:c['result'] for c in job.get('metrics',{}).get('checks',[])}
    return job.get('state')=='complete' and all(cs.get(k)=='PASS' for k in required)


def emit(**obj):
    print(json.dumps(obj, ensure_ascii=False), flush=True)


def api(endpoint, method='GET', body=None):
    global seq, last_request_at, next_check_at, cooldown_until
    if method == 'POST' and endpoint == '/simulations':
        if rejection := local_rejection(body):
            return rejection
    target=max(last_request_at+1,cooldown_until,next_check_at if endpoint.endswith('/check') else 0)
    while target>time.monotonic():
        time.sleep(min(target-time.monotonic(),30))
    last_request_at=time.monotonic()
    if endpoint.endswith('/check'):
        next_check_at=last_request_at+2
    seq += 1
    ident = f'api-{PREFIX}-{seq:04d}'
    request = dict(path=endpoint, method=method)
    if body is not None:
        request['body'] = body
    write(OUT/'command.json', dict(id=ident, action='api', request=request))
    target = OUT/(ident+'.json')
    for _ in range(140):
        if target.exists():
            result = read(target)
            if 'error' in result:
                raise RuntimeError(result['error'])
            if result.get('status')==429:
                cooldown_until=time.monotonic()+float(result.get('headers',{}).get('retry-after') or 30)
                emit(event='api_throttled',path=endpoint,cooldownUntil=cooldown_until)
            if (result.get('status')==200 and result.get('body')=='' and result.get('headers',{}).get('retry-after')) or (isinstance(result.get('body'),dict) and set(result['body'])=={'progress'}):
                target.unlink()
            return result
        time.sleep(.5)
    raise RuntimeError('Browser response unavailable; reconcile platform state before replaying a write')


def ready(endpoint):
    for _ in range(24):
        result = api(endpoint)
        delay = result.get('headers', {}).get('retry-after')
        if isinstance(result.get('body'), dict) or not delay:
            return result
        time.sleep(min(float(delay), 20))
    return result


def account():
    records, offset, before = [], 0, None
    seen = set()
    while True:
        suffix = '&dateCreated%3C' + quote(before, safe='') if before else ''
        result = api(f'/users/self/alphas?limit=100&offset={offset}&order=-dateCreated{suffix}')
        if result['status'] == 429:
            time.sleep(max(30, float(result.get('headers', {}).get('retry-after') or 30)))
            continue
        if result['status'] != 200:
            raise RuntimeError(f'Account unavailable: {result["status"]}')
        batch = result['body']['results']
        for alpha in batch:
            if alpha['id'] not in seen:
                records.append(alpha)
                seen.add(alpha['id'])
        if not result['body'].get('next'):
            break
        if offset >= 900:
            before = (datetime.fromisoformat(batch[-1]['dateCreated']) + timedelta(seconds=1)).isoformat()
            offset = 0
        else:
            offset += 100
        time.sleep(1)
    write(OUT/'account-latest.json', records)
    return records


def save(jobs):
    write(OUT/'results-state.json', jobs)


def run(planfile, concurrency=3):
    jobs = read(OUT/'results-state.json')
    plan = read(OUT/planfile)
    if len({e['id'] for e in plan})!=len(plan):
        raise ValueError('Experiment IDs must be unique within a batch')
    needs_lookup = any(not any(j['id'] == exp['id'] and j['state'] != 'sending' for j in jobs) for exp in plan)
    current = account() if needs_lookup else []
    for exp in plan:
        existing = next((j for j in jobs if j['id'] == exp['id']), None)
        if existing and existing['state'] != 'sending':
            continue
        matches = [a for a in current if a.get('regular',{}).get('code','').replace(' ','') == exp['request']['regular'].replace(' ','')
                   and all(a['settings'].get(k) == v for k,v in exp['request']['settings'].items())]
        if matches:
            a = matches[0]
            if existing:
                jobs.remove(existing)
            jobs.append({**exp,'state':'complete','alpha':a['id'],'detail':a,'metrics':a['is'],'reused':True})
        elif existing:
            raise RuntimeError('Unresolved simulation write; inspect platform before another dispatch')
    save(jobs)
    while True:
        waiting = [e for e in plan if not any(j['id'] == e['id'] for j in jobs)]
        for exp in waiting:
            if sum(j['state'] == 'running' for j in jobs) >= concurrency:
                break
            job = {**exp,'state':'sending'}
            jobs.append(job)
            save(jobs)
            result = api('/simulations','POST',exp['request'])
            job['dispatch'] = result
            if result.get('localPreflight'):
                job.update(state='rejected', disposition=result['body']['message'])
                save(jobs)
                emit(event='local_formula_rejected', id=job['id'], body=result['body'])
                continue
            if result['status'] == 201:
                job['state'] = 'running'
            else:
                job['state'] = 'rejected'
                save(jobs)
                raise RuntimeError(f'Simulation not accepted: {result}')
            emit(event='dispatched',id=job['id'],status=result['status'],location=result.get('headers',{}).get('location'),form=job.get('form'),factors=job.get('factors'))
            save(jobs)
            time.sleep(2)
        running = [j for j in jobs if j['state'] == 'running']
        if not running:
            if not waiting:
                break
            continue
        due = [job for job in running if simulation_poll_wait(job) <= 0]
        if not due:
            time.sleep(min(30, min(simulation_poll_wait(job) for job in running)))
            continue
        for job in due:
            result = api(job['dispatch']['headers']['location'].replace('https://api.worldquantbrain.com',''))
            job['progress'] = result
            body = result.get('body')
            if result['status'] == 401:
                save(jobs)
                raise RuntimeError('BRAIN login required')
            if result['status'] == 429:
                time.sleep(min(float(result['headers'].get('retry-after') or 15),30))
                continue
            if isinstance(body,dict) and body.get('alpha'):
                job['alpha'] = body['alpha']
                detail = ready('/alphas/'+job['alpha'])
                if detail['status'] == 200 and isinstance(detail['body'],dict):
                    job.update(state='complete',detail=detail['body'],metrics=detail['body']['is'])
                    m = job['metrics']
                    emit(event='completed',id=job['id'],alpha=job['alpha'],sharpe=m['sharpe'],fitness=m['fitness'],turnover=m['turnover'],fails=[c for c in m['checks'] if c['result']=='FAIL'])
            elif isinstance(body,dict) and body.get('status') in ('ERROR','FAIL','FAILED'):
                job['state'] = 'failed'
                emit(event='simulation_error',id=job['id'],body=body)
            save(jobs)
            time.sleep(1)
    emit(event='round_finished',completed=sum(j['state']=='complete' for j in jobs),eligible=[j['alpha'] for j in jobs if j.get('eligible')])


def submitted_ids(jobs):
    account_file=OUT/'account-latest.json'
    ids={a['id'] for a in read(account_file) if a.get('dateSubmitted')} if account_file.exists() else set()
    for job in jobs:
        body=job.get('submission',{}).get('body')
        if isinstance(body,dict) and body.get('dateSubmitted'):
            ids.add(job['alpha'])
    return sorted(ids)


def checked_for_current_account(job,jobs):
    body=job.get('fullCheck',{}).get('body')
    cs=body.get('is',{}).get('checks',[]) if isinstance(body,dict) else []
    required={'LOW_SHARPE','LOW_FITNESS','LOW_TURNOVER','HIGH_TURNOVER','CONCENTRATED_WEIGHT','LOW_SUB_UNIVERSE_SHARPE','SELF_CORRELATION'}
    return required.issubset({c['name'] for c in cs}) and all(c['result']=='PASS' for c in cs) and job.get('checkedSubmittedIds')==submitted_ids(jobs)


def sharpe_basis(detail):
    settings = detail.get('settings') or {}
    keys = ('instrumentType', 'region', 'universe', 'delay', 'startDate', 'endDate',
            'testPeriod', 'simulationMode')
    basis = {key: settings.get(key) for key in keys}
    basis['testPeriod'] = re.sub(r'0[MD]', '', basis['testPeriod'] or 'P0Y')
    basis['isStartDate'] = detail.get('is', {}).get('startDate')
    return basis


def comparable_sharpe(one, other):
    basis = sharpe_basis(one)
    return all(value is not None for value in basis.values()) and basis == sharpe_basis(other)


def correlation_allowed(r, candidate_sharpe=None, counterpart_sharpe=None, comparable=False):
    if not isinstance(r, (int, float)) or not math.isfinite(r) or not -1 <= r <= 1:
        return False
    if r < .70:
        return True
    values = (candidate_sharpe, counterpart_sharpe)
    return (comparable and all(isinstance(x, (int, float)) and math.isfinite(x) for x in values)
            and counterpart_sharpe > 0 and candidate_sharpe >= 1.10 * counterpart_sharpe)


def self_correlation_unavailable(job):
    body = job.get('fullCheck', {}).get('body')
    cs = body.get('is', {}).get('checks', []) if isinstance(body, dict) else []
    required = {'LOW_SHARPE', 'LOW_FITNESS', 'LOW_TURNOVER', 'HIGH_TURNOVER',
                'CONCENTRATED_WEIGHT', 'LOW_SUB_UNIVERSE_SHARPE', 'MATCHES_COMPETITION'}
    return (required.issubset({c['name'] for c in cs})
            and all(c['result'] in {'ERROR', 'PENDING'} if c['name'] == 'SELF_CORRELATION'
                    else c['result'] == 'PASS' for c in cs))


def local_correlation_approved(job, jobs):
    approval = job.get('localCorrelationApproval') or {}
    current = submitted_ids(jobs)
    comparisons = approval.get('comparisons', [])
    body = job.get('fullCheck', {}).get('body')
    cs = body.get('is', {}).get('checks', []) if isinstance(body, dict) else []
    required = {'LOW_SHARPE', 'LOW_FITNESS', 'LOW_TURNOVER', 'HIGH_TURNOVER',
                'CONCENTRATED_WEIGHT', 'LOW_SUB_UNIVERSE_SHARPE', 'SELF_CORRELATION', 'MATCHES_COMPETITION'}
    allowed_checks = (self_correlation_unavailable(job) or
                      required.issubset({c['name'] for c in cs}) and all(c['result'] == 'PASS' for c in cs))
    if job.get('consultantIdea'):
        from brain_consultant_daily import checks_pass
        allowed_checks = checks_pass(cs)
    return (allowed_checks
            and approval.get('checkedSubmittedIds') == current
            and sorted(c['alpha'] for c in comparisons) == current
            and all(c.get('days', 0) >= (500 if job.get('consultantIdea') else 2) and isinstance(c.get('r'), (int, float))
                    and correlation_allowed(c['r'], job.get('metrics', {}).get('sharpe'),
                                            c.get('counterpartSharpe'), c.get('comparable', False))
                    for c in comparisons))


def submit(alpha, *, consultant_day=None):
    jobs = read(OUT/'results-state.json')
    job = next(j for j in jobs if j.get('alpha') == alpha)
    detail = ready('/alphas/'+alpha)
    if detail['status'] != 200:
        raise RuntimeError('Alpha unavailable')
    if detail['body'].get('dateSubmitted'):
        job['submission'] = detail
        completion=job.get('submissionCompletion',{}).get('body')
        cs=completion.get('is',{}).get('checks',[]) if isinstance(completion,dict) else []
        if job.get('submitAttempted') and job.get('submissionReceipt',{}).get('status')==201 and (not cs or any(c['result']!='PASS' for c in cs)):
            job['submissionCompletion']=ready('/alphas/'+alpha+'/submit')
        save(jobs)
        emit(event='already_submitted',alpha=alpha,status=detail['body'].get('status'))
        return
    if not job.get('submitAttempted'):
        if consultant_day is not None:
            from brain_consultant_daily import verify_submission
            verify_submission(job, detail['body'], consultant_day, jobs, local_correlation_approved)
            local_approval = True
        else:
            local_approval = self_correlation_unavailable(job) and local_correlation_approved(job, jobs)
        check = job['fullCheck'] if local_approval or checked_for_current_account(job,jobs) else ready('/alphas/'+alpha+'/check')
        job['fullCheck'] = check
        if not local_approval:
            job['checkedSubmittedIds']=submitted_ids(jobs)
        check_body=check.get('body')
        cs = check_body.get('is',{}).get('checks',[]) if isinstance(check_body,dict) else []
        job['platformChecksAllPass'] = bool(cs) and all(c['result']=='PASS' for c in cs)
        job['eligible'] = job['platformChecksAllPass'] or local_approval
        save(jobs)
        if not job['eligible']:
            raise RuntimeError(f'Current submission checks: {cs}')
        if detail['body']['regular']['code'] != job['request']['regular']:
            raise RuntimeError('Formula differs from the candidate')
        job['submitAttempted'] = True
        save(jobs)
        receipt = api('/alphas/'+alpha+'/submit','POST')
        job['submissionReceipt'] = receipt
        save(jobs)
        emit(event='submission_post',alpha=alpha,status=receipt['status'])
    else:
        receipt=job.get('submissionReceipt',{})
    if receipt['status'] != 201:
        raise RuntimeError(f'Submission not accepted: {receipt}')
    job['submissionCompletion'] = ready('/alphas/'+alpha+'/submit')
    completion_checks=job['submissionCompletion'].get('body',{}).get('is',{}).get('checks',[]) if isinstance(job['submissionCompletion'].get('body'),dict) else []
    if completion_checks:
        job['eligible']=all(c['result']=='PASS' for c in completion_checks)
    job['submission'] = ready('/alphas/'+alpha)
    save(jobs)
    emit(event='submission_readback',alpha=alpha,status=job['submission']['body'].get('status'),stage=job['submission']['body'].get('stage'),dateSubmitted=job['submission']['body'].get('dateSubmitted'),os=job['submission']['body'].get('os'))


def review():
    jobs = read(OUT/'results-state.json')
    selected = [j for j in jobs if j['state']=='complete' and not any(c['result']=='FAIL' for c in j['metrics'].get('checks',[]))]
    existing = [a for a in read(OUT/'account-latest.json') if a.get('dateSubmitted')]
    alphas = list(dict.fromkeys([j['alpha'] for j in selected]+[a['id'] for a in existing]))
    daily = {}
    for alpha in alphas:
        cache=OUT/(alpha+'-pnl.json')
        response = read(cache) if cache.exists() else ready('/alphas/'+alpha+'/recordsets/pnl')
        write(cache,response)
        records = response.get('body',{}).get('records',[]) if isinstance(response.get('body'),dict) else []
        if not records:
            continue
        daily[alpha] = {records[i][0]:records[i][1]-records[i-1][1] for i in range(1,len(records)) if records[i][1] is not None and records[i-1][1] is not None}
        yearly=OUT/(alpha+'-yearly.json')
        if any(j['alpha']==alpha for j in selected) and not yearly.exists():
            write(yearly,ready('/alphas/'+alpha+'/recordsets/yearly'))
    pairs = []
    for i,left in enumerate(alphas):
        for right in alphas[i+1:]:
            if left not in daily or right not in daily:
                continue
            dates=sorted(set(daily[left])&set(daily[right]))
            if len(dates)>2:
                pairs.append(dict(left=left,right=right,observations=len(dates),correlation=statistics.correlation([daily[left][d] for d in dates],[daily[right][d] for d in dates])))
    write(OUT/'candidate-correlations.json',pairs)
    emit(event='correlations',pairs=pairs)


def main():
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument('action',choices=['account','run','submit','get','review','status','finish'])
    parser.add_argument('target',nargs='?')
    parser.add_argument('--output',type=Path,default=OUT)
    args = parser.parse_args()
    OUT=args.output.resolve()
    if args.action == 'account':
        rows = account()
        emit(event='account',count=len(rows),submitted=[dict(id=a['id'],code=a.get('regular',{}).get('code'),isMetrics=a.get('is'),status=a.get('status')) for a in rows if a.get('dateSubmitted')])
    elif args.action == 'run':
        run(args.target)
    elif args.action == 'submit':
        submit(args.target)
    elif args.action == 'get':
        result = ready(args.target)
        write(OUT/'last-read.json',result)
        emit(**result)
    elif args.action == 'review':
        review()
    elif args.action == 'status':
        jobs=read(OUT/'results-state.json')
        for job in jobs:
            completion=job.get('submissionCompletion',{}).get('body')
            if isinstance(completion,dict) and completion.get('is',{}).get('checks'):
                job['eligible']=all(c['result']=='PASS' for c in completion['is']['checks'])
            if job.get('submitAttempted'):
                job['submission']=ready('/alphas/'+job['alpha'])
                body=job['submission'].get('body',{})
                emit(event='status',alpha=job['alpha'],dateSubmitted=body.get('dateSubmitted'),status=body.get('status'),stage=body.get('stage'),os=body.get('os'))
        save(jobs)
    else:
        write(OUT/'command.json',dict(id='finish-'+PREFIX,action='finish'))


if __name__=='__main__':
    main()
