"""Single recovery of an earlier V5 trial with the running session's shared check queue."""
from types import SimpleNamespace

import brain_v5_advisor as advisor
from brain_v5_research import read
from brain_v5_selection import reviewed


def waiting_for_first(row):
    """Only a completed and economically reviewed candidate can still need a first check."""
    end = row.get('admission') or {}
    return (end.get('status') == 'window_pending' and end.get('coexistenceChecked')
            and end.get('expiredAt') is not None and not row.get('checkHistory')
            and row.get('advisorStarted') is None and row.get('role') == 'candidate'
            and bool(row.get('thesis')) and reviewed(row))


def still_open(row, now):
    """An experimental cutoff can precede the original advisor deadline."""
    end = row.get('admission') or {}
    start = row.get('advisorStarted')
    closed = end.get('expiredAt')
    return (end.get('status') == 'advisor_deferred' and start is not None and closed is not None
            and start <= closed <= now < start + advisor.prod.BUDGET
            and not any(row.get(k) for k in ('continuedAt','advisorTimeout','delayedRead','finalRecovery'))
            and not advisor.blocked_measurement(row['alpha'], row['checkHistory'], require_report=True))


def recovered(folder, source):
    """Keep the original simulation and interpretation immutable during the extra review."""
    updated = read(folder / 'late' / 'reviews.json', {})
    originals = {r.get('alpha'): r for r in source}
    for alpha, row in updated.items():
        old = originals[alpha]
        before = old.get('checkHistory', [])
        first = row.get('firstQueueAt')
        if first and (not waiting_for_first(old) or first < old['admission']['expiredAt']):
            raise ValueError('Unmatched first check: ' + alpha)
        carried = row.get('continuedAt')
        if carried:
            start = (row.get('advisorTimeout') or {}).get('start', row.get('advisorStarted'))
            if not still_open(old, carried) or start != old['advisorStarted']:
                raise ValueError('Changed advisor window: ' + alpha)
        obs = row.get('delayedRead')
        if obs:
            i = obs['index']
            prior = old
            if (carried or first) and i >= len(before):
                prior = dict(old, checkHistory=row['checkHistory'][:i],selfAfter=row.get('selfAfter'))
                if advisor.blocked_measurement(alpha, prior['checkHistory']):
                    prior['admission'] = dict(status='correlation_review')
            if (i != len(prior['checkHistory']) or len(row['checkHistory']) <= i
                    or row['checkHistory'][i]['response']['path'] != obs['path']
                    or row['checkHistory'][i]['at'] != obs['at']
                    or obs['path'] != delayed_path(prior)):
                raise ValueError('Inconsistent delayed measurement: ' + alpha)
        if (not eligible(old) or not (row.get('advisorTimeout') or obs or carried or first)
                or row['checkHistory'][:len(before)] != before
                or any(row.get(k) != old.get(k) for k in (
                    'id','alpha','request','dispatch','simulation','detail','role','thesis','economicReview'))):
            raise ValueError('Inconsistent delayed consultant review: ' + alpha)
    return updated


def delayed_path(row):
    """A high standalone prod value needs an explicit platform verdict, never a local waiver."""
    if (row.get('admission') or {}).get('status') != 'correlation_review':
        return advisor.remaining_correlation(row)
    alpha = row['alpha']
    conflict = advisor.blocked_measurement(alpha, row['checkHistory'])
    if not conflict or conflict['test'] != advisor.PC or not conflict['fullCheck']:
        return None
    rows = advisor.rows_of(alpha, conflict['fullCheck'])
    verdicts = {c['name']:c['result'] for c in rows}
    if (verdicts.get(advisor.DD) == 'PASS' and verdicts.get(advisor.SC) == 'PASS'
            and advisor.consultant.decision(rows,simulation=True) == 'passed'):
        return advisor.path(alpha)


def eligible(row):
    return (row.get('role') == 'candidate' and row.get('thesis') and reviewed(row)
            and ((row.get('admission') or {}).get('status') == 'advisor_deferred'
                 or waiting_for_first(row) or advisor.screened_only(row)
                 or ((row.get('admission') or {}).get('status') == 'correlation_review' and delayed_path(row) is not None))
            and (not row.get('advisorTimeout') or (not row.get('finalRecovery')
                 and (advisor.remaining_correlation(row) is not None or advisor.waiting_for_both(row))))
            and advisor.validate_new(row))


def withdrawals(folder, source, updates):
    """Keep an economic veto on a closed trial separate from the original review."""
    from datetime import datetime
    entries = read(folder / 'late' / 'withdrawals.json', {})
    index = {row['id']:row for row in source}
    for ident, decision in entries.items():
        row = index[ident]
        alpha = row['alpha']
        latest = updates.get(alpha,row)
        if (decision['alpha'] != alpha or not decision.get('finding','').strip()
                or not reviewed(row) or row.get('role') != 'candidate'
                or datetime.fromisoformat(decision['at']) < datetime.fromisoformat(row['economicReview']['reviewedAt'])
                or latest['admission']['status'] not in ('advisor_deferred','correlation_review','window_pending')):
            raise ValueError('Unmatched withdrawal of a closed candidate: ' + ident)
    return entries


def read_reference_curve(folder, job, history, research):
    """Collect one missing matched daily control for a measured, locally eligible proposal."""
    ref = job.get('referenceId')
    baseline = history.get(ref)
    adm = job.get('admission') or {}
    if (not ref or not baseline or job.get('role') != 'candidate' or not job.get('thesis')
            or job.get('state') != 'complete' or (job.get('dispatch') or {}).get('status') != 201
            or adm.get('status') != 'pending' or not adm.get('coexistenceChecked')
            or job.get('checkHistory') or job.get('economicReview') or job.get('referenceCurve')):
        return
    from brain_v5_panel import book_comparison
    detail = job['detail']
    if (baseline.get('id') != ref or ref == job['alpha'] or job['alpha'] != detail['id']
            or not detail.get('author') or baseline.get('author') != detail['author']
            or baseline.get('type') != 'REGULAR' or baseline['settings'] != detail['settings']
            or not book_comparison(detail,baseline)):
        return
    from brain_parallel_reserve import policy
    from brain_v5_catalog import local_pnl
    tools = policy().tools
    local_pnl(tools, {ref})
    if tools.curve(ref) or not tools.curve(job['alpha']):
        return
    url = f'/alphas/{ref}/recordsets/daily-pnl'
    try:
        response = research.get(url, attempts=1)
    except RuntimeError as exc:
        if str(exc) not in (url+': response still pending',url+': HTTP 404'):
            raise
        job['referenceCurve'] = 'missing'
        return
    data = response.get('body') or {}
    if (response.get('path') != url or response.get('status') != 200
            or data.get('schema',{}).get('name') != 'daily-pnl' or not data.get('records')):
        job['referenceCurve'] = 'missing'
        return
    target = folder/'late'/f'curve-{ref}.json'
    target.parent.mkdir(exist_ok=True)
    research.write(target,response)
    job['referenceCurve'] = 'stored'


def read_control_curves(folder, source, research, only=None):
    """Collect daily PnL for specified finished controls without adding them to the reserve."""
    names = read(folder / 'control-pnl.json', [])
    if not names or (only is not None and only not in names):
        return
    if only is not None:
        names = [only]
    jobs = {r['id']:r for r in source}
    out = folder / 'late'
    out.mkdir(exist_ok=True)
    for name in names:
        job = jobs[name]
        if (job.get('role') != 'control' or job.get('state') != 'complete'
                or job['alpha'] != job['detail']['id']
                or (job.get('dispatch') or {}).get('status') != 201
                or (job.get('admission') or {}).get('status') != 'control'):
            raise ValueError('A completed experimental control is required: ' + name)
        target = out / ('curve-' + job['alpha'] + '.json')
        if target.is_file():
            continue
        path = '/alphas/' + job['alpha'] + '/recordsets/daily-pnl'
        result = research.get(path)
        data = result.get('body') or {}
        if (result.get('path') != path or result.get('status') != 200
                or data.get('schema',{}).get('name') != 'daily-pnl' or not data.get('records')):
            raise ValueError('Wrong daily PnL for ' + name)
        research.write(target,result)


def final_read(rows, others, now):
    """Use one idle observation, prioritizing the last missing value."""
    import brain_check_queue as checks
    options, joint = [], []
    all_rows = [*rows, *others]
    last_idle = max(((row.get('finalRecovery') or {}).get('idleAt', 0)
                     for row in all_rows), default=0)
    for row in rows:
        history = row.get('checkHistory', [])
        state = row['admission']['status']
        if not history or row.get('finalRecovery') or state not in ('advisor_deferred','correlation_review'):
            continue
        last = max(checks.seconds(history[-1]['at']), row['admission'].get('expiredAt', 0))
        obs = row.get('delayedRead')
        if row.get('advisorTimeout'):
            # Without new work there may be no independent receipt to signal a recovery.
            if (obs or state != 'advisor_deferred' or now - max(last, last_idle) < 7200
                    or advisor.blocked_measurement(row['alpha'], history)):
                continue
        if obs:
            elapsed = now - last
            # Consume the current computation. A later standalone poll would start a new one.
            follow = (state == 'correlation_review' or
                      (state == 'advisor_deferred' and elapsed < 1800
                       and obs['path'] == delayed_path(row)))
            if (follow and obs['index'] == len(history)-1
                    and checks.blank(history[-1]) and elapsed >= advisor.FULL_RETRY):
                options.append((0, row['id'], row, obs['path']))
            continue
        if now - last < 3600:
            continue
        if row.get('advisorTimeout') and advisor.waiting_for_both(row):
            # Reuse the idle slot only if no final single measurement is due.
            joint.append((last, row['id'], row, advisor.path(row['alpha'])))
            continue
        url = delayed_path(row)
        if url and (state == 'correlation_review' or (
                url == row['admission'].get('next')
                and any(e['response']['path'] == url and checks.blank(e) for e in history))):
            options.append((last, row['id'], row, url))
    if not (options or joint):
        return None
    stamp, _, selected, url = min(options or joint, key=lambda t:t[:2])
    for row in all_rows:
        if (row.get('admission') or {}).get('status') == 'pending' or row.get('state') == 'pending':
            return None
        history = row.get('checkHistory', [])
        if history:
            last = history[-1]
            gap = advisor.FULL_RETRY if stamp == 0 and row is selected else 1800
            if now < checks.seconds(last['at']) + max(gap, last.get('retryAfter') or 0):
                return None
    if now < checks.health(all_rows, now)['nextProbeAt']:
        return None
    return selected, url


class LateReviews:
    def __init__(self, folders, port):
        self.port = port
        self.owners = {}
        self.rows = []
        self.others = []
        for folder in folders:
            cp = read(folder / 'checkpoint.json')
            if (cp['phase'] != 'paused' or cp['inflight'] or cp['pendingAdmissions']
                    or not read(folder / 'trial-end.json')):
                raise ValueError('Recovery requires a closed trial')
            source = read(folder / 'results-state.json')
            updates = recovered(folder, source)
            withdrawn = withdrawals(folder,source,updates)
            read_control_curves(folder, source, port.research)
            for original in source:
                if not original.get('checkHistory') and not waiting_for_first(original):
                    continue
                alpha = original['alpha']
                if original['id'] in withdrawn or not eligible(original):
                    prior = updates.get(alpha,original)
                    self.others.append({k:prior[k] for k in (
                        'id','alpha','checkHistory','advisorTimeout','finalRecovery') if k in prior})
                    continue
                if alpha in self.owners:
                    raise ValueError('Duplicate recovery: ' + alpha)
                self.owners[alpha] = folder / 'late'
                self.rows.append(updates.get(alpha, original))

    def save(self, directory):
        directory.mkdir(exist_ok=True)
        target = directory / 'reviews.json'
        records = read(target,{})
        records.update({j['alpha']: j for j in self.rows
                        if (j.get('advisorTimeout') or j.get('delayedRead') or j.get('continuedAt') or j.get('firstQueueAt'))
                        and self.owners[j['alpha']] == directory})
        self.port.research.write(target,records)

    def pending(self):
        return [r for r in self.rows if r['admission']['status'] == 'pending']

    def expire(self, now):
        expired = advisor.expire_checks(self.rows, now)
        for job in expired:
            d = self.owners[job['alpha']]
            self.port.research.write(d / f"admission-{job['alpha']}.json", job['admission'])
        for directory in {self.owners[j['alpha']] for j in expired}:
            self.save(directory)

    def observe(self, get, extra, now):
        option = final_read(self.rows, extra, now)
        if not option:
            return
        job, url = option
        if job.get('advisorTimeout'):
            # Spend the same two-read budget, starting with a fresh local coexistence check.
            job['finalRecovery'] = dict(start=job.pop('advisorStarted'), idleAt=now,
                                        service='full' if url == advisor.path(job['alpha']) else url.rsplit('/',1)[-1],
                                        index=len(job['checkHistory']),
                                        admission=job['admission'])
            job['admission'] = dict(status='pending', alpha=job['alpha'], reason='复核当前名单')
            job['checkDue'] = 0
            self.save(self.owners[job['alpha']])
            return
        receipt = get(url)
        h = advisor.check_event(job['alpha'], receipt, self.port, now)
        job['checkHistory'].append(h)
        job.setdefault('delayedRead', dict(index=len(job['checkHistory'])-1, path=url, at=h['at']))
        terminal = any(advisor.correlation(job['alpha'], test, receipt) is not None
                       for test in advisor.ENDPOINT)
        if url == advisor.path(job['alpha']):
            rows = advisor.rows_of(job['alpha'],receipt)
            terminal = (any(c['name'] == advisor.PC and c['result'] in ('PASS','FAIL') for c in rows)
                        and advisor.assess(job['alpha'],[e['response'] for e in job['checkHistory']])['state']
                        in ('passed','rejected'))
        if terminal:
            job['advisorTimeout'] = dict(start=job.pop('advisorStarted'), admission=job['admission'],
                                         end=now, observedAt=h['at'])
            job['admission'] = dict(status='pending', alpha=job['alpha'], reason='复核当前名单')
            job['checkDue'] = 0
        self.save(self.owners[job['alpha']])
        print('Delayed observation', job['id'], h['status'], h['values'], flush=True)

    def resume_window(self, now):
        # Continue a short trial's outstanding calculations on the original 25-minute clock.
        for row in self.rows:
            if waiting_for_first(row) and now >= row['admission']['expiredAt']:
                row['firstQueueAt'] = now
                row['checkHistory'] = []
            elif still_open(row, now):
                row['continuedAt'] = now
            else:
                continue
            row['admission'] = dict(status='pending', alpha=row['alpha'], reason='复核当前名单')
            self.save(self.owners[row['alpha']])

    def local_due(self, now):
        waiting = (r for r in self.pending() if not r['admission'].get('coexistenceChecked')
                   and r.get('checkDue',0) <= now)
        return min(waiting, key=lambda r:(r.get('advisorStarted',float('inf')), r['id']), default=None)

    def refresh_portfolio(self, get, now):
        """During a gap, refresh one portfolio and never request a check or correlation."""
        self.resume_window(now)
        target = self.local_due(now)
        if target:
            self.evaluate(target,get,False)

    def step(self, get, extra, now, current=()):
        self.resume_window(now)
        # Allocate each independent result once, regardless of which trial owns the candidate.
        reopened = advisor.resume_after_recovery([*current, *self.rows], extra)
        if reopened:
            for d in {self.owners[j['alpha']] for j in self.pending() if j['id'] in reopened}:
                self.save(d)
            if any(j['id'] in reopened for j in current):
                self.port.dispatch.save(current)
            print('Review after service recovery', reopened, flush=True)
        target = advisor.due_choice([*current, *self.rows], now, extra)
        if target is not None and not any(target is row for row in self.rows):
            return
        if target is None:
            target = self.local_due(now)
        if not target:
            if not self.pending():
                self.observe(get, [*extra, *current], now)
            return
        self.evaluate(target,get,bool(target['admission'].get('coexistenceChecked')))
        if target['admission']['status']=='admitted':
            self.revisit_after(target,current)

    def revisit_after(self, addition, current=()):
        """A new reserve member can invalidate a local comparison in either queue."""
        from brain_v5_research import revisit_waiting
        changed = set(revisit_waiting(self.rows,addition))
        for directory in {self.owners[r['alpha']] for r in self.rows if r['id'] in changed}:
            self.save(directory)
        if current and revisit_waiting(current,addition):
            self.port.dispatch.save(current)

    def evaluate(self, target, get, allow):
        directory = self.owners[target['alpha']]
        port = SimpleNamespace(**vars(self.port), HERE=directory,
                               save=lambda name, data: self.port.research.write(directory/name, data))
        if advisor.evaluate(target, get, port, allow):
            if not allow and target['admission'].get('coexistenceChecked'):
                from time import time
                target['portfolioCheckedAt'] = time()
            self.save(directory)
            print('Late consultant review', target['id'], target['admission']['status'], flush=True)
