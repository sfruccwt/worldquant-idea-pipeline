"""V4.2 production-correlation requests and research-only evidence."""
from math import isfinite
import msvcrt

from brain_data import OUTPUT

BUDGET = 25 * 60
GAP = 30


def daily_busy():
    lock = OUTPUT / 'brain-daily-submission' / 'daily-submit.lock'
    if not lock.exists():
        return False
    with lock.open('r+b') as stream:
        try:
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            return True
        msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
    return False


def endpoint(alpha):
    return f'/alphas/{alpha}/correlations/prod'


def value(receipt, alpha):
    if receipt.get('status') != 200 or receipt.get('path') != endpoint(alpha):
        return None
    body = receipt.get('body')
    schema = body.get('schema') if isinstance(body, dict) else None
    if not isinstance(schema, dict) or schema.get('name') != 'prodCorrelation':
        return None
    number = body.get('max')
    if type(number) in (float, int) and isfinite(number) and -1 <= number <= 1:
        return number
    return None


def next_delay(attempt, started, now):
    if attempt.get('status') == 429:
        delay = 60
    elif now - started < 90:
        delay = GAP
    elif now - started < 360:
        delay = 60
    else:
        delay = 120
    return max(delay, attempt.get('retryAfter') or 0)


def active(row):
    return row.get('prodStarted') is not None and (row.get('admission') or {}).get('status') in ('pending','deferred')


def occupies(row):
    if not active(row):
        return False
    return any(h.get('kind') == 'prod' and h.get('status') != 429
               for h in row.get('checkHistory', []))


def expire(jobs, now, save=None):
    changed = False
    for row in jobs:
        if active(row) and now >= row['prodStarted'] + BUDGET:
            row['admission'].update(status='prod_timeout', reason='生产相关性单轮观察满 25 分钟，保留待核')
            row['prodEnded'] = now
            if save:
                save(f"admission-{row['alpha']}.json", row['admission'])
            changed = True
    return changed


def track(row, attempt, started, now):
    """Keep unresolved IDs in their lanes across polls and process restarts."""
    row.setdefault('prodStarted', started)
    attempt['kind'] = 'prod'
    number = value(attempt['response'], row['alpha'])
    if number is not None:
        attempt['values'] = {'PROD_CORRELATION': number}
        row['prodEnded'] = now
    return next_delay(attempt, row['prodStarted'], now)


def local_evidence(alpha, rows, pairs, receipt):
    pc = value(receipt, alpha)
    if pc is None or pc >= .70:
        raise ValueError('Production correlation requires separate review')
    own = [p for p in pairs if p['group'] == 'submitted']
    dd = next((c for c in rows if c['name'] == 'DATA_DIVERSITY'), None)
    return dict(source='simulation+local+prod', alpha=alpha, prodMax=pc,
                localSelfMax=max((p['r'] for p in own), default=None),
                submittedCompared=len(own), dataDiversity=dd, submissionVerified=False)
