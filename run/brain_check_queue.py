"""V4 consultant checks. The queue owns timing only, never an admission verdict."""
from datetime import datetime
from functools import lru_cache
from itertools import groupby
from math import ceil

import brain_consultant as rules

PC = 'PROD_CORRELATION'


def seconds(at):
    return datetime.fromisoformat(at).timestamp()


def blank(attempt):
    return attempt.get('status') == 200 and (attempt.get('response') or {}).get('body') == ''


def delay(history):
    """Return a per-version delay, measured from the most recent receipt."""
    last = history[-1]
    wait = 30
    if blank(last):
        start = seconds(last['at'])
        count = 0
        for h in reversed(history):
            if h.get('status') == 429:
                continue
            if not blank(h) or start - seconds(h['at']) >= 1800:
                break
            start = seconds(h['at'])
            count += 1
        if count == 2:
            wait = max(30, ceil(start + 330 - seconds(last['at'])))
        elif count > 2:
            wait = 900
    elif 'ERROR' in last.get('verdicts', {}).values():
        previous = next((a['verdicts'] for a in reversed(history[:-1]) if a.get('verdicts')), {})
        wait = 3600 if 'ERROR' in previous.values() else 900
    elif last.get('status') == 429:
        wait = 60
    elif len(history) >= 4:
        wait = 900
    return max(wait, last.get('retryAfter') or 0)


def warning_names(row):
    checks = metrics(row).get('checks', [])
    for h in reversed(row.get('checkHistory', [])):
        body = (h.get('response') or {}).get('body')
        if isinstance(body, dict) and (body.get('is') or {}).get('checks'):
            checks = body['is']['checks']
            break
    return tuple(sorted({c['name'] for c in checks if c.get('result') == 'WARNING'
                         and c['name'] not in rules.LABELS}))


def metrics(row):
    return (row.get('detail') or {}).get('is') or {}


def score(row):
    m = metrics(row)
    return (-(m.get('sharpe') or 0), -(m.get('fitness') or 0), row.get('id', ''))


def history_events(jobs):
    events = []
    for row in jobs:
        prior = None
        for h in row.get('checkHistory', []):
            if not h.get('at'):
                continue
            t = seconds(h['at'])
            fresh = prior is None or t - prior >= 1800
            if h.get('status') == 200:
                prior = t
            events.append((t, row.get('alpha') or row.get('id'), h, fresh))
    return sorted(events, key=lambda e: e[0])


def health(jobs, now):
    """A rolling five-minute start limit and a separate stop on new simulations."""
    events = history_events(jobs)
    limit, starts, errors = 3, [], {}
    for window, bucket in groupby(events, key=lambda e: int(e[0] // 300)):
        limited = False
        for t, alpha, h, fresh in bucket:
            if h.get('status') == 429:
                limit = max(1, limit - 1)
                limited = True
            if fresh and t > now - 300:
                starts.append(t)
            verdict = h.get('verdicts') or {}
            if verdict.get(PC) in ('PASS', 'FAIL'):
                errors.clear()
            elif verdict and h.get('representative'):
                errors.setdefault(alpha, t)
        if not limited and window < int(now // 300):
            limit = min(3, limit + 1)
    since = min(errors.values(), default=None)
    blocked = len(errors) >= 3 and now - since >= 1800
    return dict(newLimit=limit, recentStarts=len(starts), unresolvedRepresentatives=len(errors),
                unresolvedSince=since,
                pauseSimulations=blocked)


def diagnostic(jobs, state, now):
    # One pair per incident. A delayed read of an empty response is sufficient for diagnosis.
    since = state['unresolvedSince']
    if since is None:
        return None
    for row in jobs:
        samples = [s for s in row.get('correlationProbes', []) if s['since'] == since]
        if not samples:
            continue
        for kind in ('self', 'prod'):
            history = [s for s in samples if s['kind'] == kind]
            if not history:
                return row, kind
            if len(history) == 1 and blank(history[0]) and now >= seconds(history[0]['at']) + 330:
                return row, kind
        return None
    for row in jobs:
        if row.get('alpha') and any(h.get('representative') and
                'ERROR' in h.get('verdicts', {}).values() and seconds(h['at']) >= since
                for h in row.get('checkHistory', [])):
            return row, 'self'
    return None


def last_success(row):
    return next((h for h in reversed(row.get('checkHistory', [])) if h.get('status') == 200), None)


def fresh(row, now):
    last = last_success(row)
    return not last or not last.get('at') or now - seconds(last['at']) >= 1800


@lru_cache(maxsize=8192)
def similarity(a, b):
    from brain_parallel_reserve import policy, curve
    if not curve(a) or not curve(b):
        return None
    return policy().tools.evidence.pair(a, b)['r']


def representatives(rows):
    """Compare each new candidate directly to the earlier representatives."""
    selected = []
    for row in sorted(rows, key=score):
        alpha = row.get('alpha')
        if alpha and metrics(row).get('sharpe') is not None:
            if any(other.get('alpha') and (similarity(alpha, other['alpha']) or 0) >= .90
                   for other in selected):
                continue
        selected.append(row)
    return selected


def choose(jobs, now):
    ready = [r for r in jobs if (r.get('admission') or {}).get('coexistenceChecked')
             and r['admission']['status'] in ('pending', 'deferred')]
    if not ready:
        return None
    state = health(jobs, now)
    available = state['recentStarts'] < state['newLimit']
    groups, normal, incomplete = {}, [], []
    for row in ready:
        names = warning_names(row)
        if 'UNITS' in names:
            continue
        if names:
            groups.setdefault(names, []).append(row)
        elif rules.decision(metrics(row).get('checks', []), simulation=True) == 'passed':
            normal.append(row)
        else:
            incomplete.append(row)

    # Keep an outstanding example for each warning signature until it is resolved.
    samples = [min(group, key=lambda r: (not bool(r.get('checkHistory')), score(r)))
               for group in groups.values()]

    def due(row):
        return row.get('checkDue', 0) <= now and (available or not fresh(row, now))

    def priority(row):
        last = last_success(row)
        if last and blank(last) and last.get('at'):
            return (0, seconds(last['at']))
        if not last:
            return (1, row.get('checkDue', 0))
        return (2, row.get('checkDue', 0))

    due_normal = [r for r in normal if due(r)]
    candidates = [r for r in due_normal if last_success(r) and blank(last_success(r))]
    if not candidates and due_normal:
        candidates = [r for r in representatives(normal) if due(r)]
    if not candidates:
        candidates = [r for r in samples if due(r)]
    if not candidates:
        candidates = [r for r in incomplete if due(r)]
        return min(candidates, key=lambda r: (not blank(last_success(r) or {}), r.get('checkDue', 0)), default=None)
    return min(candidates, key=priority)
