"""V4 consultant checks. The queue owns timing only, never an admission verdict."""
from datetime import datetime
from functools import lru_cache
from itertools import groupby
from math import ceil

import brain_consultant as rules
import brain_prod_check as prod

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


def can_probe(row):
    """A forecast awaiting its comparison cannot send an advisor request."""
    if not queued(row):
        return False
    if not row.get('thesis'):
        return True
    from brain_v5_selection import reviewed
    return reviewed(row)


def health(jobs, now):
    """A rolling five-minute start limit and a separate stop on new simulations."""
    events = history_events(jobs)
    limit, starts, errors = 3, [], {}
    unavailable = []
    for window, bucket in groupby(events, key=lambda e: int(e[0] // 300)):
        limited = False
        for t, alpha, h, fresh in bucket:
            if h.get('status') == 429:
                limit = max(1, limit - 1)
                limited = True
            if fresh and t > now - 300:
                starts.append(t)
            verdict = h.get('verdicts') or {}
            if (h.get('kind') == 'prod' and PC in h.get('values', {})
                    or h.get('kind') == 'advisor' and h.get('values')):
                unavailable.clear()
                errors.clear()
                continue
            if h.get('kind') == 'prod' or blank(h) or h.get('status') == 429:
                # A single stale retry before a long stop is not a continuing incident.
                if unavailable and len(unavailable) < 3 and t - unavailable[-1] >= 1800:
                    unavailable.clear()
                unavailable.append(t)
                continue
            body = (h.get('response') or {}).get('body')
            rows = (body.get('is') or {}).get('checks') if isinstance(body, dict) else None
            if h.get('status') != 200 or not (verdict or rows):
                continue
            unavailable.clear()
            if verdict.get(PC) in ('PASS', 'FAIL'):
                errors.clear()
            elif verdict and (h.get('representative') or h.get('checkGroup')):
                errors.setdefault(alpha, t)
        if not limited and window < int(now // 300):
            limit = min(3, limit + 1)
    # Rebuild membership with the same leaders as choose(), including after a leader exits.
    unresolved = {}
    if errors:
        for member, leader in group_members(ordinary_candidates(jobs)):
            key = member.get('alpha') or member['id']
            if key in errors:
                group = leader.get('alpha') or leader['id']
                unresolved[group] = min(unresolved.get(group, errors[key]), errors[key])
    since = min(unresolved.values(), default=None)
    reasons = []
    if len(unresolved) >= 3 and now - since >= 1800:
        reasons.append('correlation_pending')
    next_probe = 0
    if len(unavailable) >= 3 and now - unavailable[0] >= 900:
        # With no ID to probe after the last timeout, allow a new candidate after the quiet period.
        retry = max(t + (h.get('retryAfter') or 0) for t, _, h, _ in events if t >= unavailable[0])
        due = max(unavailable[-1] + 300, retry)
        exhausted = (events[-1][2].get('kind') in ('prod', 'advisor') and now >= due
                     and not any(can_probe(row) for row in jobs))
        if not exhausted:
            reasons.append('check_unavailable')
            next_probe = max(events[-1][0] + 300, due)
    return dict(newLimit=limit, recentStarts=len(starts), unresolvedRepresentatives=len(unresolved),
                unresolvedSince=since, unavailableSince=unavailable[0] if unavailable else None,
                unavailableCount=len(unavailable), pauseReasons=reasons,
                nextProbeAt=next_probe,
                pauseSimulations=bool(reasons))


def diagnostic(jobs, state, now):
    # One pair per incident. A delayed read of an empty response is sufficient for diagnosis.
    since = state['unresolvedSince']
    if since is None or 'check_unavailable' in state['pauseReasons']:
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
        if row.get('alpha') and any((h.get('representative') or h.get('checkGroup')) and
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


def group_members(rows):
    """Compare each new candidate directly to the earlier representatives."""
    selected = []
    for row in sorted(rows, key=score):
        alpha = row.get('alpha')
        leader = None
        if alpha and metrics(row).get('sharpe') is not None:
            leader = next((other for other in selected if other.get('alpha') and
                           (alpha == other['alpha'] or (similarity(alpha, other['alpha']) or 0) >= .90)), None)
        if leader is None:
            leader = row
            selected.append(row)
        yield row, leader


def representatives(rows):
    return [row for row, leader in group_members(rows) if row is leader]


def queued(row):
    admission = row.get('admission') or {}
    return admission.get('coexistenceChecked') and admission['status'] in ('pending', 'deferred')


def passed_simulation(row):
    return rules.decision(metrics(row).get('checks', []), simulation=True) == 'passed'


def ordinary_candidates(jobs):
    return [row for row in jobs if queued(row) and not warning_names(row) and passed_simulation(row)]


def check_group(job, jobs):
    if not jobs:
        return job.get('alpha') if not warning_names(job) and passed_simulation(job) else None
    return next((leader.get('alpha') or leader['id']
                 for row, leader in group_members(ordinary_candidates(jobs)) if row is job), None)


def choose(jobs, now, lanes=1):
    ready = [r for r in jobs if queued(r)]
    if not ready:
        return None
    state = health(jobs, now)
    if now < state['nextProbeAt']:
        return None
    running = [row for row in ready if prod.occupies(row)]
    due_running = [row for row in running if row.get('checkDue', 0) <= now]
    revisit = min(due_running, key=lambda row: row.get('checkDue', 0), default=None)
    if len(running) >= lanes or (revisit and state['pauseSimulations']):
        return revisit
    available = state['recentStarts'] < state['newLimit']
    groups, normal, incomplete = {}, [], []
    for row in ready:
        names = warning_names(row)
        if 'UNITS' in names:
            continue
        if names:
            groups.setdefault(names, []).append(row)
        elif passed_simulation(row):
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

    # Do not start another representative of an already active PnL group.
    def clear(row):
        return not any(row is other or
                       (row.get('alpha') and other.get('alpha') and
                        (row['alpha'] == other['alpha'] or
                         (similarity(row['alpha'], other['alpha']) or 0) >= .90))
                       for other in running)

    # Preserve coverage of different signals after earlier representatives leave the queue.
    finished = {r['alpha'] for r in jobs if r.get('alpha') and r.get('prodEnded') is not None}

    def coverage_priority(row):
        alpha = row.get('alpha')
        previous = sum(alpha == other or (similarity(alpha, other) or 0) >= .90
                       for other in finished) if alpha else 0
        return previous, priority(row)

    # A 429 must not inherit priority from an older empty 200 response.
    throttled = []

    def pick(rows, key=priority):
        eligible = []
        for row in rows:
            if not due(row) or not clear(row):
                continue
            history = row.get('checkHistory')
            if history and history[-1].get('status') == 429:
                throttled.append(row)
            else:
                eligible.append(row)
        return min(eligible, key=key, default=None)

    return (pick(r for r in normal if blank(last_success(r) or {}))
            or pick(representatives(normal), coverage_priority)
            or pick(samples)
            or pick(incomplete, lambda r: (not blank(last_success(r) or {}), r.get('checkDue', 0)))
            or revisit
            or min(throttled, key=lambda r: seconds(r['checkHistory'][-1]['at']), default=None))
