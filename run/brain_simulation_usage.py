"""Read observed BRAIN activity and count this worker's simulation POST receipts."""

from collections import Counter
from datetime import datetime


def result_counts(jobs):
    jobs = list(jobs)
    accepted = [job for job in jobs if (job.get('dispatch') or {}).get('status') == 201]
    return {
        'accepted': len(accepted),
        'acceptedFailed': sum(job['state'] == 'failed' for job in accepted),
        'platformRejected': sum(job['state'] == 'rejected'
                                and (job.get('dispatch') or {}).get('status') in {400, 401, 403, 422}
                                and not (job.get('dispatch') or {}).get('localPreflight') for job in jobs),
        'http400Or422': sum(job['state'] == 'rejected'
                            and (job.get('dispatch') or {}).get('status') in {400, 422}
                            and not (job.get('dispatch') or {}).get('localPreflight') for job in jobs),
    }


def summarize_dispatches(directory, read):
    statuses = Counter()
    for path in directory.glob('dispatch-*.json'):
        receipt = read(path)
        if receipt.get('path') == '/simulations' and not receipt.get('localPreflight'):
            statuses[str(receipt.get('status', 'unknown'))] += 1
    return {'postResponses': sum(statuses.values()), 'httpStatuses': dict(statuses)}


def sample_activity(directory, research):
    """An activity observation is not a real-time remaining quota."""
    try:
        receipt = research.api('/users/self/activities/simulations')
    except RuntimeError as error:
        receipt = {'at': research.now(), 'error': str(error)}
    research.write(directory / 'simulation-activity-latest.json', receipt)
    return record_usage(directory, research)


def record_usage(directory, research):
    path = directory / 'simulation-activity-latest.json'
    receipt = research.read(path) if path.exists() else {}
    body = receipt.get('body')
    rows = (body.get('records') or {}).get('records', []) if isinstance(body, dict) else []
    activity = {'at': receipt.get('at'), 'httpStatus': receipt.get('status')}
    if receipt.get('status') == 200 and isinstance(body, dict) and body.get('type') == 'DAILY' and rows:
        activity.update(period=rows[-1][0], reportedSimulations=rows[-1][1])
    monitoring = {**summarize_dispatches(directory, research.read), 'accountActivity': activity,
                  'localCountAt': research.now(),
                  'quotaUsed': None, 'quotaRemaining': None}
    research.write(directory / 'simulation-usage.json', monitoring)
    return monitoring


def in_flight_time(jobs, slots, as_of=None):
    """Integrate accepted requests from 201 to terminal progress receipt over one allocation."""
    if slots < 1:
        raise ValueError('Use a positive slot allocation for the measurement period')
    events = []
    seen = set()
    families = {}
    limit = datetime.fromisoformat(as_of) if as_of else None
    if limit and limit.tzinfo is None:
        raise ValueError('Supply a UTC offset for the cutoff')
    for job in jobs:
        accepted = job.get('dispatch') or {}
        if accepted.get('status') != 201:
            continue
        start = datetime.fromisoformat(accepted['at'])
        if limit and start > limit:
            continue
        key = job.get('simulation') or job['id']
        if key in seen:
            continue
        seen.add(key)
        families[job['id']] = job.get('family')
        progress = job.get('progress') or {}
        body = progress.get('body')
        terminal = isinstance(body, dict) and body.get('status') in {
            'COMPLETE', 'WARNING', 'ERROR', 'FAIL', 'FAILED', 'CANCELLED'}
        if terminal and progress.get('at'):
            end = datetime.fromisoformat(progress['at'])
            if limit is not None:
                end = min(end, limit)
        elif limit and job['state'] in ('running', 'sending', 'uncertain', 'unresolved'):
            end = limit
        else:
            raise ValueError(f"{job['id']}: need a terminal receipt or a cutoff for an active job")
        if end < start:
            raise ValueError(f"{job['id']}: reversed receipt timestamps")
        events.extend([(start, 1, job['id']), (end, -1, job['id'])])
    if not events:
        raise ValueError('No accepted simulations in this window')
    events.sort()
    start = previous = events[0][0]
    counts, gaps = Counter(), []
    active = 0
    last = None
    for now, change, name in events:
        seconds = (now - previous).total_seconds()
        if seconds:
            counts[active] += seconds
            if active == 0:
                gaps.append(dict(after=last, before=name, seconds=seconds))
        active += change
        previous, last = now, name
    if limit and limit > previous:
        counts[0] += (limit - previous).total_seconds()
    elapsed = sum(counts.values())
    if not elapsed or max(counts) > slots:
        raise ValueError('Check the time window and the fixed slot allocation')
    gap_seconds = Counter()
    for gap in gaps:
        a, b = families[gap['after']], families[gap['before']]
        if a and b:
            gap_seconds['sameFamily' if a == b else 'changeFamily'] += gap['seconds']
    return dict(start=start.isoformat(), end=(limit or previous).isoformat(), seconds=elapsed,
                accepted=len(seen), slots=slots, byConcurrencySeconds=dict(sorted(counts.items())),
                utilization=sum(n*t for n,t in counts.items())/(slots*elapsed),
                gapSeconds=dict(gap_seconds), gaps=gaps)


if __name__ == '__main__':
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description='Offline analysis of observed simulation intervals')
    parser.add_argument('state', type=Path, help='results-state.json')
    parser.add_argument('--slots', type=int, required=True, help='Constant allocation during this run')
    parser.add_argument('--until', help='ISO timestamp with offset, required for running jobs')
    args = parser.parse_args()
    data = json.loads(args.state.read_text(encoding='utf-8-sig'))
    print(json.dumps(in_flight_time(data, args.slots, args.until), ensure_ascii=False, indent=2))
