"""Read observed BRAIN activity and count this worker's simulation POST receipts."""

from collections import Counter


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
