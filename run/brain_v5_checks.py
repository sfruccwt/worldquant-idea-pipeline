"""Reduce empty production lookups while preserving the account-level request budget."""
from datetime import datetime
from statistics import median


def followup(jobs, current):
    """Additional delay after an empty 200. Never shorten a per-ID or server delay."""
    history = current.get('checkHistory', [])
    if (not history or history[-1].get('status') != 200
            or (history[-1].get('response') or {}).get('body') != ''):
        return 0
    now = datetime.fromisoformat(history[-1]['at']).timestamp()
    elapsed = now - current['prodStarted']
    if elapsed >= 90:
        return 120
    if elapsed >= 20:
        return 90
    latencies = []
    for row in jobs:
        if not row.get('prodEnded') or now - row['prodEnded'] > 1800:
            continue
        last = row.get('checkHistory', [])
        if last and 'PROD_CORRELATION' in last[-1].get('values', {}):
            latencies.append((row['prodEnded'], row['prodEnded'] - row['prodStarted']))
    estimate = median(n for end, n in sorted(latencies)[-4:]) if len(latencies) >= 2 else 90
    return min(420, max(60, estimate*.8))
