"""Reduce empty production lookups while preserving the account-level request budget."""
from datetime import datetime
from statistics import median

from brain_prod_check import GAP


# Seconds from the first empty production response for this ID.
PROD_LOOKS = (0, 30, 60, 90, 165, 465)
SPARE_LOOKS = (60, 90)


def production_retry(polls, now):
    """Return the gap after the last reply and whether to yield to normal queue work."""
    from brain_check_queue import blank, seconds
    origin = last = seconds(polls[-1]['at'])
    count = 1
    for p in reversed(polls[:-1]):
        at = seconds(p['at'])
        if not blank(p) or origin - at >= 1800:
            break
        origin = at
        count += 1
    elapsed = last - origin
    for offset in PROD_LOOKS[count:]:
        spare = offset in SPARE_LOOKS
        if offset <= elapsed or (spare and now >= origin + offset + GAP):
            continue
        return max(GAP, offset - elapsed), spare
    return 300, False


def daily_resume_after(root, retry):
    """Inherit the daily check interval at startup and immediately after its lock clears."""
    from brain_v5_research import read
    due = 0
    for report in sorted((root/'brain-daily-submission').glob('????-??-??/results-state.json'))[-2:]:
        for job in read(report, []):
            receipt = job.get('fullCheck') or {}
            if receipt.get('at'):
                gap = 60 if receipt.get('status') == 429 else 30
                due = max(due, datetime.fromisoformat(receipt['at']).timestamp() + max(gap,retry(receipt)))
    return due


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
