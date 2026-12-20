"""Reconcile each comparison from the local daily PnL and report time dependence."""
import argparse
import json
from pathlib import Path
from math import sqrt

import numpy as np
import pandas as pd

from brain_parallel_reserve import policy
from brain_correlation import correlation_allowed
from brain_v5_research import read


def sharpe(x):
    x = x.dropna()
    if len(x) < 500 or not x.std():
        return None
    return float(sqrt(252)*x.mean()/x.std())


def compare(x, y, p):
    days = x.index.intersection(y.index)
    if p['group'] == 'submitted':
        days = days[days >= x.index[-1].replace(month=12, day=31) - pd.DateOffset(years=4) + pd.Timedelta(days=1)]
    if len(days) < 500 or len(days) != p['days']:
        raise ValueError('Pair overlap days')
    left, right = x.reindex(days).to_numpy(), y.reindex(days).to_numpy()
    left, right = left - left.mean(), right - right.mean()
    correlation = (left @ right) / np.sqrt((left @ left)*(right @ right))
    if not np.isclose(correlation, p['r'], rtol=0, atol=1e-9):
        raise ValueError('Recomputed correlation differs')
    if correlation >= .70:
        a, b = p['candidateSharpe'], p['counterpartSharpe']
        forward = correlation_allowed(float(correlation), a, b, p['comparable'])
        reverse = p['group'] == 'reserve' and correlation_allowed(float(correlation), b, a, p['comparable'])
        if not (forward or reverse):
            raise ValueError('No comparable Sharpe exception')
    return float(correlation)


def recent_comparison(x, y, pair):
    """Recompute the shorter submitted window before using a stored order constraint."""
    info = pair['recentFourYears']
    days = x.index.intersection(y.index)
    start = x.index[-1].replace(month=12, day=31) - pd.DateOffset(years=4) + pd.Timedelta(days=1)
    days = days[days >= start]
    if len(days) != info['days'] or len(days) < 500:
        raise ValueError('Short window history')
    r = x.loc[days].corr(y.loc[days])
    if not np.isclose(r, info['r'], atol=1e-9, rtol=0):
        raise ValueError('Short window correlation differs')
    return float(r)


def order_constraints(records):
    """Identify earlier reserves that would affect another new submission."""
    conflicts, priorities = [], []
    for alpha, pair in records:
        old = pair['against']
        p = pair['recentFourYears']
        left, right = p['ifCandidateSecond'], p['ifReferenceSecond']
        if not left and not right:
            conflicts.append(dict(pair=[old, alpha], r=p['r']))
        elif left != right:
            first, second = (old, alpha) if left else (alpha, old)
            priorities.append(dict(first=first, second=second, r=p['r']))
    return dict(comparisons=len(records), conflicts=conflicts, precedence=priorities)


def curve(file, alpha):
    result = read(file)
    if result is None:
        return None
    data = result.get('body') or {}
    if (result.get('status') != 200 or result.get('path') != f'/alphas/{alpha}/recordsets/daily-pnl'
            or data.get('schema', {}).get('name') != 'daily-pnl' or not data.get('records')):
        raise ValueError('Wrong daily PnL for ' + alpha)
    records = pd.DataFrame(data['records'], columns=['date','pnl'])
    records['date'] = pd.to_datetime(records['date'])
    if not records['date'].is_unique:
        raise ValueError('Duplicate daily PnL for ' + alpha)
    return records.set_index('date')['pnl'].dropna().sort_index()


def paired_windows(x, y):
    """Use the same realized dates for both arms. Last year is part of the second half."""
    p = pd.concat([x.rename('candidate'),y.rename('control')], axis=1, join='inner').dropna()
    p = p.sort_index().loc['2014':'2023']
    def segment(frame):
        a, b = frame['candidate'], frame['control']
        row = dict(days=len(frame), equalDays=int(a.eq(b).sum()))
        if len(frame) < 500:
            return row
        r = a.corr(b) if a.std() and b.std() else None
        return dict(row, r=r, meanPnl=[float(a.mean()),float(b.mean())],
                    annualized=[sharpe(a),sharpe(b)])
    annual = p.groupby(p.index.year).sum()
    return dict(early=segment(p.loc['2014':'2018']), late=segment(p.loc['2019':'2023']),
                yearsAhead=int(annual.candidate.gt(annual.control).sum()), yearsObserved=len(annual))


def paired(folder):
    """Collect measured comparisons for human review without changing the queue."""
    from brain_v5_selection import contrast, validate
    from brain_parallel_reserve import BANK
    jobs = read(folder/'results-state.json')
    controls = {j['id']:j for j in jobs if j.get('role') == 'control'}
    pairs = []
    for job in jobs:
        plan = job.get('thesis') or {}
        if not plan.get('higherSharpeThan'):
            continue
        validate(job)
        result = contrast(job,controls)
        item = dict(id=job['id'], alpha=job.get('alpha'), other=plan['higherSharpeThan'],
                    rejectIf=plan['rejectIf'], status=(job.get('admission') or {}).get('status'),
                    metrics=result, windows=None)
        if result:
            c = result['control']
            x = curve(BANK/'daily-pnl'/(job['alpha']+'.json'),job['alpha'])
            y = curve(folder/'late'/('curve-'+c+'.json'),c)
            if x is not None and y is not None:
                item['windows'] = paired_windows(x,y)
        pairs.append(item)
    return dict(pairs=pairs)


def audit(folder, ledger):
    evidence = policy().tools.evidence
    verified, total = [], 0
    pnl, recent = {}, []
    for item in ledger['products']:
        alpha = item['alpha']
        report = read(folder / f'admission-{alpha}.json')
        proof = read(folder / f'advisor-{alpha}.json', {})
        x = evidence.series(alpha)
        pnl[alpha] = x
        for pair in proof.get('pairs', report['pairs']):
            try:
                y = evidence.series(pair['against'])
                compare(x, y, pair)
                if pair['group'] == 'reserve' and pair['against'] in pnl:
                    recent_comparison(x, y, pair)
                    recent.append((alpha, pair))
            except ValueError as e:
                raise ValueError(f"{alpha} / {pair['against']} {e}") from e
            total += 1
        verified.append(dict(id=item['id'], alpha=alpha, earlier=sharpe(x.loc['2014':'2018']),
                             later=sharpe(x.loc['2019':'2023']), dailyStart=str(x.index.min().date()),
                             dailyEnd=str(x.index.max().date()), days=len(x)))
    result = dict(verifiedPairs=total, sample=verified, recent=order_constraints(recent))
    if len(pnl) > 1:
        p = pd.DataFrame(pnl)
        a = p.corr(min_periods=500)
        values = a.values[np.triu_indices(len(a), 1)]
        result.update(medianPair=float(np.median(values)), maxPair=float(np.max(values)),
                      highPairs=int(np.sum(values >= .70)), totalPairs=len(values))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('ledger', type=Path, nargs='?')
    parser.add_argument('--paired', action='store_true')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.paired == bool(args.ledger):
        parser.error('Supply either a ledger or --paired')
    result = paired(args.folder) if args.paired else audit(args.folder, read(args.ledger))
    if args.out:
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    if args.paired:
        print(len(result['pairs']) if args.out else json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print({k:v for k,v in result.items() if k != 'sample'})
