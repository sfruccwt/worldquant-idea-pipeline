"""Reconcile each comparison from the local daily PnL and report time dependence."""
import argparse
import json
from pathlib import Path
from math import sqrt

import numpy as np
import pandas as pd

from brain_parallel_reserve import policy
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
        forward = b > 0 and a >= 1.1*b
        reverse = p['group'] == 'reserve' and a > 0 and b >= 1.1*a
        if not p['comparable'] or not (forward or reverse):
            raise ValueError('No comparable Sharpe exception')
    return float(correlation)


def audit(folder, ledger):
    evidence = policy().tools.evidence
    verified, total = [], 0
    pnl = {}
    for item in ledger['products']:
        alpha = item['alpha']
        report = read(folder / f'admission-{alpha}.json')
        x = evidence.series(alpha)
        pnl[alpha] = x
        for pair in report['pairs']:
            try:
                compare(x, evidence.series(pair['against']), pair)
            except ValueError as e:
                raise ValueError(f"{alpha} / {pair['against']} {e}") from e
            total += 1
        verified.append(dict(id=item['id'], alpha=alpha, earlier=sharpe(x.loc['2014':'2018']),
                             later=sharpe(x.loc['2019':'2023']), dailyStart=str(x.index.min().date()),
                             dailyEnd=str(x.index.max().date()), days=len(x)))
    result = dict(verifiedPairs=total, sample=verified)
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
    parser.add_argument('ledger', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    result = audit(args.folder, read(args.ledger))
    if args.out:
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print({k:v for k,v in result.items() if k != 'sample'})
