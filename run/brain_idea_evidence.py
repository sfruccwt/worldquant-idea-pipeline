"""Read-only comparisons of measured Idea portfolios. PnL is in bp of gross book."""

import json
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd


def daily_bp(path, alpha, book_size):
    """Load daily (not cumulative) amounts, preserving absent observations."""
    receipt = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if receipt.get('path') != f'/alphas/{alpha}/recordsets/daily-pnl' or receipt.get('status') != 200:
        raise ValueError(f'{alpha}: expected its own daily-pnl receipt')
    body = receipt['body']
    if body['schema']['name'] != 'daily-pnl' or not book_size or book_size <= 0:
        raise ValueError(f'{alpha}: missing daily PnL or gross book')
    frame = pd.DataFrame(body['records'], columns=['date', 'amount'])
    frame['date'] = pd.to_datetime(frame['date'])
    if not frame.date.is_unique:
        raise ValueError(f'{alpha}: duplicate daily PnL date')
    amounts = frame.set_index('date')['amount'].dropna().astype(float)
    if not np.isfinite(amounts).all() or amounts.empty:
        raise ValueError(f'{alpha}: no usable daily PnL')
    return amounts.sort_index().rename(alpha) * (10000 / book_size)


def mean_spread(daily, lags=20):
    """Bartlett HAC interval on paired daily changes, conditional on the selected pair."""
    x = np.asarray(daily, dtype=float)
    n = len(x)
    mean = x.mean()
    out = {'meanBp': float(mean)}
    if n > lags + 1:
        u = x - mean
        total = u @ u + 2 * sum((1 - k / (lags + 1)) * (u[k:] @ u[:-k])
                                for k in range(1, lags + 1))
        half = 1.96 * sqrt(max(0., total)) / n
        out.update(hacLags=lags, interval95Bp=[float(mean - half), float(mean + half)])
    return out


def paired(base, changed):
    """Compare whole portfolios on common dates. Split Sharpe in both replacement orders."""
    frame = pd.concat([base.rename('base'), changed.rename('new')], axis=1,
                      join='inner').dropna().sort_index()
    if len(frame) < 2:
        raise ValueError('Need at least two overlapping daily observations')
    x, y = frame['base'], frame['new']
    spread = y - x
    months = frame.index.to_period('M')
    missing_months = pd.period_range(months.min(), months.max(), freq='M').difference(months)
    out = {
        'days': len(x), 'start': str(x.index[0].date()), 'end': str(x.index[-1].date()),
        'monthsWithoutCommonData': [str(m) for m in missing_months],
        'excludedDays': {'base': len(base.dropna()) - len(x), 'new': len(changed.dropna()) - len(y)},
        'base': {'meanBp': float(x.mean()), 'dailySdBp': float(x.std())},
        'new': {'meanBp': float(y.mean()), 'dailySdBp': float(y.std())},
        'change': mean_spread(spread),
        'annualChangesBpPerDay': {str(year): float(group.mean())
                                  for year, group in spread.groupby(spread.index.year)},
        'annualSdBp': {str(year): {k: float(group[k].std()) for k in ('base', 'new')}
                       for year, group in frame.groupby(frame.index.year) if len(group) > 1},
    }
    if x.std() > 0 and y.std() > 0:
        k = sqrt(252)
        out['correlation'] = float(x.corr(y))
        out['sharpeChange252'] = {
            'total': float(k * (y.mean() / y.std() - x.mean() / x.std())),
            'mean': float(k * (y.mean() - x.mean()) * (1 / x.std() + 1 / y.std()) / 2),
            'volatility': float(k * (y.mean() + x.mean()) * (1 / y.std() - 1 / x.std()) / 2),
        }
    # Freeze the risk ratio before the first observation of each comparison year.
    scaled = []
    years = {}
    for year, current in frame.groupby(frame.index.year):
        prior = frame.loc[frame.index.year < year]
        if len(prior) < 2 or prior['base'].std() == 0 or prior['new'].std() == 0:
            continue
        ratio = prior['new'].std() / prior['base'].std()
        benchmark = current['base'] * ratio
        gap = current['new'] - benchmark
        scaled.append(gap)
        years[str(year)] = {'scaleBase': float(ratio), **mean_spread(gap)}
        if len(gap) > 1:
            years[str(year)].update(scaledBaseSdBp=float(benchmark.std()),
                                    newSdBp=float(current['new'].std()))
    if scaled:
        out['priorRiskComparison'] = {'years': years, **mean_spread(pd.concat(scaled))}
    return out


def actual(job):
    return job.get('detail') if job.get('state') == 'complete' else None


def compare_jobs(base, changed, folders):
    """Keep the proposal and observed results separate. No network fallback."""
    a, b = actual(base), actual(changed)
    if not a or not b:
        raise ValueError('Use two completed simulations with actual receipts')
    if a['id'] == b['id']:
        raise ValueError('Both versions use the same Alpha')
    result = {}
    for key, job, detail in [('base', base, a), ('new', changed, b)]:
        result[key] = {
            'version': job['id'], 'alpha': detail['id'], 'prediction': job.get('prediction'),
            'test': job.get('test'), 'parent': job.get('parent'), 'basis': job.get('basis'),
            'grade': detail.get('grade'), 'admission': (job.get('admission') or {}).get('status'),
            'regular': detail['regular']['code'],
            'metrics': {item: detail['is'].get(item)
                        for item in ('sharpe', 'returns', 'turnover', 'drawdown', 'bookSize')},
        }
    result['isRegisteredParent'] = changed.get('parent') == base['id']
    settings = [v.get('settings') or {} for v in (a, b)]
    result['settingChanges'] = {k: [r.get(k) for r in settings] for k in sorted(set().union(*settings))
                                if settings[0].get(k) != settings[1].get(k)}
    if not all(settings) or result['settingChanges']:
        result['comparison'] = '设置缺失或不同，无法单独比较公式改动。'
        return result
    curves = []
    for label, detail in [('base', a), ('new', b)]:
        name = detail['id']
        path = next((p for folder in folders if (p := folder / f'{name}.json').is_file()), None)
        if path is None:
            result.setdefault('missingDailyPnl', []).append(name)
            continue
        book = detail['is']['bookSize']
        curve = daily_bp(path, name, book)
        curve = curve.loc[detail['settings'].get('startDate'):detail['settings'].get('endDate')]
        if detail['is'].get('pnl') is not None:
            result[label]['reportedPnlMinusDailySum'] = round(detail['is']['pnl'] - curve.sum()*book/10000, 3)
        curves.append(curve)
    if len(curves) == 2:
        result['daily'] = paired(*curves)
        result['comparison'] = '同设置的整条策略差。核对原式、覆盖与同时改动的条件，再判断能否归给某一项。'
        change = result['daily'].get('sharpeChange252')
        if (change and change['total'] > 0 and change['mean'] <= 0
                and result['daily']['new']['dailySdBp'] < result['daily']['base']['dailySdBp']):
            result['comparison'] += '共同日期的夏普上升，日均收益没有上升。波动下降足以解释这次夏普改善。'
    else:
        result['comparison'] = '缺少日盈亏，仅列平台回执。'
    return result
