"""Consultant USA D1 research, submission eligibility and ranking."""
from collections import Counter
from datetime import datetime
from zoneinfo import ZoneInfo

ET = ZoneInfo('America/New_York')
WINDOW = {'startDate': '2014-01-01', 'endDate': '2023-12-31'}
LIMIT = 2
BASIC = {'LOW_SHARPE', 'LOW_FITNESS', 'LOW_TURNOVER', 'HIGH_TURNOVER',
         'CONCENTRATED_WEIGHT', 'LOW_SUB_UNIVERSE_SHARPE'}
TIME_TEST = {'IS_LADDER_SHARPE', 'LOW_2Y_SHARPE'}
MANDATORY = BASIC | {'PROD_CORRELATION', 'SELF_CORRELATION', 'REGULAR_SUBMISSION', 'DATA_DIVERSITY'}
LABELS = {'CLUSTER_TEST', 'POOL_ORTHOGONAL', 'MATCHES_PYRAMID', 'MATCHES_THEMES',
          'OSMOSIS_ALLOCATION', 'HT_TURNOVER', 'HT_HIGH_TURNOVER_RETURNS_RATIO'}


def scope(settings):
    return (settings.get('instrumentType') == 'EQUITY' and settings.get('region') == 'USA'
            and settings.get('delay') == 1 and settings.get('simulationMode') == 'FULL'
            and all(settings.get(k) == v for k, v in WINDOW.items()))


def decision(rows, *, simulation=False, submitting=False):
    """Only submission consumes the daily quota. A missing cloud verdict never clears admission."""
    names = {x['name'] for x in rows}
    needed = BASIC if simulation else MANDATORY - {'REGULAR_SUBMISSION'}
    pending = not needed <= names or not TIME_TEST.intersection(names)
    quota = None
    for row in rows:
        name, result = row['name'], row.get('result')
        if name == 'REGULAR_SUBMISSION':
            if submitting and result != 'PASS':
                pending = True
            quota = row
            continue
        if result == 'FAIL':
            return 'rejected'
        if (name == 'MATCHES_COMPETITION' and result == 'WARNING'
                and set(row) == {'name', 'result', 'competitions'} and row['competitions']
                and all(isinstance(c, dict) and c.get('id') and c.get('name') for c in row['competitions'])):
            continue
        if simulation and name in MANDATORY - BASIC and result in ('PENDING', 'ERROR'):
            continue
        if result != 'PASS' and not (name in LABELS and result == 'WARNING'):
            pending = True
    if submitting:
        if not quota or quota.get('result') != 'PASS':
            return 'pending'
        if not all(isinstance(quota.get(k), (int, float)) for k in ('limit', 'value')):
            return 'pending'
        if not 0 <= quota['value'] < min(quota['limit'], LIMIT):
            return 'pending'
    return 'pending' if pending else 'passed'


def checks_pass(rows):
    return decision(rows, submitting=True) == 'passed'


def pyramids(rows):
    check = next((c for c in rows if c['name'] == 'MATCHES_PYRAMID'), {})
    names = sorted({p['name'] for p in check.get('pyramids', [])})
    if (check.get('result') != 'PASS' or len(names) > 2
            or check.get('effective', len(names)) != len(names)):
        return []
    return names


def coverage(submitted, now=None):
    today = now or datetime.now(ET)
    counts = Counter()
    for row in submitted:
        if not row.get('dateSubmitted'):
            continue
        day = datetime.fromisoformat(row['dateSubmitted']).astimezone(ET)
        if (day.year, (day.month-1)//3) != (today.year, (today.month-1)//3):
            continue
        counts.update(pyramids((row.get('is') or {}).get('checks', [])))
    return counts


def profile(metrics, rows, counts):
    checks = {x['name']: x for x in rows}
    sharpe = metrics.get('sharpe') or 0
    sub = checks.get('LOW_SUB_UNIVERSE_SHARPE', {}).get('value')
    retention = sub / sharpe if sub is not None and sharpe > 0 else None
    categories = pyramids(rows)
    theme = checks.get('MATCHES_THEMES', {})
    pyramid = checks.get('MATCHES_PYRAMID', {})
    pc = checks.get('PROD_CORRELATION', {}).get('value')
    sc = checks.get('SELF_CORRELATION', {}).get('value')
    return dict(pyramids=categories, fills=[k for k in categories if counts.get(k, 0) == 2],
                advances=[k for k in categories if counts.get(k, 0) < 3],
                theme=theme.get('result') == 'PASS',
                pyramidMultiplier=pyramid.get('multiplier') or 1,
                retention=retention, prod=pc, self=sc,
                orthogonal=checks.get('POOL_ORTHOGONAL', {}).get('value'),
                robust=(retention is not None and retention >= .70
                        and (metrics.get('margin') or 0) > .0004
                        and (metrics.get('turnover') or 1) < .30),
                strong=sharpe >= 2 and (metrics.get('fitness') or 0) >= 1.5,
                distinct=all(x is not None and x < .5 for x in (pc, sc)))


def priority(info, metrics):
    """Prefer complementary, robust signals. Break ties with current pyramid needs and quality."""
    delta = info.get('deltaSharpe')
    return (delta is not None and delta < 0, not info['distinct'], not info['robust'],
            -len(info['fills']), not info['theme'], -len(info['advances']),
            -info['pyramidMultiplier'], not info['strong'], -(delta or 0),
            info['prod'] if info['prod'] is not None else 1,
            info['self'] if info['self'] is not None else 1,
            -metrics['fitness'], -metrics['sharpe'])


def portfolio_change(candidate, existing):
    """Equal-risk historical diagnostic on common dates. Never represents the platform VF."""
    import pandas as pd
    if not existing:
        return {}
    panel = pd.concat([*existing, candidate], axis=1, join='inner').dropna()
    return portfolio_panel_change(panel)


def portfolio_panel_change(panel):
    """Compare an aligned, complete panel with its last column held out."""
    if panel.shape[1] < 2 or len(panel) < 500:
        return {}
    vol = panel.std()
    if not (vol > 0).all():
        return {}
    scaled = panel / vol
    before, after = scaled.iloc[:, :-1].mean(axis=1), scaled.mean(axis=1)
    if min(before.std(), after.std()) <= 0:
        return {}
    delta = (after.mean()/after.std() - before.mean()/before.std()) * 252**.5
    return {'deltaSharpe': float(delta), 'commonDays': len(panel), 'baseSize': panel.shape[1]-1}
