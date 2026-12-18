"""Read-only comparisons of measured Idea portfolios. PnL is in bp of gross book."""

import json
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from brain_idea_feedback import hypothesis_groups, matched_receipt, window_changes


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
    def risk_change(gap):
        raw = spread.loc[gap.index]
        return {'days': len(gap), 'rawMeanBp': float(raw.mean()),
                'rescalingBp': float((raw - gap).mean()), **mean_spread(gap, 60)}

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
        years[str(year)] = {'scaleBase': float(ratio), 'trainDays': len(prior), **risk_change(gap)}
        if len(gap) > 1:
            years[str(year)].update(scaledBaseSdBp=float(benchmark.std()),
                                    newSdBp=float(current['new'].std()))
    if scaled:
        out['priorRiskComparison'] = {'years': years, **risk_change(pd.concat(scaled))}
    return out


def actual(job):
    return matched_receipt(job) or None


def observed_curve(detail, folders):
    name = detail['id']
    path = next((p for folder in folders if (p := folder / f'{name}.json').is_file()), None)
    if path is None:
        return None
    params = detail['settings']
    values = daily_bp(path, name, detail['is']['bookSize'])
    return values.loc[params.get('startDate'):params.get('endDate')]


def simultaneous_bound(names, conflicts):
    """Largest set with no known pair conflict, using the input order to break ties."""
    blocked = {key:set() for key in names}
    for a,b in conflicts:
        blocked[a].add(b)
        blocked[b].add(a)
    best = []

    def expand(chosen, available):
        if len(chosen) > len(best):
            best[:] = chosen
        if len(chosen) + len(available) <= len(best):
            return
        # Each group consists of mutually conflicting versions. At most one can be
        # added per group. Build suffix bounds so the search keeps its input order.
        groups, bounds = [], []
        for key in reversed(available):
            for group in groups:
                if group <= blocked[key]:
                    group.add(key)
                    break
            else:
                groups.append({key})
            bounds.append(len(groups))
        for i,key in enumerate(available):
            if len(chosen) + bounds.pop() <= len(best):
                break
            expand(chosen+[key],[k for k in available[i+1:] if k not in blocked[key]])

    expand([],names)
    return best


def pending_coexistence(jobs, folders, *, reference=None, output=None):
    """Bound simultaneous additions from pending checks. Unmeasured pairs remain possible."""
    from brain_consultant import pyramids
    from importlib import import_module
    from itertools import combinations
    rules = import_module('brain-factor-library')
    unique = {}
    waiting = 0
    for job in jobs:
        info = job.get('admission') or {}
        if info.get('status') in ('pending','deferred') and info.get('coexistenceChecked'):
            detail = actual(job)
            if detail:
                waiting += 1
                unique.setdefault(detail['id'],(job['id'],detail))
    details = dict(unique.values())
    curves = {k:observed_curve(d,folders) for k,d in details.items()}
    names = sorted(details,key=lambda k:details[k]['is'].get('sharpe') or 0)
    conflicts = {'full':set(),'recent':set()}
    unknown = {'full':set(),'recent':set()}
    required_order = set()
    # Pairwise deletion preserves each pair's own dates, including when a third curve starts late.
    found = {k:v for k,v in curves.items() if v is not None}
    panel = pd.concat(found,axis=1,sort=True) if found else pd.DataFrame()
    full = panel.corr(min_periods=500)
    groups = {}
    for k in found:
        end = details[k]['settings'].get('endDate')
        if end:
            groups.setdefault(end,[]).append(k)
    recent = {}
    for date,members in groups.items():
        if len(members) < 2 or len(panel) < 500:
            continue
        end = pd.Timestamp(date)
        data = panel.loc[end-pd.DateOffset(years=4)+pd.Timedelta(days=1):end,members]
        recent[date] = data.corr(min_periods=500)
    for a,b in combinations(names,2):
        x,y = details[a],details[b]
        end = x['settings'].get('endDate')
        short = recent.get(end) if end == y['settings'].get('endDate') else None
        same = rules.comparable_sharpe(x,y)
        for window,matrix in (('full',full),('recent',short)):
            if matrix is None or a not in found or b not in found or pd.isna(matrix.at[a,b]):
                unknown[window].add((a,b))
                continue
            r = min(1., max(-1., float(matrix.at[a,b])))
            # For comparable positive Sharpes only the stronger version can follow a high correlation.
            if not rules.correlation_allowed(r,y['is'].get('sharpe'),x['is'].get('sharpe'),same):
                conflicts[window].add((a,b))
            elif reference and not rules.correlation_allowed(r,x['is'].get('sharpe'),y['is'].get('sharpe'),same):
                required_order.add((a,b))
    conflicts['both'] = conflicts['full'] | conflicts['recent']
    unknown['both'] = (unknown['full'] | unknown['recent']) - conflicts['both']
    report = dict(waiting=waiting,distinct=len(names),pairs=len(names)*(len(names)-1)//2,
                  missingDaily=[k for k,v in curves.items() if v is None])
    for window,blocked in conflicts.items():
        example = simultaneous_bound(names,blocked)
        report[window] = dict(conflicts=len(blocked),unknown=len(unknown[window]),
                              upperBound=len(example),optimisticExample=example)
    # Individual category maxima need not occur in the same compatible selection.
    categories = {}
    for k in names:
        for category in pyramids(details[k]['is'].get('checks', [])):
            categories.setdefault(category,[]).append(k)
    report['simulationPyramids'] = {}
    for category,members in categories.items():
        pairs = set(combinations(members,2))
        values = dict(candidates=len(members))
        for window in ('full','both'):
            selected = simultaneous_bound(members,pairs & conflicts[window])
            values[window] = dict(upperBound=len(selected),optimisticExample=selected,
                                  unknown=len(pairs & unknown[window]))
        report['simulationPyramids'][category] = values
    if reference:
        source = next((job for job in jobs if job['id'] == reference), {})
        pairs = (source.get('admission') or {}).get('pairs') or []
        roster = [p['against'] for p in pairs if p['group'] == 'submitted']
        end = (actual(source) or {}).get('settings', {}).get('endDate')
        if not end or output is None:
            raise ValueError('Need a measured reference version and its output directory')
        if not roster or len(set(roster)) != len(roster) or set(roster).intersection(unique):
            raise ValueError('Need a recorded submitted roster distinct from pending versions')
        pool = inventory_curves({}, set(roster), output, folders)
        blocked = conflicts['both'] | unknown['both']

        def baskets(available):
            for i,key in enumerate(available):
                yield [key]
                remaining = [k for k in available[i+1:] if (key,k) not in blocked]
                for rest in baskets(remaining):
                    yield [key, *rest]

        measurable = [k for k in names if k in found]
        choices = basket_increments([pool[k] for k in roster], found, baskets(measurable), end)
        for row in choices:
            row['requiredOrder'] = [pair for pair in combinations(row['versions'],2) if pair in required_order]
        report['basketChanges'] = dict(reference=reference, endDate=end, baseSize=len(pool),
                                       excludedUnknownPairs=len(unknown['both']), rows=choices)
    return report


def repeated_daily(jobs, curves):
    """Compare all observed dates and bp values. Keep each version's separate admission result."""
    groups = []
    missing, observed = 0, 0
    for job in jobs:
        detail = actual(job)
        if not detail:
            continue
        curve = curves[job['id']]
        if curve is None or curve.empty:
            missing += 1
            continue
        observed += 1
        item = {'version': job['id'], 'alpha': detail['id'], 'family': job['family'],
                'role': job.get('role'), 'test': job.get('test'),
                'status': (job.get('progress', {}).get('body') or {}).get('status'),
                'admission': (job.get('admission') or {}).get('status'),
                'reason': (job.get('admission') or {}).get('reason')}
        for reference, versions in groups:
            if reference.equals(curve):
                versions.append(item)
                break
        else:
            groups.append((curve, [item]))
    return {'observed': observed, 'missing': missing,
            'groups': [{'days': len(curve), 'start': str(curve.index[0].date()),
                        'end': str(curve.index[-1].date()), 'versions': versions}
                       for curve, versions in groups if len(versions) > 1],
            'scope': '仅标记可见交易日及单位资金日盈亏完全相同的版本。检查结果和入库资格逐项保留。'}


def conflict_changes(base, changed, x, y):
    """Decompose movements against each prior conflict on its actual admission window."""
    prior = (base.get('admission') or {}).get('pairs', [])
    current = {p['against']: p for p in (changed.get('admission') or {}).get('pairs', [])}
    reports = []
    for p in prior:
        if p['allowed']:
            continue
        q = current.get(p['against'])
        row = {'against': p['against'], 'baseCorrelation': p['r']}
        reports.append(row)
        if not q:
            row['unavailable'] = '新版没有同一对象的检查记录。'
            continue
        row.update(newCorrelation=q['r'], allowed=q['allowed'])
        if not p['comparable'] or not q['comparable'] or any(
                p[k] != q[k] for k in ('start', 'end', 'days')):
            row['unavailable'] = '两次逐对检查的日期或可比性不同。'
            continue
        a = x.loc[p['start']:p['end']]
        b = y.loc[p['start']:p['end']]
        if len(a) != p['days'] or not a.index.equals(b.index) or not a.std() or not b.std():
            row['unavailable'] = '本地日盈亏无法还原相同的比较期。'
            continue
        r = float(a.corr(b))
        row.update(start=p['start'], end=p['end'], days=len(a), baseNewCorrelation=r,
                   projectedChange=(r - 1) * p['r'], residualChange=q['r'] - r * p['r'],
                   meanChangeBp=float((b - a).mean()))
    return reports


def concentration_days(base, changed, x, y):
    """Measure differences around platform-reported concentration dates on the shared calendar."""
    dates = {}
    for name, detail in [('base', base), ('new', changed)]:
        for check in detail['is'].get('checks', []):
            if check.get('name') == 'CONCENTRATED_WEIGHT' and check.get('result') == 'FAIL' and check.get('date'):
                dates.setdefault(check['date'], []).append(name)
    gap = (y - x).dropna().sort_index()
    observations = []
    for day, versions in sorted(dates.items()):
        ts = pd.Timestamp(day)
        entry = {'date': day, 'failed': versions, 'observed': ts in gap.index}
        if entry['observed']:
            i = gap.index.get_loc(ts)
            before = max(0, i - 20)
            window = gap.iloc[before:i + 21]
            outside = gap.drop(window.index)
            after = gap.iloc[i+1:i+3]
            entry.update(onDateBp=float(gap.loc[ts]), afterDates=[str(t.date()) for t in after.index],
                         afterSumBp=float(after.sum()) if len(after) else None,
                         start=str(window.index[0].date()), end=str(window.index[-1].date()),
                         days=len(window), sumBp=float(window.sum()), outsideDays=len(outside),
                         outsideMeanBp=float(outside.mean()) if len(outside) else None)
        observations.append(entry)
    return observations


def fitness_room(metrics):
    """One-variable break-even levels at the receipt's own Fitness threshold."""
    rule = next((r for r in metrics.get('checks', []) if r['name']=='LOW_FITNESS'), {})
    limit = rule.get('limit')
    sharpe, annual, turn = (metrics.get(k) for k in ('sharpe','returns','turnover'))
    if not (limit and limit>0 and sharpe and sharpe>0 and annual and annual>0
            and turn is not None and turn>=0):
        return None
    base = max(turn,.125)
    cap = annual*(sharpe/limit)**2
    return dict(limit=limit, verdict=rule.get('result'), implied=sharpe*sqrt(annual/base),
                effectiveTurnover=base, atTurnoverFloor=sharpe*sqrt(annual/.125),
                turnoverAtLimit=cap if cap>=.125 else None,
                sharpeAtLimit=limit*sqrt(base/annual), returnsAtLimit=base*(limit/sharpe)**2)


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
            'version': job['id'], 'alpha': detail['id'], 'role': job.get('role'),
            'prediction': job.get('prediction'),
            'test': job.get('test'), 'parent': job.get('parent'), 'basis': job.get('basis'),
            'grade': detail.get('grade'), 'admission': (job.get('admission') or {}).get('status'),
            'regular': detail['regular']['code'],
            'metrics': {item: detail['is'].get(item)
                        for item in ('sharpe', 'fitness', 'returns', 'turnover', 'drawdown', 'bookSize',
                                     'longCount', 'shortCount')},
        }
        room = fitness_room(detail['is'])
        if room:
            result[key]['fitnessRoom'] = room
        limit = next((c for c in detail['is'].get('checks', [])
                      if c.get('name') == 'CONCENTRATED_WEIGHT'), None)
        if limit:
            result[key]['concentration'] = limit
    result['isRegisteredParent'] = changed.get('parent') == base['id']
    settings = [v.get('settings') or {} for v in (a, b)]
    result['settingChanges'] = {k: [r.get(k) for r in settings] for k in sorted(set().union(*settings))
                                if settings[0].get(k) != settings[1].get(k)}
    changes = result['settingChanges']
    same_code = result['base']['regular'] == result['new']['regular']
    setting = next(iter(changes)) if same_code and len(changes) == 1 else None
    if not all(settings) or (changes and setting not in ('neutralization', 'decay', 'truncation')):
        result['comparison'] = '设置缺失或不同，无法单独比较公式改动。'
        return result
    if setting:
        result['singleSetting'] = setting
    if all('fitnessRoom' in result[key] for key in ('base','new')):
        old, new = (result[key]['fitnessRoom'] for key in ('base','new'))
        result['fitnessRatio'] = dict(
            sharpe=b['is']['sharpe']/a['is']['sharpe'],
            returns=sqrt(b['is']['returns']/a['is']['returns']),
            turnover=sqrt(old['effectiveTurnover']/new['effectiveTurnover']),
            combined=new['implied']/old['implied'])
    windows = window_changes(a, b)
    if windows:
        result['windowChanges'] = windows
    curves = []
    for label, detail in [('base', a), ('new', b)]:
        name = detail['id']
        curve = observed_curve(detail, folders)
        if curve is None:
            result.setdefault('missingDailyPnl', []).append(name)
            continue
        book = detail['is']['bookSize']
        if detail['is'].get('pnl') is not None:
            result[label]['reportedPnlMinusDailySum'] = round(detail['is']['pnl'] - curve.sum()*book/10000, 3)
        curves.append(curve)
    if len(curves) == 2:
        result['daily'] = paired(*curves)
        events = concentration_days(a, b, *curves)
        if events:
            result['daily']['concentrationDays'] = events
        conflicts = conflict_changes(base, changed, *curves)
        if conflicts:
            result['priorConflicts'] = conflicts
        result['comparison'] = (f'平台回执中公式相同，仅改变 {setting}。差额衡量该设置对组合的影响。'
                                if setting else '同设置的整条策略差。核对原式、覆盖与同时改动的条件，再判断能否归给某一项。')
        change = result['daily'].get('sharpeChange252')
        if (change and change['total'] > 0 and change['mean'] <= 0
                and result['daily']['new']['dailySdBp'] < result['daily']['base']['dailySdBp']):
            result['comparison'] += '共同日期的夏普上升，日均收益没有上升。波动下降足以解释这次夏普改善。'
        risk = result['daily'].get('priorRiskComparison')
        if risk:
            result['comparison'] += (
                f"可用往年波动比的 {risk['days']} 日里，日均差 {risk['rawMeanBp']:+.2f} 基点。"
                f"按该比率调整基版，基版日均变动 {risk['rescalingBp']:+.2f} 基点，"
                f"新版与调整后基版相差 {risk['meanBp']:+.2f} 基点。")
    else:
        result['comparison'] = '缺少日盈亏，仅列平台回执。'
    if windows:
        changes = '、'.join(f"{w['operator']} 从 {w['baseDays']} 到 {w['newDays']} 日" for w in windows)
        result['comparison'] += f'回执只改动时间窗口，{changes}。'
        ops = {w['operator'] for w in windows}
        if 'ts_count_nans' in ops:
            result['comparison'] += ('缺失值统计和其他窗口同时变化。用只改缺失值窗口的对照分开检验。'
                                     if len(ops) > 1 else '仅缺失值统计窗口变化。核对有效样本与持仓范围。')
    return result


def concurrent_conflicts(jobs):
    """Identify a sole blocker tested concurrently against the same earlier roster."""
    admitted = {actual(j)['id']: j for j in jobs
                if actual(j) and (j.get('admission') or {}).get('status') == 'admitted'}
    rows = []
    for j in jobs:
        check = j.get('admission') or {}
        if not actual(j) or check.get('status') != 'rejected':
            continue
        pairs = check.get('pairs', [])
        failed = [p for p in pairs if not p['allowed']]
        if len(failed) != 1:
            continue
        blocked = failed[0]
        peer = admitted.get(blocked['against'])
        if not peer or any(not j.get(k) or peer.get(k) != j[k] for k in ('family', 'prediction')):
            continue
        if not all(row.get('registeredAt') and row.get('completedAt') for row in (j, peer)):
            continue
        if max(pd.Timestamp(row['registeredAt']) for row in (j, peer)) >= min(
                pd.Timestamp(row['completedAt']) for row in (j, peer)):
            continue
        prior = {p['against'] for p in peer['admission'].get('pairs', [])}
        if prior != {p['against'] for p in pairs if p['allowed']}:
            continue
        old, new = actual(peer)['is'], actual(j)['is']
        lag = pd.Timestamp(j['completedAt']) - pd.Timestamp(peer['completedAt'])
        rows.append({'admitted': peer['id'], 'blocked': j['id'], 'priorRosterCount': len(prior),
                     'completionGapSeconds': lag.total_seconds(),
                     'correlation': blocked['r'], 'admittedSharpe': old['sharpe'],
                     'blockedSharpe': new['sharpe'], 'admittedReturns': old['returns'],
                     'blockedReturns': new['returns']})
    return rows


def swap_effect(incumbent, alternate, jobs, curves):
    """Change one reserve name, leaving all other recorded references fixed."""
    from importlib import import_module
    rules = import_module('brain-factor-library')
    before, after = actual(incumbent), actual(alternate)
    summary = {'compared': 0, 'unavailable': [], 'wouldBlock': [], 'wouldClear': []}
    for job in jobs:
        candidate = actual(job)
        if not candidate or candidate['id'] == after['id']:
            continue
        check = job.get('admission') or {}
        pairs = check.get('pairs', [])
        old = next((p for p in pairs if p['against'] == before['id'] and p.get('group') == 'reserve'), None)
        if not old or any(not p['allowed'] for p in pairs if p is not old):
            continue
        x, y = curves[alternate['id']], curves[job['id']]
        if x is None or y is None:
            summary['unavailable'].append(job['id'])
            continue
        x, y = x.align(y, join='inner')
        if len(x) < 500 or min(x.std(), y.std()) == 0:
            summary['unavailable'].append(job['id'])
            continue
        correlation = float(x.corr(y))
        same = rules.comparable_sharpe(candidate, after)
        a, b = candidate['is']['sharpe'], after['is']['sharpe']
        allowed = (rules.correlation_allowed(correlation, a, b, same)
                   or rules.correlation_allowed(correlation, b, a, same))
        summary['compared'] += 1
        if old['allowed'] != allowed:
            summary['wouldClear' if allowed else 'wouldBlock'].append({
                'version': job['id'], 'admission': check['status'], 'days': len(x),
                'oldR': old['r'], 'newR': correlation, 'sharpe': a, 'comparable': same})
    return summary


def admission_basis(jobs):
    """Identify which side of each recorded comparison allowed two correlated Alphas."""
    from importlib import import_module
    allowed = import_module('brain-factor-library').correlation_allowed
    counts = dict(belowLimit=0, higherCandidate=0, higherReserve=0, both=0, incomplete=0)
    rows = []
    for job in jobs:
        entry = job.get('admission') or {}
        if entry.get('status') != 'admitted':
            continue
        pairs = entry.get('pairs') or []
        found = []
        complete = bool(pairs)
        sides = set()
        for p in pairs:
            r = p.get('r')
            if r is None or not p.get('allowed'):
                complete = False
                continue
            if r < .70:
                continue
            a, b, same = p.get('candidateSharpe'), p.get('counterpartSharpe'), p.get('comparable')
            if allowed(r, a, b, same):
                side = 'higherCandidate'
                high, low = a, b
            elif p.get('group') == 'reserve' and allowed(r, b, a, same):
                side = 'higherReserve'
                high, low = b, a
            else:
                complete = False
                continue
            sides.add(side)
            found.append({'against': p['against'], 'group': p.get('group'), 'r': r,
                          'candidateSharpe': a, 'counterpartSharpe': b, 'basis': side,
                          'margin': round(high - 1.10 * low, 8),
                          'oneStepSensitive': not allowed(r, high, round(low + .01, 2), same)})
        if not complete:
            reason = 'incomplete'
        elif not sides:
            reason = 'belowLimit'
        else:
            reason = 'both' if len(sides) > 1 else next(iter(sides))
        counts[reason] += 1
        rows.append({'version': job['id'], 'alpha': job.get('alpha'), 'pairs': len(pairs),
                     'basis': reason, 'exceptions': found})
    return {'counts': counts, 'versions': rows}


def origins(state, folders=(), field_prefixes=None):
    """Trace registered parents of admissions. Only follow explicit links between runs."""
    sources = {}

    def index(path):
        if path not in sources:
            rows = json.loads(path.read_text(encoding='utf-8-sig')) if path.is_file() else []
            sources[path] = ({row['id']: row for row in rows},
                             {row['alpha']: row for row in rows if row.get('alpha') and actual(row)})
        return sources[path]

    if not state.is_file():
        raise FileNotFoundError(state)
    groups, unresolved, admitted = {}, [], set()
    for row in index(state)[0].values():
        admission = row.get('admission') or {}
        if admission.get('status') != 'admitted':
            continue
        name = admission.get('alpha') or row['alpha']
        if name in admitted:
            continue
        admitted.add(name)
        links, job, path = [], row, state
        while True:
            step = {'state': str(path), 'version': job['id']}
            if step in links:
                raise ValueError(f"Cyclic parent reference at {job['id']}")
            links.append(step)
            member = {'version': row['id'], 'alpha': name, 'parents': links[1:]}
            parent = job.get('parent') or job.get('externalParentAlpha')
            if not parent:
                root = groups.setdefault((path, job['id']), {
                    **step, 'role': job.get('role'), 'test': job.get('test'),
                    'prediction': job.get('prediction'), 'startingAlpha': job.get('startingAlpha'),
                    'members': []})
                root['members'].append(member)
                break
            if job.get('enhancementTodoSource'):
                path = Path(job['enhancementTodoSource'])
            by_id, by_alpha = index(path)
            previous = by_id.get(parent) or by_alpha.get(parent)
            if previous is None:
                key = 'externalAlpha' if parent in (job.get('startingAlpha'), job.get('externalParentAlpha')) else 'missingParent'
                unresolved.append({**member, key: parent, 'source': str(path)})
                break
            job = previous
    jobs = index(state)[0].values()
    selected = [j for j in jobs if (j.get('admission') or {}).get('status') == 'admitted']
    report = {'admitted': len(admitted), 'roots': list(groups.values()), 'outside': unresolved,
              'admissionBasis': admission_basis(selected),
              'admittedHypotheses': hypothesis_groups(jobs, selected),
              'concurrentConflicts': concurrent_conflicts(jobs)}
    if field_prefixes:
        report['fieldUsage'] = field_usage(jobs, field_prefixes)
    if folders:
        curves = {j['id']: observed_curve(actual(j), folders) for j in jobs if actual(j)}
        report['sameDailyPnl'] = repeated_daily(jobs, curves)
        by_id = index(state)[0]
        for row in report['concurrentConflicts']:
            row['swap'] = swap_effect(by_id[row['admitted']], by_id[row['blocked']], jobs, curves)
    return report


def prior_replica(target, controls):
    """Estimate slopes on earlier years only. The replica receives no fitted intercept."""
    years, predicted = {}, []
    for year, now in controls.groupby(controls.index.year):
        past = controls.loc[controls.index.year < year]
        if len(past) <= len(controls.columns):
            continue
        y = target.loc[past.index]
        beta, _, rank, _ = np.linalg.lstsq(past - past.mean(), y - y.mean(), rcond=None)
        if rank < len(controls.columns):
            continue
        for i, name in enumerate(past.columns):
            if past[name].equals(y):
                beta[:] = 0.
                beta[i] = 1.
                break
        replica = now @ beta
        predicted.append(replica)
        outcome = target.loc[now.index]
        years[str(year)] = {'trainDays': len(past), 'days': len(now),
                            'slopes': dict(zip(controls.columns, beta.tolist())),
                            'targetMeanBp': float(outcome.mean()), 'fittedMeanBp': float(replica.mean()),
                            'remaining': mean_spread(outcome - replica)}
    return years, pd.concat(predicted) if predicted else pd.Series(dtype=float)


def prior_exposure(target, controls):
    years, proxy = prior_replica(target, controls)
    if proxy.empty:
        return {'years': {}, 'reason': '没有更早年份的数据可识别各对照的独立载荷。'}
    outcome = target.loc[proxy.index]
    diff = outcome - proxy
    report = {'years': years, 'days': len(outcome), 'targetMeanBp': float(outcome.mean()),
              'fittedMeanBp': float(proxy.mean()), 'remaining': mean_spread(diff),
              'remaining60': mean_spread(diff, 60)}
    if len(diff) > 1 and outcome.var() > 0:
        report['varianceReduction'] = float(1 - diff.var() / outcome.var())
    return report


def decompose_change(product, base, controls):
    """Keep the base projection fixed when measuring the added explanatory power of controls."""
    reduced, old = prior_replica(product, base.to_frame())
    models, joint = prior_replica(product, pd.concat([base, controls], axis=1))
    if joint.empty:
        return {'years': {}, 'reason': '没有可用的往年数据，或原版与对照的历史盈亏线性相关。'}

    # Both approximations use slopes known before the year under evaluation.
    now, original = product.loc[joint.index], base.loc[joint.index]
    proxy = old.loc[joint.index]
    terms = pd.DataFrame({'totalChange': now - original,
                          'baseResizing': proxy - original,
                          'addedControls': joint - proxy,
                          'remaining': now - joint})

    def describe(rows):
        simple_error = rows.addedControls + rows.remaining
        result = {k: mean_spread(v, 60) for k, v in rows.items()}
        result['days'] = len(rows)
        if len(rows) > 1:
            variance = now.loc[rows.index].var()
            if variance > 0.:
                basic = 1. - simple_error.var() / variance
                full = 1. - rows.remaining.var() / variance
                result.update(baseVarianceReduction=float(basic), jointVarianceReduction=float(full),
                              extraVarianceReduction=float(full - basic))
        return result

    report = describe(terms)
    report.update(base=base.name, controls=controls.columns.to_list(), years={})
    for year, rows in terms.groupby(terms.index.year):
        k = str(year)
        report['years'][k] = {**describe(rows), 'trainDays': models[k]['trainDays'],
                              'baseSlope': reduced[k]['slopes'][base.name],
                              'jointSlopes': models[k]['slopes']}
    return report


def opposing_weights(first, second, controls):
    """Split two equal-notional books into their average and half-difference."""
    avg = (first + second) / 2
    tilt = (first - second) / 2
    out = {'first': first.name, 'second': second.name, 'days': len(tilt),
           'halfDifference': {**mean_spread(tilt, 60), 'dailySdBp': float(tilt.std())},
           'priorHalfDifference': prior_exposure(tilt, controls)}
    if first.std() > 0 and second.std() > 0:
        out['correlation'] = float(first.corr(second))
    if avg.var() + tilt.var() > 0:
        out['varianceShareOfAverage'] = float(avg.var() / (avg.var() + tilt.var()))
    _, x = prior_replica(first, controls)
    _, y = prior_replica(second, controls)
    if len(x) > 1:
        a, b = first.loc[x.index] - x, second.loc[y.index] - y
        out['remainingDays'] = len(a)
        out['firstRemaining'] = mean_spread(a, 60)
        out['secondRemaining'] = mean_spread(b, 60)
        if min(a.std(), b.std()) > 0:
            out['remainingCorrelation'] = float(a.corr(b))
    return out


def compare_basket(jobs, targets, controls, folders, subtract=None):
    """Compare a target basket or its change from one base with independent controls."""
    if not targets or not controls:
        raise ValueError('Specify both targets and controls')
    index = {j['id']: j for j in jobs}
    ids, curves, settings, missing = {}, {}, {}, []
    for name in [*targets, *controls] + ([subtract] if subtract else []):
        detail = actual(index.get(name, {}))
        if not detail:
            raise ValueError(f'{name}: expected a completed simulation')
        alpha = detail['id']
        if alpha in ids.values():
            raise ValueError(f'{name}: repeated Alpha {alpha}')
        ids[name] = alpha
        settings[name] = detail['settings']
        daily = observed_curve(detail, folders)
        if daily is None:
            missing.append(alpha)
            continue
        curves[name] = daily
    if missing:
        raise ValueError('Missing daily PnL: ' + ', '.join(missing))
    common = pd.concat(curves, axis=1, join='inner').sort_index()
    if len(common) < 2:
        raise ValueError('Need at least two common days for all versions')
    product = common[targets].mean(axis=1)
    refs = common[controls]
    differences = {}
    for key in sorted(set().union(*settings.values())):
        values = {name: params.get(key) for name, params in settings.items()}
        if any(v != values[targets[0]] for v in values.values()):
            differences[key] = values
    report = {
        'targets': targets, 'controls': controls, 'alphas': ids, 'settingDifferences': differences,
        'excludedDaysByVersion': {name: len(curve) - len(common) for name, curve in curves.items()},
        'scope': '按共同日期比较组合。以往年份估计的载荷只用于分解收益和波动，剩余项仍可能来自筛选、非线性和持仓差异。',
    }
    if subtract:
        report['subtract'] = subtract
        report['targetChange'] = paired(common[subtract], product)
        report['changeAttribution'] = decompose_change(product, common[subtract], refs)
        product = product - common[subtract]
        report['contrastToControls'] = paired(refs.mean(axis=1), product)
        report['scope'] += '先从等权目标中减去指定原版，再用对照解释逐日差额。差额未重新归一化，不代表单独投资的收益。'
    else:
        report['equalBook'] = paired(refs.mean(axis=1), product)
        if len(targets) == 2:
            report['twoBooks'] = opposing_weights(common[targets[0]], common[targets[1]], refs)
            if len(controls) == 1:
                report['twoBooks']['rebuildControl'] = prior_book(refs.iloc[:, 0], common[targets])
    report['priorExposure'] = prior_exposure(product, refs)
    return report


def book_weights(y, x):
    """Fit fluctuations with a fully allocated nonnegative mixture of existing books."""
    if len(x.columns) == 2:
        # The two weights sum to one. Fit the spread against the second book.
        diff = x.iloc[:, 0] - x.iloc[:, 1]
        change = y - x.iloc[:, 1]
        variance = diff.var()
        share = np.clip(change.cov(diff) / variance, 0., 1.) if variance > 0 else .5
        return pd.Series([share, 1. - share], index=x.columns)
    from scipy.optimize import minimize

    a = (x - x.mean()).to_numpy()
    b = (y - y.mean()).to_numpy()
    scale = b @ b
    h = (a.T @ a) / scale
    g = (a.T @ b) / scale
    start = np.zeros(len(g))
    start[np.argmin(h.diagonal() - 2 * g)] = 1.
    result = minimize(lambda w: w @ (h @ w - 2 * g), start,
                      jac=lambda w: 2 * (h @ w - g), method='SLSQP',
                      bounds=[(0., 1.)] * len(g),
                      constraints=[{'type': 'eq', 'fun': lambda w: w.sum() - 1.,
                                    'jac': lambda w: np.ones(len(w))}],
                      options={'maxiter': 300, 'ftol': 1.e-10})
    if not result.success:
        raise ValueError(f'Book allocation: {result.message}')
    return pd.Series(result.x, index=x.columns)


def prior_book(target, controls):
    """Rebalance each year using only earlier observations. Preserve the realized mean gap."""
    years, pieces = {}, []
    for year, now in controls.groupby(controls.index.year):
        past = controls.loc[controls.index.year < year]
        y = target.loc[past.index]
        if len(y) < 2 or y.std() == 0:
            continue
        weights = book_weights(y, past)
        replica = now @ weights
        pieces.append(replica)
        delta = target.loc[now.index] - replica
        years[str(year)] = {'trainDays': len(y), 'days': len(now),
                            'weights': weights[weights > 1.e-8].sort_values(ascending=False).to_dict(),
                            'remaining': mean_spread(delta, 60)}
    if not pieces:
        return {'years': {}, 'reason': '没有更早年份的可用波动记录。'}
    proxy = pd.concat(pieces)
    outcome = target.loc[proxy.index]
    delta = outcome - proxy
    report = {'years': years, 'days': len(proxy), 'targetMeanBp': float(outcome.mean()),
              'fittedMeanBp': float(proxy.mean()), 'remaining': mean_spread(delta, 60)}
    if len(delta) > 1:
        report.update(targetSdBp=float(outcome.std()), fittedSdBp=float(proxy.std()),
                      remainingSdBp=float(delta.std()))
        if outcome.var() > 0:
            report['varianceReduction'] = float(1 - delta.var() / outcome.var())
            if proxy.var() > 0:
                report['correlation'] = float(proxy.corr(outcome))
    return report


def includes_fields(code, prefixes):
    from brain_formula_preflight import tokens
    parts = tokens(code)
    assigned = {t[0] for i, t in enumerate(parts[:-1]) if parts[i+1][0] == '='}
    names = {t[0] for i, t in enumerate(parts) if t.lastgroup == 'name'
             and t[0] not in assigned and (i+1 == len(parts) or parts[i+1][0] != '(')}
    return all(any(n.startswith(prefix) for n in names) for prefix in prefixes)


def field_usage(jobs, prefixes):
    """Count actual tests at each stage. A declined request never used a simulation slot."""
    from brain_consultant import decision, scope
    from brain_idea_observation import checks_from
    groups = {}
    for job in jobs:
        detail = actual(job) or {}
        code = ((detail.get('regular') or {}).get('code') or
                (job.get('request') or {}).get('regular') or job.get('formula'))
        if not code:
            raise ValueError(f"{job['id']}: missing formula for field usage")
        source = job.get('openingSource') or 'unclassified'
        key = 'withAll' if includes_fields(code, prefixes) else 'remaining'
        row = groups.setdefault((source, key), {
            'source': source, 'fields': key, 'registered': 0, 'duplicates': 0,
            'requestRejected': 0, 'accepted': 0, 'failed': 0, 'completed': 0,
            'excellentOrSpectacular': 0, 'admissionRejected': 0, 'admitted': 0})
        status = (job.get('admission') or {}).get('status')
        row['registered'] += 1
        row['duplicates'] += job['state'] == 'duplicate'
        row['requestRejected'] += job['state'] == 'rejected'
        dispatch = job.get('dispatch')
        row['accepted'] += (dispatch.get('status') == 201 if dispatch else bool(job.get('simulation')))
        row['failed'] += job['state'] == 'failed'
        row['completed'] += job['state'] == 'complete'
        if detail.get('type') == 'REGULAR' and scope(detail.get('settings', {})):
            observed = row.setdefault('consultant', dict(new=0, archived=0, simulationPassed=0,
                                                        completeCheckPassed=0, pending=0, deferred=0))
            observed['new' if job['state'] == 'complete' else 'archived'] += 1
            checks = (detail.get('is') or {}).get('checks', [])
            observed['simulationPassed'] += decision(checks, simulation=True) == 'passed'
            receipt = (job.get('admission') or {}).get('fullCheck') or {}
            observed['completeCheckPassed'] += (receipt.get('status') == 200
                                                and decision(checks_from(receipt)) == 'passed')
            if status in ('pending', 'deferred'):
                observed[status] += 1
        else:
            row['excellentOrSpectacular'] += detail.get('grade') in ('EXCELLENT', 'SPECTACULAR')
        row['admissionRejected'] += status == 'rejected'
        row['admitted'] += status == 'admitted'
    return {'prefixes': prefixes, 'groups': list(groups.values())}


def split_by_fields(details, roster, prefixes):
    """Split the reference list by direct field use in the measured expressions."""
    groups = {'withAll': [], 'remaining': []}
    for alpha in roster:
        code = (details[alpha].get('regular') or {}).get('code')
        if not code:
            raise ValueError(f'{alpha}: missing measured formula for the field comparison')
        groups['withAll' if includes_fields(code, prefixes) else 'remaining'].append(alpha)
    if not all(groups.values()):
        raise ValueError('Field prefixes must leave at least one reference in each group')
    return groups


def inventory_curves(details, roster, output, folders):
    targets = set(details)
    bank = output / 'alpha-submit-ready-40-20261121'
    submitted = json.loads((bank / 'submitted-current.json').read_text(encoding='utf-8-sig'))
    reserve = json.loads((bank / 'representatives.json').read_text(encoding='utf-8-sig'))
    for d in [*submitted['body']['results'], *(r['detail'] for r in reserve)]:
        if d['id'] in roster:
            details[d['id']] = d
    paths = {p.stem: p for p in output.glob('*/daily-pnl/*.json')}
    paths.update({p.name.removesuffix('-daily-pnl.json'): p for p in output.glob('*/*-daily-pnl.json')})
    for folder in [bank / 'daily-pnl', *reversed(folders)]:
        paths.update({p.stem: p for p in folder.glob('*.json')})
    missing = sorted((targets | set(roster)) - (details.keys() & paths.keys()))
    if missing:
        raise ValueError('Missing reference details or daily PnL: ' + ', '.join(missing))
    curves = {}
    for alpha, detail in details.items():
        amounts = daily_bp(paths[alpha], alpha, detail['is']['bookSize'])
        s = detail['settings']
        curves[alpha] = amounts.loc[s.get('startDate'):s.get('endDate')]
    return curves


def compare_inventory(jobs, targets, reference, output, folders, field_prefixes=None):
    """Freeze the roster recorded in an actual admission, not today's inventory."""
    index = {j['id']: j for j in jobs}
    source = index.get(reference, {})
    pairs = (source.get('admission') or {}).get('pairs')
    if not pairs or not targets:
        raise ValueError('Provide targets and a version with recorded admission pairs')
    roster = {p['against']: p['group'] for p in pairs}
    ids = {}
    details = {}
    for name in targets:
        detail = actual(index.get(name, {}))
        if not detail:
            raise ValueError(f'{name}: expected a completed simulation')
        alpha = detail['id']
        if alpha in roster or alpha in details:
            raise ValueError(f'{name}: target already counted in comparison: {alpha}')
        ids[name] = alpha
        details[alpha] = detail
    curves = inventory_curves(details, roster, output, folders)
    common = pd.concat(curves, axis=1, join='inner').sort_index()
    if len(common) < 2:
        raise ValueError('Need at least two common days across the inventory')
    y = common[list(ids.values())].mean(axis=1)
    x = common[list(roster)]
    report = {'targets': ids, 'referenceOf': reference, 'roster': roster,
              'excludedDaysByAlpha': {k: len(v) - len(common) for k, v in curves.items()},
              'equalBook': paired(x.mean(axis=1), y), 'priorBook': prior_book(y, x),
              'scope': '按指定准入记录冻结名单。非负权重合计为一，逐年只拟合往年波动。'
                       '比较以既有策略和名义账本为单位，仍受历史选版、底层仓位抵消和成本影响。'}
    if field_prefixes:
        groups = split_by_fields(details, roster, field_prefixes)
        split = {'prefixes': field_prefixes}
        for label, members in groups.items():
            split[label] = {'members': members, 'priorBook': prior_book(y, x[members])}
        report['fieldComparison'] = split
    return report


def centered_pairs(series, panel):
    """Center separately on the dates observed for both the candidate and each reference."""
    y = panel.to_numpy(dtype=float)
    x = series.reindex(panel.index).to_numpy(dtype=float)[:, None]
    valid = np.isfinite(y) & np.isfinite(x)
    counts = valid.sum(axis=0).clip(min=1)

    def centered(values):
        means = np.where(valid,values,0.).sum(axis=0) / counts
        return np.where(valid,values-means,0.)

    return centered(x), centered(y), valid


def reference_correlations(series, panel):
    """Pearson correlations on the recorded pair-specific windows."""
    x,y,_ = centered_pairs(series,panel)
    scale = np.sqrt((x*x).sum(axis=0) * (y*y).sum(axis=0))
    with np.errstate(divide='ignore',invalid='ignore'):
        values = (x*y).sum(axis=0) / scale
    return pd.Series(values.clip(-1,1), index=panel.columns)


def removal_correlations(series, panel, periods):
    """Recenter the retained sample using sums for each omitted period."""
    x,y,valid = centered_pairs(series,panel)

    def totals(a):
        if periods is None:
            return a
        return np.add.reduceat(a, periods, axis=0)

    n = valid.sum(axis=0) - totals(valid.astype(int))
    # Each full series is centered, so the retained and deleted sums have opposite signs.
    def product(a, b):
        ab = a * b
        return ab.sum(axis=0) - totals(ab) - totals(a) * totals(b) / n

    with np.errstate(divide='ignore', invalid='ignore'):
        xx, yy = product(x, x), product(y, y)
        rho = product(x, y) / np.sqrt(xx * yy)
    return np.where((n >= 500) & (xx > 0) & (yy > 0), rho, np.nan)


def admission_sensitivity(job, curves):
    """Hold the original reference list and reported Sharpe exceptions fixed."""
    from importlib import import_module
    rules = import_module('brain-factor-library')
    pairs = job['admission']['pairs']
    alpha = actual(job)['id']
    pnl = curves[alpha]
    by_id = {p['against']: p for p in pairs}
    references = {k: curves[k].loc[p['start']:p['end']] for k, p in by_id.items()}
    panel = pd.concat(references, axis=1, sort=False).reindex(pnl.index)
    measured = reference_correlations(pnl,panel)
    eligible = []
    for k, p in by_id.items():
        if (panel[k].count() != p['days'] or not np.isclose(measured[k], p['r'], rtol=0, atol=1e-8)):
            raise ValueError(f'{alpha} vs {k}: cannot reproduce the recorded daily comparison')
        a, b, same = p['candidateSharpe'], p['counterpartSharpe'], p['comparable']
        if rules.correlation_allowed(1., a, b, same):
            continue
        if p['group'] == 'reserve' and rules.correlation_allowed(1., b, a, same):
            continue
        eligible.append(k)
    blocked = [k for k in eligible if measured[k]>=.70]
    result = {'version': job['id'], 'alpha': alpha, 'pairs': len(pairs),
              'admission': job['admission']['status'], 'blockedBy': blocked,
              'exempt': len(pairs) - len(eligible),
              'aboveLimitByException': int((measured >= .70).sum()) - len(blocked)}
    if not eligible:
        return result
    panel = panel[eligible]
    nearest = measured[eligible].idxmax()
    result['nearest'] = {'against': nearest, 'r': float(measured[nearest])}
    quarters = pnl.index.to_period('Q')
    starts = np.flatnonzero(~quarters.duplicated())
    for key, dates, groups in [('omitDay', pnl.index.date, None), ('omitQuarter', quarters[starts], starts)]:
        r = removal_correlations(pnl, panel, groups)
        conflicts = r >= .70
        unknown = ~np.isfinite(r).all(axis=1)
        if blocked:
            # A ten-year candidate can have a four-year submitted comparison.
            # Dates outside every binding window cannot remove the original conflict.
            support = panel[blocked].notna().any(axis=1).to_numpy()
            if groups is not None:
                support = np.logical_or.reduceat(support, groups)
            clear = support & ~unknown & ~conflicts.any(axis=1)
            result[key] = {'periods': int(support.sum()),
                           'stillBlocked': int((support & ~unknown & conflicts.any(axis=1)).sum()),
                           'cleared': [dict(period=str(dates[i]),against=eligible[r[i].argmax()],
                                            r=float(r[i].max())) for i in np.flatnonzero(clear)],
                           'insufficient': [str(dates[i]) for i in np.flatnonzero(support & unknown)]}
            continue
        changes = []
        for i in np.flatnonzero(conflicts.any(axis=1)):
            j = np.nanargmax(r[i])
            peer = eligible[j]
            changes.append({'period': str(dates[i]), 'conflicts': int(conflicts[i].sum()),
                            'against': peer, 'r': float(r[i, j]), 'original': float(measured[peer])})
        result[key] = {'periods': len(dates), 'blocked': changes,
                       'insufficient': [str(dates[i]) for i in np.flatnonzero(unknown)]}
    return result


def comparison_targets(jobs, names):
    """Default to admissions. A named rejection must carry its own comparison evidence."""
    index = {j['id']: j for j in jobs if (j.get('admission') or {}).get('status') in ('admitted','rejected')
             and actual(j)}
    selected = []
    for name in names or [k for k,j in index.items() if j['admission']['status']=='admitted']:
        if name not in index or not index[name]['admission'].get('pairs'):
            raise ValueError(f'{name}: expected an admission or rejection with recorded comparisons')
        selected.append(index[name])
    return selected


def admission_stress(jobs, names, output, folders):
    selected = comparison_targets(jobs,names)
    if not selected:
        return []
    roster = {p['against'] for j in selected for p in j['admission']['pairs']}
    details = {actual(j)['id']: actual(j) for j in selected}
    curves = inventory_curves(details, roster, output, folders)
    return [admission_sensitivity(j, curves) for j in selected]


def addition_risk(pool, candidate, size):
    """Sharpe needed to keep the old portfolio Sharpe at this candidate's actual weight."""
    prior, extra = pool.std(), candidate.std()
    total = (size * pool + candidate).std()
    if min(prior, extra, total) <= 0:
        return None
    baseline = pool.mean() / prior * sqrt(252)
    # With the new variance fixed, solve for the candidate mean that offsets its risk.
    required = baseline * (total - size * prior) / extra
    return dict(poolSharpe=float(baseline), candidateSharpe=float(candidate.mean() / extra * sqrt(252)),
                correlationWithPool=float(candidate.corr(pool)), breakEvenSharpe=float(required),
                candidateRiskOverTotal=float(extra / total))


def _same_risk_increment(old, additions, ids, names, valid, prior_correlations):
    """Compare one unit of the basket to each member on the basket's dates."""
    # Each member already has unit volatility in its own pre-year history.
    variances = [corr[np.ix_(ids, ids)].sum() for _, corr in prior_correlations]
    lengths = [length for length, _ in prior_correlations]
    variance = np.repeat(variances, lengths)[valid]
    if not np.isfinite(variance).all() or variance.min() <= np.finfo(float).eps * len(ids)**2:
        return None
    members = additions[:, ids][valid]
    mix = members.sum(axis=1) / np.sqrt(variance)
    options = old[:, None] + np.column_stack((mix, members))
    risk = options.std(axis=0, ddof=1)
    if not (risk > 0).all():
        return None
    changes = (options.mean(axis=0)/risk - old.mean()/old.std(ddof=1)) * sqrt(252)
    best = int(np.argmax(changes[1:]))
    return dict(oneUnit=float(changes[0]), bestSingle=names[best],
                bestSingleDelta=float(changes[1 + best]),
                vsBetterSingle=float(changes[0] - changes[1 + best]))


def basket_increments(submitted, candidates, baskets, end_date):
    """Evaluate joint additions, sharing risk estimates only on identical trading dates."""
    selections = [list(group) for group in baskets]
    if not selections:
        return []
    if not submitted or any(not group or len(set(group)) != len(group) for group in selections):
        raise ValueError('Need submitted references and distinct members in each nonempty basket')
    names = list(dict.fromkeys(k for group in selections for k in group))
    end = pd.Timestamp(end_date)
    base = pd.concat(submitted, axis=1, join='inner').dropna().sort_index().loc[:end]
    extra = pd.concat([candidates[k] for k in names], axis=1).reindex(base.index)
    present = extra.notna().to_numpy()
    columns = {k:i for i,k in enumerate(names)}
    dates = {}
    result = []
    for group in selections:
        ids = [columns[k] for k in group]
        keep = present[:, ids].all(axis=1)
        row = dict(versions=group)
        result.append(row)
        dates.setdefault(keep.tobytes(), (keep, []))[1].append((ids, row))

    def compare(scaled, groups, metric, count, prior_correlations=None):
        original = scaled[:, :len(submitted)].sum(axis=1)
        additions = scaled[:, len(submitted):]
        for ids,row in groups:
            updated = original + additions[:, ids].sum(axis=1)
            valid = np.isfinite(updated) & np.isfinite(original)
            row[count] = int(valid.sum())
            row[metric] = None
            joint = prior_correlations is not None and len(ids) > 1
            if joint:
                row['sameRisk'] = None
            if row[count] < 500:
                continue
            old,new = original[valid],updated[valid]
            a,b = old.std(ddof=1),new.std(ddof=1)
            if min(a,b) > 0:
                combined = new.mean()/b
                row[metric] = float((combined - old.mean()/a) * sqrt(252))
                if joint:
                    # A separately evaluated subset may include dates missing from this basket.
                    marginal = {}
                    for name,i in zip(row['versions'],ids):
                        others = [column for column in ids if column != i]
                        subset = old + additions[:, others].sum(axis=1)[valid]
                        risk = subset.std(ddof=1)
                        marginal[name] = float((combined - subset.mean()/risk) * sqrt(252)) if risk > 0 else None
                    row['priorMarginal'] = marginal
                    row['sameRisk'] = _same_risk_increment(
                        old, additions, ids, row['versions'], valid, prior_correlations)

    def scale(values, history):
        risk = history.std()
        return values.div(risk.where(risk > 0)).to_numpy()

    for keep,groups in dates.values():
        panel = pd.concat([base.loc[keep], extra.loc[keep]], axis=1, ignore_index=True)
        recent = panel.loc[panel.index > end - pd.DateOffset(years=4)]
        compare(scale(panel, panel), groups, 'deltaSharpe', 'days')
        compare(scale(recent, recent), groups, 'recentFourYears', 'recentDays')
        years = panel.index.year
        parts, correlations = [], []
        joint = any(len(ids) > 1 for ids, _ in groups)
        for year in years.unique()[1:]:
            history = panel.loc[years < year]
            part = scale(panel.loc[years == year], history)
            parts.append(part)
            if joint:
                correlations.append((len(part), history.iloc[:, len(submitted):].corr().to_numpy()))
        prior = np.vstack(parts) if parts else np.empty((0, panel.shape[1]))
        compare(prior, groups, 'priorVolatility', 'priorDays', correlations)
    return result


def portfolio_increment(candidate, submitted, end_date):
    """Study sign changes on one fixed roster, re-estimating risk on each retained sample."""
    from brain_consultant import portfolio_panel_change
    if not submitted:
        raise ValueError('Need submitted references')
    panel = pd.concat([*submitted, candidate], axis=1, join='inner').dropna().sort_index()
    end = pd.Timestamp(end_date)
    panel = panel.loc[:end].copy()

    def change(part):
        return portfolio_panel_change(part).get('deltaSharpe')

    delta = change(panel)
    if delta is None:
        raise ValueError('Need 500 common dates and nonzero risk for the portfolio comparison')
    scaled = panel / panel.std()
    before = scaled.iloc[:, :-1].mean(axis=1)
    after = scaled.mean(axis=1)
    mean = (after.mean() - before.mean()) * (.5 / before.std() + .5 / after.std()) * sqrt(252)
    months = pd.period_range(panel.index[0], panel.index[-1], freq='M')
    missing = months.difference(panel.index.to_period('M').unique())
    result = dict(days=len(panel), baseSize=len(submitted), start=panel.index[0].date().isoformat(),
                  end=panel.index[-1].date().isoformat(), deltaSharpe=delta,
                  additionRisk=addition_risk(before, scaled.iloc[:, -1], len(submitted)),
                  missingMonths=[str(month) for month in missing],
                  meanContribution=float(mean), volatilityContribution=float(delta - mean),
                  recentFourYears=change(panel.loc[panel.index > end - pd.DateOffset(years=4)]))
    for label, freq in [('omitYear', 'Y'), ('omitQuarter', 'Q')]:
        periods = panel.index.to_period(freq)
        values = {str(k): change(panel.loc[periods != k]) for k in periods.unique()}
        result[label] = {'deltaSharpe': values,
                         'signChanges': [k for k, v in values.items() if v is not None and (v < 0) != (delta < 0)],
                         'insufficient': [k for k, v in values.items() if v is None]}

    pieces = []
    for year in panel.index.year.unique()[1:]:
        vol = panel.loc[panel.index.year < year].std()
        if (vol > 0).all():
            y = panel.loc[panel.index.year == year] / vol
            pieces.append(pd.DataFrame({'before': y.iloc[:, :-1].mean(axis=1), 'candidate': y.iloc[:, -1]}))
    if pieces:
        prior = pd.concat(pieces)
        if len(prior) >= 500:
            effects = volatility_effects(panel.loc[prior.index], prior)
            if effects:
                result['priorVolatility'] = effects
    return result


def volatility_effects(panel, prior):
    """Switch the submitted pool and the candidate to earlier risk estimates in both orders."""
    size = panel.shape[1] - 1

    def gain(pool, candidate):
        combined = (size * pool + candidate) / (size + 1)
        before, after = pool.std(), combined.std()
        if min(before, after) <= 0:
            return None
        return float((combined.mean() / after - pool.mean() / before) * sqrt(252))

    both = gain(prior['before'], prior['candidate'])
    if both is None:
        return {}
    result = dict(days=len(prior), deltaSharpe=both, sameDates=None,
                  additionRisk=addition_risk(prior['before'], prior['candidate'], size))
    vol = panel.std()
    if not (vol > 0).all():
        return result
    fixed = panel / vol
    pool, candidate = fixed.iloc[:, :-1].mean(axis=1), fixed.iloc[:, -1]
    same = gain(pool, candidate)
    result['sameDates'] = same
    pool_only = gain(prior['before'], candidate)
    candidate_only = gain(pool, prior['candidate'])
    if None not in (same, pool_only, candidate_only):
        result.update(poolOnly=pool_only, candidateOnly=candidate_only,
                      poolEffect=.5 * (pool_only - same + both - candidate_only),
                      candidateEffect=.5 * (candidate_only - same + both - pool_only))
    return result


def personal_pool(jobs, names, output, folders):
    """Reconstruct the recorded submitted roster, excluding unsubmitted reserves."""
    selected = comparison_targets(jobs,names)
    rosters = {}
    for job in selected:
        name = job['id']
        roster = [p['against'] for p in job['admission'].get('pairs', []) if p['group'] == 'submitted']
        if not roster or len(set(roster)) != len(roster) or actual(job)['id'] in roster:
            raise ValueError(f'{name}: incomplete or repeated submitted references')
        rosters[name] = roster
    if not selected:
        return []
    details = {actual(j)['id']: actual(j) for j in selected}
    curves = inventory_curves(details, set().union(*rosters.values()), output, folders)
    report = []
    for job in selected:
        name = job['id']
        detail = actual(job)
        result = portfolio_increment(curves[detail['id']], [curves[k] for k in rosters[name]],
                                     detail['settings']['endDate'])
        saved = job['admission'].get('consultantProfile') or job.get('consultantProfile') or {}
        if saved.get('deltaSharpe') is not None and (
                result['days'] != saved.get('commonDays') or result['baseSize'] != saved.get('baseSize')
                or abs(result['deltaSharpe'] - saved['deltaSharpe']) > 1.e-8):
            raise ValueError(f'{name}: cannot reproduce the recorded portfolio increment')
        report.append(dict(version=name, alpha=detail['id'], admission=job['admission']['status'], **result))
    return report


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Trace admitted versions or compare measured portfolios offline')
    parser.add_argument('--state', type=Path, required=True)
    diagnostics = parser.add_mutually_exclusive_group()
    diagnostics.add_argument('--pending-coexistence',action='store_true',
                             help='Bound pending sets. Add --reference-of to measure sets verified in both windows')
    diagnostics.add_argument('--sensitivity', nargs='*', metavar='VERSION',
                             help='Omit one day or quarter for admissions or named versions with recorded pairs')
    diagnostics.add_argument('--increment', nargs='*', metavar='VERSION',
                             help='Recompute portfolio increments for admissions or named versions with recorded pairs')
    parser.add_argument('--targets', nargs='+', metavar='VERSION')
    parser.add_argument('--subtract', metavar='VERSION', help='Subtract this version before fitting controls')
    reference = parser.add_mutually_exclusive_group()
    reference.add_argument('--controls', nargs='+', metavar='VERSION')
    reference.add_argument('--reference-of', metavar='VERSION', help='Use the admission roster recorded for this version')
    parser.add_argument('--field-prefixes', nargs='+', help='Count field use by source, or split a reference portfolio')
    parser.add_argument('--pnl-dir', type=Path, action='append', default=[])
    args = parser.parse_args()
    if args.pending_coexistence and any((args.targets, args.controls, args.field_prefixes)):
        parser.error('Pending comparisons accept --state, --pnl-dir and --reference-of')
    if (args.sensitivity is not None or args.increment is not None) and any(
            (args.targets, args.controls, args.reference_of, args.field_prefixes)):
        parser.error('Use admission diagnostics with --state and optional --pnl-dir only')
    if args.field_prefixes and (args.targets or args.controls) and not args.reference_of:
        parser.error('With targets, --field-prefixes requires --reference-of')
    if args.subtract and not (args.targets and args.controls):
        parser.error('--subtract requires --targets and --controls')
    try:
        folders = [args.state.parent / 'daily-pnl', *args.pnl_dir]
        if args.pending_coexistence:
            jobs = json.loads(args.state.read_text(encoding='utf-8-sig'))
            report = pending_coexistence(jobs, folders, reference=args.reference_of,
                                         output=args.state.resolve().parents[1])
        elif args.increment is not None:
            jobs = json.loads(args.state.read_text(encoding='utf-8-sig'))
            report = personal_pool(jobs, args.increment, args.state.resolve().parents[1], folders)
        elif args.sensitivity is not None:
            jobs = json.loads(args.state.read_text(encoding='utf-8-sig'))
            report = admission_stress(jobs, args.sensitivity, args.state.resolve().parents[1], folders)
        elif args.reference_of:
            jobs = json.loads(args.state.read_text(encoding='utf-8-sig'))
            report = compare_inventory(jobs, args.targets, args.reference_of, args.state.resolve().parents[1],
                                       folders, args.field_prefixes)
        elif args.targets or args.controls:
            jobs = json.loads(args.state.read_text(encoding='utf-8-sig'))
            report = compare_basket(jobs, args.targets, args.controls, folders, args.subtract)
        else:
            report = origins(args.state, folders if args.pnl_dir else (), args.field_prefixes)
    except (ValueError, FileNotFoundError) as error:
        parser.exit(1, f'{error}\n')
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
