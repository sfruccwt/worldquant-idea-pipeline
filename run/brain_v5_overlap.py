"""Estimate overlap before simulation from comparable measured two-source controls."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from brain_parallel_reserve import curve, policy, reference
from brain_v5_pairs import leg
from brain_v5_research import read


def normalized(y):
    centered = y - y.mean(axis=-1, keepdims=True)
    return centered / np.maximum(np.linalg.norm(centered, axis=-1, keepdims=True), 1e-12)


def weights(row, signals):
    """Use only unconditioned baselines whose component definitions still match."""
    keys = row.get('legs', [])
    if len(keys) != 2 or not all(k in signals for k in keys):
        return None
    prefix = leg(signals[keys[0]], 'legx') + leg(signals[keys[1]], 'legy')
    tail = row['formula'].removeprefix(prefix)
    m = re.fullmatch(r'add\(([\d.]+)\*zscore\(legx\),([\d.]+)\*zscore\(legy\),filter=true\)', tail)
    if m and tail != row['formula']:
        return dict(zip(keys, map(float, m.groups())))


def load_controls(rows, signals, series):
    controls = []
    for row in rows:
        if row.get('state') != 'complete' or not (terms := weights(row, signals)) or not curve(row['alpha']):
            continue
        pnl = series(row['alpha']).loc['2014':'2023']
        if len(pnl) >= 2000 and not pnl.isna().any() and pnl.std() > 0:
            controls.append((row['id'], terms, pnl))
    return controls


def references(calendar, submitted, reserve, series):
    """Group curves sharing a calendar to normalize on exactly their common days."""
    blocks = defaultdict(list)
    for group, ids in [('submitted', submitted), ('reserve', reserve)]:
        for alpha in ids:
            history = series(alpha).reindex(calendar)
            valid = history.notna()
            if group == 'submitted':
                valid &= calendar >= pd.Timestamp('2020-01-01')
            positions = np.flatnonzero(valid)
            if len(positions) < 500:
                raise ValueError('Incomplete history for ' + alpha)
            blocks[group, tuple(positions)].append((alpha, history.iloc[positions].to_numpy()))
    return [(group, list(positions), [k for k, _ in pairs], normalized(np.stack([v for _, v in pairs])))
            for (group, positions), pairs in blocks.items()]


def nearest(paths, blocks):
    outputs = [{} for _ in paths]
    for group, positions, ids, observed in blocks:
        scores = normalized(paths[:, positions]) @ observed.T
        for out, row in zip(outputs, scores):
            best = int(row.argmax())
            if group not in out or row[best] > out[group]['r']:
                out[group] = dict(alpha=ids[best], r=float(row[best]))
    for out in outputs:
        out['max'] = max(val['r'] for val in out.values())
    return outputs


def contributions(x, y):
    # Each observed day has the same design. Solve once for all dates.
    return np.linalg.solve(x.T @ x + .12*np.eye(x.shape[1]), x.T @ y)


class Model:
    def __init__(self, controls):
        if not controls:
            raise ValueError('No comparable controls')
        self.ids = [name for name, _, _ in controls]
        self.terms = [terms for _, terms, _ in controls]
        self.keys = sorted(set().union(*self.terms))
        self.calendar = controls[0][2].index
        if any(not self.calendar.equals(p.index) for _, _, p in controls):
            raise ValueError('Mismatched trading days')
        self.x = np.array([[terms.get(k, 0.) for k in self.keys] for terms in self.terms])
        self.y = normalized(np.stack([p.to_numpy() for _, _, p in controls]))
        sets = {frozenset(terms) for terms in self.terms}
        self.counts = {k: sum(k in keys for keys in sets) for k in self.keys}
        self.parts = dict(zip(self.keys, contributions(self.x, self.y)))

    def estimate(self, item):
        x, y = item['legs']
        w = item['weight']
        path = w*self.parts[x] + (1-w)*self.parts[y]
        if 'confirm' in item:
            p = item['confirm']['weight']
            scale = np.hypot(w, 1-w)
            path = (1-p)*path/scale + p*self.parts[item['confirm']['key']]
        return normalized(path)

    def validate(self, blocks):
        """Hold out every weight and trading setting of the same unordered pair."""
        pairs = [frozenset(t) for t in self.terms]
        records = []
        for i, pair in enumerate(pairs):
            keep = np.array([key != pair for key in pairs])
            n = min(self.counts[k]-1 for k in pair)
            if not n:
                continue
            pred = normalized(self.x[i] @ contributions(self.x[keep], self.y[keep]))
            a, b = nearest(np.stack([pred, self.y[i]]), blocks)
            records.append(dict(id=self.ids[i], minN=n, r=float(pred @ self.y[i]),
                                forecast=a['max'], actual=b['max']))
        return records

    def forecast(self, plan, blocks):
        results, paths = [], []
        for item in plan:
            keys = list(item['legs'])
            if 'confirm' in item:
                keys.append(item['confirm']['key'])
            n = min(self.counts.get(k, 0) for k in keys)
            target = item.get('variant', item['id']) if 'confirm' in item else item['id']
            record = dict(id=target, minN=n)
            if n:
                paths.append(self.estimate(item))
            results.append(record)
        if paths:
            forecasts = iter(nearest(np.stack(paths), blocks))
            for record in results:
                if record['minN']:
                    record.update(next(forecasts))
        return results


def study(folder, catalog, plan):
    series = policy().tools.evidence.series
    controls = load_controls(read(folder/'results-state.json'), catalog['signals'], series)
    model = Model(controls)
    sub, bank = reference(current_idea=True)
    sub = [r['id'] for r in sub]
    bank = [r['alpha'] for r in bank]
    baseline = read(folder/'baseline.json')
    original = references(model.calendar, baseline['submitted'],
                          [k for k in bank if k in baseline['reserve']], series)
    current = references(model.calendar, sub, bank, series)
    return dict(at=datetime.now(timezone.utc).isoformat(), controls=model.ids, submitted=sub, reserve=bank,
                validation=model.validate(original), forecasts=model.forecast(plan, current))


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('folder', type=Path)
    cli.add_argument('catalog', type=Path)
    cli.add_argument('plan', type=Path)
    cli.add_argument('out', type=Path)
    args = cli.parse_args()
    result = study(args.folder, read(args.catalog), read(args.plan))
    args.out.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print('Controls', len(result['controls']), 'holdouts', len(result['validation']),
          'forecasts', sum(r['minN'] > 0 for r in result['forecasts']))
