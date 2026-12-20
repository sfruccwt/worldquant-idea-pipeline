"""Suggest cross-source combinations for economic review from prior measured PnL."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from itertools import product
import json
from pathlib import Path

from brain_formula_preflight import LIMIT, operator_count
from brain_parallel_reserve import policy, reference
from brain_v5_overlap import Model, load_controls, references
from brain_v5_research import read


def members(item):
    return item['legs'] + ([item['confirm']['key']] if 'confirm' in item else [])


def combinations(groups, signals, counts, history, weights):
    """Fix relative weights before exploring which observations to combine."""
    if len(groups) not in (2, 3) or len(weights) != len(groups)-1 or any(not 0 < w < 1 for w in weights):
        raise ValueError('Specify one positive fractional weight per combination step')
    keys = [k for group in groups for k in group]
    if not all(groups) or len(set(keys)) != len(keys) or not set(keys) <= signals.keys():
        raise ValueError('Use distinct, nonempty groups of catalog signals')
    known = {frozenset(r['legs']) for r in history if r.get('legs')}
    supported = [[k for k in group if counts.get(k, 0) >= 2] for group in groups]
    lengths = {k:operator_count(signals[k]['formula']) for group in supported for k in group}
    extra = operator_count('add(0.5*zscore(legx),0.5*zscore(legy),filter=true)') * len(weights)
    for terms in product(*supported):
        if frozenset(terms) in known or sum(lengths[k] for k in terms)+extra > LIMIT:
            continue
        item = dict(id='/'.join(terms), legs=list(terms[:2]), weight=weights[0])
        if len(terms) == 3:
            item['confirm'] = dict(key=terms[2], weight=weights[1])
        yield item


def shortlist(model, proposals, blocks, limit):
    """Keep new exposures spread across the batch and away from existing reservations."""
    tested, selected = [], []
    for i in range(0, len(proposals), 128):
        chunk = proposals[i:i+128]
        for spec, forecast in zip(chunk, model.forecast(chunk, blocks)):
            if forecast.get('max', 1) < .70:
                tested.append({**spec, **forecast})
    paths, uses = [], Counter()
    for item in sorted(tested, key=lambda x: (x['max'], -x['minN'], x['id'])):
        if len(selected) >= limit:
            break
        terms = members(item)
        if any(uses[key] >= 2 for key in terms):
            continue
        path = model.estimate(item)
        peak = max((float(path @ other) for other in paths), default=None)
        if peak is not None and peak >= .70:
            continue
        selected.append(dict(item, withinBatch=peak))
        uses.update(terms)
        paths.append(path)
    return dict(evaluated=len(proposals), belowLimit=len(tested), candidates=selected)


def suggest(folders, catalog, sets, limit):
    rows = [row for folder in folders for row in read(folder/'results-state.json')]
    signals = catalog['signals']
    series = policy().tools.evidence.series
    controls = load_controls(rows, signals, series)
    model = Model(controls)
    submitted, reserve = reference(current_idea=True)
    own, bank = [r['id'] for r in submitted], [r['alpha'] for r in reserve]
    blocks = references(model.calendar, own, bank, series)
    proposals = [p for s in sets for p in combinations(s['groups'], signals, model.counts, rows, s['weights'])]
    if len({frozenset(members(p)) for p in proposals}) != len(proposals):
        raise ValueError('Use a single weight specification per signal combination')
    batch = shortlist(model, proposals, blocks, limit)
    for item in batch['candidates']:
        item['observations'] = [signals[k]['title'] for k in members(item)]
    return dict(at=datetime.now(timezone.utc).isoformat(), controls=model.ids, support=model.counts,
                submitted=own, reserve=bank, **batch)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('catalog', type=Path)
    cli.add_argument('sets', type=Path)
    cli.add_argument('out', type=Path)
    cli.add_argument('folders', type=Path, nargs='+')
    cli.add_argument('--limit', type=int, default=16)
    args = cli.parse_args()
    result = suggest(args.folders, read(args.catalog), read(args.sets), args.limit)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Controls', len(result['controls']), 'evaluated', result['evaluated'],
          'below limit', result['belowLimit'], 'review', len(result['candidates']))
