"""Assemble matched tests from reviewed, private Fast Expression components."""
import argparse
import re
from pathlib import Path

from brain_v5_research import condition, outcome, read, stage


def leg(signal, name):
    source, sep, expression = signal['formula'].strip().rstrip(';').rpartition(';')
    return f'{source}{sep}{name}={expression};'


def build(spec, signals):
    x, y = spec['legs']
    code = leg(signals[x], 'legx') + leg(signals[y], 'legy')
    names = re.findall(r'(?:^|;)\s*([A-Za-z_]\w*)\s*=(?!=)', code)
    if len(set(names)) != len(names) or {'cx', 'outv'}.intersection(names):
        raise ValueError(f"Name collision in {spec['id']}")
    weight = spec['weight']
    if not 0 < weight < 1:
        raise ValueError('Both legs need positive weights')
    code += f'add({weight:g}*zscore(legx),{1-weight:g}*zscore(legy),filter=true)'
    item = {k:spec[k] for k in ('id','family','title','source','prediction','legs','settings',
                               'designReview','formulaReview')}
    item.update(role='control', formula=code, test=f'{x} / {y}，首项权重 {weight:g}，基础版')
    return item


def matched(plan, catalog):
    """Both legs, weights, universe, decay, truncation and neutralization are fixed within pairs."""
    assigned, result = set(), []
    for index, spec in enumerate(plan):
        if spec['family'] in assigned:
            raise ValueError('One primary comparison per hypothesis')
        assigned.add(spec['family'])
        base = build(spec, catalog['signals'])
        context = catalog['contexts'][spec['context']]
        variant = condition(base, context, version=spec['variant'], mode=spec['mode'])
        # Both arms are designed before results. No dependence on a pending parent's receipt.
        variant['pairedWith'] = variant.pop('parent')
        base['pairedWith'] = variant['id']
        base['arm'], variant['arm'] = 'base', 'conditional'
        result.extend([base, variant] if index % 2 == 0 else [variant, base])
    return result


def evaluate(rows):
    """Compare completed pairs and keep queue delays separate from measured failures."""
    from collections import Counter
    from statistics import median
    from brain_consultant import decision
    paired = {r['id']:r for r in rows if r.get('arm') in ('base','conditional')}
    included, waiting = [], []
    for name, a in paired.items():
        if a['arm'] != 'base':
            continue
        b = paired.get(a['pairedWith'])
        if not b or any(r.get('state') != 'complete' or outcome(r) == 'waiting_local' for r in (a,b)):
            waiting.append(name)
            continue
        if (b.get('pairedWith') != name or b['family'] != a['family'] or b['arm'] != 'conditional'
                or a['request']['settings'] != b['request']['settings']):
            raise ValueError('Mismatched pair ' + name)
        record = {'family': a['family']}
        for r, other in ((a,b), (b,a)):
            m = r['detail']['is']
            out = r['admission']
            examined = bool(out.get('coexistenceChecked') or r.get('prodStarted') is not None
                            or out['status'] == 'admitted')
            hits = [v['against'] for v in out.get('pairs', []) if not v['allowed']]
            record[r['arm']] = dict(id=r['id'], alpha=r['alpha'], sharpe=m['sharpe'], fitness=m['fitness'],
                                    simulation=decision(m['checks'], simulation=True)=='passed',
                                    local=examined, admitted=out['status']=='admitted',
                                    blockedByPartner=other['alpha'] in hits,
                                    status=out['status'])
        included.append(record)
    summary = {}
    if included:
        for arm in ('base','conditional'):
            summary[arm] = {k:sum(r[arm][k] for r in included)
                            for k in ('simulation','local','admitted','blockedByPartner')}
        summary['localTransitions'] = dict(Counter(
            ('both' if r['base']['local'] and r['conditional']['local'] else
             'baseOnly' if r['base']['local'] else 'conditionalOnly' if r['conditional']['local']
             else 'neither') for r in included))
        summary['medianDelta'] = {k:median(r['conditional'][k]-r['base'][k] for r in included)
                                  for k in ('sharpe','fitness')}
    return dict(completed=len(included), waiting=waiting, summary=summary, pairs=included)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('tag')
    parser.add_argument('plan', type=Path)
    parser.add_argument('catalog', type=Path)
    args = parser.parse_args()
    stage(args.folder.resolve(), args.tag, matched(read(args.plan), read(args.catalog)))
