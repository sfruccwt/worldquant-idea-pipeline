"""Assemble matched tests from reviewed, private Fast Expression components."""
import argparse
import re
from pathlib import Path

from brain_v5_research import condition, read, stage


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


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('tag')
    parser.add_argument('plan', type=Path)
    parser.add_argument('catalog', type=Path)
    args = parser.parse_args()
    stage(args.folder.resolve(), args.tag, matched(read(args.plan), read(args.catalog)))
