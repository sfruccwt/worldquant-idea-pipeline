"""Match explicit changes in measured Fast Expressions across Idea families."""

import argparse
from collections import Counter
import json
from pathlib import Path

import pandas as pd

from brain_formula_preflight import tokens
from brain_idea_evidence import actual, mean_spread, observed_curve, paired


def expression(text):
    return tuple(token[0] for token in tokens(text))


def rewrite(code, edits):
    """Apply each requested edit to the original tokens, without cascading."""
    result, counts = [], [0] * len(edits)
    i = 0
    while i < len(code):
        for k, (before, after) in enumerate(edits):
            if code[i:i + len(before)] == before:
                result.extend(after)
                counts[k] += 1
                i += len(before)
                break
        else:
            result.append(code[i])
            i += 1
    return (tuple(result), counts) if all(counts) else (None, None)


def version(job):
    detail = job['detail']
    return dict(version=job['id'], alpha=detail['id'], test=job.get('test'),
                grade=detail.get('grade'), returns=detail['is'].get('returns'),
                sharpe=detail['is'].get('sharpe'),
                admission=(job.get('admission') or {}).get('status'))


def contrast(jobs, replacements, folders):
    edits = [(expression(a), expression(b)) for a, b in replacements]
    if not edits or any(not a or a == b for a, b in edits):
        raise ValueError('Each change requires a source expression and a different replacement')
    if len({a for a, b in edits}) != len(edits):
        raise ValueError('A source expression may have only one replacement')
    # Identical formula and settings designate one portfolio, independent of how often it was proposed.
    measured = {}
    for job in jobs:
        detail = actual(job)
        if detail:
            spec = tuple(sorted(detail['settings'].items()))
            measured.setdefault((spec, expression(detail['regular']['code'])), job)
    pairs, unmatched, curves = [], [], {}
    for (spec, code), job in measured.items():
        alternative, counts = rewrite(code, edits)
        if alternative is None or alternative == code:
            continue
        control = measured.get((spec, alternative))
        if control is None:
            unmatched.append(job['id'])
            continue
        row = dict(base=version(job), changed=version(control), replacements=counts)
        pairs.append(row)
        for item in (job, control):
            if item['id'] not in curves:
                curves[item['id']] = observed_curve(item['detail'], folders)
        x, y = curves[job['id']], curves[control['id']]
        if x is not None and y is not None:
            row['daily'] = paired(x, y)
    report = dict(edits=replacements, measured=len(measured), unmatched=unmatched, pairs=pairs,
                  missingDaily=[name for name, values in curves.items() if values is None])
    uses = Counter(row['changed']['version'] for row in pairs)
    report['sharedControls'] = {key: count for key, count in uses.items() if count > 1}
    if not pairs or report['missingDaily']:
        return report
    # Use the same calendar for every pair and average across variants before estimating uncertainty.
    panel = pd.concat(curves, axis=1, join='inner').dropna()
    if len(panel) < 2:
        raise ValueError('Matched pairs have no common daily comparison period')
    x = panel[[row['base']['version'] for row in pairs]]
    y = panel[[row['changed']['version'] for row in pairs]]
    result = paired(x.mean(axis=1), y.mean(axis=1))
    result['change60'] = mean_spread(y.mean(axis=1) - x.mean(axis=1), 60)
    report['equalPairs'] = result
    if len(pairs) > 1:
        spreads = y.set_axis(x.columns, axis=1) - x
        report['omitOnePairBp'] = {col: float(spreads.drop(columns=col).mean(axis=1).mean())
                                   for col in spreads}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state', type=Path, required=True)
    parser.add_argument('--replace', action='append', nargs=2, metavar=('BEFORE', 'AFTER'), required=True)
    parser.add_argument('--pnl-dir', type=Path, action='append', default=[])
    args = parser.parse_args()
    try:
        jobs = json.loads(args.state.read_text(encoding='utf-8-sig'))
        report = contrast(jobs, args.replace, [args.state.parent / 'daily-pnl', *args.pnl_dir])
    except (ValueError, FileNotFoundError) as error:
        parser.exit(1, f'{error}\n')
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
