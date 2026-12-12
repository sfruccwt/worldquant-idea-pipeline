"""Prepare explicit alternatives from registered REGULAR requests, before their results arrive."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

from brain_formula_preflight import LIMIT, operator_count, tokens
from brain_idea_feedback import history_concentrations, recurring_guards, sign_comparisons


def signature(request):
    return (tuple(t[0] for t in tokens(request['regular'])),
            tuple(sorted(request['settings'].items())))


def tenor(code, days):
    """Only edit the three matched legs. Other uses of the same mean field stay unchanged."""
    if days < 1:
        raise ValueError('Expected a positive tenor')
    parts = tokens(code)
    matches = []
    for i, part in enumerate(parts):
        m = re.fullmatch(r'implied_volatility_call_(\d+)', part[0])
        if not m or i == 0:
            continue
        suffix = m[1]
        expected = ['(', part[0], '-', 'implied_volatility_put_' + suffix,
                    ')', '/', 'implied_volatility_mean_' + suffix]
        if [t[0] for t in parts[i-1:i+6]] == expected:
            matches.append([parts[i], parts[i+2], parts[i+5]])
    if len(matches) != 1:
        return None
    for t in reversed(matches[0]):
        field = t[0].rsplit('_', 1)[0] + '_' + str(days)
        code = code[:t.start()] + field + code[t.end():]
    return code


def outer_call(parts, name):
    """Read a complete two-argument call with a fixed integer as its second argument."""
    if len(parts) < 6 or [p[0] for p in parts[:2]] != [name, '(']:
        return None
    if parts[-3][0] != ',' or not parts[-2][0].isdecimal() or parts[-1][0] != ')':
        return None
    depth = 0
    for part in parts[2:-3]:
        if part[0] == '(':
            depth += 1
        elif part[0] == ')':
            depth -= 1
        elif part[0] == ',' and depth == 0:
            return None
        if depth < 0:
            return None
    if depth == 0:
        return parts[2:-3]


def holding(code, window):
    """Keep the complete event definition and change only its final averaging interval."""
    match = re.fullmatch(r'([1-9]\d*)-([1-9]\d*)', window)
    if not match or int(match[1]) > int(match[2]):
        raise ValueError('Use one-based inclusive holding days, for example 21-40')
    start, stop = map(int, match.groups())
    items = tokens(code)
    if items and items[-1][0] == ';':
        items.pop()
    pos = max((i + 1 for i, t in enumerate(items) if t[0] == ';'), default=0)
    tail = items[pos:]
    immediate = outer_call(tail, 'ts_delay') or tail
    argument = outer_call(immediate, 'ts_mean')
    if not argument:
        return None
    body = code[argument[0].start():argument[-1].end()]
    expr = f'ts_mean({body},{stop-start+1})'
    if start > 1:
        expr = f'ts_delay({expr},{start-1})'
    return code[:tail[0].start()] + expr + code[tail[-1].end():]


def alternatives(parent, tenors=(), windows=(), groups=()):
    req = parent['request']
    code = req['regular']
    for value in tenors:
        yield 'tenor', value, tenor(code, value), {}
    for value in windows:
        yield 'holding', value, holding(code, value), {}
    for group in groups:
        yield 'neutralization', group, code, {'neutralization': group}


def prepare(jobs, parents, tenors=(), windows=(), groups=()):
    """Preview one change per row. An existing request is a reference, not a new observation."""
    if not parents or not (tenors or windows or groups):
        raise ValueError('Choose parents and at least one alternative')
    selected = {}
    existing = defaultdict(list)
    for job in jobs:
        req = job.get('request') or {}
        if req.get('type') != 'REGULAR' or (req.get('settings') or {}).get('language') != 'FASTEXPR':
            continue
        existing[signature(req)].append(dict(id=job['id'], state=job['state']))
        if job['id'] in parents:
            selected[job['id']] = job
    drafts, found, skipped = {}, [], []
    for key in dict.fromkeys(parents):
        if key not in selected:
            raise ValueError(f'{key}: missing REGULAR FASTEXPR request')
        parent = selected[key]
        req = parent['request']
        own = signature(req)
        for axis, value, code, settings in alternatives(parent, tenors, windows, groups):
            change = dict(parent=key, change=axis, value=value)
            if code is None:
                skipped.append(dict(**change, reason='no unique target'))
                continue
            variant = dict(regular=code, settings=req['settings'] | settings)
            match = signature(variant)
            if match == own:
                continue
            if match in existing:
                found.append(dict(**change, prior=existing[match]))
                continue
            if match in drafts:
                drafts[match]['alsoFrom'].append(change)
                continue
            count = operator_count(code)
            if count > LIMIT:
                skipped.append(dict(**change, reason='operator limit', operators=count))
                continue
            proposal = dict(id=f"{key}~{axis}-{value}", parent=key, family=parent['family'],
                            formula=code, settings=settings)
            drafts[match] = dict(**change, operators=count, alsoFrom=[], draft=proposal)
    proposals = [r['draft'] for r in drafts.values()]
    return dict(preview=list(drafts.values()), seen=found, skipped=skipped,
                priorGuardWarnings=recurring_guards(jobs, proposals),
                signComparisonHints=sign_comparisons(proposals),
                historyConcentrations=history_concentrations(jobs, proposals))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state', required=True, type=Path)
    parser.add_argument('--parents', required=True, nargs='+')
    parser.add_argument('--tenor', type=int, nargs='+', default=[])
    parser.add_argument('--holding', nargs='+', default=[])
    parser.add_argument('--neutralization', nargs='+', default=[],
                        choices=['MARKET', 'SECTOR', 'INDUSTRY', 'SUBINDUSTRY'])
    args = parser.parse_args()
    try:
        jobs = json.loads(args.state.read_text(encoding='utf-8-sig'))
        result = prepare(jobs, args.parents, args.tenor, args.holding, args.neutralization)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
