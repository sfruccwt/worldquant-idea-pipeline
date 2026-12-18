"""Read one Idea's complete local simulation history and its researcher's round notes."""

import argparse
import json
import re
from datetime import datetime
from pathlib import Path
from urllib.parse import quote


def family_state(family):
    from brain_idea_opening import DEFAULT_STATE, read
    openings = read(DEFAULT_STATE, {}).get('openings', [])
    paths = {Path(item['workdir']) / 'results-state.json' for item in openings if item.get('family') == family}
    if len(paths) != 1:
        raise ValueError('Specify --state for an unregistered or ambiguous family')
    return paths.pop()


QUESTION = ('结合原预测和直接对照，收益、风险和换手分别怎样变化？哪些解释仍无法区分？'
            '同题等待回执时可先准备会改变下一步的对照，按实际结果取舍。'
            '若单做探测，不同结果会怎样改变下一步或对原预测的判断？'
            '本题收口后通过开题调度器关闭，再领取待增强事项或独立开题。')


def enhancement_todos(jobs, decisions=None):
    """Derive deferred research starts from actual admission failures."""
    decisions = decisions or {}
    todos = {}
    seen = {job.get('alpha') for job in jobs if (job.get('admission') or {}).get('status') == 'admitted'}
    for job in jobs:
        outcome = job.get('admission') or {}
        detail = job.get('detail') or job.get('returnedDetail') or {}
        if outcome.get('status') != 'rejected':
            continue
        failed = {row['name'] for row in outcome.get('failedChecks', []) if isinstance(row, dict)}
        if failed & {'LOW_SHARPE', 'LOW_FITNESS'}:
            continue
        issues = outcome.get('issues') or [outcome.get('reason', '')]
        if any(reason.startswith(('same_id ', 'same_formula_settings ')) for reason in issues):
            continue
        alpha = outcome.get('alpha') or detail.get('id')
        if not alpha:
            continue
        if alpha in seen:
            continue
        seen.add(alpha)
        decision = decisions.get(job['id']) or {}
        if decision.get('decision') == 'close' and str(decision.get('reason') or '').strip():
            continue
        todos[alpha] = {
            'id': job['id'], 'alpha': alpha, 'family': job['family'],
            'grade': detail.get('grade'), 'reason': outcome.get('reason'),
            'failedChecks': outcome.get('failedChecks', []),
            'conflicts': [pair for pair in outcome.get('pairs', []) if not pair.get('allowed')],
            'issues': issues,
            'followUps': [row['id'] for row in jobs if row.get('enhancementTodo') == job['id']],
        }
    return list(todos.values())


def feedback_entry(state_path, family, jobs=()):
    """The worker advertises this local entry without loading receipts again on each poll."""
    entry = {
        'family': family,
        'question': QUESTION,
        'state': str(state_path),
        'notes': str(state_path.parent / 'round-notes' / (quote(family, safe='') + '.md')),
    }
    hints = {job['id']: hint for job in jobs
             if job['family'] == family and (hint := missing_guard_hint(job))}
    if hints:
        entry['missingGuardSuggestions'] = hints
    return entry


def read_feedback(state_path, family):
    jobs = json.loads(state_path.read_text(encoding='utf-8-sig')) if state_path.is_file() else []
    versions = [job for job in jobs if job['family'] == family]
    checkpoint = state_path.with_name('checkpoint.json')
    waiting = (json.loads(checkpoint.read_text(encoding='utf-8-sig')).get('waitingParents', [])
               if checkpoint.is_file() else [])
    waiting = [item for item in waiting if item['family'] == family]
    if not versions and not waiting:
        raise ValueError(f'No registered versions for family {family!r} in {state_path}')
    entry = feedback_entry(state_path, family)
    notes = Path(entry['notes'])
    entry['roundNotes'] = notes.read_text(encoding='utf-8-sig') if notes.is_file() else ''
    entry['versions'] = versions
    decision_path = state_path.with_name('enhancement-decisions.json')
    decisions = json.loads(decision_path.read_text(encoding='utf-8-sig')) if decision_path.is_file() else {}
    entry['enhancementTodos'] = [item for item in enhancement_todos(jobs, decisions) if item['family'] == family]
    entry['waitingParents'] = waiting
    # Earlier campaigns sometimes named an existing Alpha or a version in another family.
    by_id = {job['id']: job for job in jobs}
    by_alpha = {job['alpha']: job for job in jobs if job.get('alpha') and job.get('detail')}
    included = {job['id'] for job in versions}
    references = []
    external_references = set()
    missing = set()
    pending = list(versions)
    while pending:
        job = pending.pop()
        for key in ('parent', 'directParent', 'historicalParent', 'externalParentAlpha', 'controlAlpha', 'duplicateOf'):
            ref = job.get(key)
            if not ref or (key == 'duplicateOf' and ref == (job.get('returnedDetail') or {}).get('id')):
                continue
            source = job.get('enhancementTodoSource') if key == 'parent' else None
            if source:
                external_key = (source, ref)
                path = Path(source)
                foreign_jobs = json.loads(path.read_text(encoding='utf-8-sig')) if path.is_file() else []
                target = next((row for row in foreign_jobs if row['id'] == ref), None)
                if target is None:
                    missing.add(f'{source}: {ref}')
                elif external_key not in external_references:
                    external_references.add(external_key)
                    references.append({**target, 'referenceState': source})
                continue
            target = by_id.get(ref) or by_alpha.get(ref)
            if target is None:
                missing.add(ref)
            elif target['id'] not in included:
                included.add(target['id'])
                references.append(target)
                pending.append(target)
    entry['referencedVersions'] = references
    entry['referencesOutsideState'] = sorted(missing)
    return entry


SUM_GUARD = r'\bis_nan\s*\(\s*(?P<terms>[A-Za-z_]\w*(?:\s*\+\s*[A-Za-z_]\w*)+)\s*\)'


def missing_guard_hint(job):
    """Offer a local edit only inside an actual add-unit warning, never change a request."""
    body = (job.get('progress') or {}).get('body')
    if not isinstance(body, dict) or body.get('status') != 'WARNING':
        return None
    loc = body.get('location') or {}
    if loc.get('type') != 'UNITS' or 'input of "add"' not in (body.get('message') or ''):
        return None
    code = (job.get('request') or {}).get('regular') or ''
    if not code or body.get('regular') != code or loc.get('property') != 'regular':
        return None
    if not all(isinstance(loc.get(key), int) for key in ('start', 'end')):
        return None
    part = code[loc['start']:loc['end']]
    matches = list(re.finditer(SUM_GUARD, part))
    if len(matches) != 1:
        return None
    return guard_edit(code, matches[0]['terms'], loc['start'], loc['end'])


def guard_edit(code, terms, start=0, end=None):
    part = code[start:end]
    guard = r'\bis_nan\s*\(\s*' + re.escape(terms) + r'\s*\)'
    full = re.search(r'\bif_else\s*\(\s*' + guard + r'\s*,\s*' + re.escape(terms) + r'\s*,', part)
    match = full or re.search(guard, part)

    def split(terms):
        if len(terms) == 1:
            return f'is_nan({terms[0]})'
        mid = len(terms) // 2
        return f'or({split(terms[:mid])},{split(terms[mid:])})'

    separate = split(re.split(r'\s*\+\s*', terms))
    before = match[0]
    after = f'if_else({separate},NaN,' if full else separate
    from brain_formula_preflight import operator_count, LIMIT
    count = operator_count(code) - operator_count(before) + operator_count(after)
    return dict(start=start + match.start(), before=before, after=after,
                operatorsAfter=count, withinLimit=count <= LIMIT)


def inherited_guard(parent, hint, code):
    """A direct child can append fields to an earlier mixed-unit sum."""
    original = parent['request']['regular']
    definitions = original[:hint['start']].rpartition(';')[0]
    if not definitions or not code.startswith(definitions + ';'):
        return None
    terms = re.search(SUM_GUARD, hint['before'])['terms']
    prefix = re.split(r'\s*\+\s*', terms)
    matches = [m['terms'] for m in re.finditer(SUM_GUARD, code)
               if re.split(r'\s*\+\s*', m['terms'])[:len(prefix)] == prefix]
    if len(matches) == 1:
        return guard_edit(code, matches[0])


def draft_boundary(versions, proposals):
    ids = {row['id'] for row in proposals}
    cutoff = min((datetime.fromisoformat(j['registeredAt']) for j in versions
                  if j['id'] in ids and j.get('registeredAt')), default=None)
    return ids, cutoff


def recurring_guards(versions, proposals):
    """Use only unit warnings available before this draft, including the direct parent's."""
    from brain_formula_preflight import operator_count, LIMIT
    prior = {}
    parents = {}
    parent_ids = {row.get('parent') for row in proposals}
    families = {row['family'] for row in proposals}
    ids, cutoff = draft_boundary(versions, proposals)
    for job in versions:
        if job['id'] in ids or (job['family'] not in families and job['id'] not in parent_ids):
            continue
        hint = missing_guard_hint(job)
        if hint:
            observed = job['progress'].get('at')
            if cutoff and (not observed or datetime.fromisoformat(observed) >= cutoff):
                continue
            prior[job['family'], hint['before']] = (job['id'], hint['after'])
            if job['id'] in parent_ids:
                parents[job['id']] = (job, hint)
    suggestions = []
    for row in proposals:
        code = row.get('formula') or ''
        parent = row.get('parent')
        if parent in parents:
            edit = inherited_guard(*parents[parent], code)
            if edit:
                suggestions.append(dict(id=row['id'], priorWarning=parent, **edit))
                continue
        for (family, before), (source, after) in prior.items():
            if row['family'] == family and before in code:
                count = operator_count(code.replace(before, after, 1))
                suggestions.append(dict(id=row['id'], priorWarning=source, start=code.index(before),
                                        before=before, after=after, operatorsAfter=count,
                                        withinLimit=count <= LIMIT))
    return suggestions


def complete_history(code):
    """Match the input definitions and strict zero-missing gate before the event split."""
    if 'ts_count_nans' not in code:
        return None
    compact = re.sub(r'\s+', '', code)
    gate = re.search(r';(\w+)=ts_count_nans\((\w+),(\d+)\);', compact)
    if gate and re.search(r'[(,]' + gate[1] + r'>0\)+,NaN,', compact[gate.end():]):
        return compact[:gate.start()], gate[2], int(gate[3])


def history_concentrations(versions, proposals):
    """Collect earlier weight checks for the same history filter, across families."""
    wanted = {}
    for row in proposals:
        spec = complete_history(row.get('formula') or '')
        if spec:
            wanted.setdefault(spec, []).append(row['id'])
    if not wanted:
        return []
    ids, cutoff = draft_boundary(versions, proposals)
    observed = []
    for job in versions:
        at = job.get('completedAt')
        if job['id'] in ids or not at or (cutoff and datetime.fromisoformat(at) >= cutoff):
            continue
        spec = complete_history(job.get('formula') or '')
        if not spec:
            continue
        detail = job.get('detail') or {}
        settings = detail.get('settings') or {}
        for check in (detail.get('is') or {}).get('checks', []):
            if check['name'] == 'CONCENTRATED_WEIGHT' and check.get('result') in ('PASS', 'FAIL'):
                observed.append((spec, dict(id=job['id'], neutralization=settings.get('neutralization'), **check)))
    hints = []
    for spec, drafts in wanted.items():
        same = [c for key, c in observed if key == spec]
        fails = [c for c in same if c['result'] == 'FAIL']
        if not fails:
            continue
        shorter = {}
        for (head, source, days), check in observed:
            if (head, source) == spec[:2] and days < spec[2]:
                counts = shorter.setdefault(days, {'PASS': 0, 'FAIL': 0})
                counts[check['result']] += 1
        hints.append(dict(ids=drafts, source=spec[1], days=spec[2], earlierChecks=len(same),
                          failures=fails, shorterWindows=shorter))
    return hints


def sign_comparisons(proposals):
    """Preview mixed return and price legs in a guarded max(...) < 0 test."""
    from brain_formula_preflight import LIMIT, operator_count
    suggestions = []
    for row in proposals:
        code = row.get('formula') or ''
        head, _, tail = code.rpartition(';')
        definitions = {name.strip(): re.sub(r'\s+', '', rhs)
                       for line in head.split(';') for name, sep, rhs in [line.partition('=')] if sep}
        daily = {k for k, expr in definitions.items() if expr == 'group_neutralize(returns,industry)'}
        lag = {k for k, expr in definitions.items() if expr == 'ts_delay(close,1)'}
        prices = {k for k, expr in definitions.items() for base in lag
                  if expr in (f'group_neutralize(open/{base},industry)',
                              f'group_neutralize((close-open)/{base},industry)')}
        if not daily or not prices:
            continue
        guard = re.search(r'\bif_else\s*\(\s*(?:or\s*\(\s*)?is_nan\s*\(\s*(\w+(?:\s*\*\s*\w+)+)\s*\)', tail)
        if not guard:
            continue
        factors = re.split(r'\s*\*\s*', guard[1])
        product = r'\w+\s*\*\s*\w+'
        comparison = rf'\bmax\s*\(\s*({product}(?:\s*,\s*{product})+)\s*\)\s*<\s*0(?=\s*[,)]|$)'
        for test in re.finditer(comparison, tail):
            pairs = re.findall(r'(\w+)\s*\*\s*(\w+)', test[1])
            names = {b for _, b in pairs}
            common = pairs[0][0]
            if (common in names or any(a != common for a, _ in pairs)
                    or not (names & daily and names & prices) or not names <= daily | prices
                    or not (names | {common}) <= set(factors) or guard.end() >= test.start()):
                continue
            parts = [f'{a}*{b}<0' for a, b in pairs]
            split = parts[0]
            for part in parts[1:]:
                split = f'and({split},{part})'
            revised = tail[:test.start()] + split + tail[test.end():]
            candidate = head + ';' + revised
            direct = operator_count(candidate)
            if direct > LIMIT and not re.search(r'\bmove_product\b', code):
                # Compute one product once for both its sign and the missing-value test.
                a, b = pairs[0]
                terms = factors.copy()
                terms[terms.index(b)] = 'move_product'
                terms.remove(a)
                revised = revised[:guard.start(1)] + '*'.join(terms) + revised[guard.end(1):]
                revised = revised.replace(split, split.replace(parts[0], 'move_product<0', 1), 1)
                candidate = f'{head}; move_product={a}*{b};' + revised
            count = operator_count(candidate)
            suggestions.append(dict(id=row['id'], before=test[0], split=split,
                                    operatorsIfSplit=direct, operatorsAfter=count, withinLimit=count <= LIMIT,
                                    proposedFormula=candidate))
    return suggestions


def call_arguments(items, start):
    depth = 0
    left = start + 2
    args = []
    for i in range(left, len(items)):
        token = items[i][0]
        if token in (',', ')') and not depth:
            args.append(''.join(t[0] for t in items[left:i]))
            if token==')':
                return args,items[i].end()
            left = i+1
        elif token=='(':
            depth += 1
        elif token==')':
            depth -= 1
    return [],None


def raw_bucket_previews(jobs, proposals):
    """Group drafts sharing an unverified group_rank bucket on a direct matrix field."""
    from brain_formula_preflight import tokens, field_types

    def buckets(row):
        request = row.get('request') or {}
        code = request.get('regular') or row.get('formula') or ''
        if 'bucket' not in code or 'group_rank' not in code:
            return
        items = tokens(code)
        for i,t in enumerate(items):
            if t[0] != 'group_rank':
                continue
            args,_ = call_arguments(items,i)
            if len(args) < 2 or not args[1].startswith('bucket('):
                continue
            parts,end = call_arguments(tokens(args[1]),0)
            if len(parts) < 2 or end != len(args[1]) or field_types().get(parts[0]) != 'MATRIX':
                continue
            settings = request.get('settings') or row.get('settings') or {}
            yield (args[1],settings.get('unitHandling','VERIFY')), parts[0]

    groups = {}
    for row in proposals:
        for key,field in buckets(row):
            item = groups.setdefault(key,dict(field=field, groupArgument=key[0], unitHandling=key[1],
                                              proposals=[], measured=[], groupTypeErrors=[]))
            if row['id'] not in item['proposals']:
                item['proposals'].append(row['id'])
    if not groups:
        return []
    for job in jobs:
        for key,_ in buckets(job):
            if key not in groups:
                continue
            item = groups[key]
            body = (job.get('progress') or {}).get('body') or {}
            if job.get('state') == 'complete' and job.get('detail'):
                target = item['measured']
            elif (job.get('state') == 'failed' and isinstance(body,dict) and
                  'Incompatible unit for input of "group_rank" at index 1' in (body.get('message') or '')):
                target = item['groupTypeErrors']
            else:
                continue
            if job['id'] not in target:
                target.append(job['id'])
    return [g for g in groups.values() if not g['measured'] or g['groupTypeErrors']]


def linked_sign_controls(proposals):
    """Find paired filters where changing the selected sign also flips another sign against the signal."""
    from brain_formula_preflight import tokens

    def factors(text):
        if text.startswith('and('):
            args,end = call_arguments(tokens(text),0)
            if end == len(text):
                for part in args:
                    yield from factors(part)
        else:
            match = re.fullmatch(r'([a-zA-Z_]\w*)\*([a-zA-Z_]\w*)([<>])0',text)
            if match and match[1] != match[2]:
                yield text, {match[1],match[2]}, match[3]

    drafts = {}
    for row in proposals:
        settings = json.dumps(row.get('settings'),sort_keys=True)
        code = ''.join(t[0] for t in tokens(row.get('formula') or ''))
        drafts.setdefault((settings,code),row['id'])
    hints = []
    for (settings,code),version in drafts.items():
        items = tokens(code)
        for i,token in enumerate(items):
            if token[0] != 'if_else':
                continue
            args,end = call_arguments(items,i)
            if len(args) != 3 or args[2] != '0':
                continue
            condition,signal,_ = args
            tests = list(factors(condition))
            for source,names,sign in tests:
                if signal not in names or sign != '>':
                    continue
                other, = names - {signal}
                revised,n = re.subn(r'(?<=[(,])'+re.escape(source)+r'(?=[,)])',source[:-2]+'<0',condition)
                if n != 1:
                    continue
                alternative = code[:token.start()]+f'if_else({revised},{signal},0)'+code[end:]
                partner = drafts.get((settings,alternative))
                if not partner:
                    continue
                for held,terms,direction in tests:
                    if other not in terms or signal in terms:
                        continue
                    third, = terms - {other}
                    reverse = '<' if direction == '>' else '>'
                    hints.append(dict(positive=version,negative=partner,changed=source,fixed=held,
                                      impliedPositive=f'{signal}*{third}{direction}0',
                                      impliedNegative=f'{signal}*{third}{reverse}0'))
    return hints


def opposite_group_hints(proposals):
    """Preview binary peer weights when both branches mask out the receiving stock."""
    from brain_formula_preflight import LIMIT, NUMBER, operator_count, tokens

    peer = re.compile(r'group_mean\(if_else\(([^,]+),(\w+),[Nn]a[Nn]\),1,(\w+)\)')
    opposite = {'<':'>=', '<=':'>', '>':'<=', '>=':'<'}
    hints = []
    for row in proposals:
        code = row.get('formula') or ''
        if 'group_mean' not in code:
            continue
        items = tokens(code)
        for i, token in enumerate(items[:-1]):
            if token[0] != 'if_else' or items[i+1][0] != '(':
                continue
            args,end = call_arguments(items,i)
            if len(args)!=3:
                continue
            gate = re.fullmatch(r'(\w+)(<=|>=|<|>)('+NUMBER+')',args[0])
            left,right = peer.fullmatch(args[1]),peer.fullmatch(args[2])
            if not gate or not left or not right or left.groups()[1:] != right.groups()[1:]:
                continue
            if left[1] != gate[1]+opposite[gate[2]]+gate[3] or right[1] != args[0]:
                continue
            def weighted(m):
                return f'group_mean({m[2]},if_else({m[1]},1,0),{m[3]})'
            replacement = f'if_else({args[0]},{weighted(left)},{weighted(right)})'
            candidate = code[:token.start()] + replacement + code[end:]
            count = operator_count(candidate)
            hints.append(dict(id=row['id'], signal=left[2], group=left[3], gate=args[0],
                              before=code[token.start():end], after=replacement,
                              operatorsAfter=count, withinLimit=count<=LIMIT, proposedFormula=candidate))
    return hints


def _hold_windows(rest, event, days, value):
    """Apply the horizon to the amount before any later change-of-position trigger."""
    from brain_formula_preflight import tokens

    def alternatives(amount):
        active = f'ts_sum(if_else({event},1,0),{days})>0'
        counted = f'if_else({active},trade_when({event},{amount},-1),0)'
        bounded = f'add(ts_backfill(if_else({event},{amount},NaN),{days}),0,filter=true)'
        return counted, bounded

    trade = rf'trade_when\({event},(\w+),-1\)'
    if direct := re.fullmatch(trade, value):
        return [rest.replace(value, expr, 1) for expr in alternatives(direct[1])]
    assigned = re.search(rf'\b(\w+)={trade};', rest)
    if not assigned:
        return None
    held, amount = assigned.groups()
    versions = [rest.replace(assigned[0], f'{held}={expr};', 1) for expr in alternatives(amount)]
    if value == held:
        return versions
    if not value.startswith(f'trade_when(or({event},'):
        return None
    args, _ = call_arguments(tokens(value), 0)
    adjust, end = call_arguments(tokens(args[1]), 0)
    if (len(adjust) != 3 or end != len(args[1]) or adjust[0] != event
            or adjust[1] not in (held, amount) or adjust[2] not in ('0', f'0.5*{held}')):
        return None
    fraction = '0' if adjust[2] == '0' else '0.5'
    scale = f'trade_when({args[0]},if_else({event},1,{fraction}),-1)'
    return [v.replace(value, f'multiply({held},{scale},filter=true)', 1) for v in versions]


def hold_period_controls(proposals):
    """Separate a zero moving average from an entire lookback with no new event."""
    from brain_formula_preflight import tokens, operator_count, LIMIT

    def preview(code):
        count = operator_count(code)
        return dict(proposedFormula=code, operatorsAfter=count, withinLimit=count <= LIMIT)

    controls = []
    for row in proposals:
        source = row.get('formula') or ''
        if 'trade_when' not in source:
            continue
        code = ''.join(t[0] for t in tokens(source))
        for match in re.finditer(r'\b(\w+)=(?:ts_decay_linear|ts_mean)\((\w+),(\d+)\);', code):
            target, signal, days = match.groups()
            test = f'or({signal}!=0,{target}==0)'
            rest = code[match.end():]
            if rest.count(test) != 1:
                continue
            alias = re.match(r'(\w+)=' + re.escape(test) + ';', rest)
            if alias:
                event = alias[1]
                if f'trade_when({event},' not in rest:
                    continue
                rest = rest.replace(test, f'{signal}!=0')
            else:
                event = 'held_event'
                if f'trade_when({test},' not in rest or re.search(r'\bheld_event\b', code):
                    continue
                rest = f'{event}={signal}!=0;' + rest.replace(test, event)
            items = tokens(rest)
            for i,t in enumerate(items):
                if t[0] != 'if_else':
                    continue
                args, _ = call_arguments(items, i)
                if len(args) != 3 or args[2].lower() != 'nan' or not args[0].startswith('ts_count_nans('):
                    continue
                value = args[1]
                if value.startswith('trade_when('):
                    trade, stop = call_arguments(tokens(value), 0)
                    if stop != len(value) or len(trade) != 3 or trade[2] != '-1':
                        continue
                    if trade[0] != event and not (trade[0].startswith(f'or({event},') and
                                                  trade[1].startswith(f'if_else({event},')):
                        continue
                elif not re.fullmatch(r'\w+', value) or not re.search(
                        rf'\b{value}=trade_when\({event},\w+,-1\);', rest[:t.start()]):
                    continue
                # A last-event-only rule can use the moving average solely as a reset test.
                used = re.search(r'\b' + re.escape(target) + r'\b', rest)
                head = code[:match.end() if used else match.start()]
                windows = _hold_windows(rest, event, days, value)
                if not windows:
                    continue
                counted, bounded = windows
                entry = dict(id=row['id'], signal=signal, days=int(days), zeroTest=test,
                             eventOnly=preview(head+rest), eventWindow=preview(head+counted))
                if not entry['eventWindow']['withinLimit']:
                    entry['boundedHold'] = preview(head+bounded)
                controls.append(entry)
                break
    return controls


def event_rank_hints(proposals):
    """Keep the rank population fixed and preview zero on days without an event."""
    from brain_formula_preflight import tokens, operator_count, LIMIT

    def threshold(test, name):
        if test.startswith('and('):
            args, end = call_arguments(tokens(test), 0)
            return end == len(test) and any(threshold(arg, name) for arg in args)
        return bool(re.fullmatch(re.escape(name) + r'(?:<|>=)0?\.5', test))

    hints = []
    for row in proposals:
        code = row.get('formula') or ''
        items = tokens(code)
        names = [t[0] for t in items]
        for i, token in enumerate(items):
            if (i < 2 or names[i-1:i+4] != ['=', 'rank', '(', 'if_else', '(']
                    or items[i-2].lastgroup != 'name'):
                continue
            rank, end = call_arguments(items, i)
            gate, gate_end = call_arguments(items, i+2)
            if (len(rank) != 1 or len(gate) != 3 or gate[2].lower() != 'nan'
                    or code[gate_end:end].strip() != ')' or not code[end:].lstrip().startswith(';')):
                continue
            match = re.fullmatch(r'([A-Za-z_]\w*)!=0', gate[0])
            name = names[i-2]
            raw = name + 'r'
            if not match or names.count(name) != 2 or raw in names:
                continue
            event = match[1]
            for j in range(i+3, len(items)):
                if names[j] != 'if_else' or items[j].start() <= end:
                    continue
                args, _ = call_arguments(items, j)
                if len(args) != 3 or args[1:] != [event, '0'] or not threshold(args[0], name):
                    continue
                start = items[i-2].start()
                after = f'{raw}={code[token.start():end]}; {name}=if_else({event}==0,0,{raw})'
                candidate = code[:start] + after + code[end:]
                count = operator_count(candidate)
                hints.append(dict(id=row['id'], signal=event, rank=name, before=code[start:end],
                                  after=after, operatorsAfter=count, withinLimit=count <= LIMIT,
                                  proposedFormula=candidate))
                break
    return hints


def masked_event_hints(proposals):
    """Preview a zero outside the event before testing a masked signal's sign."""
    from brain_formula_preflight import tokens, operator_count, LIMIT

    hints = []
    for row in proposals:
        code = row.get('formula') or ''
        items = tokens(code)
        masked = {}
        for i,t in enumerate(items[:-1]):
            if t[0]!='if_else' or items[i+1][0]!='(':
                continue
            args,end = call_arguments(items,i)
            if len(args)!=3:
                continue
            test,yes,no = args
            if (i>=2 and items[i-1][0]=='=' and re.fullmatch(r'\w+', test)
                    and no.lower()=='nan' and code[end:].lstrip().startswith(';')):
                masked[items[i-2][0]] = test
            if no!='0':
                continue
            m = re.fullmatch(r'and\((\w+),((\w+)\*[\w()+*/.-]+)(>=|<=)0\)',test)
            if not m or masked.get(m[3])!=m[1]:
                continue
            opposite = '<' if m[4]=='>=' else '>'
            replacement = f'if_else({m[1]},if_else({m[2]}{opposite}0,0,{yes}),0)'
            candidate = code[:t.start()]+replacement+code[end:]
            count = operator_count(candidate)
            hints.append(dict(id=row['id'],signal=m[3],gate=m[1],before=code[t.start():end],
                              after=replacement,operatorsAfter=count,withinLimit=count<=LIMIT,
                              proposedFormula=candidate))
    return hints


def sub_universe(metrics):
    check = next((c for c in metrics.get('checks', []) if c.get('name') == 'LOW_SUB_UNIVERSE_SHARPE'), None)
    if check and check.get('value') is not None and check.get('limit') is not None:
        value, limit = check['value'], check['limit']
        return {'subSharpe': value, 'subLimit': limit, 'subMargin': round(value - limit, 7)}
    return {}


def window_changes(base, changed):
    """Match receipts differing only in explicit lookbacks of two-argument time-series calls."""
    from brain_formula_preflight import tokens
    old, new = ([t[0] for t in tokens(d.get('regular', {}).get('code', ''))] for d in (base, changed))
    if len(old) != len(new) or not base.get('settings') or base['settings'] != changed.get('settings'):
        return []
    windows = {'ts_mean', 'ts_sum', 'ts_std_dev', 'ts_delta', 'ts_delay', 'ts_count_nans',
               'ts_rank', 'ts_arg_max', 'ts_av_diff', 'ts_backfill', 'ts_decay_linear', 'ts_scale'}
    stack, result = [], []
    for i, (a, b) in enumerate(zip(old, new)):
        if a != b:
            if not (stack and stack[-1][0] in windows and stack[-1][1] == 1
                    and old[i-1] == ',' and old[i+1:i+2] == [')'] and a.isdigit() and b.isdigit()):
                return []
            result.append({'operator': stack[-1][0], 'baseDays': int(a), 'newDays': int(b)})
        elif a == '(':
            stack.append([old[i-1] if i else '', 0])
        elif a == ',' and stack:
            stack[-1][1] += 1
        elif a == ')' and stack:
            stack.pop()
    return result


def matched_receipt(job):
    if job.get('state') == 'complete':
        return job.get('detail') or {}
    if job.get('admission') and job.get('state') in ('duplicate', 'platform_reused'):
        from brain_idea_observation import measured
        return measured(job) or {}
    return {}


def hypothesis_groups(jobs, selected):
    """Show each recorded prediction alongside the versions that tested it in this family."""
    groups = {}
    for job in selected:
        if job.get('family') and job.get('prediction'):
            key = (job.get('referenceState'), job['family'], job['prediction'])
            groups.setdefault(key, {'family': job['family'], 'prediction': job['prediction'],
                                    'versions': []})
    for job in jobs:
        key = (job.get('referenceState'), job.get('family'), job.get('prediction'))
        if key not in groups:
            continue
        item = {k: job[k] for k in ('id', 'role', 'test', 'parent', 'state', 'duplicateOf')
                if job.get(k)}
        decision = job.get('admission') or {}
        if decision:
            item['admission'] = {k: decision[k] for k in ('status', 'reason') if decision.get(k)}
        if detail := matched_receipt(job):
            stats = detail['is']
            if job['state'] != 'complete':
                item['source'] = 'archived'
            item.update(alpha=detail['id'], neutralization=detail.get('settings', {}).get('neutralization'),
                        sharpe=stats.get('sharpe'), returns=stats.get('returns'), **sub_universe(stats))
        groups[key]['versions'].append(item)
    return list(groups.values())


def brief(entry):
    """First read for a research decision, without repeated payloads and pair histories."""
    rows = entry['versions'] + entry['referencedVersions']
    by_id = {(j.get('referenceState'), j['id']): j for j in rows}
    predictions = list(dict.fromkeys(j['prediction'] for j in rows if j.get('prediction')))

    def measured(job):
        if detail := matched_receipt(job):
            return detail
        history = job.get('returnedDetail') or {}
        if job.get('state') == 'duplicate' and history.get('id') == job.get('duplicateOf'):
            return history
        return {}

    def row(job):
        detail = measured(job)
        metrics = detail.get('is') or {}
        admission = job.get('admission') or {}
        progress = (job.get('progress') or {}).get('body') or {}
        item = {k: job[k] for k in ('id', 'state', 'role', 'parent', 'test', 'controlAlpha',
                                    'directParent', 'duplicateOf', 'disposition', 'referenceState',
                                    'enhancementTodoSource') if job.get(k)}
        if job.get('prediction'):
            item['predictionIndex'] = predictions.index(job['prediction'])
        if detail:
            item.update(alpha=detail.get('id'), grade=detail.get('grade'),
                        **{k: metrics.get(k) for k in ('sharpe', 'fitness', 'returns',
                                                      'drawdown', 'turnover', 'longCount', 'shortCount')})
            if job.get('consultantProfile'):
                item['consultantProfile'] = job['consultantProfile']
            sub = sub_universe(metrics)
            if sub:
                item['subMargin'] = sub['subMargin']
            if job['state'] in ('duplicate', 'platform_reused'):
                item['source'] = 'archived'
            else:
                source = job.get('enhancementTodoSource') or job.get('referenceState')
                parent = measured(by_id.get((source, job.get('parent')), {}))
                if parent and parent['id'] != detail['id']:
                    if not detail.get('settings') or detail['settings'] != parent.get('settings'):
                        item['parentComparison'] = '设置不同或缺失'
                    else:
                        old = parent['is']
                        windows = window_changes(parent, detail)
                        if windows:
                            item['windowChanges'] = windows
                        item['changeVsParent'] = {
                            k: round(metrics[k] - old[k], 7)
                            for k in ('sharpe', 'returns', 'drawdown', 'turnover')
                            if metrics.get(k) is not None and old.get(k) is not None}
                        prior = sub_universe(old)
                        if sub and prior:
                            item['changeVsParent'].update({k: round(sub[k] - prior[k], 7) for k in sub})
            item['checks'] = [c for c in metrics.get('checks', [])
                              if c.get('result') in ('FAIL', 'WARNING')
                              or c.get('name') == 'LOW_SUB_UNIVERSE_SHARPE']
        if isinstance(progress, dict) and progress.get('message'):
            item['message'] = progress['message']
            hint = missing_guard_hint(job)
            if hint:
                item['missingGuardSuggestion'] = hint
        if admission:
            item['admission'] = {k: admission[k] for k in ('status', 'reason', 'failedChecks')
                                 if admission.get(k)}
            conflicts = [p for p in admission.get('pairs', []) if p.get('allowed') is False]
            if conflicts:
                item['conflicts'] = [{k: p.get(k) for k in ('against', 'r', 'requiredSharpe')}
                                     for p in conflicts]
        return item

    return {**{k: entry[k] for k in ('family', 'state', 'notes', 'question', 'waitingParents',
                                      'referencesOutsideState')},
            'predictions': predictions,
            'openEnhancements': [j['id'] for j in entry['enhancementTodos']],
            'versions': [row(j) for j in entry['versions']],
            'referencedVersions': [row(j) for j in entry['referencedVersions']]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('family', help='Exact family name of the current Idea')
    parser.add_argument('--state', type=Path, help='Local results-state.json')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--brief', action='store_true', help='Show metrics, checks and conflicts only')
    mode.add_argument('--preview', type=Path, help='Check a draft for unit conflicts and repeated warnings')
    mode.add_argument('--compare', nargs=2, metavar=('BASE', 'NEW'), help='Compare measured version IDs')
    parser.add_argument('--pnl-dir', type=Path, action='append', default=[],
                        help='Directory of local daily-pnl receipts named by Alpha ID')
    args = parser.parse_args()
    try:
        state = (args.state or family_state(args.family)).resolve()
        if args.preview:
            proposals = json.loads(args.preview.read_text(encoding='utf-8-sig'))
            if not proposals or any(row['family'] != args.family for row in proposals):
                raise ValueError('Provide a nonempty draft batch for this family only')
            jobs = json.loads(state.read_text(encoding='utf-8-sig'))
            feedback = {'family': args.family, 'priorGuardWarnings': recurring_guards(jobs, proposals),
                        'signComparisonHints': sign_comparisons(proposals),
                        'linkedSignControls': linked_sign_controls(proposals),
                        'maskedEventHints': masked_event_hints(proposals),
                        'eventRankHints': event_rank_hints(proposals),
                        'holdPeriodControls': hold_period_controls(proposals),
                        'rawBucketPreviews': raw_bucket_previews(jobs, proposals),
                        'oppositeGroupHints': opposite_group_hints(proposals),
                        'historyConcentrations': history_concentrations(jobs, proposals)}
        else:
            feedback = read_feedback(state, args.family)
        if args.brief:
            feedback = brief(feedback)
        elif args.compare:
            from brain_idea_evidence import compare_jobs
            rows = feedback['versions'] + feedback['referencedVersions']
            versions = []
            for name in args.compare:
                matches = [j for j in rows if j['id'] == name]
                if len(matches) != 1:
                    raise ValueError(f'{name}: expected one version in this family or its references')
                versions.append(matches[0])
            local = Path(feedback['state']).parent / 'daily-pnl'
            feedback = compare_jobs(*versions, [local, *args.pnl_dir])
            feedback['hypotheses'] = hypothesis_groups(rows, versions)
    except (FileNotFoundError, ValueError) as error:
        parser.exit(1, f'{error}\n')
    print(json.dumps(feedback, ensure_ascii=False))


if __name__ == '__main__':
    main()
