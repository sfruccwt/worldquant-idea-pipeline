"""Shared, persistent opening scheduler for independent Idea research (V4)."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from errno import EDEADLK
import json
import math
import msvcrt
import os
from pathlib import Path
import random
import time

from brain_idea_feedback import enhancement_todos

from brain_data import ROOT
from brain_consultant import coverage, scope
DEFAULT_STATE = ROOT / 'output/idea-v4-opening/openings.json'
DEFAULT_INVENTORY = ROOT / 'output/level1-materials/inventory.json'
DEFAULT_INDEX = ROOT / 'output/level1-materials/idea-theme-index.json'
THEMES = Path(__file__).with_name('brain-idea-themes.json')
UNSETTLED = {'planned', 'throttled', 'sending', 'uncertain', 'unresolved', 'running', 'awaiting_detail'}


def read(path, default=None):
    return json.loads(path.read_text(encoding='utf-8-sig')) if path.is_file() else default


def write(path, value, *, indent=2):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=indent), encoding='utf-8')
    for attempt in range(20):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(.05)


def now():
    return datetime.now(timezone.utc).isoformat()


def empty_state():
    return {'themeCycle': 0, 'themesRemaining': [], 'lastTheme': None,
            'nextSource': 'autonomous', 'alphaPools': {}, 'campaigns': [], 'openings': []}


@contextmanager
def locked_state(state_path):
    state_path.parent.mkdir(parents=True, exist_ok=True)
    with state_path.with_suffix('.lock').open('a+b') as lock:
        lock.seek(0)
        while True:
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
                break
            except OSError as error:
                if error.errno != EDEADLK:
                    raise
        try:
            yield read(state_path, empty_state())
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


@contextmanager
def transaction(state_path):
    with locked_state(state_path) as state:
        yield state
        write(state_path, state)


def workdir_key(workdir):
    return os.path.normcase(str(Path(workdir).resolve()))


def current(state, workdir):
    key = workdir_key(workdir)
    return next((item for item in reversed(state['openings'])
                 if workdir_key(item['workdir']) == key and item['phase'] != 'closed'), None)


def active_assignment(state_path, workdir):
    opening = current(read(Path(state_path), empty_state()), workdir)
    return opening if opening and opening['phase'] == 'researching' else None


def load_catalog(inventory_path, index_path):
    inventory = read(inventory_path)
    index = read(index_path)
    if inventory is None or index is None:
        raise ValueError('The local level-1 inventory and economic theme index must both exist')
    materials = {row['alpha']: row for row in inventory['materials'].values()}
    pools = {theme['id']: [] for theme in read(THEMES)['themes']}
    seen = set()
    for item in index['items']:
        alpha, theme = item['alpha'], item.get('theme')
        if alpha in seen:
            raise ValueError(f'Duplicate Alpha in theme index: {alpha}')
        seen.add(alpha)
        if theme is None or alpha not in materials:
            continue
        if theme not in pools:
            raise ValueError(f'Unknown economic theme {theme} for {alpha}')
        material = materials[alpha]
        if material.get('testedFormula') and material.get('request', {}).get('settings'):
            pools[theme].append(alpha)
    return materials, pools


def draw_theme(state, rng):
    if not state['themesRemaining']:
        queue = [theme['id'] for theme in read(THEMES)['themes']]
        rng.shuffle(queue)
        if len(queue) > 1 and queue[0] == state['lastTheme']:
            swap = rng.randrange(1, len(queue))
            queue[0], queue[swap] = queue[swap], queue[0]
        state['themesRemaining'] = queue
        state['themeCycle'] += 1
    theme = state['themesRemaining'].pop(0)
    state['lastTheme'] = theme
    return theme


def balanced_groups(alphas, rng):
    """Small pools are presented whole; larger pools have balanced groups near ten."""
    shuffled = list(alphas)
    rng.shuffle(shuffled)
    if not shuffled:
        return []
    count = 1 if len(shuffled) <= 11 else math.ceil(len(shuffled) / 10)
    size, extra = divmod(len(shuffled), count)
    groups, offset = [], 0
    for index in range(count):
        end = offset + size + (index < extra)
        groups.append(shuffled[offset:end])
        offset = end
    return groups


def draw_group(state, theme, eligible, rng):
    pool = state['alphaPools'].setdefault(str(theme), {'groupsRemaining': [], 'used': [], 'cycle': 0})
    eligible = list(dict.fromkeys(eligible))
    held = {alpha for item in state['openings']
            if item.get('theme') == theme and item['phase'] != 'closed'
            for alpha in (item.get('offeredAlphaIds', []) if item['phase'] == 'offered'
                          else [item.get('selectedAlpha')])}
    allowed = set(eligible) - held
    used = set(pool['used'])
    # Keep the remaining group order across resume. Retired/selected entries no longer appear.
    groups = [[alpha for alpha in group if alpha in allowed - used]
              for group in pool['groupsRemaining']]
    pool['groupsRemaining'] = [group for group in groups if group]
    if not allowed:
        return [], pool['cycle']
    if not pool['groupsRemaining']:
        remaining = [alpha for alpha in eligible if alpha in allowed - used]
        if not remaining:
            if set(eligible) - used:
                return [], pool['cycle']
            pool['used'] = []
            remaining = [alpha for alpha in eligible if alpha in allowed]
        pool['groupsRemaining'] = balanced_groups(remaining, rng)
        pool['cycle'] += 1
    return pool['groupsRemaining'].pop(0), pool['cycle']


def campaign_results(workdir):
    return read(Path(workdir) / 'results-state.json', [])


def campaign_todos(workdir):
    workdir = Path(workdir)
    return enhancement_todos(campaign_results(workdir), read(workdir / 'enhancement-decisions.json', {}))


def measured_result(job):
    if job['state'] == 'complete':
        return job.get('detail')
    if job['state'] in {'duplicate', 'platform_reused'}:
        from brain_parallel_reserve import policy
        research = policy().tools.evidence.research
        detail = job.get('returnedDetail')
        if (detail and detail.get('is')
                and research.actual_key(detail) == research.request_key(job['request'])):
            return detail
    return None


def admission_pending(job):
    detail = measured_result(job)
    if not detail or not scope(detail.get('settings', {})) or detail.get('type') != 'REGULAR':
        return False
    previous = job.get('admission') or {}
    return (previous.get('status') in (None, 'pending')
            or previous.get('status') == 'ineligible')


REVIEW_AT = 30
HARD_LIMIT = 60


def budget(opening, jobs):
    family = opening['family']
    own = [r for r in jobs if r.get('family') == family]
    used = opening.get('carried', 0) + sum(r['state'] == 'complete' for r in own)
    live = sum(r['state'] in UNSETTLED - {'planned', 'throttled'} for r in own)
    reviewed = bool(opening.get('review'))
    boundary = HARD_LIMIT if reviewed else REVIEW_AT
    return dict(used=used, inflight=live, remaining=max(0, boundary - used - live),
                reviewDue=not reviewed and REVIEW_AT <= used < HARD_LIMIT,
                exhausted=used >= HARD_LIMIT, limit=HARD_LIMIT)


def review(state, workdir, reason):
    item = current(state, workdir)
    if not item or item['phase'] != 'researching' or not reason.strip():
        raise ValueError('记录继续研究的假说与可改变决策的对照')
    info = budget(item, campaign_results(workdir))
    if not info['reviewDue'] or info['inflight']:
        raise ValueError('只在中期复核点且在途已结清时允许续题')
    item['review'] = dict(at=now(), reason=reason.strip(), used=info['used'])
    return item


def unfinished(workdir, family=None, *, discard_queue=False, closed=()):
    jobs = campaign_results(workdir)
    if family is not None:
        jobs = [job for job in jobs if job['family'] == family]
    checkpoint = read(Path(workdir) / 'checkpoint.json', {})
    completed = discard_queue or checkpoint.get('phase') == 'completed'
    unsettled_states = UNSETTLED - {'planned', 'throttled'} if completed else UNSETTLED
    active = [job['id'] for job in jobs if job.get('state') in unsettled_states
              and not (job.get('family') in closed and job['state'] in {'planned', 'throttled'})]
    pending = [job['id'] for job in jobs if admission_pending(job)
               and not (job.get('admission') or {}).get('coexistenceChecked')]
    waiting = [] if completed else checkpoint.get('waitingParents', [])
    waiting = [item['id'] for item in waiting if item['family'] not in closed and (family is None or item['family'] == family)]
    unregistered = []
    if family is not None and not completed:
        registered = {job['id'] for job in jobs}
        for batch in Path(workdir).glob('batch-*.json'):
            unregistered.extend(row['id'] for row in read(batch, [])
                                if row['family'] == family and row['id'] not in registered)
    return list(dict.fromkeys(active + pending + waiting + unregistered))



def deferred_queue(state, preferred_workdir):
    """Claim a settled family's todo once, even when its original worker is finished."""
    from brain_parallel_reserve import policy
    research = policy().tools.evidence.research
    by_path = {path: campaign_results(path) for path in state['campaigns']}
    seen, done = set(), set()
    candidates, outstanding = [], []

    def identities(job):
        keys = {('alpha', job.get('alpha') or job['admission']['alpha'])}
        if job.get('request'):
            keys.add(('request', research.request_key(job['request'])))
        return keys

    spent, active_roots = {}, set()
    roots = {}
    for item in state['openings']:
        root = item.get('budgetRoot', item['id'])
        if item['phase'] != 'closed':
            active_roots.add(root)
        if not item.get('family'):
            continue
        roots[workdir_key(item['workdir']), item['family']] = root
    for path, jobs in by_path.items():
        key = workdir_key(path)
        for job in jobs:
            root = roots.get((key, job['family']))
            if root is not None and job['state'] == 'complete':
                spent[root] = spent.get(root, 0) + 1
        decisions = read(Path(path) / 'enhancement-decisions.json', {})
        for job in jobs:
            if ((job.get('admission') or {}).get('status') == 'admitted'
                    or decisions.get(job['id'], {}).get('decision') == 'close'):
                done.update(identities(job))
        by_id = {job['id']: job for job in jobs}
        for todo in enhancement_todos(jobs, decisions):
            candidates.append((path, todo, identities(by_id[todo['id']])))
    for item in state['openings']:
        if item.get('source') == 'enhancementTodo' and item['phase'] != 'closed':
            _, parent = todo_parent(item)
            seen.update(identities(parent))
            outstanding.append((item['workdir'], item['todo']))
    available = []
    candidates.sort(key=lambda row: workdir_key(row[0]) != workdir_key(preferred_workdir))
    for path, todo, keys in candidates:
        if keys & (seen | done):
            continue
        root = roots.get((workdir_key(path), todo['family']))
        if root is not None:
            if spent.get(root, 0) >= HARD_LIMIT:
                continue
            todo = dict(todo, budgetRoot=root, carried=spent.get(root, 0))
            if root in active_roots:
                outstanding.append((path, todo))
                continue
        seen.update(keys)
        outstanding.append((path, todo))
        active = current(state, path)
        if active and active.get('family') == todo['family']:
            if read(Path(path) / 'checkpoint.json', {}).get('phase') != 'completed':
                continue
        available.append((path, todo))
    return outstanding, available


def todo_parent(opening):
    source = Path(opening.get('todoWorkdir', opening['workdir']))
    return source, next(job for job in campaign_results(source) if job['id'] == opening['todo']['id'])


def claim(state, workdir, pools, rng=random):
    workdir = Path(workdir).resolve()
    if saved := current(state, workdir):
        return saved
    if workdir_key(workdir) not in {workdir_key(path) for path in state['campaigns']}:
        state['campaigns'].append(str(workdir))
    checkpoint = read(workdir / 'checkpoint.json', {})
    if checkpoint.get('phase') == 'completed':
        return {'phase': 'completed', 'workdir': str(workdir)}
    closed = {x.get('family') for x in state['openings'] if x['phase'] == 'closed'
              and x.get('closedBudget') and workdir_key(x['workdir']) == workdir_key(workdir)}
    if pending := unfinished(workdir, closed=closed):
        return {'phase': 'waitingForResults', 'versions': pending}
    opening = {'id': len(state['openings']) + 1, 'workdir': str(workdir),
               'phase': 'offered', 'offeredAt': now()}
    outstanding, available = deferred_queue(state, workdir)
    if available:
        source_dir, todo = available[0]
        opening.update(source='enhancementTodo', todo=todo, todoWorkdir=source_dir)
        if 'budgetRoot' in todo:
            root = todo['budgetRoot']
            opening.update(budgetRoot=root, carried=todo['carried'])
            for prior in state['openings']:
                if prior.get('budgetRoot', prior['id']) == root and prior.get('review'):
                    opening['review'] = prior['review']
    else:
        if outstanding:
            return {'phase': 'waitingForEnhancementTodos', 'workdirs': list(dict.fromkeys(path for path, _ in outstanding))}
        theme = draw_theme(state, rng)
        source = state['nextSource']
        candidates, group_cycle = [], None
        if source == 'existingAlpha':
            candidates, group_cycle = draw_group(state, theme, pools.get(theme, []), rng)
            if not candidates:
                source = 'autonomous'
        state['nextSource'] = 'existingAlpha' if source == 'autonomous' else 'autonomous'
        opening.update(source=source, theme=theme, themeCycle=state['themeCycle'],
                       offeredAlphaIds=candidates, groupCycle=group_cycle,
                       fallback='noClassifiedAlpha' if source == 'autonomous' and group_cycle is not None else None)
    workdir.mkdir(parents=True, exist_ok=True)
    state['openings'].append(opening)
    return opening


def begin(state, workdir, family, alpha=None, materials=None):
    opening = current(state, workdir)
    if not opening:
        raise ValueError('Claim an opening before beginning a research family')
    family = family.strip()
    if not family:
        raise ValueError('Research family must be nonempty')
    if opening['phase'] == 'researching':
        if opening['family'] != family or opening.get('selectedAlpha') != alpha:
            raise ValueError('This executor already has an active research family')
        return opening
    if any(item.get('family') == family and workdir_key(item['workdir']) == workdir_key(workdir)
           for item in state['openings'] if item is not opening) or any(job['family'] == family for job in campaign_results(workdir)):
        raise ValueError('Use a new family for the new research opening')
    if opening['source'] == 'existingAlpha':
        if alpha not in opening['offeredAlphaIds']:
            raise ValueError('Select exactly one Alpha from the offered group')
        state['alphaPools'][str(opening['theme'])]['used'].append(alpha)
        opening['selectedAlpha'] = alpha
        if materials is not None:
            row = materials[alpha]
            opening['baselineRequest'] = {**row['request'], 'regular': row['testedFormula']}
    elif alpha is not None:
        raise ValueError('This opening does not require selection of an existing Alpha')
    opening.update(phase='researching', family=family, beganAt=now())
    return opening


def close(state, workdir, reason):
    opening = current(state, workdir)
    if not opening:
        raise ValueError('There is no opening to close')
    if not reason.strip():
        raise ValueError('Record a concrete reason for closing this research')
    info = budget(opening, campaign_results(workdir)) if opening.get('family') else {}
    capped = info.get('exhausted') or info.get('reviewDue')
    if pending := unfinished(workdir, opening.get('family'), discard_queue=capped):
        raise ValueError(f'Settle the active research first: {pending}')
    if opening['source'] == 'enhancementTodo':
        path = Path(opening.get('todoWorkdir', opening['workdir'])) / 'enhancement-decisions.json'
        decisions = read(path, {})
        decisions[opening['todo']['id']] = {'decision': 'close', 'reason': reason.strip(),
                                           'researchWorkdir': opening['workdir'], 'family': opening.get('family'),
                                           'openingId': opening['id']}
        write(path, decisions)
    if info:
        opening['closedBudget'] = info
    opening.update(phase='closed', closedAt=now(), reason=reason.strip())
    return opening


def card(material):
    return {key: material[key] for key in ('alpha', 'title', 'prediction', 'testedFormula', 'grade', 'metrics') if key in material}


def describe(opening, materials):
    result = dict(opening)
    if opening.get('phase') == 'researching':
        result['budget'] = budget(opening, campaign_results(opening['workdir']))
    if opening.get('theme'):
        config = read(THEMES)
        result['themeDefinition'] = next(theme for theme in config['themes'] if theme['id'] == opening['theme'])
        if opening['source'] == 'autonomous':
            result['prompt'] = config['autonomousPrompt']
    if opening.get('phase') == 'offered' and opening.get('source') == 'existingAlpha':
        result['candidates'] = [card(materials[alpha]) for alpha in opening['offeredAlphaIds'] if alpha in materials]
    if opening.get('phase') == 'researching' and opening.get('selectedAlpha'):
        row = materials[opening['selectedAlpha']]
        result['selectedMaterial'] = {**row, 'request': {**row['request'], 'regular': row['testedFormula']}}
    if opening.get('source') == 'enhancementTodo' and opening['phase'] != 'closed':
        _, result['parentVersion'] = todo_parent(opening)
    return result


def validate_proposal(opening, proposal, jobs):
    if proposal['family'] != opening['family']:
        raise ValueError('Proposal does not belong to the claimed research family')
    family_jobs = [job for job in jobs if job['family'] == opening['family']]
    if not family_jobs and not str(proposal.get('prediction') or '').strip():
        raise ValueError(f"Missing economic prediction for {proposal['id']}")
    todo = opening.get('todo')
    if todo:
        has_parent = any(job['family'] == opening['family'] and job.get('enhancementTodo') == todo['id']
                         for job in jobs)
        if not has_parent or proposal.get('enhancementTodo'):
            if proposal.get('parent') != todo['id'] or proposal.get('enhancementTodo') != todo['id']:
                raise ValueError('The deferred opening must first address its claimed rejected direct parent')
    elif proposal.get('enhancementTodo'):
        raise ValueError('An independent opening cannot claim a different enhancement todo')
    metadata = {'openingId': opening['id'], 'openingSource': opening['source'], 'openingTheme': opening.get('theme'),
                'startingAlpha': opening.get('selectedAlpha') or (todo or {}).get('alpha')}
    if todo and proposal.get('enhancementTodo') and workdir_key(opening.get('todoWorkdir', opening['workdir'])) != workdir_key(opening['workdir']):
        metadata['enhancementTodoSource'] = str(Path(opening['todoWorkdir']) / 'results-state.json')
    return metadata


def opening_bank(workdir, state):
    if read(workdir / 'slot-allocation.json', {}).get('validationOnly'):
        if state.resolve().parent != workdir.resolve():
            raise ValueError('Validation needs an independent opening state in the run directory')
        return workdir / 'validation-bank'
    return None


def research_priorities(bank_path=None):
    from brain_parallel_reserve import reference
    from brain_consultant import pyramids, decision
    submitted, reserve = reference(current_idea=True, bank=bank_path)
    counts = coverage(submitted)
    bank = {}
    examples = {}
    for row in reserve:
        detail = row['detail']
        if scope(detail.get('settings', {})):
            checks = (detail.get('is') or {}).get('checks', [])
        else:
            replay = read(ROOT / 'output/idea-consultant-audit-20261218' / f"new-{row['alpha']}.json", {})
            if (not replay.get('verified') or replay.get('old') != row['alpha']
                    or not scope(replay.get('settings', {})) or decision(replay.get('check') or []) != 'passed'):
                continue
            detail = replay
            checks = replay['check']
        for name in pyramids(checks):
            bank[name] = bank.get(name, 0) + 1
        examples[detail.get('dateCreated') or row['alpha']] = checks
    recent = examples[max(examples)] if examples else []
    return {'submittedThisQuarter': dict(counts), 'oneShort': sorted(k for k,v in counts.items() if v == 2),
            'reserveByCategory': bank, 'latestThemeCheck': next(
                (x for x in recent if x['name'] == 'MATCHES_THEMES'), None),
            'focus': '按经济预测和直接对照选字段。金字塔统计仅供参考，类别数不限制研究入库。'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state', type=Path, default=DEFAULT_STATE)
    parser.add_argument('--workdir', type=Path, required=True)
    parser.add_argument('--inventory', type=Path, default=DEFAULT_INVENTORY)
    parser.add_argument('--theme-index', type=Path, default=DEFAULT_INDEX)
    commands = parser.add_subparsers(dest='action', required=True)
    commands.add_parser('claim')
    commands.add_parser('status')
    start = commands.add_parser('begin')
    start.add_argument('--family', required=True)
    start.add_argument('--alpha')
    commands.add_parser('review').add_argument('--reason', required=True)
    finish = commands.add_parser('close')
    finish.add_argument('--reason', required=True)
    args = parser.parse_args()
    try:
        bank = opening_bank(args.workdir, args.state)
        materials, pools = load_catalog(args.inventory, args.theme_index)
        if args.action == 'status':
            result = current(read(args.state, empty_state()), args.workdir)
            result = describe(result, materials) if result else {'phase': 'ready'}
        else:
            with transaction(args.state) as state:
                if args.action == 'claim':
                    opening = claim(state, args.workdir, pools)
                elif args.action == 'begin':
                    opening = begin(state, args.workdir, args.family, args.alpha, materials)
                elif args.action == 'review':
                    opening = review(state, args.workdir, args.reason)
                else:
                    opening = close(state, args.workdir, args.reason)
                result = describe(opening, materials)
                if args.action == 'claim':
                    result['consultant'] = research_priorities(bank)
    except (ValueError, FileNotFoundError) as error:
        parser.exit(1, f'{error}\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
