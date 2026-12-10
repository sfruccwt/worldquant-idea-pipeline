"""Shared, persistent opening scheduler for independent Idea research (V3)."""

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

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STATE = ROOT / 'output/idea-v3-opening/openings.json'
DEFAULT_INVENTORY = ROOT / 'output/level1-materials/inventory.json'
DEFAULT_INDEX = ROOT / 'output/level1-materials/idea-theme-index.json'
THEMES = Path(__file__).with_name('brain-idea-themes.json')
QUALITY = {'EXCELLENT', 'SPECTACULAR'}
UNSETTLED = {'planned', 'throttled', 'sending', 'uncertain', 'unresolved', 'running', 'awaiting_detail'}


def read(path, default=None):
    return json.loads(path.read_text(encoding='utf-8-sig')) if path.is_file() else default


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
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
def transaction(state_path):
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
            state = read(state_path, empty_state())
            yield state
            write(state_path, state)
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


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


def unfinished(workdir, family=None):
    jobs = campaign_results(workdir)
    if family is not None:
        jobs = [job for job in jobs if job['family'] == family]
    checkpoint = read(Path(workdir) / 'checkpoint.json', {})
    completed = checkpoint.get('phase') == 'completed'
    unsettled_states = UNSETTLED - {'planned', 'throttled'} if completed else UNSETTLED
    active = [job['id'] for job in jobs if job.get('state') in unsettled_states]
    pending = []
    for job in jobs:
        if job.get('state') not in {'complete', 'duplicate', 'platform_reused'}:
            continue
        detail = job.get('detail') or job.get('returnedDetail') or {}
        if detail.get('grade') in QUALITY and (job.get('admission') or {}).get('status') in (None, 'pending', 'ineligible'):
            pending.append(job['id'])
    waiting = [] if completed else checkpoint.get('waitingParents', [])
    waiting = [item['id'] for item in waiting if family is None or item['family'] == family]
    unregistered = []
    if family is not None and not completed:
        registered = {job['id'] for job in jobs}
        for batch in Path(workdir).glob('batch-*.json'):
            unregistered.extend(row['id'] for row in read(batch, [])
                                if row['family'] == family and row['id'] not in registered)
    return list(dict.fromkeys(active + pending + waiting + unregistered))



def deferred_queue(state, preferred_workdir):
    """Claim a settled family's todo once, even when its original worker is finished."""
    claimed = {(workdir_key(item.get('todoWorkdir', item['workdir'])), item['todo']['id'])
               for item in state['openings']
               if item.get('source') == 'enhancementTodo' and item['phase'] != 'closed'}
    outstanding, available = [], []
    for path in state['campaigns']:
        active = current(state, path)
        completed = read(Path(path) / 'checkpoint.json', {}).get('phase') == 'completed'
        for todo in campaign_todos(path):
            outstanding.append((path, todo))
            if (workdir_key(path), todo['id']) in claimed:
                continue
            if active and active.get('family') == todo['family'] and not completed:
                continue
            available.append((path, todo))
    available.sort(key=lambda pair: workdir_key(pair[0]) != workdir_key(preferred_workdir))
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
    if pending := unfinished(workdir):
        return {'phase': 'waitingForResults', 'versions': pending}
    opening = {'id': len(state['openings']) + 1, 'workdir': str(workdir),
               'phase': 'offered', 'offeredAt': now()}
    outstanding, available = deferred_queue(state, workdir)
    if available:
        source_dir, todo = available[0]
        opening.update(source='enhancementTodo', todo=todo, todoWorkdir=source_dir)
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


def begin(state, workdir, family, alpha=None):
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
    if pending := unfinished(workdir, opening.get('family')):
        raise ValueError(f'Settle the active research first: {pending}')
    if opening['source'] == 'enhancementTodo':
        path = Path(opening.get('todoWorkdir', opening['workdir'])) / 'enhancement-decisions.json'
        decisions = read(path, {})
        decisions[opening['todo']['id']] = {'decision': 'close', 'reason': reason.strip(),
                                           'researchWorkdir': opening['workdir'], 'family': opening.get('family'),
                                           'openingId': opening['id']}
        write(path, decisions)
    opening.update(phase='closed', closedAt=now(), reason=reason.strip())
    return opening


def card(material):
    return {key: material[key] for key in ('alpha', 'title', 'prediction', 'testedFormula', 'grade', 'metrics') if key in material}


def describe(opening, materials):
    result = dict(opening)
    if opening.get('theme'):
        config = read(THEMES)
        result['themeDefinition'] = next(theme for theme in config['themes'] if theme['id'] == opening['theme'])
        if opening['source'] == 'autonomous':
            result['prompt'] = config['autonomousPrompt']
    if opening.get('phase') == 'offered' and opening.get('source') == 'existingAlpha':
        result['candidates'] = [card(materials[alpha]) for alpha in opening['offeredAlphaIds'] if alpha in materials]
    if opening.get('phase') == 'researching' and opening.get('selectedAlpha'):
        result['selectedMaterial'] = materials[opening['selectedAlpha']]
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
    finish = commands.add_parser('close')
    finish.add_argument('--reason', required=True)
    args = parser.parse_args()
    try:
        materials, pools = load_catalog(args.inventory, args.theme_index)
        if args.action == 'status':
            result = current(read(args.state, empty_state()), args.workdir)
            result = describe(result, materials) if result else {'phase': 'ready'}
        else:
            with transaction(args.state) as state:
                if args.action == 'claim':
                    opening = claim(state, args.workdir, pools)
                elif args.action == 'begin':
                    opening = begin(state, args.workdir, args.family, args.alpha)
                else:
                    opening = close(state, args.workdir, args.reason)
                result = describe(opening, materials)
    except (ValueError, FileNotFoundError) as error:
        parser.exit(1, f'{error}\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
