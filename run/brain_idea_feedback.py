"""Read one Idea's complete local simulation history and its researcher's round notes."""

import argparse
import json
from pathlib import Path
from urllib.parse import quote


def family_state(family):
    from brain_idea_opening import DEFAULT_STATE, read
    openings = read(DEFAULT_STATE, {}).get('openings', [])
    paths = {Path(item['workdir']) / 'results-state.json' for item in openings if item.get('family') == family}
    if len(paths) != 1:
        raise ValueError('Specify --state for an unregistered or ambiguous family')
    return paths.pop()
QUESTION = ('结合原 Idea、直接父版和历轮结果，这一轮最值得试什么，为什么？'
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
        if outcome.get('status') != 'rejected' or detail.get('grade') not in {'EXCELLENT', 'SPECTACULAR'}:
            continue
        issues = outcome.get('issues') or [outcome.get('reason', '')]
        if any(reason.startswith(('same_id ', 'same_formula_settings ')) for reason in issues):
            continue
        alpha = outcome['alpha']
        if alpha in seen:
            continue
        seen.add(alpha)
        decision = decisions.get(job['id']) or {}
        if decision.get('decision') == 'close' and str(decision.get('reason') or '').strip():
            continue
        todos[alpha] = {
            'id': job['id'], 'alpha': alpha, 'family': job['family'],
            'grade': detail['grade'], 'reason': outcome.get('reason'),
            'failedChecks': outcome.get('failedChecks', []),
            'conflicts': [pair for pair in outcome.get('pairs', []) if not pair.get('allowed')],
            'issues': issues,
            'followUps': [row['id'] for row in jobs if row.get('enhancementTodo') == job['id']],
        }
    return list(todos.values())


def feedback_entry(state_path, family):
    """The worker advertises this local entry without loading receipts again on each poll."""
    return {
        'family': family,
        'question': QUESTION,
        'state': str(state_path),
        'notes': str(state_path.parent / 'round-notes' / (quote(family, safe='') + '.md')),
    }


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('family', help='Exact family name of the current Idea')
    parser.add_argument('--state', type=Path, help='Local results-state.json')
    args = parser.parse_args()
    try:
        feedback = read_feedback((args.state or family_state(args.family)).resolve(), args.family)
    except (FileNotFoundError, ValueError) as error:
        parser.exit(1, f'{error}\n')
    print(json.dumps(feedback, ensure_ascii=False))


if __name__ == '__main__':
    main()
