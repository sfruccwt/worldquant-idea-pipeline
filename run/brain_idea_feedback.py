"""Read one Idea's complete local simulation history and its researcher's round notes."""

import argparse
import json
from pathlib import Path
from urllib.parse import quote


STATE = (Path(__file__).resolve().parents[1] / 'output'
         / 'alpha-idea-multi-agent-20261204' / 'results-state.json')
QUESTION = '结合原 Idea、直接父版和历轮结果，这一轮最值得试什么，为什么？'


def feedback_entry(state_path, family):
    """The worker advertises this local entry without loading receipts again on each poll."""
    return {
        'family': family,
        'question': QUESTION,
        'state': str(state_path),
        'notes': str(state_path.parent / 'round-notes' / (quote(family, safe='') + '.md')),
    }


def read_feedback(state_path, family):
    jobs = json.loads(state_path.read_text(encoding='utf-8-sig'))
    versions = [job for job in jobs if job['family'] == family]
    if not versions:
        raise ValueError(f'No registered versions for family {family!r} in {state_path}')
    entry = feedback_entry(state_path, family)
    notes = Path(entry['notes'])
    entry['roundNotes'] = notes.read_text(encoding='utf-8-sig') if notes.is_file() else ''
    entry['versions'] = versions
    # Earlier campaigns sometimes named an existing Alpha or a version in another family.
    by_id = {job['id']: job for job in jobs}
    by_alpha = {job['alpha']: job for job in jobs if job.get('alpha') and job.get('detail')}
    included = {job['id'] for job in versions}
    references = []
    missing = set()
    pending = list(versions)
    while pending:
        job = pending.pop()
        for key in ('parent', 'directParent', 'historicalParent', 'externalParentAlpha', 'controlAlpha', 'duplicateOf'):
            ref = job.get(key)
            if not ref:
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
    parser.add_argument('--state', type=Path, default=STATE, help='Local results-state.json')
    args = parser.parse_args()
    try:
        feedback = read_feedback(args.state.resolve(), args.family)
    except (FileNotFoundError, ValueError) as error:
        parser.exit(1, f'{error}\n')
    print(json.dumps(feedback, ensure_ascii=False))


if __name__ == '__main__':
    main()
