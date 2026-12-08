"""Keep the submission reserve available by research route."""

from pathlib import PurePosixPath


CURRENT_IDEA_RUNS = {
    'alpha-idea-mechanisms-20261201',
    'alpha-idea-mechanisms-20261201-next30',
    'alpha-idea-mechanism-first-20261202',
    'alpha-idea-multi-agent-20261204',
}

COMBINATION_FILE = '组合管线.json'
CURRENT_IDEA_FILE = '最新Idea管线.json'
HISTORICAL_FILE = '历史Idea及其他.json'
CATEGORY_FILES = (COMBINATION_FILE, CURRENT_IDEA_FILE, HISTORICAL_FILE)


def category(row):
    admission = row.get('reserveAdmission') or {}
    paths = [admission.get('report', ''), *(admission.get('sources') or [])]
    runs = {PurePosixPath(path.replace('\\', '/')).parent.name for path in paths if path}
    if admission.get('researchRoute') == 'currentIdea' or runs & CURRENT_IDEA_RUNS:
        return CURRENT_IDEA_FILE
    if row.get('members') or any(run.startswith(('alpha-combo-', 'combo-alpha-search-')) for run in runs):
        return COMBINATION_FILE
    return HISTORICAL_FILE


def write_categories(bank, rows, write):
    groups = {name: [] for name in CATEGORY_FILES}
    for row in rows:
        groups[category(row)].append(row)
    directory = bank / '分类'
    directory.mkdir(exist_ok=True)
    for name, group in groups.items():
        write(directory / name, group)
    return {name: len(group) for name, group in groups.items()}


if __name__ == '__main__':
    from brain_parallel_reserve import BANK, policy, reserve_transaction

    with reserve_transaction():
        rules = policy()
        print(write_categories(BANK, rules.read(BANK / 'representatives.json'), rules.write))
