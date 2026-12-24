"""Shared admission and submitted references for parallel BRAIN research."""

from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
from errno import EDEADLK
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
import msvcrt
from pathlib import Path

from brain_reserve_categories import CURRENT_IDEA_FILE, CURRENT_IDEA_RUNS, category, write_categories


from brain_data import OUTPUT
import brain_consultant as v4
import brain_prod_check as prod

PRIMARY_BANK = OUTPUT / 'alpha-submit-ready-40-20261121'
BANK = PRIMARY_BANK
BASIC_CHECKS = v4.BASIC

@lru_cache(maxsize=1)
def policy():
    spec = spec_from_file_location('brain_reserve_policy', Path(__file__).with_name('brain-submit-reserve.py'))
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    module.tools.evidence.research.FULL_WINDOW.update(v4.WINDOW)
    return module


@contextmanager
def reserve_transaction(bank=None):
    with ((bank or BANK) / 'reserve.lock').open('a+b') as lock:
        lock.seek(0)
        while True:
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
                break
            except OSError as error:
                if error.errno != EDEADLK:
                    raise
        try:
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def reference(*, current_idea=False, bank=None):
    rules = policy()
    bank = bank or BANK
    with reserve_transaction(bank):
        submitted = rules.read(bank / 'submitted-current.json')['body']['results']
        ids = {row['id'] for row in submitted}
        reserve = [row for row in rules.read(bank / 'representatives.json')
                   if row['alpha'] not in ids and (not current_idea or category(row) == CURRENT_IDEA_FILE)]
    return submitted, reserve


def read_submitted(get):
    rows = []
    while True:
        receipt = get('/users/self/alphas?status=ACTIVE&order=-dateSubmitted&limit=100&offset=' + str(len(rows)))
        page = receipt.get('body')
        if receipt.get('status') != 200 or not isinstance(page, dict) or not isinstance(page.get('results'), list):
            raise RuntimeError('BRAIN 已交名单暂不可用')
        results = page['results']
        rows.extend(results)
        if not page.get('next'):
            if len({row['id'] for row in rows}) != len(rows) or len(rows) != page['count']:
                raise RuntimeError('BRAIN 已交名单分页期间发生变化')
            return {**receipt, 'body': {**page, 'next': None, 'previous': None, 'results': rows}}
        if not results:
            raise RuntimeError('BRAIN 已交名单分页为空')


def curve(alpha, get=None):
    rules = policy()
    tools = rules.tools
    if tools.curve(alpha):
        return True
    # Another research worker may have stored the curve after this process started.
    folders = ('alpha-combo-parallel-*', 'alpha-idea-enhancement-parallel-*')
    paths = [BANK / 'daily-pnl' / f'{alpha}.json']
    for pattern in folders:
        paths.extend(path / 'daily-pnl' / f'{alpha}.json' for path in BANK.parent.glob(pattern))
    for path in paths:
        if path.is_file():
            tools.evidence._curves[alpha] = path
            return True
    return get is not None and tools.evidence.remember_curve(alpha, get(f'/alphas/{alpha}/recordsets/daily-pnl'))


def submitted_pair(job, other):
    rules = policy()
    pd = rules.tools.evidence.pd
    end = pd.Timestamp(job['detail']['settings']['endDate'])
    start = end - pd.DateOffset(years=4) + pd.Timedelta(days=1)
    pair = rules.tools.evidence.pair(job['alpha'], other['alpha'], str(start.date()), str(end.date()))
    return rules.exception(job, other, pair)


def coexistence_pair(job, other, group):
    if group == 'submitted':
        return submitted_pair(job, other), False
    rules = policy()
    raw = rules.tools.evidence.pair(job['alpha'], other['alpha'])
    result = rules.exception(job, other, raw)
    recent = submitted_pair(job, other)
    result['recentFourYears'] = {'r': recent['r'], 'days': recent['days'],
                                 'ifCandidateSecond': recent['allowed'],
                                 'ifReferenceSecond': rules.exception(other, job, recent)['allowed']}
    return result, rules.exception(other, job, raw)['allowed']


def idea_diagnostics(job, get=None):
    """Identify realized PnL overlap with the current Idea admission references."""
    submitted, active = reference(current_idea=True)
    alpha = job['alpha']
    references = [('submitted', {'alpha': row['id'], 'detail': row}) for row in submitted]
    references.extend(('reserve', row) for row in active)
    pairs, missing = [], []
    if not curve(alpha, get):
        missing.append(alpha)
    else:
        for group, other in references:
            other_id = other['alpha']
            if other_id == alpha:
                continue
            if not curve(other_id, get):
                missing.append(other_id)
                continue
            pair, reverse = coexistence_pair(job, other, group)
            if pair['r'] is None:
                missing.append(other_id)
            else:
                pairs.append({**pair, 'against': other_id, 'group': group,
                              'allowed': pair['allowed'] or reverse})
    pairs.sort(key=lambda pair: pair['r'], reverse=True)
    return {'alpha': alpha, 'referenceScope': 'submitted_and_current_idea',
            'nearest': pairs[0] if pairs else None,
            'conflicts': [pair for pair in pairs if not pair['allowed']],
            'pairs': pairs, 'missing': missing}


def sync_submitted(get):
    """Update references under the same lock used for research admissions."""
    rules = policy()
    snapshot_file = BANK / 'submitted-current.json'
    snapshot = read_submitted(get)
    submitted = snapshot['body']['results']
    ids = {row['id'] for row in submitted}
    previous = rules.read(snapshot_file)
    before = {row['id'] for row in previous['body']['results']}
    owners = {row['author'] for row in previous['body']['results']}
    if owners and {row['author'] for row in submitted} != owners:
        raise RuntimeError('BRAIN 已交名单来自不同账号')
    if not before.issubset(ids):
        raise RuntimeError('BRAIN 已交名单缺少此前确认的提交')
    target = BANK / 'representatives.json'
    old = rules.read(target)
    retired = set(ids)
    changed = ids - before
    known = {row['alpha']: row for row in old}
    newly_submitted = [
        {**known.get(row['id'], {}), 'alpha': row['id'], 'detail': row}
        for row in submitted if row['id'] in changed
    ]
    if newly_submitted:
        for row in old:
            if row['alpha'] in retired or category(row) != CURRENT_IDEA_FILE:
                continue
            for other in newly_submitted:
                if rules.hard_reason(row, other):
                    retired.add(row['alpha'])
                    break
                if not curve(row['alpha'], get) or not curve(other['alpha'], get):
                    raise RuntimeError('新提交成品的相关性证据尚未齐全')
                checked = submitted_pair(row, other)
                if checked['r'] is None:
                    raise RuntimeError('新提交成品与储备的共同日盈亏不足')
                if not checked['allowed']:
                    retired.add(row['alpha'])
                    break
    kept = [row for row in old if row['alpha'] not in retired]
    for row in kept:
        if 'reservePredecessors' in row:
            row['reservePredecessors'] = sorted(set(row['reservePredecessors']) - retired)
    if len(kept) != len(old):
        rules.write(target, kept)
        write_categories(BANK, kept, rules.write)
    if ids != before:
        rules.write(snapshot_file, snapshot)
    return submitted


def refresh_submitted(get):
    with reserve_transaction():
        return sync_submitted(get)


def improves(job, other):
    a, b = job['detail'], other['detail']
    return a['is']['sharpe'] > b['is']['sharpe'] and a['is']['fitness'] >= b['is']['fitness']


def admit(job, get, workdir, *, current_idea=False, mechanism_replacements=None, allow_platform_check=True, advisor_proof=None):
    """Publish a newly measured candidate, or record why it cannot enter."""
    if advisor_proof is not None or job.get('id','').startswith('V5-') or Path(workdir).name.startswith('alpha-idea-v5-'):
        from brain_v5_runtime import require_executor
        require_executor(workdir, 'admit', late=True)
    rules = policy()
    alpha = job['alpha']
    current_idea = current_idea or Path(workdir).name in CURRENT_IDEA_RUNS
    path = Path(workdir) / f'admission-{alpha}.json'
    root = BANK.parent.parent
    if not path.is_relative_to(root):
        root = BANK.resolve().parent.parent
    detail = job['detail']

    def record(status, **values):
        result = {'status': status, 'alpha': alpha,
                  **({'referenceScope': 'submitted_and_current_idea'} if current_idea else {}), **values}
        rules.write(path, result)
        return result

    if not current_idea or detail.get('type') != 'REGULAR' or not v4.scope(detail.get('settings', {})):
        return record('ineligible', reason='非顾问美股 D1 FULL 回执')
    rows = detail['is'].get('checks', [])
    simulation = v4.decision(rows, simulation=True)
    if simulation == 'rejected':
        return record('rejected', reason='模拟检查未通过',
                      failedChecks=[x for x in rows if x['result'] == 'FAIL' and x['name'] != 'REGULAR_SUBMISSION'])

    split = bool(job.get('reserveByAlpha'))
    if split and simulation != 'passed':
        return record('research_review', reason='模拟指标待核，保留警告原文',
                      simulationChecks=rows)

    if advisor_proof is not None:
        from brain_v5_advisor import record as confirmed_record, validate_new, verified
        if Path(workdir).name.startswith('alpha-idea-v5-r2-'):
            from brain_idea_checks import record as confirmed_record, verified
        from brain_v5_selection import reviewed
        if not split or not validate_new(job) or not reviewed(job) or not verified(alpha, advisor_proof):
            raise ValueError('Missing advisor approval for this candidate')
    elif job.get('thesis') and (allow_platform_check or not split):
        raise ValueError('V5 economic candidates require advisor review')

    def platform_check():
        receipt = get(f'/alphas/{alpha}/check')
        body = receipt.get('body')
        rows = (body.get('is') or {}).get('checks', []) if isinstance(body, dict) else []
        verdict = v4.decision(rows) if receipt.get('status') == 200 else 'pending'
        if verdict == 'pending':
            return receipt, record('pending', reason='等待顾问完整检查', fullCheck=receipt)
        if verdict == 'rejected':
            return receipt, record('rejected', reason='平台完整检查未通过',
                                   failedChecks=[x for x in rows if x['result'] == 'FAIL' and x['name'] != 'REGULAR_SUBMISSION'],
                                   fullCheck=receipt)
        return receipt, None

    def production_check():
        receipt = get(prod.endpoint(alpha))
        pc = prod.value(receipt, alpha)
        if pc is None:
            return receipt, record('pending', reason='等待生产相关性', coexistenceChecked=True, prodCheck=receipt)
        if pc >= .70:
            return receipt, record('prod_review', reason='需另核高相关 Sharpe 例外', coexistenceChecked=True,
                                   prodCheck=receipt, prodMax=pc)
        return receipt, None

    receipt = None
    if split and allow_platform_check and (job.get('admission') or {}).get('coexistenceChecked'):
        # Poll outside the bank lock. On success recheck the current portfolio before admission.
        receipt, outcome = production_check()
        if outcome:
            return outcome
    check = None
    if not split:
        check, outcome = platform_check()
        if outcome:
            return outcome

    preview = (Path(workdir).name.startswith('alpha-idea-v5-r2-') and split
               and not allow_platform_check and advisor_proof is None)
    if preview and not curve(alpha, get):
        return {'status': 'pending', 'alpha': alpha, 'reason': '等待成品日盈亏'}
    with reserve_transaction():
        submitted = (rules.read(BANK / 'submitted-current.json')['body']['results']
                     if preview else sync_submitted(get))
        if submitted and {row['author'] for row in submitted} != {detail['author']}:
            raise RuntimeError('成品与已交名单来自不同账号')
        target = BANK / 'representatives.json'
        old = rules.read(target)
        previous = next((row for row in old if row['alpha'] == alpha), None)
        if previous and previous.get('reserveAdmission', {}).get('report') == path.relative_to(root).as_posix():
            return rules.read(path)
        if path.is_file() and any(row['id'] == alpha for row in submitted):
            stored = rules.read(path)
            if stored.get('status') == 'admitted':
                return stored
        active = old
        if current_idea:
            active = []
            for other in old:
                if category(other) == CURRENT_IDEA_FILE:
                    active.append(other)
                else:
                    hard = rules.hard_reason(job, other)
                    if hard in ('same_id', 'same_formula_settings'):
                        return record('rejected', reason=f"{hard} {other['alpha']}")
        # Per-Alpha Idea admissions compare submitted IDs, formulas and PnL directly.
        # A seed or another family rule still needs the local research metadata.
        by_idea_alpha = (current_idea and job.get('reserveByAlpha') and not job.get('seed_id')
                         and rules.tools.daily.family(job)[0] == 'idea')
        known = {} if by_idea_alpha else rules.tools.daily.library()
        if not curve(alpha, get):
            return {'status': 'pending', 'alpha': alpha, 'reason': '等待成品日盈亏'}
        pairs, upgrades, issues = [], set(), []
        replacements = []
        predecessors, after_candidate = set(), set()
        comparisons = [
            ('submitted', {**known.get(row['id'], {}), 'alpha': row['id'], 'detail': row})
            for row in submitted
        ] + [('reserve', row) for row in active]
        for group, other in comparisons:
            other_id = other['alpha']
            hard = rules.hard_reason(job, other)
            if hard:
                if group == 'reserve' and hard in ('same_idea_family', 'same_wsgp_seed', 'same_family_key') and improves(job, other):
                    upgrades.add(other_id)
                else:
                    issues.append(f'{hard} {other_id}')
                continue
            if not curve(other_id, get):
                return {'status': 'pending', 'alpha': alpha, 'reason': f'等待参照 {other_id} 的日盈亏'}
            pair, reverse = coexistence_pair(job, other, group)
            pairs.append({**pair, 'against': other_id, 'group': group, 'allowed': pair['allowed'] or reverse})
            if pair['r'] is None:
                return {'status': 'pending', 'alpha': alpha, 'reason': f'与 {other_id} 共同日盈亏不足'}
            if not (pair['allowed'] or reverse):
                basis = (mechanism_replacements or {}).get(other_id)
                if group == 'reserve' and other.get('members') and basis and pair['r'] >= .70:
                    replacements.append({'alpha': other_id, 'basis': basis, 'pair': pairs[-1],
                                         'formula': other['detail']['regular']['code'],
                                         'settings': other['detail']['settings'],
                                         'previousSources': other.get('reserveAdmission', {}).get('sources', [])})
                else:
                    issues.append(f'逐对相关与夏普例外未通过 {other_id}')
            elif group == 'reserve' and pair['r'] >= .70:
                (predecessors if pair['allowed'] else after_candidate).add(other_id)
        if preview:
            rules.write(path.with_name(f'coexistence-{alpha}.json'), dict(
                alpha=alpha, job=job['id'], binding=job.get('binding'),
                checkedAt=datetime.now(timezone.utc).isoformat(),
                submittedIds=sorted(row['id'] for row in submitted),
                reserveIds=sorted(row['alpha'] for row in active),
                pairs=pairs, issues=issues, upgrades=sorted(upgrades)))
        if issues:
            platform_evidence = {'fullCheck': check} if check is not None else {}
            if receipt:
                platform_evidence['prodCheck'] = receipt
            return record('rejected', reason=issues[0], issues=issues, pairs=pairs, **platform_evidence)

        if job.get('thesis') and split and not Path(workdir).name.startswith('alpha-idea-v5-r2-'):
            from brain_v5_advisor import latest_submission, for_portfolio
            job['selfAfter'] = latest_submission(submitted)
            if advisor_proof is not None and for_portfolio(advisor_proof, job['selfAfter'])['state'] == 'pending':
                return dict(status='pending', alpha=alpha, reason='已交名单变化，等待新版自相关',
                            coexistenceChecked=True)
        evidence = {'fullCheck': check}
        if advisor_proof is not None:
            local = confirmed_record(alpha, advisor_proof, pairs)
            check = advisor_proof['fullCheck']
            evidence = dict(fullCheck=check, researchEvidence=local, advisorEvidence=advisor_proof)
            profile = v4.profile(detail['is'], check['body']['is']['checks'], v4.coverage(submitted))
            sc = local['localSelfMax'] if local.get('localSelfCheck') else local['selfMax']
            profile.update(prod=local['prodMax'], self=sc,
                           distinct=sc is not None and sc < .5 and local['prodMax'] is not None
                           and local['prodMax'] < .5)
        elif split:
            if not allow_platform_check:
                return dict(status='pending', alpha=alpha, reason='等待生产相关性', coexistenceChecked=True)
            if receipt is None:
                receipt, outcome = production_check()
                if outcome:
                    return outcome
            local = prod.local_evidence(alpha, rows, pairs, receipt)
            pc = local['prodMax']
            evidence = dict(prodCheck=receipt, researchEvidence=local)
            profile = v4.profile(detail['is'], rows, v4.coverage(submitted))
            sc = local['localSelfMax']
            profile.update(prod=pc, self=sc, distinct=sc is not None and sc < .5 and pc < .5)
        else:
            profile = v4.profile(detail['is'], check['body']['is']['checks'], v4.coverage(submitted))
        if submitted:
            series = rules.tools.evidence.series
            profile.update(v4.portfolio_change(series(alpha), [series(row['id']) for row in submitted]))
        job = {**job, 'consultantProfile': profile}
        if split:
            job.pop('fullCheck', None)
            job.pop('admission', None)
        if Path(workdir).name.startswith('alpha-idea-v5-r2-'):
            require_executor(workdir, 'admit')
        now = datetime.now(timezone.utc).isoformat()
        relative = path.relative_to(root).as_posix()
        order = max((row.get('reserveOrder', 0) for row in old), default=-1) + 1
        removed = upgrades | {row['alpha'] for row in replacements}
        kept = [deepcopy(row) for row in old if row['alpha'] not in removed]
        for row in kept:
            deps = set(row.get('reservePredecessors', [])) - removed
            if row['alpha'] in after_candidate:
                deps.add(alpha)
            row['reservePredecessors'] = sorted(deps)
        entry = {
            **job, 'state': 'complete', 'metrics': detail['is'], **evidence,
            'reserveOrder': order, 'reservePredecessors': sorted(predecessors),
            'reserveAdmission': {
                'active': True, 'asOf': now, 'submittedIds': sorted(row['id'] for row in submitted),
                'sources': [relative], 'report': relative, 'platformCheckRequired': True,
                **({'researchRoute': 'currentIdea', 'referenceScope': 'submitted_and_current_idea'}
                   if current_idea else {}),
                'highCorrelationExceptions': [pair for pair in pairs if pair['r'] >= .70 and pair['allowed']],
                **({'mechanismReplacements': replacements} if replacements else {}),
            },
        }
        decision = record('admitted', consultantProfile=profile, action='upgrade' if upgrades else 'new',
                          pairs=pairs, replaces=sorted(upgrades), **evidence,
                          **({'mechanismReplacements': replacements} if replacements else {}))
        rows = kept + [entry]
        rules.write(target, rows)
        write_categories(BANK, rows, rules.write)
        return decision
