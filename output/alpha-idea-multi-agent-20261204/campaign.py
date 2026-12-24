"""Dispatch independently reviewed Idea experiments on the task's BRAIN page."""

import importlib.util
import argparse
from datetime import datetime, timezone
import msvcrt
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
RUN = HERE.parents[1] / 'run'
sys.path.insert(0, str(RUN))
from brain_data import OUTPUT as OUT
import brain_consultant as v4
import brain_check_queue as checks
import brain_prod_check as prod
import brain_idea_opening as scheduler
import brain_parallel_reserve as reserve
from brain_idea_feedback import enhancement_todos, feedback_entry
from brain_idea_opening import (DEFAULT_STATE, active_assignment, admission_pending, campaign_results,
                                locked_state, measured_result, validate_proposal, workdir_key)
from brain_formula_preflight import describe, field_batch, input_names, inspect_request
from brain_simulation_usage import result_counts, sample_activity, record_usage

spec = importlib.util.spec_from_file_location('idea', RUN / 'brain-parallel-idea.py')
idea = importlib.util.module_from_spec(spec)
spec.loader.exec_module(idea)
dispatch, research, _ = idea.load_transport(HERE)
dispatch.PEER_STOP = HERE / 'STOP'
ACTIVE = dispatch.ACTIVE | {'unresolved'}
TARGET = None
FACTORIAL_STATUS = OUT / 'alpha-idea-factorial-20261205' / 'D' / 'status.json'
OPENING_STATE = None


PROD_LANES = 1


def configure_workdir(workdir, opening_state):
    global HERE, dispatch, research, ACTIVE, OPENING_STATE, PROD_LANES
    HERE = Path(workdir).resolve()
    HERE.mkdir(parents=True, exist_ok=True)
    OPENING_STATE = Path(opening_state).resolve()
    allocation = load('slot-allocation.json', {})
    PROD_LANES = allocation.get('prodLanes', 1)
    allowed = (1, 2, 6) if allocation.get('pipeline') == 'V5' else (1, 2)
    if PROD_LANES not in allowed:
        raise ValueError(f'Production correlation tracking options: {allowed}')
    reserve.BANK = reserve.PRIMARY_BANK
    if allocation.get('validationOnly'):
        if OPENING_STATE.parent != HERE:
            raise ValueError('Validation needs an independent opening state in the run directory')
        reserve.BANK = HERE / 'validation-bank'
        if not all((reserve.BANK / f).is_file() for f in ('representatives.json', 'submitted-current.json')):
            raise ValueError('Missing validation baseline')
        evidence = reserve.policy().tools.evidence
        evidence.PNL = reserve.BANK / 'daily-pnl'
        evidence.PNL.mkdir(exist_ok=True)
        evidence._curves.update({path.stem: path for path in evidence.PNL.glob('*.json')})
    dispatch, research, _ = idea.load_transport(HERE)
    if allocation.get('pipeline') == 'V5' or HERE.name.startswith('alpha-idea-v5-'):
        from brain_v5_runtime import bind_transport
        bind_transport(research)
    dispatch.PEER_STOP = HERE / 'STOP'
    ACTIVE = dispatch.ACTIVE | {'unresolved'}


def load(name, default):
    path = HERE / name
    return research.read(path) if path.exists() else default


def save(name, value):
    research.write(HERE / name, value)


def snapshot(submitted, pending):
    return {'at': research.now(), 'submitted': [row['id'] for row in submitted],
            'reserve': [row['alpha'] for row in pending]}


def local_formula_error(job):
    return job['state'] == 'invalid_formula' or job.get('dispatch', {}).get('localPreflight', False)


def authentication_rejection(job):
    return (job.get('state') == 'rejected' and job.get('dispatch', {}).get('status') == 401
            and not job.get('simulation'))


def progress(jobs, baseline, slots, active_idea=None):
    submitted, pending = reserve.reference()
    live = {row['id'] for row in submitted} | {row['alpha'] for row in pending}
    prior = set(baseline['submitted'] + baseline['reserve'])
    admitted = {job['alpha']: 'V5' if OPENING_STATE is None else 'V4' for job in jobs
                if job.get('admission', {}).get('status') == 'admitted' and job['alpha'] in live - prior}
    shared = dict(admitted)
    target = TARGET
    if OPENING_STATE is not None:
        state = research.read(OPENING_STATE) if OPENING_STATE.exists() else {}
        target = state.get('target', TARGET)
        for directory in state.get('campaigns', []):
            if workdir_key(directory) != workdir_key(HERE):
                for other in campaign_results(directory):
                    if (other.get('admission') or {}).get('status') == 'admitted' and other['alpha'] in live:
                        shared[other['alpha']] = 'V4'
    removed = {row['alpha']: row for job in jobs if job.get('admission', {}).get('status') == 'admitted'
               for row in job['admission'].get('mechanismReplacements', [])}
    return {'at': research.now(), 'target': target, 'admitted': admitted, 'sharedAdmitted': shared,
            'targetReached': target is not None and len(shared) >= target, 'removedCombinations': len(removed),
            'netCampaignIncrease': len(admitted) - len(removed), 'slots': slots,
            'activeIdea': active_idea, 'pipeline': 'V5' if OPENING_STATE is None else 'V4.2',
            'prodLanes': PROD_LANES,
            'prodActive': [r['id'] for r in jobs if prod.occupies(r)],
            'fieldReviews': [r['id'] for r in jobs if r['state'] == 'field_review'],
            'prodReviews': [r['id'] for r in jobs if (r.get('admission') or {}).get('status')
                            in ('research_review', 'prod_review', 'prod_timeout')],
            'checkQueue': check_health(jobs),
            **({'roundFeedback': feedback_entry(HERE / 'results-state.json', active_idea, jobs)} if active_idea else {}),
            **result_counts(jobs),
            'completed': sum(job['state'] == 'complete' for job in jobs),
            'inflight': [job['id'] for job in jobs if job['state'] in ACTIVE],
            'queued': [job['id'] for job in jobs if job['state'] in {'planned', 'throttled'}],
            'localFormulaErrors': [{'id': job['id'], 'family': job['family'],
                                    'reason': job.get('disposition')}
                                   for job in jobs if local_formula_error(job)],
            'deferredChecks': [job['id'] for job in jobs if (job.get('admission') or {}).get('status') == 'deferred'],
            'pendingAdmissions': [job['id'] for job in jobs if admission_pending(job)],
            'enhancementTodos': enhancement_todos(jobs, load('enhancement-decisions.json', {}))}


def due_admissions(jobs, now):
    """Order checks by their due time so repeated retries cannot monopolize the queue."""
    ready = [job for job in jobs if job.get('checkDue', now) <= now
             and ((job.get('admission') or {}).get('status') == 'deferred' or admission_pending(job))]
    return sorted(ready, key=lambda job: job.get('checkDue', now))


def resume_check_time(jobs):
    """Restore the worker-wide request gap separately from per-Alpha deferrals."""
    due = 0
    for job in jobs:
        receipt = (job.get('admission') or {}).get('fullCheck') or {}
        for probe in job.get('correlationProbes', []):
            due = max(due, checks.seconds(probe['at']) + max(30, probe.get('retryAfter') or 0))
        history = job.get('checkHistory') or []
        last = history[-1] if history else {}
        at = last.get('at') or receipt.get('at')
        if at:
            delay = last.get('retryAfter') or dispatch.retry(receipt)
            gap = 60 if last.get('kind') in ('advisor','prod') and last.get('status') == 429 else 30
            due = max(due, datetime.fromisoformat(at).timestamp() + max(gap, delay))
    return due


def timed_check(path):
    """Leave unavailable GET responses undecided and retry through the normal queue."""
    started = time.monotonic()
    try:
        response = research.api(path)
    except RuntimeError as error:
        if 'Browser response unavailable' in str(error):
            reason = 'responseTimeout'
        elif 'Failed to fetch' in str(error):
            reason = 'fetchFailed'
        else:
            raise
        response = {'at': research.now(), 'status': None, 'transportError': reason}
    response['elapsedSeconds'] = round(time.monotonic() - started, 3)
    return response


PREVIOUS_REVIEWS = ()


def next_correlation_check(jobs, now):
    if HERE.name.startswith('alpha-idea-v5-r2-'):
        from brain_idea_checks import choose
        shutdown = load('slot-allocation.json', {}).get('shutdown') or {}
        deadline = checks.seconds(shutdown['pauseAt']) if shutdown.get('pauseAt') else float('inf')
        return choose(jobs, now, deadline)
    if jobs and jobs[0].get('thesis'):
        from brain_v5_advisor import due_choice
        return due_choice(jobs, now, PREVIOUS_REVIEWS)
    return checks.choose(jobs, now, PROD_LANES)


def admission_turns(jobs, check_available, *, refill=False):
    """Revisit the oldest eligible check between local reviews and after the last one."""
    local = [job for job in due_admissions(jobs, time.time())
             if not (job.get('admission') or {}).get('coexistenceChecked')]
    if refill:
        # One local review makes progress even if another simulation finishes every turn.
        local = local[:1]
    running = [row for row in jobs if row['state'] == 'running']
    for index, job in enumerate([*local, None]):
        now = time.time()
        if check_available(now):
            turn = next_correlation_check(jobs, now)
            if turn is not None:
                yield turn
        if job is not None:
            # Do not let a long sequence of portfolio comparisons delay a due simulation poll.
            if index and any(not research.brain.simulation_poll_wait(row) for row in running):
                break
            yield job


def check_attempt(receipt, at):
    """Keep the actual response, including empty bodies and failed attempts."""
    body = receipt.get('body')
    rows = ((body.get('is') or {}).get('checks') or []) if isinstance(body, dict) else []
    correlations = [r for r in rows if r['name'] in ('SELF_CORRELATION', 'PROD_CORRELATION')]
    return {'at': at, 'status': receipt.get('status'), 'elapsedSeconds': receipt.get('elapsedSeconds'),
            'retryAfter': dispatch.retry(receipt), 'response': receipt,
            **({'transportError': receipt['transportError']} if 'transportError' in receipt else {}),
            'verdicts': {r['name']: r['result'] for r in correlations},
            'values': {r['name']: r['value'] for r in correlations if r.get('value') is not None}}


def evaluate_admission(job, get, *, allow_platform_check=True, jobs=()):
    """Classify consultant simulations and keep slow checks outside the opening queue."""
    previous = job.get('admission') or {}
    deferred = previous.get('status') == 'deferred'
    if not (admission_pending(job) or deferred):
        return False
    now = time.time()
    if prod.expire([job], now, save):
        return True
    if now < job.get('checkDue', 0):
        return False
    if allow_platform_check:
        turn = next_correlation_check(jobs, now)
        allow_platform_check = not jobs or turn is job
    if not allow_platform_check and previous.get('coexistenceChecked'):
        return False
    history = job.get('checkHistory')
    if history and previous.get('fullCheck') and 'response' not in history[-1]:
        last = history[-1]
        saved = check_attempt(previous['fullCheck'], last['at'])
        if all(last.get(k) == saved[k] for k in ('status', 'elapsedSeconds', 'verdicts')):
            history[-1] = {**saved, **last}
    detail = measured_result(job)
    job.update(alpha=detail['id'], detail=detail, reserveByAlpha=True)
    if job.get('thesis'):
        from brain_v5_advisor import evaluate
        from types import SimpleNamespace
        port = SimpleNamespace(save=save, HERE=HERE, research=research, dispatch=dispatch,
                               check_attempt=check_attempt)
        return evaluate(job, get, port, allow_platform_check)
    group = checks.check_group(job, jobs) if allow_platform_check else None
    job['admission'] = reserve.admit({**job, 'state': 'complete'}, get, HERE,
                                    current_idea=True, allow_platform_check=allow_platform_check)
    outcome = job['admission']
    receipt = outcome.get('prodCheck') or outcome.get('fullCheck') or {}
    body = receipt.get('body')
    rows = ((body.get('is') or {}).get('checks') or []) if isinstance(body, dict) else []
    if receipt:
        attempt = check_attempt(receipt, research.now())
        # Refreshing submitted references and comparing curves can cross a recheck boundary.
        if outcome.get('prodCheck'):
            prod_delay = prod.track(job, attempt, now, time.time())
        attempt['checkGroup'] = group
        attempt['representative'] = bool(group and group == job['alpha'])
        attempt['selectedAt'] = datetime.fromtimestamp(now, timezone.utc).isoformat()
        job.setdefault('checkHistory', []).append(attempt)
    job['consultantProfile'] = outcome.get('consultantProfile') or v4.profile(
        detail['is'], rows or detail['is'].get('checks', []), {})
    delay = 30
    if outcome.get('prodCheck') and outcome['status'] == 'pending':
        job['checkAttempts'] = job.get('checkAttempts', 0) + 1
        delay = prod_delay
        if PROD_LANES == 6:
            from brain_v5_checks import followup
            delay = max(delay, followup(jobs, job))
    elif outcome['status'] == 'pending' and ('fullCheck' in outcome or not outcome.get('coexistenceChecked')):
        job['checkAttempts'] = job.get('checkAttempts', 0) + 1
        if job['checkAttempts'] >= 4:
            outcome['status'] = 'deferred'
            delay = 900
        if receipt and job['checkAttempts'] <= len(job['checkHistory']):
            delay = checks.delay(job['checkHistory'])
    job['checkDue'] = time.time() + max(delay, dispatch.retry(receipt))
    if outcome.get('researchEvidence'):
        job.update(consultantProfile=outcome['consultantProfile'], researchEvidence=outcome['researchEvidence'])
    return True


def handoff_current_round(view):
    if not FACTORIAL_STATUS.exists():
        return
    state = research.read(FACTORIAL_STATUS)
    if state.get('phase') != 'awaiting_current_round':
        return
    state.update(updatedAt=view['at'], currentRoundAdmitted=len(view['admitted']),
                 currentRoundInFlight=view['inflight'], currentRoundPhase=view['phase'])
    research.write(FACTORIAL_STATUS, state)


def parent_wait_reason(parent_id, known, archived_detail):
    parent = known.get(parent_id)
    if parent is None:
        return f'Awaiting registration of {parent_id}'
    source = parent
    detail = None
    if parent['state'] == 'duplicate':
        ref = parent['duplicateOf']
        source = known.get(ref)
        if source is None:
            detail = parent.get('returnedDetail') or archived_detail(ref, research.request_key(parent['request']))
    if source is not None:
        if source['state'] == 'complete':
            return None
        if source['state'] != 'platform_reused':
            return f"{source['id']}: {source['state']}"
        detail = source.get('returnedDetail')
    if detail and detail.get('is') and research.actual_key(detail) == research.request_key(parent['request']):
        if source is None:
            parent['returnedDetail'] = detail
        return None
    return f"No matching result for {parent.get('duplicateOf', parent_id)}"


def register(jobs, history, batches, active_idea=None, *, account_details=None, opening=None, peers=()):
    known = {job['id']: job for job in jobs}
    seen = {research.request_key(job['request']): job['id'] for job in jobs
            if job['state'] not in {'duplicate', 'superseded', 'parent_failed'}
            and not local_formula_error(job) and not authentication_rejection(job)}
    peer_history = {}
    for row in peers:
        detail = measured_result(row)
        key = research.request_key(row['request'])
        if detail and detail.get('is'):
            peer_history[key] = detail
        elif row['state'] in ACTIVE | {'planned', 'throttled'}:
            peer_history.setdefault(key, None)
    reserve_history = None
    waiting = []

    def reserve_result(key):
        nonlocal reserve_history
        if reserve_history is None:
            submitted, pending = reserve.reference()
            reserve_history = {research.actual_key(row): row
                               for row in [*submitted, *(item['detail'] for item in pending)]}
        return reserve_history.get(key)

    def archived_detail(alpha, key):
        detail = (account_details or {}).get(alpha) or reserve_result(key)
        return detail if detail and detail['id'] == alpha else None

    for path in batches:
        changed_batch = False
        for proposal in research.read(path):
            if active_idea is not None and proposal['family'] != active_idea:
                continue
            recorded = known.get(proposal['id'])
            if recorded and recorded['family'] != proposal['family']:
                waiting.append({'id': proposal['id'], 'family': proposal['family'], 'parent': None,
                                'reason': f"Version ID already registered in {recorded['family']}. Rename this version."})
                continue
            auth_duplicate = (recorded and recorded['state'] == 'duplicate'
                              and authentication_rejection(known.get(recorded.get('duplicateOf'), {})))
            if recorded is not None and not auth_duplicate:
                if not local_formula_error(recorded) or all(
                        recorded.get(key) == value for key, value in proposal.items()):
                    continue
            if HERE.name.startswith('alpha-idea-v5-') or proposal['id'].startswith('V5-'):
                from brain_v5_selection import validate
                from brain_v5_runtime import check_origin
                validate(proposal)
                if not proposal['thesis'].get('plannedAt'):
                    raise ValueError('Stage the research plan before dispatch')
                check_origin(HERE, proposal)
            opening_metadata = validate_proposal(opening, proposal, jobs) if opening else {}
            parent = proposal.get('parent')
            parent_versions = known
            baseline = (opening or {}).get('baselineRequest')
            if proposal.get('useStartingAlpha'):
                if not baseline or parent:
                    raise ValueError('A baseline must use the selected Alpha as its own starting point')
                proposal = {**proposal, 'formula': baseline['regular'], 'settings': baseline['settings']}
            if baseline and parent == opening['selectedAlpha'] and parent not in known:
                result = archived_detail(parent, research.request_key(baseline))
                if result and research.actual_key(result) == research.request_key(baseline):
                    parent_versions = {parent: {'id': parent, 'state': 'complete', 'request': baseline}}
            if opening_metadata.get('enhancementTodoSource'):
                parent_versions = {job['id']: job for job in campaign_results(opening['todoWorkdir'])}
            if parent and (reason := parent_wait_reason(parent, parent_versions, archived_detail)):
                source = parent_versions.get(parent, {})
                if source.get('state') == 'duplicate':
                    source = parent_versions.get(source.get('duplicateOf'), source)
                if source.get('state') in {'failed', 'rejected', 'receipt_mismatch', 'superseded', 'parent_failed'}:
                    job = {**proposal, **opening_metadata, 'state': 'parent_failed',
                           'disposition': reason, 'registeredAt': research.now()}
                    jobs.append(job)
                    known[job['id']] = job
                    changed_batch = True
                    continue
                waiting.append({'id': proposal['id'], 'family': proposal['family'],
                                'parent': parent, 'reason': reason})
                continue
            if not proposal['designReview'] or not proposal['formulaReview']:
                raise ValueError(f"Missing independent review for {proposal['id']}")
            todo = proposal.get('enhancementTodo')
            if todo:
                claimed_todo = opening and opening.get('todo', {}).get('id') == todo
                if parent != todo or (not claimed_todo and not any(item['id'] == todo for item in enhancement_todos(jobs))):
                    raise ValueError(f"Enhancement todo must refer to the rejected direct parent: {proposal['id']}")
                if not str(proposal.get('prediction') or '').strip():
                    raise ValueError(f"Missing economic prediction for {proposal['id']}")
            base = parent_versions[parent]['request']['settings'] if parent else research.BASE_SETTINGS
            if not parent and baseline and research.normalized(proposal['formula']) == research.normalized(baseline['regular']):
                base = baseline['settings']
            settings = base | proposal.get('settings', {})
            if parent:
                changed = {key for key in settings if settings[key] != base.get(key)}
                scope_changes = changed - {'decay', 'truncation', 'neutralization'}
                if scope_changes:
                    raise ValueError(f"Parent comparison settings differ for {proposal['id']}: {sorted(scope_changes)}")
            if not v4.scope(v4.WINDOW | settings):
                raise ValueError('V4 只接受美股 D1 FULL 顾问窗口')
            request = {'type': 'REGULAR', 'regular': proposal['formula'], 'settings': settings}
            preflight = inspect_request(request)
            job = {**proposal, **opening_metadata, 'request': request, 'registeredAt': research.now(),
                   'operatorCount': preflight['operatorCount']}
            if preflight['errors']:
                job.update(state='invalid_formula', formulaPreflight=preflight,
                           disposition=describe(preflight['errors']))
                print('LOCAL_FORMULA', proposal['id'], job['disposition'], flush=True)
                if recorded is None:
                    jobs.append(job)
                    known[job['id']] = job
                else:
                    recorded.clear()
                    recorded.update(job)
                changed_batch = True
                continue
            for previous_id in proposal.get('supersedes', []):
                previous = known.get(previous_id)
                if previous and previous['state'] in {'planned', 'throttled'}:
                    previous.update(state='superseded', supersededBy=proposal['id'])
                    seen.pop(research.request_key(previous['request']), None)
            key = research.request_key(request)
            historic_alpha = history.get(key)
            detail = archived_detail(historic_alpha, key) if historic_alpha else reserve_result(key)
            if not historic_alpha and not detail and key in peer_history:
                detail = peer_history[key]
                if not detail:
                    waiting.append({'id': proposal['id'], 'family': proposal['family'],
                                    'parent': None, 'reason': 'Matching simulation in another executor'})
                    continue
            duplicate = historic_alpha or (detail and detail['id']) or seen.get(key)
            job['state'] = 'duplicate' if duplicate else 'planned'
            if duplicate:
                job['duplicateOf'] = duplicate
                if detail:
                    job['returnedDetail'] = detail
            else:
                seen[key] = job['id']
            if recorded is None:
                jobs.append(job)
                known[job['id']] = job
            else:
                recorded.clear()
                recorded.update(job)
            changed_batch = True
        if changed_batch:
            dispatch.save(jobs)
    return waiting


def dispatch_queue(jobs, scoped, active_idea, now):
    """Select work for the current opening only after all dispatch backoffs expire."""
    if any(job['state'] == 'throttled' and job.get('dispatchDue', 0) > now for job in jobs):
        return []
    return [job for job in jobs if job['state'] in {'planned', 'throttled'}
            and (scoped is None or job['id'] in scoped)
            and (active_idea is None or job['family'] == active_idea)
            and now >= job.get('dispatchDue', 0)]


def previous_checks(folder, recovering=()):
    """Carry the last account clocks, including late readings owned by an earlier trial."""
    cp = research.read(folder / 'checkpoint.json')
    if cp['phase'] not in ('paused', 'completed') or cp['inflight']:
        raise ValueError('Previous trial is still active')
    rows = research.read(folder / 'results-state.json') if folder.name not in recovering else []
    policy = folder / 'slot-allocation.json'
    if policy.is_file():
        for owner in research.read(policy).get('recoverTrials', []):
            path = folder.parent / owner / 'late' / 'reviews.json'
            if owner not in recovering and path.is_file():
                rows.extend(research.read(path).values())
    return [dict(id=r['id'], alpha=r['alpha'], checkHistory=r['checkHistory'])
            for r in rows if r.get('checkHistory')]


def check_health(jobs):
    if HERE.name.startswith('alpha-idea-v5-r2-'):
        from brain_idea_checks import check_health as trial_health
        return trial_health(jobs, time.time())
    return checks.health([*PREVIOUS_REVIEWS, *jobs], time.time())


def fill_slots(jobs, scoped, active_idea, slots, drain_at, measured=None):
    allocation = load('slot-allocation.json', {'slots': 0})
    live = sum(job['state'] in ACTIVE for job in jobs)
    free = min(slots, allocation['slots'], 8) - live
    if allocation.get('validationOnly'):
        reservations = sum(r['state'] in ACTIVE or (r.get('dispatch') or {}).get('status') == 201
                           or bool(r.get('simulation')) for r in jobs)
        free = min(free, 300 - reservations)
    if OPENING_STATE is not None:
        current = active_assignment(OPENING_STATE, HERE)
        if not current or current['family'] != active_idea:
            return None
        if allocation.get('validationOnly') and current['id'] > 5:
            return None
        free = min(free, scheduler.budget(current, jobs)['remaining'])
    if free <= 0 or check_health(jobs)['pauseSimulations']:
        return None
    if allocation.get('shutdown'):
        drain_at = min(drain_at, datetime.fromisoformat(allocation['shutdown']['drainAt']).timestamp())
    ready = dispatch_queue(jobs, scoped, active_idea, time.time())
    priority = set(allocation.get('priority', []))
    ready.sort(key=lambda job: job['id'] not in priority)
    if ready and measured is not None:
        ready, changed = field_batch(ready, jobs, ACTIVE, measured, timed_check)
        if changed:
            dispatch.save(jobs)
    for job in ready[:free]:
        if time.time() >= drain_at or dispatch.stopped():
            break
        dispatch.send(job, jobs)
        if authentication_rejection(job):
            return time.time() + max(30, dispatch.retry(job['dispatch']))
        if job['state'] in {'sending', 'uncertain', 'throttled'}:
            break
    return None


def finish_capped(opening, jobs):
    own = [r for r in jobs if r['family'] == opening['family']]
    if any(admission_pending(r) and not (r.get('admission') or {}).get('coexistenceChecked') for r in own):
        return False
    with scheduler.transaction(OPENING_STATE) as state:
        current = scheduler.current(state, HERE)
        if not current or current['id'] != opening['id']:
            return False
        for row in own:
            if row['state'] in {'planned', 'throttled'}:
                row.update(state='superseded', disposition='单题有效回测预算已用完')
        dispatch.save(jobs)
        scheduler.close(state, HERE, '达到单题有效回测上限，保留已完成回执与待核验版本')
    return True


def simulation_history(account):
    """Refresh tested requests from a complete simulation history, never an ACTIVE-only page."""
    cache = load('consultant-history.json', {})
    past = []
    cutoff = None
    if cache and cache['account'] != account:
        raise RuntimeError('BRAIN account differs from the simulation history')
    if cache and cache['window'] == research.FULL_WINDOW:
        past, cutoff = cache['rows'], cache['cutoff']
    else:
        # Daily submission snapshots can now contain just the submitted portfolio.
        for path in sorted((OUT / 'brain-daily-submission').glob('*/account-latest.json'), reverse=True):
            rows = research.read(path)
            if any(row.get('status') == 'UNSUBMITTED' for row in rows):
                past = rows
                cutoff = max(row['dateCreated'] for row in past)
                break
    if any(row['author'] != account for row in past):
        raise RuntimeError('BRAIN account differs from the simulation history')
    if HERE.name.startswith('alpha-idea-v5-r2-A-'):
        from brain_idea_trial import refresh_history
        recent = refresh_history(HERE, research, account, cutoff)
    else:
        recent = research.account(full=cutoff is None, cutoff=cutoff)
    if any(row['author'] != account for row in recent.values()):
        raise RuntimeError('BRAIN account differs from the simulation history')
    details = {}
    for row in [*past, *recent.values()]:
        if (row.get('is') and row.get('type') == 'REGULAR' and v4.scope(row.get('settings', {}))
                and research.actual_key(row) is not None):
            details[row['id']] = row
    if details:
        record = {'account': account, 'window': research.FULL_WINDOW,
                  'cutoff': max(row['dateCreated'] for row in details.values()),
                  'rows': list(details.values())}
        if record != cache:
            save('consultant-history.json', record)
    return details


def run(batch=None):
    independent = HERE.name.startswith('alpha-idea-v5-r2-')
    managed = HERE.name.startswith('alpha-idea-v5-') or load('slot-allocation.json',{}).get('pipeline')=='V5'
    if managed:
        from brain_v5_runtime import require_executor, execution_window
        require_executor(HERE, 'campaign')
    account = research.get('/users/self')['body']['id']
    reserve.refresh_submitted(research.get)
    submitted, pending = reserve.reference()
    owners = {row['author'] for row in submitted} | {row['detail']['author'] for row in pending}
    if owners != {account}:
        raise RuntimeError('BRAIN account differs from the unified reserve')
    baseline = load('baseline.json', None)
    if baseline is None:
        baseline = snapshot(submitted, pending)
        save('baseline.json', baseline)
    if '--baseline' in sys.argv:
        print(f"BASELINE {len(baseline['submitted'])} submitted, {len(baseline['reserve'])} pending", flush=True)
        return

    jobs = load('results-state.json', [])
    if independent:
        from brain_idea_trial import (check_settlements, deferred, forecast_reviews, pause_inflight,
                                      reconcile_attribution)
        if not (HERE / 'results-state.json').exists():
            dispatch.save(jobs)
        reconcile_attribution(HERE, jobs)
    scoped = {proposal['id'] for proposal in research.read(batch)} if batch else None
    if scoped is not None and any(job['id'] not in scoped and job['state'] in ACTIVE for job in jobs):
        raise RuntimeError('Resolve existing simulations outside the selected batch before restarting')
    account_details = simulation_history(account)
    measured = {(r['settings']['universe'], name) for r in account_details.values()
                for name in input_names(r['regular']['code'])}
    history = {research.actual_key(row): row['id'] for row in account_details.values()}
    if independent:
        settled = check_settlements(HERE, research, account_details)
        history.update(settled)
    search = None
    if independent and (HERE / 'research-plan.json').is_file():
        from brain_idea_search import Search
        sources = {k: r for k, r in account_details.items() if research.actual_key(r) not in settled}
        search = Search(HERE, research, sources, load('research-plan.json', {}))
        search.seen.update(history)
    waiting_parents = load('checkpoint.json', {}).get('waitingParents', [])
    global PREVIOUS_REVIEWS
    backlog = None
    policy = load('slot-allocation.json', {})
    previous = policy.get('reviewFolder')
    earlier = policy.get('previousTrial') if OPENING_STATE is None else None
    recover = policy.get('recoverTrials', []) if OPENING_STATE is None else []
    carried = previous_checks(OUT / earlier, recover) if earlier else []
    late = None
    if recover:
        from brain_v5_late import LateReviews
        from types import SimpleNamespace
        port = SimpleNamespace(research=research, check_attempt=check_attempt, dispatch=dispatch)
        late = LateReviews([OUT / name for name in recover], port)
        carried.extend(late.others)
    prior = [*carried, *late.rows] if late else carried
    PREVIOUS_REVIEWS = prior
    if previous and OPENING_STATE is None:
        from brain_v5_backlog import Backlog
        from types import SimpleNamespace
        port = SimpleNamespace(research=research, check_attempt=check_attempt)
        backlog = Backlog(OUT / previous, port)
        PREVIOUS_REVIEWS = [*prior, *backlog.data.values()]
    next_check = max(resume_check_time([*prior, *jobs]), backlog.earliest() if backlog else 0)
    inherit_daily_gap = policy.get('pipeline') == 'V5'
    next_activity_check = 0
    login_check_at = None

    def get(path):
        nonlocal next_check, login_check_at
        if path.endswith('/check') or '/correlations/' in path:
            get.checkAfter = next_check
            response = timed_check(path)
            gap = 60 if response.get('status') == 429 else prod.GAP
            next_check = time.time() + max(gap, dispatch.retry(response))
            if response.get('status') == 401:
                login_check_at = next_check
            return response
        return research.get(path)

    last_opening = object()
    while True:
        allocation = load('slot-allocation.json', {'slots': 0})
        opening = active_assignment(OPENING_STATE, HERE) if OPENING_STATE is not None else None
        active_idea = (opening['family'] if opening else None) if OPENING_STATE is not None else allocation.get('activeIdea')
        can_open = OPENING_STATE is None or opening is not None
        shutdown = allocation.get('shutdown', {})
        drain_at = datetime.fromisoformat(shutdown['drainAt']).timestamp() if shutdown else float('inf')
        pause_at = datetime.fromisoformat(shutdown['pauseAt']).timestamp() if shutdown else float('inf')
        bounds = execution_window(HERE, allocation) if managed else None
        revoked = managed and bounds is None
        if bounds:
            drain_at, pause_at = bounds
        draining = time.time() >= drain_at or revoked
        slots = 0 if draining else allocation['slots']
        if login_check_at is not None and login_check_at <= time.time() < pause_at:
            owner = research.api('/users/self')
            if owner['status'] == 200 and isinstance(owner['body'], dict) and owner['body'].get('id') == account:
                login_check_at = None
            else:
                login_check_at = time.time() + max(30, dispatch.retry(owner))
        if login_check_at is None and not draining and not dispatch.stopped() and time.time() >= next_activity_check:
            usage = sample_activity(HERE, research)
            if usage['accountActivity']['httpStatus'] == 401:
                login_check_at = time.time() + 30
            next_activity_check = time.time() + 300
        if login_check_at is not None:
            can_open = False
        view = progress(jobs, baseline, slots, active_idea)
        enough = view['targetReached']
        if independent and pause_inflight(HERE, view, save, time.time()):
            return
        if OPENING_STATE is not None and last_opening != active_idea and not draining:
            last_opening = active_idea
            closed = {x.get('family') for x in scheduler.read(OPENING_STATE, scheduler.empty_state())['openings']
                      if x['phase'] == 'closed' and x.get('closedBudget')
                      and workdir_key(x['workdir']) == workdir_key(HERE)}
            stale = [r for r in jobs if r['state'] in {'planned', 'throttled'} and r['family'] in closed]
            if stale:
                for row in stale:
                    row.update(state='superseded', disposition='本题已收口')
                dispatch.save(jobs)
            waiting_parents = [w for w in waiting_parents if w['family'] not in closed]
        if opening and not scheduler.budget(opening, jobs)['remaining']:
            can_open = False
        if can_open and not enough and not draining and not dispatch.stopped() and (not managed or slots):
            batches = [batch] if batch else sorted(HERE.glob('batch-*.json'))
            if opening:
                with locked_state(OPENING_STATE) as state:
                    peers = [job for path in state['campaigns'] if workdir_key(path) != workdir_key(HERE)
                             for job in campaign_results(path) if job.get('request')]
                    waiting_parents = register(jobs, history, batches, active_idea, account_details=account_details,
                                               opening=opening, peers=peers)
            else:
                waiting_parents = register(jobs, history, batches, active_idea, account_details=account_details)
                if search and not view['checkQueue']['pauseSimulations'] and time.time() < drain_at - 5:
                    free = slots - sum(j['state'] in ACTIVE | {'planned', 'throttled'} for j in jobs)
                    pending_batch = search.refill(jobs, free)
                    if pending_batch:
                        register(jobs, history, [pending_batch], account_details=account_details)
        for job in jobs:
            if login_check_at is not None or (time.time() >= pause_at and not independent):
                break
            if scoped is None or job['id'] in scoped:
                if job['state'] in {'sending', 'uncertain', 'unresolved'} and time.time() >= job.get('reconcileDue', 0):
                    dispatch.reconcile(job, jobs)
                    job['reconcileDue'] = time.time() + 90
                if job['state'] in {'running', 'awaiting_detail'}:
                    dispatch.receive(job, jobs)
        if view['pipeline'] == 'V5':
            from brain_v5_advisor import expire_checks
            expired = expire_checks(jobs, time.time())
            for row in expired:
                save(f"admission-{row['alpha']}.json", row['admission'])
            if expired:
                dispatch.save(jobs)
            if late:
                late.expire(time.time())
        if prod.expire(jobs, time.time(), save):
            dispatch.save(jobs)
        health = check_health(jobs)
        if health['pauseSimulations']:
            slots = 0
        refill = (can_open and not enough and not dispatch.stopped()
                  and sum(job['state'] in ACTIVE for job in jobs) < slots
                  and bool(dispatch_queue(jobs, scoped, active_idea, time.time())))
        filled = False
        checking = not (revoked or dispatch.stopped()) and (independent or not draining)
        if checking and prod.daily_busy():
            checking = False
            inherit_daily_gap = policy.get('pipeline') == 'V5'
        elif checking and inherit_daily_gap:
            from brain_v5_checks import daily_resume_after
            next_check = max(next_check, daily_resume_after(OUT, dispatch.retry))
            inherit_daily_gap = False
        if checking and managed and time.time() >= next_check:
            from brain_v5_checks import theme_resume_after
            next_check = max(next_check, theme_resume_after(OUT))
        if not revoked and view['pipeline'] == 'V5' and any(
                row.get('thesis') and not row.get('economicReview')
                and (row.get('admission') or {}).get('status') in ('pending','advisor_deferred')
                for row in jobs):
            from brain_v5_selection import apply_reviews
            decisions = load('economic-reviews.json', {})
            if independent:
                decisions.update(forecast_reviews(jobs))
            assessed = apply_reviews(jobs, decisions, save)
            if assessed:
                print('Reviewed economic predictions', assessed, flush=True)
                dispatch.save(jobs)
        if not independent and not late and checking and login_check_at is None and time.time() >= next_check and any(
                (row.get('admission') or {}).get('status') == 'advisor_deferred' for row in jobs):
            from brain_v5_advisor import resume_after_recovery
            reopened = resume_after_recovery(jobs, PREVIOUS_REVIEWS)
            if reopened:
                print('Review after service recovery', reopened, flush=True)
                dispatch.save(jobs)
        if late and checking and login_check_at is None and time.time() >= next_check:
            extra = list(carried)
            if backlog:
                extra.extend(backlog.data.values())
            late.step(get, extra, time.time(), current=jobs)
        elif (late and checking and login_check_at is None and not refill
              and 0 < next_check - time.time() <= prod.GAP):
            late.refresh_portfolio(get, time.time())
        if backlog and checking and login_check_at is None and time.time() >= next_check:
            now = time.time()
            review = backlog.choose([*prior, *jobs], now)
            current = next_correlation_check(jobs, now)
            if review and current and review.get('haveDiversity'):
                review = None
            if review and backlog.step(review, get) in (401, 403):
                raise RuntimeError('Review requires account verification')
        for job in admission_turns(jobs, lambda now: checking and now >= next_check, refill=refill):
            if revoked or login_check_at is not None or time.time() >= pause_at:
                break
            # Let a due correlation request detect 401 before dispatch. An unlimited run can
            # start the next simulations before the slow local review of a finished Alpha.
            if refill and not filled and view['target'] is None and time.time() < next_check:
                filled = True
                login_check_at = fill_slots(jobs, scoped, active_idea, slots, drain_at, measured)
                if login_check_at is not None:
                    break
            if evaluate_admission(job, get, allow_platform_check=checking and time.time() >= next_check, jobs=jobs):
                if managed and checking and job.get('referenceId'):
                    from brain_v5_late import read_reference_curve
                    read_reference_curve(HERE, job, account_details, research)
                if job['admission']['status'] == 'admitted':
                    print('ADMITTED', job['id'], job['alpha'], view['pipeline'], flush=True)
                    if view['pipeline'] == 'V5':
                        from brain_v5_research import revisit_waiting
                        revisit_waiting(jobs, job)
                        if late:
                            late.revisit_after(job)
                dispatch.save(jobs)
                if independent and job['admission']['status'] == 'admitted':
                    reconcile_attribution(HERE, jobs)
        view = progress(jobs, baseline, slots, active_idea)
        enough = view['targetReached']
        settled = not view['inflight'] and not any(
            admission_pending(row) and not (row.get('admission') or {}).get('coexistenceChecked')
            for row in jobs)
        if revoked and not view['inflight']:
            settled = True
        if independent and (draining or dispatch.stopped()):
            settled = not view['inflight'] and (revoked or dispatch.stopped() or not view['pendingAdmissions'])
        if (enough or draining or dispatch.stopped()) and (
                settled or time.time() >= pause_at and (not independent or not view['inflight'])):
            if not draining and not view['inflight'] and login_check_at is None:
                reserve.refresh_submitted(research.get)
            if independent:
                deferred(jobs, save)
                dispatch.save(jobs)
                reconcile_attribution(HERE, jobs)
            elif managed and draining and not revoked and not view['inflight']:
                from brain_v5_advisor import close_window
                if close_window(jobs, time.time(), save):
                    dispatch.save(jobs)
            save('reserve-readback.json', snapshot(*reserve.reference()))
            view = progress(jobs, baseline, slots, active_idea)
            view['waitingParents'] = waiting_parents
            if late:
                view['lateDeferred'] = [r['id'] for r in late.pending()]
                view['lateAdmitted'] = [r['alpha'] for r in late.rows if r['admission']['status'] == 'admitted']
            complete = view['targetReached'] and settled
            if draining or dispatch.stopped() or complete:
                view['phase'] = 'completed' if complete else 'paused'
                if not complete:
                    view['pauseReason'] = 'shutdown' if draining else 'stop'
                save('checkpoint.json', view)
                handoff_current_round(view)
                record_usage(HERE, research)
                research.api(None)
                return
        view['phase'] = 'draining' if draining else 'running'
        if opening and not draining and not dispatch.stopped():
            info = view['budget'] = scheduler.budget(opening, jobs)
            if info['reviewDue']:
                view['phase'] = 'awaiting_research_review'
            if info['exhausted'] and not info['inflight'] and login_check_at is None:
                if finish_capped(opening, jobs):
                    waiting_parents = []
                    view['phase'] = 'research_closed'
                    view['queued'] = [r['id'] for r in jobs if r['state'] in {'planned', 'throttled'}]
                    can_open = False
        if not draining and view['checkQueue']['pauseSimulations']:
            view.update(phase='waiting_for_correlations', slots=0)
        if login_check_at is not None:
            view['phase'] = 'waiting_for_login'
            can_open = False
        view['waitingParents'] = waiting_parents
        if late:
            view['latePending'] = [r['id'] for r in late.pending()]
            view['lateAdmitted'] = [r['alpha'] for r in late.rows if r['admission']['status'] == 'admitted']
        if scoped is not None:
            view['scope'] = sorted(scoped)
        save('checkpoint.json', view)
        if draining:
            handoff_current_round(view)
        if not filled and can_open and not enough and not draining and not dispatch.stopped():
            login_check_at = fill_slots(jobs, scoped, active_idea, slots, drain_at, measured)
        time.sleep(3)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workdir', type=Path, required=True, help='V4 executor run directory')
    parser.add_argument('--opening-state', type=Path, default=DEFAULT_STATE, help='Shared V4 opening state, common to all executors')
    parser.add_argument('--baseline', action='store_true')
    parser.add_argument('--finish-batch', type=Path)
    args = parser.parse_args()
    configure_workdir(args.workdir, args.opening_state)
    if (HERE / 'STOP').exists() and not load('checkpoint.json', {}).get('inflight'):
        parser.exit(0, '生产已人工暂停，未连接平台。\n')
    batch = (HERE / args.finish_batch).resolve() if args.finish_batch else None
    if batch and (batch.parent != HERE or not batch.match('batch-*.json') or not batch.is_file()):
        parser.error('--finish-batch requires an existing batch in this run directory')
    with (HERE / 'campaign.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        save('worker.json', {'pid': os.getpid(), 'startedAt': research.now()})
        run(batch)
