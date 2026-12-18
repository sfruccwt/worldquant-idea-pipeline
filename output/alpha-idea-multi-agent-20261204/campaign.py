"""Dispatch independently reviewed Idea experiments on the task's BRAIN page."""

import importlib.util
import argparse
from datetime import datetime, timezone
from heapq import nlargest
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
import brain_parallel_reserve as reserve
from brain_idea_feedback import enhancement_todos, feedback_entry
from brain_idea_opening import (DEFAULT_STATE, active_assignment, admission_pending, campaign_results,
                                locked_state, measured_result, validate_proposal, workdir_key)
from brain_formula_preflight import describe, inspect_request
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


def configure_workdir(workdir, opening_state):
    global HERE, dispatch, research, ACTIVE, OPENING_STATE
    HERE = Path(workdir).resolve()
    HERE.mkdir(parents=True, exist_ok=True)
    OPENING_STATE = Path(opening_state).resolve()
    dispatch, research, _ = idea.load_transport(HERE)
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
    admitted = {job['alpha']: 'V4' for job in jobs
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
            'activeIdea': active_idea,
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
    """Restore the worker-wide /check delay separately from per-Alpha deferrals."""
    due = 0
    for job in jobs:
        receipt = (job.get('admission') or {}).get('fullCheck') or {}
        history = job.get('checkHistory') or []
        last = history[-1] if history else {}
        at = last.get('at') or receipt.get('at')
        if at:
            delay = last.get('retryAfter') or dispatch.retry(receipt)
            due = max(due, datetime.fromisoformat(at).timestamp() + max(30, delay))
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


def empty_check_at(row):
    receipt = (row.get('admission') or {}).get('fullCheck') or {}
    history = row.get('checkHistory') or []
    if (receipt.get('status') == 200 and receipt.get('body') == '' and dispatch.retry(receipt) > 0
            and history and history[-1].get('status') == 200 and not history[-1].get('verdicts')):
        return datetime.fromisoformat(history[-1]['at']).timestamp()
    return None


def first_check_candidate(row, history):
    if any(h.get('status') != 429 for h in history):
        return False
    detail = (row.get('detail') or {}).get('is') or {}
    return v4.decision(detail.get('checks') or [], simulation=True) == 'passed'


def awaiting_first_response(row):
    """Full simulation verdict, with no check yet or only throttled requests."""
    receipt = (row.get('admission') or {}).get('fullCheck')
    return (not receipt or receipt.get('status') == 429) and first_check_candidate(row, row.get('checkHistory') or [])


def first_check_slot(jobs, position, candidate):
    """Use a spare even turn only for a candidate already due at the last eighth turn."""
    recent = nlargest(6, ((h, row, i) for row in jobs for i, h in enumerate(row.get('checkHistory') or [])),
                      key=lambda item: item[0]['at'])
    offset = position % 8
    if offset:
        previous = recent[offset - 1][0]
        start = datetime.fromisoformat(previous['at']).timestamp() - (previous.get('elapsedSeconds') or 0)
        if candidate.get('checkDue', 0) > start:
            return False
    # Only positions n-2, n-4 and n-6 could have used this opportunity.
    return not any(first_check_candidate(row, row['checkHistory'][:i]) for _, row, i in recent[1::2])


def next_correlation_check(jobs, now):
    """Reserve at least every other check for the oldest due version."""
    ready = [row for row in jobs if (row.get('admission') or {}).get('coexistenceChecked')
             and row['admission']['status'] in ('pending', 'deferred') and row.get('checkDue', 0) <= now]
    oldest = min(ready, key=lambda row: row.get('checkDue', 0), default=None)
    position = 1 + sum(len(row.get('checkHistory') or []) for row in jobs)
    if len(ready) < 2 or position % 2:
        return oldest

    waiting = [(at, row) for row in ready
               if (at := empty_check_at(row)) is not None and 900 <= now - at < 1800]
    # Only the regular eighth turn can postpone a nonurgent recheck.
    if position >= 8 and (not waiting or position % 8 == 0 and len(waiting) == 1 and now - waiting[0][0] < 1500):
        first = min((row for row in ready if awaiting_first_response(row)),
                    key=lambda row: row.get('checkDue', 0), default=None)
        if first is not None and first is not oldest:
            recent = sum(1 for row in jobs
                         if (at := empty_check_at(row)) is not None and 0 <= now - at < 300)
            if recent < 3 and first_check_slot(jobs, position, first):
                return first
    return min(waiting, key=lambda pair: pair[0])[1] if waiting else oldest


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
    if now < job.get('checkDue', 0):
        return False
    if allow_platform_check:
        turn = next_correlation_check(jobs, now)
        allow_platform_check = turn is None or turn is job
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
    job['admission'] = reserve.admit({**job, 'state': 'complete'}, get, HERE,
                                    current_idea=True, allow_platform_check=allow_platform_check)
    outcome = job['admission']
    receipt = outcome.get('fullCheck') or {}
    body = receipt.get('body')
    rows = ((body.get('is') or {}).get('checks') or []) if isinstance(body, dict) else []
    if receipt:
        attempt = check_attempt(receipt, research.now())
        # Refreshing submitted references and comparing curves can cross a recheck boundary.
        attempt['selectedAt'] = datetime.fromtimestamp(now, timezone.utc).isoformat()
        job.setdefault('checkHistory', []).append(attempt)
    job['consultantProfile'] = outcome.get('consultantProfile') or v4.profile(
        detail['is'], rows or detail['is'].get('checks', []), {})
    delay = 30
    if outcome['status'] == 'pending' and ('fullCheck' in outcome or not outcome.get('coexistenceChecked')):
        job['checkAttempts'] = job.get('checkAttempts', 0) + 1
        if job['checkAttempts'] >= 4:
            outcome['status'] = 'deferred'
            delay = 900
    job['checkDue'] = time.time() + max(delay, dispatch.retry(receipt))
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


def fill_slots(jobs, scoped, active_idea, slots, drain_at):
    """Fill vacant slots once and return the login recheck time on an authentication rejection."""
    allocation = load('slot-allocation.json', {'slots': 0})
    free = min(slots, allocation['slots']) - sum(job['state'] in ACTIVE for job in jobs)
    if free <= 0:
        return None
    if allocation.get('shutdown'):
        drain_at = min(drain_at, datetime.fromisoformat(allocation['shutdown']['drainAt']).timestamp())
    ready = dispatch_queue(jobs, scoped, active_idea, time.time())
    priority = set(allocation.get('priority', []))
    ready.sort(key=lambda job: job['id'] not in priority)
    for job in ready[:free]:
        if time.time() >= drain_at or dispatch.stopped():
            break
        dispatch.send(job, jobs)
        if authentication_rejection(job):
            return time.time() + max(30, dispatch.retry(job['dispatch']))
        if job['state'] in {'sending', 'uncertain', 'throttled'}:
            break
    return None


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
    scoped = {proposal['id'] for proposal in research.read(batch)} if batch else None
    if scoped is not None and any(job['id'] not in scoped and job['state'] in ACTIVE for job in jobs):
        raise RuntimeError('Resolve existing simulations outside the selected batch before restarting')
    account_details = simulation_history(account)
    history = {research.actual_key(row): row['id'] for row in account_details.values()}
    waiting_parents = load('checkpoint.json', {}).get('waitingParents', [])
    next_check = resume_check_time(jobs)
    next_activity_check = 0
    login_check_at = None

    def get(path):
        nonlocal next_check, login_check_at
        if path.endswith('/check'):
            response = timed_check(path)
            next_check = time.time() + max(30, dispatch.retry(response))
            if response.get('status') == 401:
                login_check_at = next_check
            return response
        return research.get(path)

    while True:
        allocation = load('slot-allocation.json', {'slots': 0})
        opening = active_assignment(OPENING_STATE, HERE) if OPENING_STATE is not None else None
        active_idea = (opening['family'] if opening else None) if OPENING_STATE is not None else allocation.get('activeIdea')
        can_open = OPENING_STATE is None or opening is not None
        shutdown = allocation.get('shutdown', {})
        drain_at = datetime.fromisoformat(shutdown['drainAt']).timestamp() if shutdown else float('inf')
        pause_at = datetime.fromisoformat(shutdown['pauseAt']).timestamp() if shutdown else float('inf')
        draining = time.time() >= drain_at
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
        if can_open and not enough and not draining and not dispatch.stopped():
            batches = [batch] if batch else sorted(HERE.glob('batch-*.json'))
            if opening:
                with locked_state(OPENING_STATE) as state:
                    peers = [job for path in state['campaigns'] if workdir_key(path) != workdir_key(HERE)
                             for job in campaign_results(path) if job.get('request')]
                    waiting_parents = register(jobs, history, batches, active_idea, account_details=account_details,
                                               opening=opening, peers=peers)
            else:
                waiting_parents = register(jobs, history, batches, active_idea, account_details=account_details)
        for job in jobs:
            if login_check_at is not None or time.time() >= pause_at:
                break
            if scoped is None or job['id'] in scoped:
                if job['state'] in {'sending', 'uncertain', 'unresolved'} and time.time() >= job.get('reconcileDue', 0):
                    dispatch.reconcile(job, jobs)
                    job['reconcileDue'] = time.time() + 90
                if job['state'] in {'running', 'awaiting_detail'}:
                    dispatch.receive(job, jobs)
        refill = (can_open and not enough and not dispatch.stopped()
                  and sum(job['state'] in ACTIVE for job in jobs) < slots
                  and bool(dispatch_queue(jobs, scoped, active_idea, time.time())))
        filled = False
        for job in admission_turns(jobs, lambda now: now >= next_check, refill=refill):
            if login_check_at is not None or time.time() >= pause_at:
                break
            # Leave a due /check first so a 401 still stops dispatch. An unlimited run can
            # start the next simulations before the slow local review of a finished Alpha.
            if refill and not filled and view['target'] is None and time.time() < next_check:
                filled = True
                login_check_at = fill_slots(jobs, scoped, active_idea, slots, drain_at)
                if login_check_at is not None:
                    break
            if evaluate_admission(job, get, allow_platform_check=time.time() >= next_check, jobs=jobs):
                if job['admission']['status'] == 'admitted':
                    print('ADMITTED', job['id'], job['alpha'], 'V4', flush=True)
                dispatch.save(jobs)
        view = progress(jobs, baseline, slots, active_idea)
        enough = view['targetReached']
        settled = not view['inflight'] and not view['pendingAdmissions']
        if (enough or draining or dispatch.stopped()) and (settled or time.time() >= pause_at):
            if not draining and not view['inflight'] and login_check_at is None:
                reserve.refresh_submitted(research.get)
            save('reserve-readback.json', snapshot(*reserve.reference()))
            view = progress(jobs, baseline, slots, active_idea)
            view['waitingParents'] = waiting_parents
            complete = view['targetReached'] and not view['inflight'] and not view['pendingAdmissions']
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
        if login_check_at is not None:
            view['phase'] = 'waiting_for_login'
            can_open = False
        view['waitingParents'] = waiting_parents
        if scoped is not None:
            view['scope'] = sorted(scoped)
        save('checkpoint.json', view)
        if draining:
            handoff_current_round(view)
        if not filled and can_open and not enough and not draining and not dispatch.stopped():
            login_check_at = fill_slots(jobs, scoped, active_idea, slots, drain_at)
        time.sleep(3)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workdir', type=Path, required=True, help='V4 executor run directory')
    parser.add_argument('--opening-state', type=Path, default=DEFAULT_STATE, help='Shared V4 opening state, common to all executors')
    parser.add_argument('--baseline', action='store_true')
    parser.add_argument('--finish-batch', type=Path)
    args = parser.parse_args()
    configure_workdir(args.workdir, args.opening_state)
    batch = (HERE / args.finish_batch).resolve() if args.finish_batch else None
    if batch and (batch.parent != HERE or not batch.match('batch-*.json') or not batch.is_file()):
        parser.error('--finish-batch requires an existing batch in this run directory')
    with (HERE / 'campaign.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        save('worker.json', {'pid': os.getpid(), 'startedAt': research.now()})
        run(batch)
