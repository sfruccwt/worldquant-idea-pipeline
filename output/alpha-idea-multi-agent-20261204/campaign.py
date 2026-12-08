"""Dispatch independently reviewed Idea experiments on the task's BRAIN page."""

import importlib.util
import argparse
from datetime import datetime
import msvcrt
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
OUT = HERE.parent
RUN = OUT.parent / 'run'
sys.path.insert(0, str(RUN))
import brain_parallel_reserve as reserve
from brain_idea_feedback import feedback_entry
from brain_formula_preflight import describe, inspect_request
from brain_simulation_usage import result_counts, sample_activity, record_usage

spec = importlib.util.spec_from_file_location('idea', RUN / 'brain-parallel-idea.py')
idea = importlib.util.module_from_spec(spec)
spec.loader.exec_module(idea)
dispatch, research, _ = idea.load_transport(HERE)
dispatch.PEER_STOP = HERE / 'STOP'
ACTIVE = dispatch.ACTIVE | {'unresolved'}
TARGET = 20
FACTORIAL_STATUS = OUT / 'alpha-idea-factorial-20261205' / 'D' / 'status.json'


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
    admitted = {job['alpha']: job['detail']['grade'] for job in jobs
                if job.get('admission', {}).get('status') == 'admitted' and job['alpha'] in live - prior}
    removed = {row['alpha']: row for job in jobs if job.get('admission', {}).get('status') == 'admitted'
               for row in job['admission'].get('mechanismReplacements', [])}
    return {'at': research.now(), 'target': TARGET, 'admitted': admitted, 'removedCombinations': len(removed),
            'netCampaignIncrease': len(admitted) - len(removed), 'slots': slots,
            'activeIdea': active_idea,
            **({'roundFeedback': feedback_entry(HERE / 'results-state.json', active_idea)} if active_idea else {}),
            **result_counts(jobs),
            'completed': sum(job['state'] == 'complete' for job in jobs),
            'inflight': [job['id'] for job in jobs if job['state'] in ACTIVE],
            'queued': [job['id'] for job in jobs if job['state'] in {'planned', 'throttled'}],
            'localFormulaErrors': [{'id': job['id'], 'family': job['family'],
                                    'reason': job.get('disposition')}
                                   for job in jobs if local_formula_error(job)],
            'pendingAdmissions': [job['id'] for job in jobs if job['state'] == 'complete'
                                  and job.get('admission', {}).get('status') == 'pending']}


def handoff_current_round(view):
    if not FACTORIAL_STATUS.exists():
        return
    state = research.read(FACTORIAL_STATUS)
    if state.get('phase') != 'awaiting_current_round':
        return
    state.update(updatedAt=view['at'], currentRoundAdmitted=len(view['admitted']),
                 currentRoundInFlight=view['inflight'], currentRoundPhase=view['phase'])
    research.write(FACTORIAL_STATUS, state)


def register(jobs, history, batches, active_idea=None):
    known = {job['id']: job for job in jobs}
    seen = {research.request_key(job['request']): job['id'] for job in jobs
            if job['state'] not in {'duplicate', 'superseded'}
            and not local_formula_error(job) and not authentication_rejection(job)}
    reserve_history = None
    for path in batches:
        for proposal in research.read(path):
            if active_idea is not None and proposal['family'] != active_idea:
                continue
            recorded = known.get(proposal['id'])
            auth_duplicate = (recorded and recorded['state'] == 'duplicate'
                              and authentication_rejection(known.get(recorded.get('duplicateOf'), {})))
            if recorded is not None and not auth_duplicate:
                if not local_formula_error(recorded) or all(
                        recorded.get(key) == value for key, value in proposal.items()):
                    continue
            parent = proposal.get('parent')
            if parent and (parent not in known or known[parent]['state'] != 'complete'):
                continue
            if not proposal['designReview'] or not proposal['formulaReview']:
                raise ValueError(f"Missing independent review for {proposal['id']}")
            base = known[parent]['request']['settings'] if parent else research.BASE_SETTINGS
            settings = base | proposal.get('settings', {})
            if parent:
                changed = {key for key in settings if settings[key] != base.get(key)}
                scope_changes = changed - {'decay', 'truncation', 'neutralization'}
                if scope_changes:
                    raise ValueError(f"Parent comparison settings differ for {proposal['id']}: {sorted(scope_changes)}")
            request = {'type': 'REGULAR', 'regular': proposal['formula'], 'settings': settings}
            preflight = inspect_request(request)
            job = {**proposal, 'request': request, 'registeredAt': research.now(),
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
                dispatch.save(jobs)
                continue
            for previous_id in proposal.get('supersedes', []):
                previous = known.get(previous_id)
                if previous and previous['state'] in {'planned', 'throttled'}:
                    previous.update(state='superseded', supersededBy=proposal['id'])
                    seen.pop(research.request_key(previous['request']), None)
            key = research.request_key(request)
            if reserve_history is None:
                submitted, pending = reserve.reference()
                reserve_history = {research.actual_key(detail): detail['id']
                                   for detail in [*submitted, *(row['detail'] for row in pending)]}
            duplicate = history.get(key) or reserve_history.get(key) or seen.get(key)
            job['state'] = 'duplicate' if duplicate else 'planned'
            if duplicate:
                job['duplicateOf'] = duplicate
            else:
                seen[key] = job['id']
            if recorded is None:
                jobs.append(job)
                known[job['id']] = job
            else:
                recorded.clear()
                recorded.update(job)
            dispatch.save(jobs)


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
    past = research.read(max((OUT / 'brain-daily-submission').glob('*/account-latest.json')))
    if {row['author'] for row in past} != {account}:
        raise RuntimeError('BRAIN account differs from the simulation history')
    latest = research.account(full=False, cutoff=max(row['dateCreated'] for row in past))
    history = {research.actual_key(row): row['id'] for row in [*past, *latest.values()] if row.get('is')}
    next_check = 0
    next_activity_check = 0

    def get(path):
        nonlocal next_check
        if path.endswith('/check'):
            response = research.api(path)
            retry_after = float(response.get('headers', {}).get('retry-after') or 0)
            next_check = time.time() + max(30, retry_after)
            return response
        return research.get(path)

    while True:
        allocation = load('slot-allocation.json', {'slots': 0})
        active_idea = allocation.get('activeIdea')
        shutdown = allocation.get('shutdown', {})
        drain_at = datetime.fromisoformat(shutdown['drainAt']).timestamp() if shutdown else float('inf')
        pause_at = datetime.fromisoformat(shutdown['pauseAt']).timestamp() if shutdown else float('inf')
        draining = time.time() >= drain_at
        slots = 0 if draining else allocation['slots']
        if not draining and not dispatch.stopped() and time.time() >= next_activity_check:
            sample_activity(HERE, research)
            next_activity_check = time.time() + 300
        view = progress(jobs, baseline, slots, active_idea)
        enough = len(view['admitted']) >= TARGET
        if not enough and not draining and not dispatch.stopped():
            batches = [batch] if batch else sorted(HERE.glob('batch-*.json'))
            register(jobs, history, batches, active_idea)
        approvals = load('admission-reviews.json', {})
        for job in jobs:
            if scoped is not None and job['id'] not in scoped:
                continue
            if time.time() >= pause_at:
                break
            if job['state'] in {'sending', 'uncertain', 'unresolved'} and time.time() >= job.get('reconcileDue', 0):
                dispatch.reconcile(job, jobs)
                job['reconcileDue'] = time.time() + 90
            if job['state'] in {'running', 'awaiting_detail'}:
                dispatch.receive(job, jobs)
            if job['state'] != 'complete' or enough or draining:
                continue
            if active_idea is not None and job['family'] != active_idea:
                continue
            approval = approvals.get(job['id'])
            previous = job.get('admission', {})
            promoted = approval and approval.get('promoteControl') and job.get('role') == 'control'
            reconsider = previous.get('status') == 'rejected' or (previous.get('status') == 'ineligible' and promoted)
            replaced_review = reconsider and approval != job.get('admissionReview')
            if previous.get('status') in (None, 'pending') or replaced_review and approval:
                detail = job['detail']
                if (job.get('role') == 'control' and not promoted) or detail.get('grade') not in research.QUALITY:
                    job['admission'] = {'status': 'ineligible', 'reason': 'control or grade'}
                elif not approval or time.time() < job.get('checkDue', 0):
                    continue
                else:
                    job['reserveByAlpha'] = True
                    job['admissionReview'] = approval
                    job['admission'] = reserve.admit(job, get, HERE, current_idea=True,
                                                    allow_platform_check=time.time() >= next_check)
                    job['checkDue'] = max(time.time() + 20, next_check + 4)
                    if job['admission']['status'] == 'admitted':
                        print('ADMITTED', job['id'], job['alpha'], detail['grade'], flush=True)
                        enough = len(progress(jobs, baseline, slots)['admitted']) >= TARGET
                dispatch.save(jobs)
        view = progress(jobs, baseline, slots, active_idea)
        if (enough or draining or dispatch.stopped()) and (not view['inflight'] or time.time() >= pause_at):
            if not draining and not view['inflight']:
                reserve.refresh_submitted(research.get)
            save('reserve-readback.json', snapshot(*reserve.reference()))
            view = progress(jobs, baseline, slots, active_idea)
            complete = len(view['admitted']) >= TARGET and not view['inflight']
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
        if scoped is not None:
            view['scope'] = sorted(scoped)
        save('checkpoint.json', view)
        if draining:
            handoff_current_round(view)
        if not enough and not draining and not dispatch.stopped():
            free = max(0, slots - len(view['inflight']))
            ready = [job for job in jobs if job['state'] in {'planned', 'throttled'}
                     and (scoped is None or job['id'] in scoped)
                     and (active_idea is None or job['family'] == active_idea)
                     and time.time() >= job.get('dispatchDue', 0)]
            priority = set(allocation.get('priority', []))
            ready.sort(key=lambda job: job['id'] not in priority)
            for job in ready[:free]:
                if time.time() >= drain_at:
                    break
                dispatch.send(job, jobs)
                if job['state'] in {'sending', 'uncertain', 'throttled'}:
                    break
        time.sleep(3)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', action='store_true')
    parser.add_argument('--finish-batch', type=Path)
    args = parser.parse_args()
    batch = (HERE / args.finish_batch).resolve() if args.finish_batch else None
    if batch and (batch.parent != HERE or not batch.match('batch-*.json') or not batch.is_file()):
        parser.error('--finish-batch requires an existing batch in this run directory')
    with (HERE / 'campaign.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        save('worker.json', {'pid': os.getpid(), 'startedAt': research.now()})
        run(batch)
