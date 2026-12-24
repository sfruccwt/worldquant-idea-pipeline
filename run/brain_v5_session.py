"""Run a single V5 research session using the consultant admission policy."""
import argparse
from datetime import datetime, timezone
import importlib.util
import json
import msvcrt
import os
from pathlib import Path
import shutil
import subprocess
import time
from urllib.parse import urlparse

from brain_data import CODE, OUTPUT, ROOT

CAMPAIGN = CODE / 'output/alpha-idea-multi-agent-20261204/campaign.py'
NODE = ROOT.parent / 'research-reach/runtime/node/node.exe'
CONTROL = ROOT.parent / 'personal-toolbox/browser-tools/run/scripts/shared-browser-control.mjs'


def worker(folder):
    spec = importlib.util.spec_from_file_location('campaign', CAMPAIGN)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.configure_workdir(folder, folder / 'openings.json')
    # One executor multiplexes independent predictions on the same BRAIN page.
    mod.OPENING_STATE = None
    from brain_v5_runtime import bind_transport
    bind_transport(mod.research)
    return mod


def released(cleanup):
    if cleanup.get('closed') and cleanup.get('remaining') == 0:
        return True
    status = subprocess.run([str(NODE), str(CONTROL), 'status'], capture_output=True,
                            timeout=20, creationflags=subprocess.CREATE_NO_WINDOW)
    if status.returncode:
        return False
    state = json.loads(status.stdout)
    return state.get('taskSessions') == 0 and state.get('ownedPages') == 0


def connected(folder, mod, *, on_ready=None):
    initial = mod.load('command.json', {}).get('id')
    log = folder / f'transport-{time.time_ns()}.log'
    with log.open('w', encoding='utf-8') as stream:
        transport = subprocess.Popen([str(NODE), str(ROOT / 'run/brain-factor-library-runner.mjs'),
                                      str(folder)], stdout=stream, stderr=stream,
                                     creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            for _ in range(120):
                if transport.poll() is not None:
                    raise RuntimeError(f'Transport stopped, see {log.name}')
                if 'browser_ready' in log.read_text(encoding='utf-8', errors='replace'):
                    break
                time.sleep(1)
            else:
                raise TimeoutError('Transport startup')
            print('BRAIN ready', mod.research.now(), flush=True)
            (on_ready or mod.run)()
        finally:
            if transport.poll() is None:
                last = mod.load('command.json', {})
                if last.get('id') == initial or last.get('action') != 'finish':
                    mod.save('command.json', {'id': f'close-{time.time_ns()}', 'action': 'finish'})
                transport.wait(timeout=100)
            print('Browser cleanup', mod.load('browser-cleanup.json', {}), flush=True)
            if folder.name.startswith('alpha-idea-v5-r2-A-'):
                from brain_idea_search import record_sources
                record_sources(folder, mod.reserve.policy().tools.PNL_SOURCES)


def supervise(folder, mod):
    """Reconnect once after a transport timeout or an interrupted initial account check. The campaign reconciles uncertain POSTs."""
    previous = mod.load('browser-cleanup.json', {})
    try:
        connected(folder, mod)
    except RuntimeError as exc:
        lost_startup = ('SHARED_TOOL_FAILED' in str(exc) and 'no command was replayed' in str(exc)
                        and not (folder/'baseline.json').exists() and not (folder/'results-state.json').exists())
        if (not lost_startup and 'MCP request timeout' not in str(exc)) or (folder / 'STOP').exists():
            raise
        cleanup = mod.load('browser-cleanup.json', {})
        if not released(cleanup if previous != cleanup else {}):
            raise
        print('Reconnecting from saved receipts', mod.research.now(), flush=True)
        connected(folder, worker(folder))


def settlement_access(folder):
    """Only the original independent executor may read back an expired trial."""
    from brain_v5_runtime import current_trial
    task = current_trial(folder, 'settle')
    if not task or task['kind'] != 'trial' or time.time() < datetime.fromisoformat(task['end']).timestamp():
        raise PermissionError('Settlement requires a trial past its admission cutoff')
    import wq_runtime
    wq_runtime.quota('A')
    if (folder / 'STOP').exists() or wq_runtime.load()['A'].get('hold'):
        raise PermissionError('Settlement connection paused')
    return {k: task[k] for k in ('cycle', 'version', 'executor')}


def accepted_flight(mod, jobs, binding):
    pending = [job for job in jobs if job['state'] in mod.ACTIVE]
    if not pending:
        raise ValueError('No outstanding simulations')
    for job in pending:
        receipt = job.get('dispatch') or {}
        location = (receipt.get('headers') or {}).get('location') or ''
        if (job['state'] not in {'running', 'awaiting_detail'} or job.get('binding') != binding
                or receipt.get('status') != 201 or not job.get('simulation')
                or urlparse(location).path.rstrip('/').split('/')[-1] != job['simulation']):
            raise ValueError('Review outstanding dispatch receipts before continuing')
    return pending


def drain_receipts(folder, mod, jobs, pending, binding):
    from brain_idea_trial import deferred
    account = mod.load('consultant-history.json', {})['account']
    if settlement_access(folder) != binding or mod.research.get('/users/self')['body']['id'] != account:
        raise PermissionError('Settlement identity differs from the original trial')
    baseline = mod.load('baseline.json', None)
    while pending:
        for job in pending[:]:
            if job['state'] == 'running' and mod.research.brain.simulation_poll_wait(job):
                continue
            if settlement_access(folder) != binding:
                raise PermissionError('Settlement identity changed')
            try:
                mod.dispatch.receive(job, jobs)
            finally:
                mod.save('checkpoint.json', dict(mod.progress(jobs, baseline, 0), phase='draining'))
            if job['state'] in {'running', 'awaiting_detail'}:
                continue
            if job['state'] == 'complete' and job['detail']['author'] != account:
                raise PermissionError('Recovered Alpha account differs')
            if job['state'] not in {'complete', 'failed', 'platform_reused', 'receipt_mismatch'}:
                raise RuntimeError('Settlement needs further reconciliation')
            pending.remove(job)
        if pending:
            if (folder / 'STOP').exists():
                return
            time.sleep(2)
    deferred(jobs, mod.save)
    mod.dispatch.save(jobs)
    mod.save('reserve-readback.json', mod.snapshot(*mod.reserve.reference()))
    mod.save('checkpoint.json', dict(mod.progress(jobs, baseline, 0), phase='paused', pauseReason='shutdown'))
    mod.record_usage(folder, mod.research)


def verify_previous_exit(folder, original, prior):
    """Keep a failed close receipt separate from a later observation of browser exit."""
    if prior.get('closed') and prior.get('remaining') == 0:
        return None
    if prior.get('closed') is not False or not prior.get('error'):
        raise RuntimeError('Verify closure of the previous session first')
    control = subprocess.run([str(NODE), str(CONTROL), 'status'], check=True, timeout=20,
                             capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
    if json.loads(control.stdout).get('running') is not False:
        raise RuntimeError('A failed page close needs independent reconciliation')
    inspect = """
$ErrorActionPreference = 'Stop'
$worker = [int]$env:WQ_PREVIOUS_WORKER
$filter = "Name='chrome.exe' OR Name='node.exe' OR ProcessId=$worker"
$rows = Get-CimInstance -ClassName Win32_Process -Filter $filter
$chrome = @($rows | Where-Object { $_.Name -eq 'chrome.exe' -and $_.CommandLine -like '*chrome-login-profile*' })
$owners = @($rows | Where-Object { $_.ProcessId -eq $worker })
$nodes = @($rows | Where-Object {
    $_.Name -eq 'node.exe' -and $_.CommandLine -like '*brain-factor-library-runner.mjs*' -and
    $_.CommandLine -like "*$env:WQ_PREVIOUS_FOLDER*"
})
[pscustomobject]@{worker=$owners.Count; profile=$chrome.Count; transport=$nodes.Count} | ConvertTo-Json -Compress
"""
    observed = subprocess.run(['powershell.exe','-NoProfile','-NonInteractive','-Command',inspect],
                              env=dict(os.environ, WQ_PREVIOUS_WORKER=str(original['pid']),
                                       WQ_PREVIOUS_FOLDER=folder.name), check=True, timeout=20,
                              capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
    counts = json.loads(observed.stdout)
    if counts != dict(worker=0, profile=0, transport=0):
        raise RuntimeError('Previous browser, worker or transport is still present')
    return dict(at=datetime.now(timezone.utc).isoformat(), sharedRunning=False, counts=counts)


def settle(folder):
    binding = settlement_access(folder)
    with (folder / 'campaign.lock').open('a+b') as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        mod = worker(folder)
        original = mod.load('worker.json', {})
        if (mod.load('binding.json', {}) != binding or original.get('binding') != binding
                or mod.load('trial-start.json', {}).get('binding') != binding):
            raise PermissionError('Trial binding differs')
        prior = mod.load('browser-cleanup.json', {})
        exit_check = verify_previous_exit(folder, original, prior)
        jobs = mod.load('results-state.json', [])
        pending = accepted_flight(mod, jobs, binding)
        start = dict(pid=os.getpid(), startedAt=mod.research.now(), binding=binding, action='settle')
        mod.save(f"settle-start-{time.time_ns()}.json", dict(previous=original, cleanup=prior,
                                                            exitCheck=exit_check, start=start,
                                                            jobs=[r['id'] for r in pending]))
        mod.save('worker.json', start)
        mod.save('browser-cleanup.json', dict(closed=False, startedAt=start['startedAt']))
        connected(folder, mod, on_ready=lambda: drain_receipts(folder, mod, jobs, pending, binding))
        last = mod.load('browser-cleanup.json', {})
        if not last.get('closed') or last.get('remaining') != 0 or last == prior:
            raise RuntimeError('Settlement page closure not confirmed')


def recovered_queue(jobs):
    """Reopen an expired observation once, after another ID proves service recovery."""
    from brain_prod_check import value
    from brain_v5_research import outcome
    if any(outcome(row) in ('waiting_prod', 'waiting_local', 'deferred', 'planned', 'running', 'sending',
                            'uncertain', 'unresolved', 'awaiting_detail', 'throttled') for row in jobs):
        raise ValueError('Finish the ordinary queue before the recovery pass')
    latest = max((row.get('prodEnded', 0) for row in jobs
                  if row.get('prodEnded') and any(value(h['response'], row['alpha']) is not None
                                                for h in row.get('checkHistory', []) if h.get('response'))),
                 default=0)
    reopened = []
    for row in jobs:
        if (outcome(row) != 'prod_timeout' or row.get('expiredProduction')
                or row['prodEnded'] >= latest):
            continue
        row['expiredProduction'] = {k:row.pop(k) for k in
                                    ('prodStarted', 'prodEnded', 'admission', 'checkAttempts') if k in row}
        row['admission'] = dict(status='pending', alpha=row['alpha'], reason='恢复后重新核对当前名单')
        reopened.append(row['id'])
    return reopened


def run(folder, cache, review_timeouts=False):
    from brain_v5_runtime import SLOT_LIMIT, require_executor
    if folder.parent != OUTPUT or not folder.name.startswith('alpha-idea-v5-'):
        raise ValueError('Use a dedicated V5 output directory')
    binding = require_executor(folder, 'run')
    mod = worker(folder)
    allocation = mod.load('slot-allocation.json', {})
    if (allocation.get('pipeline') != 'V5' or not 0 <= allocation['slots'] <= SLOT_LIMIT
            or (not allocation['slots'] and not (folder/'results-state.json').is_file())):
        raise ValueError('Set the V5 slot allocation after checking other active work')
    if (folder / 'STOP').exists() and not mod.load('checkpoint.json', {}).get('inflight'):
        raise ValueError('Research paused')
    with (folder / 'campaign.lock').open('a+b') as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        if review_timeouts:
            if allocation['slots'] or mod.load('checkpoint.json', {}).get('phase') != 'paused':
                raise ValueError('Recovery requires a paused queue with zero simulation slots')
            jobs = mod.load('results-state.json', [])
            reopened = recovered_queue(jobs)
            if not reopened:
                raise ValueError('No expired observations with subsequent recovery')
            mod.dispatch.save(jobs)
            print('Checking after recovery', reopened, flush=True)
        history = folder / 'consultant-history.json'
        if cache and not history.exists():
            shutil.copyfile(cache, history)
        start = {'pid': os.getpid(), 'startedAt': mod.research.now(), 'binding': binding}
        first = mod.load('trial-start.json', {})
        if first and first.get('binding') != binding:
            raise PermissionError('Existing study has a different executor or release')
        if not first:
            from brain_v5_runtime import current_trial, state
            registered = mod.load('results-state.json', [])
            if any(j.get('binding') != binding or j.get('requestStartedAt') for j in registered):
                raise ValueError('Reconcile previous simulations before a new experiment')
            release = current_trial(folder) or state()['release']
            mod.save('trial-start.json', dict(start, startedAt=release['start']))
        mod.save('worker.json', start)
        supervise(folder, mod)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('workdir', type=Path)
    parser.add_argument('--history', type=Path)
    parser.add_argument('--review-timeouts', action='store_true')
    parser.add_argument('--settle', action='store_true')
    args = parser.parse_args()
    if args.settle:
        if args.history or args.review_timeouts:
            parser.error('Settlement reads only the original directory')
        settle(args.workdir.resolve())
    else:
        run(args.workdir.resolve(), args.history, args.review_timeouts)
