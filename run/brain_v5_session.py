"""Run a single V5 research session using the consultant admission policy."""
import argparse
import importlib.util
import json
import msvcrt
import os
from pathlib import Path
import shutil
import subprocess
import time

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


def connected(folder, mod):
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
            mod.run()
        finally:
            if transport.poll() is None:
                if mod.load('command.json', {}).get('action') != 'finish':
                    mod.save('command.json', {'id': f'close-{time.time_ns()}', 'action': 'finish'})
                transport.wait(timeout=100)
            print('Browser cleanup', mod.load('browser-cleanup.json', {}), flush=True)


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
    args = parser.parse_args()
    run(args.workdir.resolve(), args.history, args.review_timeouts)
