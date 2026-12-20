"""Run a single V5 research session using the consultant admission policy."""
import argparse
import importlib.util
import msvcrt
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from brain_data import CODE, OUTPUT, ROOT

CAMPAIGN = CODE / 'output/alpha-idea-multi-agent-20261204/campaign.py'
NODE = ROOT.parent / 'research-reach/runtime/node/node.exe'


def worker(folder):
    spec = importlib.util.spec_from_file_location('campaign', CAMPAIGN)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.configure_workdir(folder, folder / 'openings.json')
    # One executor multiplexes independent predictions on the same BRAIN page.
    mod.OPENING_STATE = None
    return mod


def run(folder, cache):
    if folder.parent != OUTPUT or not folder.name.startswith('alpha-idea-v5-'):
        raise ValueError('Use a dedicated V5 output directory')
    mod = worker(folder)
    allocation = mod.load('slot-allocation.json', {})
    if allocation.get('pipeline') != 'V5' or not 1 <= allocation['slots'] <= 8:
        raise ValueError('Set the V5 slot allocation after checking other active work')
    if (folder / 'STOP').exists() and not mod.load('checkpoint.json', {}).get('inflight'):
        raise ValueError('Research paused')
    with (folder / 'campaign.lock').open('a+b') as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        history = folder / 'consultant-history.json'
        if cache and not history.exists():
            shutil.copyfile(cache, history)
        mod.save('worker.json', {'pid': os.getpid(), 'startedAt': mod.research.now()})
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


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('workdir', type=Path)
    parser.add_argument('--history', type=Path)
    args = parser.parse_args()
    run(args.workdir.resolve(), args.history)
