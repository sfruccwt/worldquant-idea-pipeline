"""Execution boundary for the open-discovery branch."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'research-runtime' / 'run'))
import wq_runtime


def authorize(folder, action):
    """Check before research, each simulation, admission or settlement."""
    if action not in ('study', 'dispatch', 'admit', 'settle'):
        raise ValueError('Unknown research action')
    trial = wq_runtime.gate('B', folder, action)
    return wq_runtime.binding(trial)


if __name__ == '__main__':
    print(wq_runtime.apply('B', 'status'))
