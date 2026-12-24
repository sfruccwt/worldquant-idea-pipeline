"""C's shared experiment authorization and binding."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "research-runtime" / "run"))
import wq_runtime


def authorize(folder, action):
    if action not in ("study", "dispatch", "admit", "settle"):
        raise ValueError("Unknown research action")
    return wq_runtime.binding(wq_runtime.gate("C", folder, action))


if __name__ == "__main__":
    print(wq_runtime.apply("C", "status"))
