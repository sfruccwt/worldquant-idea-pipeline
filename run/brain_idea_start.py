"""Run one independent Idea trial under the assigned runtime ticket."""
import argparse
from math import isfinite
from pathlib import Path

from brain_data import OUTPUT
from brain_idea_opening import write
from brain_v5_research import read
from brain_v5_runtime import current_trial
from brain_v5_session import run


def start(folder, question, prediction, sizes, min_sharpe, edge):
    task = current_trial(folder, "run")
    if not task or task["kind"] != "trial":
        raise ValueError("Use a claimed independent trial")
    if (not question.strip() or not prediction.strip() or not sizes
            or not all(isfinite(v) and v >= 0 for v in (min_sharpe, edge))):
        raise ValueError("Provide the question, prediction and nonnegative rejection thresholds")
    comparison = (f"全池夏普与 {min_sharpe:.2f} 比，同本金可投资情景年化收益与 {edge:.2%} 比。"
                  "另以实际日盈亏和全部已交、现役顾问名单逐对检验共存。")
    plan = dict(question=question, prediction=prediction, comparison=comparison,
                dimensions=sorted(set(sizes)), minSharpe=min_sharpe, minConstrainedReturn=edge)
    path = folder / "research-plan.json"
    if path.exists() and read(path) != plan:
        raise ValueError("The forecast for this trial has already been registered")
    if not path.exists():
        write(path, plan)
    # Refresh every ID newer than the last complete account snapshot at startup.
    caches = [p for p in OUTPUT.glob("alpha-idea-v5-*/consultant-history.json") if p.parent != folder]
    history = max(caches, key=lambda p: p.stat().st_mtime, default=None)
    run(folder, history)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("question")
    cli.add_argument("prediction")
    cli.add_argument("--sizes", type=int, nargs="+", choices=(2, 3, 4), default=[2, 3])
    cli.add_argument("--min-sharpe", type=float, default=1.58)
    cli.add_argument("--min-constrained-return", type=float, default=.02)
    args = cli.parse_args()
    start(args.folder.resolve(), args.question, args.prediction,
          args.sizes, args.min_sharpe, args.min_constrained_return)
