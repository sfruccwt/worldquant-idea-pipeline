"""Compare frozen overlap forecasts against the references that informed them."""
from collections import Counter, defaultdict
from math import isfinite
from statistics import median

from brain_idea_opening import read, write


def measure(folder, job, baseline):
    """Use only like-for-like references. Missing pairs stay unmeasured."""
    alpha = job.get("alpha")
    if job["state"] != "complete" or not alpha:
        return dict(missing="not_completed")
    snapshot = read(folder / f"coexistence-{alpha}.json", {})
    if not snapshot:
        return dict(missing="no_comparison")
    if (snapshot["job"], snapshot["alpha"], snapshot["binding"]) != (job["id"], alpha, job["binding"]):
        raise ValueError("Comparison does not belong to the registered prediction")
    pairs = {(p["group"], p["against"]):p for p in snapshot["pairs"]}
    if len(pairs) != len(snapshot["pairs"]):
        raise ValueError("Repeated comparison")
    if not baseline or not baseline.issubset(pairs):
        return dict(missing="reference_gap", uncovered=len(baseline - pairs.keys()))
    rows = [pairs[k] for k in sorted(baseline)]
    if any(p["days"] < 500 or p["r"] is None or not isfinite(p["r"]) for p in rows):
        return dict(missing="invalid_comparison")
    largest = max(rows, key=lambda p:p["r"])
    return dict(observed=largest["r"], nearest=largest["against"], group=largest["group"],
                days=largest["days"], actualRetained=bool((job.get("economicReview") or {}).get("retain")))


def compare(folder, jobs, universe):
    """Pair consecutive registrations by size before considering completion or checks."""
    baseline = {(group, alpha) for alpha, group in universe.items()}
    by_size = defaultdict(list)
    for j in sorted(jobs, key=lambda j:j["id"]):
        if j.get("role") == "candidate":
            by_size[len(j["benchmarks"])].append(j)
    pairs, unpaired = [], []
    for size, group in sorted(by_size.items()):
        if len(group) % 2:
            unpaired.append(group[-1]["id"])
        for left, right in zip(group[::2], group[1::2]):
            members = []
            for j in (left, right):
                pred = j["forecast"]["maximumCorrelationProxy"]
                if not isfinite(pred):
                    raise ValueError("No finite registered overlap forecast")
                members.append(dict(job=j["id"], forecast=pred, **measure(folder, j, baseline)))
            low, high = sorted(members, key=lambda r:r["forecast"])
            row = dict(size=size, registered=[left["id"], right["id"]], low=low, high=high)
            if low["forecast"] == high["forecast"]:
                row["direction"] = "forecast_tie"
            elif "missing" in low or "missing" in high:
                row["direction"] = "unknown"
            else:
                diff = high["observed"] - low["observed"]
                row.update(realizedGap=diff, direction="correct" if diff > 0 else "reversed" if diff < 0 else "tie")
            pairs.append(row)
    counts = Counter(p["direction"] for p in pairs)
    n = len(pairs) - counts["forecast_tie"]
    observed = [p["realizedGap"] for p in pairs if "realizedGap" in p]
    summary = dict(references=len(universe), directional=n, measured=len(observed), counts=dict(counts),
                   bounds=[counts["correct"]/n, (counts["correct"]+counts["unknown"])/n] if n else None,
                   medianGap=median(observed) if observed else None)
    return dict(summary=summary, pairs=pairs, unpaired=unpaired)


def reconcile(folder, jobs):
    evidence = read(folder / "development.json", {})
    if "comparisonUniverse" not in evidence:
        return
    comparison = compare(folder, jobs, evidence["comparisonUniverse"])
    write(folder / "overlap-comparison.json", comparison)
    return comparison["summary"]
