"""Read-only developer study of missing historical daily PnL for compact USA D1 sources."""
import argparse
from collections import Counter
from datetime import datetime
from pathlib import Path
import random
import shutil
import time

import numpy as np
import pandas as pd

from brain_data import OUTPUT
from brain_idea_opening import write
from brain_idea_search import (controls, exposure_matrix, proposals, representatives,
                               source_code)
from brain_idea_trial import check_settlements
from brain_parallel_reserve import policy, reference
from brain_v5_runtime import current_trial
from brain_v5_session import connected, worker

CUTOFF = "2022-12-30"


def eligible(details, base, cached, limit):
    """The available and missing samples use identical metadata restrictions."""
    selected = {}
    for alpha, d in details.items():
        info = source_code(d, base, CUTOFF)
        if info:
            selected[alpha] = info[1]
    missing = sorted(k for k, ops in selected.items() if ops <= limit and k not in cached)
    return selected, missing


def daily(alpha, receipt):
    body = receipt.get("body")
    if (receipt.get("status") != 200 or receipt.get("path") != f"/alphas/{alpha}/recordsets/daily-pnl"
            or not isinstance(body, dict) or body.get("schema", {}).get("name") != "daily-pnl"
            or not body.get("records")):
        return
    try:
        days, values = zip(*body["records"], strict=True)
        series = pd.Series(values, index=pd.to_datetime(days), dtype=float).dropna().sort_index()
    except (TypeError, ValueError, OverflowError):
        return
    if series.index.is_unique and not series.empty and np.isfinite(series).all():
        return series


def summary(rows, dates, comparisons, fresh):
    """Measure available supply. All correlations describe the development period."""
    sources = representatives(rows, dates)
    pool, cov = proposals(sources, dates, comparisons, [2, 3])
    by_size = {}
    for size in (2, 3):
        group = [row for row in pool if len(row[1]) == size]
        low = [row for row in group if row[3] < .70]
        # Use the same ranking budget for each size. Exclude overlap with earlier choices.
        top = low[:3000]
        selected = []
        if top:
            ids = np.asarray([row[1] for row in top])
            norms = np.sqrt(cov[ids[:, :, None], ids[:, None, :]].sum(axis=(1, 2)))
            available = np.ones(len(ids), dtype=bool)
            for i, group_ids in enumerate(ids):
                if not available[i]:
                    continue
                selected.append([sources[j]["alpha"] for j in group_ids])
                overlap = cov[:, group_ids].sum(axis=1)[ids].sum(axis=1) / (norms * norms[i])
                available &= overlap < .70
        by_size[size] = dict(proposals=len(group), belowLimit=len(low), examined=len(top),
                             separated=len(selected), usingNew=sum(bool(set(v) & fresh) for v in selected),
                             examples=selected)
    return dict(controls=len(rows), distinct=len(sources),
                byOperators=dict(Counter(r["ops"] for r in sources)), bySize=by_size)


def compare(details, paths, base, refs, fresh):
    prior = {k: v for k, v in paths.items() if k not in fresh}
    rows = controls(details.values(), prior, base, CUTOFF)
    dates = max((row["series"].index for row in rows), key=len)
    comparisons = exposure_matrix(prior, dates, refs)
    return dict(cutoff=CUTOFF, references=len(refs), available=len(set(prior) & set(refs)),
                before=summary(rows, dates, comparisons, set()),
                after=summary(controls(details.values(), paths, base, CUTOFF), dates, comparisons, fresh))


def authorize(folder):
    t = current_trial(folder, "study")
    if not t or t["kind"] != "study" or t["slots"] != 0:
        raise PermissionError("Requires an independent zero-slot study")
    return t


def acquire(folder, research, selected, batch, deadline):
    attempts, added = [], {}
    due = 0.
    throttles = 0
    for alpha in batch:
        path = f"/alphas/{alpha}/recordsets/daily-pnl"
        for _ in range(3):
            if max(time.time(), due) + 45 >= deadline:
                return attempts, added
            while time.time() < due:
                time.sleep(min(5., max(0., due - time.time())))
                authorize(folder)
            response = research.api(path)
            series = daily(alpha, response)
            if series is not None:
                write(folder / "daily-pnl" / (alpha + ".json"), response)
                added[alpha] = series
            retry = (response.get("headers") or {}).get("retry-after")
            status = response.get("status")
            attempts.append(dict(alpha=alpha, ops=selected[alpha], status=status, time=response.get("at"),
                                 days=len(series) if series is not None else 0, retryAfter=retry))
            write(folder / "coverage-readback.json", attempts)
            if status not in (200, 202, 404, 429):
                return attempts, added
            delay = 1 if series is not None or status == 404 else 8
            if status == 429:
                throttles += 1
                delay = 60
                if throttles >= 2:
                    return attempts, added
            try:
                due = time.time() + max(delay, float(retry or 0))
            except (TypeError, ValueError):
                return attempts, added
            if series is not None or status == 404:
                break
    return attempts, added


def sample(folder, mod, args):
    task = authorize(folder)
    research = mod.research
    account = research.get("/users/self")["body"]["id"]
    submitted, reserve = reference(current_idea=True)
    if {r["author"] for r in submitted} | {r["detail"]["author"] for r in reserve} != {account}:
        raise ValueError("Study account does not match the comparison set")
    refs = {r["id"]: "submitted" for r in submitted} | {r["alpha"]: "reserve" for r in reserve}
    history = mod.simulation_history(account)
    blocked = check_settlements(folder, research, history)
    details = {k: r for k, r in history.items() if research.actual_key(r) not in blocked}
    evidence = policy().tools.evidence
    base = research.BASE_SETTINGS
    cached = {k for k in details if evidence.curve(k)}
    selected, missing = eligible(details, base, cached, args.max_ops)
    random.Random(task["ticket"]).shuffle(missing)
    batch = missing[:args.limit]
    plan = dict(binding=mod.load("binding.json", {}), cutoff=CUTOFF, question=args.question,
                prediction=args.prediction, maxOps=args.max_ops, limit=args.limit,
                references=refs, available=sorted(set(selected) & cached), missing=len(missing),
                draw=batch)
    write(folder / "coverage-plan.json", plan)
    deadline = datetime.fromisoformat(task["drain"]).timestamp()
    attempts, added = acquire(folder, research, selected, batch, deadline)
    authorize(folder)
    paths = {}
    for k in sorted((set(selected) & cached) | set(refs)):
        if evidence.curve(k):
            paths[k] = evidence.series(k)
    stats = compare(details, paths | added, base, refs, set(added))
    write(folder / "coverage.json", dict(stats, downloaded=len(added), attempts=len(attempts)))
    print("Development study", len(added), "daily PnL receipts", flush=True)


def main(args):
    folder = args.folder.resolve()
    task = authorize(folder)
    if not args.question.strip() or not args.prediction.strip() or not 1 <= args.max_ops <= 25 or args.limit < 1:
        raise ValueError("Specify the comparison and a positive budget for compact controls")
    if (folder / "coverage-plan.json").exists():
        raise ValueError("Read the existing study receipts before another draw")
    cache = max((p for p in OUTPUT.glob("alpha-idea-v5-*/consultant-history.json")
                 if p.parent != folder), key=lambda p: p.stat().st_mtime)
    shutil.copyfile(cache, folder / cache.name)
    mod = worker(folder)
    api = mod.research.api

    def read_only(endpoint, method="GET", request_body=None, ident=None):
        history = endpoint == "/users/self" or endpoint.startswith("/users/self/alphas?")
        pnl = endpoint.startswith("/alphas/") and endpoint.endswith("/recordsets/daily-pnl")
        if method != "GET" or not (history or pnl):
            raise PermissionError("Study reads account history and daily PnL only")
        authorize(folder)
        return api(endpoint, method, request_body, ident)

    mod.research.api = read_only
    mod.run = lambda: sample(folder, mod, args)
    write(folder / "worker.json", dict(binding=mod.load("binding.json", {}), kind=task["kind"]))
    connected(folder, mod)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("question")
    cli.add_argument("prediction")
    cli.add_argument("--max-ops", type=int, default=20)
    cli.add_argument("--limit", type=int, default=120)
    main(cli.parse_args())
