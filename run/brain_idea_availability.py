"""Paired read-only study of production results on previously completed Idea trials."""
import argparse
from datetime import datetime
from pathlib import Path
import random
import shutil
import time

import brain_prod_check as prod
from brain_data import OUTPUT
from brain_idea_checks import PC, evidence
from brain_idea_coverage import authorize
from brain_idea_opening import read, write
from brain_idea_trial import check_settlements
from brain_parallel_reserve import reference
from brain_v5_checks import daily_resume_after
from brain_v5_probe import observe
from brain_v5_session import connected, worker

LOOKS = (0, 32, 465)


def seconds(timestamp):
    return datetime.fromisoformat(timestamp).timestamp()


def group(job, now):
    """Separate old unanswered checks from controls that never entered the check queue."""
    if (job["state"] != "complete" or job["role"] != "candidate"
            or not (job.get("economicReview") or {}).get("retain")
            or (job.get("admission") or {}).get("status") not in ("advisor_deferred", "window_pending")
            or now - seconds(job["completedAt"]) < 1800):
        return
    history = job.get("checkHistory", [])
    if not history:
        return "unopened"
    if now - seconds(history[-1]["at"]) < 1800:
        return
    alpha = job["alpha"]
    empty = 0
    pending = False
    for h in history:
        receipt = h["response"]
        if receipt["status"] != 200 or now < seconds(h["at"]) + (h.get("retryAfter") or 0):
            return
        if receipt["path"] == prod.endpoint(alpha):
            if receipt.get("body") != "":
                return
            empty += 1
        else:
            rows = evidence.rows_of(alpha, receipt)
            if not rows:
                continue
            tests = {r["name"]:r for r in rows}
            result = tests.get(PC, {})
            if (tests.get("DATA_DIVERSITY", {}).get("result") != "PASS"
                    or result.get("result") != "PENDING" or result.get("value") is not None
                    or any(r.get("result") == "FAIL" and r["name"] != "REGULAR_SUBMISSION" for r in rows)):
                return
            pending = True
    if pending and empty >= 2:
        return "pending"


def eligible(trials, details, research, excluded, now):
    rows = []
    for t in reversed(trials):
        if t["kind"] != "trial" or t.get("interrupted") or not t.get("closed"):
            continue
        folder = OUTPUT / t["folder"]
        if (folder / "STOP").exists():
            continue
        expected = {key:t[key] for key in ("cycle", "version", "executor")}
        for j in read(folder / "results-state.json"):
            arm = group(j, now)
            if not arm:
                continue
            alpha = j["alpha"]
            detail = details.get(alpha)
            if (j["binding"] != expected or alpha in excluded or not detail
                    or detail.get("status") != "UNSUBMITTED"
                    or research.actual_key(detail) != research.request_key(j["request"])):
                continue
            rows.append(dict(alpha=alpha, job=j["id"], cycle=t["cycle"], arm=arm,
                             size=len(j["benchmarks"]), completedAt=j["completedAt"]))
    return rows


def match(rows, seed, pairs):
    rng = random.Random(seed)
    waiting = [r for r in rows if r["arm"] == "pending"]
    controls = [r for r in rows if r["arm"] == "unopened"]
    rng.shuffle(waiting)
    batch, used = [], set()
    for x in waiting:
        if x["alpha"] in used:
            continue
        def gap(y):
            return abs(seconds(x["completedAt"]) - seconds(y["completedAt"]))
        pool = [y for y in controls if y['alpha'] not in used and y["cycle"] == x["cycle"]
                and y["size"] == x["size"] and gap(y) <= 300]
        if not pool:
            continue
        y = min(pool, key=lambda k:(gap(k), k["job"]))
        pair = len(batch) // 2 + 1
        for item in ((x, y) if pair % 2 else (y, x)):
            batch.append(dict(item, pair=pair))
            used.add(item["alpha"])
        if pair == pairs:
            break
    return batch


def next_item(batch, events):
    """Wait for the third previous start to leave the five-minute window."""
    starts = [seconds(e["at"]) for e in events if e["index"] == 0]
    new_after = starts[-3] + 300 if len(starts) >= 3 else 0
    last = events[-1] if events else {}
    available = seconds(last["at"]) + max(prod.GAP, last["retryAfter"]) if last else 0
    options = []
    for priority, row in enumerate(batch):
        past = [e for e in events if e["alpha"] == row["alpha"]]
        if len(past) >= len(LOOKS) or (past and past[-1]["result"] != "empty"):
            continue
        due = max(available, seconds(past[0]["at"]) + LOOKS[len(past)] if past else new_after)
        options.append((due, 0 if past else 1, priority, dict(row, index=len(past), due=due)))
    if options:
        earliest = min(options)[0]
        # Keep a due first revisit from slipping by a full slot when its target is just ahead.
        early = [x for x in options if x[-1]["index"] == 1 and x[0] < earliest + prod.GAP]
        return min(early or options)[-1]


def acquire(folder, plan, api):
    events = []
    write(folder / "availability-events.json", events)
    while item := next_item(plan["batch"], events):
        authorize(folder)
        daily = daily_resume_after(OUTPUT, lambda r:float((r.get("headers") or {}).get("retry-after") or 0))
        due = max(item["due"], daily)
        if max(time.time(), due) + 45 >= seconds(plan["drain"]):
            return "deadline"
        delay = due - time.time()
        if delay > 0:
            time.sleep(min(5, delay))
            continue
        if prod.daily_busy():
            return "daily"
        write(folder / "availability-pending.json", item)
        event = observe(item, api)
        events.append(event)
        write(folder / "availability-events.json", events)
        write(folder / "availability-pending.json", None)
        print(event["at"], item["pair"], item["arm"], item["index"], event["result"], flush=True)
        if event["result"] != "empty" and event["result"] != "measured":
            return event["result"]
    return "complete"


def study(folder, mod, args, allowed):
    task = authorize(folder)
    research = mod.research
    author = research.get("/users/self")["body"]["id"]
    submitted, reserve = reference(current_idea=True)
    if {r["author"] for r in submitted} | {r["detail"]["author"] for r in reserve} != {author}:
        raise RuntimeError("Account mismatch")
    history = mod.simulation_history(author)
    blocked = check_settlements(folder, research, history)
    details = {k:r for k,r in history.items() if research.actual_key(r) not in blocked}
    excluded = {r["id"] for r in submitted} | {r["alpha"] for r in reserve}
    past = read(OUTPUT / "research-runtime-v2/state.json")["A"]["history"]
    for t in past:
        if t["kind"] == "study":
            prior = read(OUTPUT / t["folder"] / "availability-plan.json", {})
            excluded.update(r["alpha"] for r in prior.get("batch", []))
    selected_at = research.now()
    rows = eligible(past, details, research, excluded, seconds(selected_at))
    batch = match(rows, task["ticket"], args.pairs)
    plan = dict(binding=mod.load("binding.json", {}), question=args.question, prediction=args.prediction,
                selectedAt=selected_at, drain=task["drain"], looks=LOOKS, seed=task["ticket"], eligible=rows, batch=batch)
    write(folder / "availability-plan.json", plan)
    allowed.update(prod.endpoint(r["alpha"]) for r in batch)
    outcome = acquire(folder, plan, research.api)
    write(folder / "availability-status.json", dict(outcome=outcome, at=research.now()))


def main(args):
    folder = args.folder.resolve()
    t = authorize(folder)
    if not args.question.strip() or not args.prediction.strip() or not 1 <= args.pairs <= 4:
        raise ValueError("Provide a prediction and a one to four pair budget")
    if (folder / "availability-plan.json").exists():
        raise ValueError("This study has already drawn its sample")
    cache = max((p for p in OUTPUT.glob("alpha-idea-v5-r2-A-*/consultant-history.json")
                 if p.parent != folder), key=lambda p:p.stat().st_mtime)
    shutil.copyfile(cache, folder / cache.name)
    mod = worker(folder)
    api = mod.research.api
    allowed = set()

    def read_only(endpoint, method="GET", request_body=None, ident=None):
        account = endpoint == "/users/self" or endpoint.startswith("/users/self/alphas?")
        if method != "GET" or not (account or endpoint in allowed):
            raise PermissionError("Only history and the planned production reads are allowed")
        authorize(folder)
        return api(endpoint, method, request_body, ident)

    mod.research.api = read_only
    mod.run = lambda: study(folder, mod, args, allowed)
    write(folder / "worker.json", dict(binding=mod.load("binding.json", {}), kind=t["kind"]))
    connected(folder, mod)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("question")
    cli.add_argument("prediction")
    cli.add_argument("--pairs", type=int, default=4)
    main(cli.parse_args())
