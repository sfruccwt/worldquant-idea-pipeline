"""Measure time to a full production verdict for new and previously measured signals."""
import argparse
import msvcrt
import os
from pathlib import Path
import shutil
import time

from brain_consultant import decision
from brain_data import OUTPUT
from brain_formula_preflight import input_names
from brain_idea_availability import eligible, match, seconds
from brain_idea_checks import PC, evidence
from brain_idea_opening import read, write
from brain_idea_search import Search
from brain_idea_trial import check_settlements, forecast_reviews
from brain_prod_check import GAP, daily_busy
from brain_v5_advisor import validate_new
from brain_v5_checks import daily_resume_after
from brain_v5_runtime import current_trial
from brain_v5_session import connected, worker

LOOKS = (0, 135, 320, 510)
MAX_PAIRS = 3


def authorize(folder):
    trial = current_trial(folder, "study")
    if not trial or trial["kind"] != "study" or trial["slots"] not in (0, 1, 2):
        raise PermissionError("Requires a zero to two slot Idea study")
    return trial


def check_result(alpha, response):
    if response.get("path") != evidence.path(alpha, "check"):
        return "invalid"
    if response.get("status") != 200:
        return "throttled" if response.get("status") == 429 else "unavailable"
    if response.get("body") == "":
        return "empty"
    rows = evidence.rows_of(alpha, response)
    if not rows or len({r["name"] for r in rows}) != len(rows):
        return "invalid"
    verdict = next((r.get("result") for r in rows if r["name"] == PC), None)
    return verdict if verdict in ("PASS", "FAIL", "PENDING", "ERROR") else "missing"


def schedule(batch, events):
    """Prioritize due revisits, cap starts, and time each read from a received response."""
    starts = [seconds(e["at"]) for e in events if e["index"] == 0]
    new_after = starts[-3] + 300 if len(starts) >= 3 else 0
    available = max((seconds(e["at"]) + max(GAP, e["retryAfter"]) for e in events), default=0)
    options = []
    for rank, row in enumerate(batch):
        past = [e for e in events if e["alpha"] == row["alpha"]]
        if len(past) >= len(LOOKS) or (past and past[-1]["result"] != "empty"):
            continue
        due = max(available, seconds(past[0]["at"]) + LOOKS[len(past)] if past else new_after)
        options.append((due, int(not past), rank, dict(row, index=len(past), due=due)))
    if options:
        # A competing read must not occupy the gap around a block's primary observation.
        earliest = min(options)[0]
        first_look = [k for k in options if k[-1]["index"] == 1 and k[0] <= earliest + GAP]
        return min(first_look or options)[-1]


def comparisons(batch, events):
    """Keep the denominator fixed, distinguishing report availability from a real verdict."""
    result = []
    for row in batch:
        logs = [e for e in events if e["alpha"] == row["alpha"]]
        state = logs[-1]["result"] if logs else "not_started"
        verdict = state in ("PASS", "FAIL")
        elapsed = seconds(logs[-1]["at"]) - seconds(logs[0]["at"]) if logs else None
        timely = [e for e in logs if seconds(e["at"]) - seconds(logs[0]["at"]) <= 180]
        observed = any(e["result"] not in ("unavailable", "invalid", "throttled")
                       and (e["index"] or e["result"] != "empty") for e in timely)
        result.append(dict(row, reads=len(logs), result=state, elapsed=elapsed, observed180=observed,
                           terminal=verdict, within180=verdict and elapsed <= 180))
    return result


def roster(pairs, fresh):
    """Rotate order before starting any checks. Keep incomplete blocks visible."""
    batch = []
    for i in range(0, len(pairs), 2):
        prior = pairs[i:i+2]
        number = prior[0]["pair"]
        block = list(prior)
        new = next((r for r in fresh if r["pair"] == number), None)
        if new:
            block.insert((number - 1) % 3, new)
        batch.extend(block)
    return batch


def acquire(folder, mod, batch, stop):
    events = []
    write(folder / "report-events.json", events)
    while item := schedule(batch, events):
        if (folder / "STOP").exists() or time.time() + 45 >= stop:
            return "cutoff", events
        daily = daily_resume_after(OUTPUT, mod.dispatch.retry)
        due = max(item["due"], daily)
        if due + 45 >= stop:
            return "cutoff", events
        if due > time.time():
            time.sleep(min(4, max(0, due - time.time())))
            continue
        if daily_busy():
            return "daily", events
        authorize(folder)
        alpha = item["alpha"]
        intent = dict(item, requestedAt=mod.research.now())
        write(folder / "report-request.json", intent)
        response = mod.timed_check(evidence.path(alpha, "check"))
        at = mod.research.now()
        result = check_result(alpha, response)
        events.append(dict(intent, at=at, response=response, retryAfter=mod.dispatch.retry(response), result=result))
        write(folder / "report-events.json", events)
        write(folder / "report-request.json", None)
        print(at, item["pair"], item["arm"], item["index"], result, flush=True)
        if result in {"invalid", "unavailable", "throttled"}:
            return result, events
    return "complete", events


def snapshot(mod, jobs, phase):
    mod.dispatch.save(jobs)
    mod.save("checkpoint.json", dict(at=mod.research.now(), phase=phase,
             accepted=sum((j.get("dispatch") or {}).get("status") == 201 for j in jobs),
             completed=sum(j["state"] == "complete" for j in jobs),
             inflight=[j["id"] for j in jobs if j["state"] in mod.ACTIVE],
             queued=[j["id"] for j in jobs if j["state"] in {"planned", "throttled"}], admitted={}))


def measure(mod, job, owner):
    """Screen on registered terms and compare daily PnL with all current peers."""
    detail = job["detail"]
    if (detail["author"] != owner or detail["status"] != "UNSUBMITTED"
            or not validate_new(job) or decision(detail["is"]["checks"], simulation=True) != "passed"):
        return False
    diagnostics = mod.reserve.idea_diagnostics(job, mod.research.get)
    mod.save("study-pairs-" + job["alpha"] + ".json", diagnostics)
    if (not diagnostics["pairs"] or diagnostics["conflicts"] or diagnostics["missing"]
            or any(p["days"] < 500 for p in diagnostics["pairs"])):
        return False
    job["admission"].update(coexistenceChecked=True)
    review = forecast_reviews([job]).get(job["id"])
    if review:
        job["economicReview"] = review
    return bool(review and review["retain"])


def sample(folder, mod, plan, pairs, catalog, blocked, owner):
    return screen(folder, mod, plan, len(pairs) // 2, catalog, blocked, owner)


def screen(folder, mod, plan, target, catalog, blocked, owner):
    """Dispatch only unseen requests within the independent study's two-slot budget."""
    jobs = []
    snapshot(mod, jobs, "opening")
    if not plan["slots"] or not target:
        return []
    search = Search(folder, mod.research, catalog, plan)
    history = {mod.research.actual_key(r): k for k, r in catalog.items()} | blocked
    search.seen.update(history)
    measured = {(r["settings"]["universe"], name) for r in catalog.values()
                for name in input_names(r["regular"]["code"])}
    last_start = min(seconds(plan["drain"]) - 900, time.time() + 420)
    maximum = 2 * target
    fresh = []
    slots = plan["slots"]
    halted = False
    stop_at = None
    try:
        while True:
            if (folder / "STOP").exists() and stop_at is None:
                stop_at = time.time() + 85
            for j in jobs:
                if j["state"] in mod.ACTIVE:
                    current_trial(folder, "settle")
                    if j["state"] in {"sending", "uncertain", "unresolved"}:
                        mod.dispatch.reconcile(j, jobs)
                        if j["state"] in {"sending", "uncertain", "unresolved"}:
                            raise RuntimeError("Unresolved dispatch needs account reconciliation")
                    if j["state"] in {"running", "awaiting_detail"}:
                        mod.dispatch.receive(j, jobs)
                if j["state"] in {"throttled", "quota_stop"} or mod.authentication_rejection(j):
                    halted = True
            waiting = sum(j["state"] in mod.ACTIVE for j in jobs)
            if not waiting and stop_at is None:
                for j in jobs:
                    if j["state"] != "complete" or "admission" in j:
                        continue
                    if (folder / "STOP").exists() or time.time() + 600 >= seconds(plan["drain"]):
                        break
                    authorize(folder)
                    j["admission"] = dict(status="study", alpha=j["alpha"])
                    if measure(mod, j, owner):
                        fresh.append(dict(pair=len(fresh)+1, alpha=j["alpha"], job=j["id"],
                                          size=len(j["benchmarks"]), completedAt=j["completedAt"],
                                          cycle=plan["binding"]["cycle"], arm="fresh"))
                    snapshot(mod, jobs, "screening")
            can_send = (not halted and not waiting and stop_at is None and time.time() < last_start
                        and not mod.dispatch.stopped() and len(jobs) < maximum and len(fresh) < target)
            if can_send:
                authorize(folder)
                pending = search.refill(jobs, min(slots, maximum - len(jobs), target - len(fresh)))
                if not pending:
                    halted = True
                else:
                    mod.register(jobs, history, [pending], account_details=catalog)
                    mod.fill_slots(jobs, None, None, slots, last_start, measured=measured)
            elif not waiting:
                break
            if stop_at is not None and time.time() >= stop_at:
                raise RuntimeError("Pause with unsettled simulations")
            snapshot(mod, jobs, "measuring")
            time.sleep(3)
    finally:
        for j in jobs:
            if j["state"] in {"planned", "throttled"} and not j.get("simulation"):
                j.update(state="superseded", disposition="Study dispatch closed")
        snapshot(mod, jobs, "paused")
    snapshot(mod, jobs, "report")
    return fresh


def monitor_accepted(folder, research, account):
    """Read an accepted, archived ID without moving its results into the new sample."""
    from urllib.parse import urlparse
    from brain_idea_trial import settled_requests
    tasks = settled_requests(folder, research)
    for key, item in tasks.items():
        sim = item.get("platformSimulationId")
        if not sim or not item.get("countsTowardAccepted") or not item.get("lateReview", {}).get("requested"):
            continue
        source = folder.parent / ("alpha-idea-v5-r2-A-" + item["ticket"])
        original = read(source / item["originals"]["results-state.json"]["file"])
        job = next(j for j in original if j["id"] == item["job"])
        location = job["dispatch"]["headers"]["location"]
        if (job["dispatch"]["status"] != 201 or job["simulation"] != sim
                or urlparse(location).path.rstrip("/").rsplit("/", 1)[-1] != sim
                or research.request_key(job["request"]) != key
                or read(source / "consultant-history.json")["account"] != account):
            raise PermissionError("Archived request does not match the account or original ID")
        path = "/simulations/" + sim
        last = job["progress"]
        for stream in folder.parent.glob("alpha-idea-v5-r2-A-*/accepted-followup.json"):
            for event in read(stream, []):
                if event["ticket"] == item["ticket"] and event["response"]["path"] == path:
                    prior = event["response"]
                    if seconds(prior["at"]) > seconds(last["at"]):
                        last = prior
        body = last.get("body")
        if last["status"] == 200 and isinstance(body, dict) and (
                body.get("alpha") or body.get("status") in {"ERROR", "FAIL", "FAILED", "CANCELLED"}):
            continue
        retry = float((last.get("headers") or {}).get("retry-after") or 0)
        if time.time() < seconds(last["at"]) + max(600, retry):
            continue
        authorize(folder)
        response = research.api(path)
        dest = folder / "accepted-followup.json"
        events = read(dest, [])
        events.append(dict(ticket=item["ticket"], job=job["id"], response=response))
        write(dest, events)
        if response.get("path") != path or response.get("status") != 200:
            raise RuntimeError("Check the original receipt and service backoff before continuing")


def ownership(folder, mod):
    authorize(folder)
    research = mod.research
    account = research.get("/users/self")["body"]["id"]
    submitted, reserve = mod.reserve.reference(current_idea=True)
    if {r["author"] for r in submitted} | {r["detail"]["author"] for r in reserve} != {account}:
        raise PermissionError("Unexpected account")
    monitor_accepted(folder, research, account)
    details = mod.simulation_history(account)
    blocked = check_settlements(folder, research, details)
    catalog = {k: v for k,v in details.items() if research.actual_key(v) not in blocked}
    excluded = {r["id"] for r in submitted} | {r["alpha"] for r in reserve}
    return account, catalog, blocked, excluded


def run(folder, mod, plan):
    research = mod.research
    account, catalog, blocked, excluded = ownership(folder, mod)
    trials = read(OUTPUT / "research-runtime-v2/state.json")["A"]["history"]
    for t in trials:
        if t["kind"] == "study":
            for name in ("availability-plan.json", "report-batch.json"):
                prior = read(OUTPUT / t["folder"] / name, {})
                excluded.update(r["alpha"] for r in prior.get("batch", []))
    authorize(folder)
    rows = eligible(trials, catalog, research, excluded, time.time())
    pairs = match([r for r in rows if r["size"] in plan["dimensions"]], plan["seed"], plan["pairs"])
    write(folder / "report-controls.json", dict(at=research.now(), previous=pairs))
    fresh = sample(folder, mod, plan, pairs, catalog, blocked, account)
    batch = roster(pairs, fresh)
    write(folder / "report-batch.json", dict(at=research.now(), batch=batch))
    status, events = acquire(folder, mod, batch, seconds(plan["drain"]))
    write(folder / "report-results.json", dict(at=research.now(), outcome=status, rows=comparisons(batch, events)))
    snapshot(mod, mod.load("results-state.json", []), "completed" if status == "complete" else "paused")
    if status == "complete" and time.time()+60 < seconds(plan["drain"]) and not (folder / "STOP").exists():
        monitor_accepted(folder, research, account)


def main(args):
    folder = args.folder.resolve()
    t = authorize(folder)
    binding = {k:t[k] for k in ("cycle", "version", "executor")}
    if not args.question.strip() or not args.prediction.strip() or not 1 <= args.pairs <= MAX_PAIRS:
        raise ValueError("Declare a question, a prediction and one to three blocks")
    plan = dict(binding=binding, slots=t["slots"], question=args.question, prediction=args.prediction,
                comparison="对比完整检查中生产相关性在 180 秒内的终判与各次回执。新模拟要求夏普不低于 1.58，可投资年化收益高于 2%。",
                minSharpe=1.58, minConstrainedReturn=.02, dimensions=[args.size],
                drain=t["drain"], looks=LOOKS, seed=t["ticket"], pairs=args.pairs)
    open_study(folder, t, plan, "report-plan.json", run)


def open_study(folder, t, plan, name, execute):
    """Start one study on its own ticket and close the page on every exit."""
    with (folder / "campaign.lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        if any((folder / key).exists() for key in (name, "trial-start.json", "results-state.json", "worker.json")):
            raise PermissionError("Use a new study. Reconcile existing work separately.")
        cache = max((p for p in OUTPUT.glob("alpha-idea-v5-r2-A-*/consultant-history.json")
                     if p.parent != folder), key=lambda p:p.stat().st_mtime)
        shutil.copyfile(cache, folder / cache.name)
        mod = worker(folder)
        start = dict(pid=os.getpid(), binding=plan["binding"], startedAt=mod.research.now())
        mod.save(name, plan)
        mod.save("trial-start.json", dict(start, startedAt=t["start"]))
        mod.save("worker.json", start)
        mod.run = lambda: execute(folder, mod, plan)
        connected(folder, mod)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("question")
    cli.add_argument("prediction")
    cli.add_argument("--pairs", type=int, default=3)
    cli.add_argument("--size", type=int, choices=(2, 3), default=2)
    main(cli.parse_args())
