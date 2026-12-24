"""Measure the time to a usable production check for fresh USA D1 simulations."""
import argparse
from pathlib import Path
import time

from brain_data import OUTPUT
from brain_idea_checks import PC, assess, evidence, verified
from brain_idea_opening import read, write
from brain_idea_report_probe import (authorize, check_result, monitor_accepted,
                                     open_study, ownership, screen, seconds, snapshot)
from brain_prod_check import daily_busy
from brain_v5_checks import daily_resume_after


GAP = 75
START_GAP = 240
COOLDOWN = 240
REPORT = (0, 145, 460, 740)
DIRECT = (645, 960)
HORIZON = 1080
LIMIT = 4
OPEN = (0, 420, 720)
FOLLOW_FIRST = 90
FOLLOW_GAP = 425
AFTER = 900
FOLLOW_WINDOW = 1800
CLOCK_FIRST = {"earlier":210, "current":310}
CLOCK_LAST = 480
CLOCK_WINDOW = 600
CLOCK_LIMIT = 6


def result_of(alpha, route, receipt):
    if receipt.get("transportError"):
        return "unavailable"
    if receipt.get("path") != evidence.path(alpha, route):
        return "invalid"
    if receipt.get("status") != 200:
        return "throttled" if receipt.get("status") == 429 else "unavailable"
    if receipt.get("body") == "":
        return "empty"
    if route == "check":
        return check_result(alpha, receipt)
    return "measured" if evidence.value_of(alpha, PC, receipt) is not None else "invalid"


def next_read(log):
    """Start with a report and inspect a single component only after a usable report."""
    succeeded = [e for e in log if e["response"]["status"] == 200]
    if not succeeded:
        return "check", 0, 0
    start = seconds(succeeded[0]["at"])
    reports = [e for e in succeeded if e["route"] == "check"]
    latest = reports[-1]
    if latest["result"] == "empty":
        if len(reports) < len(REPORT):
            return "check", len(reports), start + REPORT[len(reports)]
        return
    if latest["result"] not in {"PENDING", "ERROR", "missing"}:
        return
    alpha = latest["alpha"]
    proof = assess(alpha, [e["response"] for e in succeeded])
    if proof.get("next") != evidence.path(alpha, PC):
        return
    prior = [e for e in succeeded if e["route"] == PC]
    if len(prior) >= len(DIRECT) or any(e["result"] == "measured" for e in prior):
        return
    return PC, len(prior), max(start + DIRECT[len(prior)], seconds(latest["at"]) + GAP)


def assign_routes(batch, seed, arms=("refresh","component")):
    """Randomize adjacent intake positions before opening any checks."""
    from random import Random
    rng = Random(seed)
    result = []
    for i in range(0,len(batch),2):
        first = rng.randrange(2)
        for pos,row in enumerate(batch[i:i+2]):
            result.append(dict(row,pair=i//2+1,arm=arms[first^pos]))
    return result


def first_pending(good):
    """Only the first substantive report can put an ID into the pending comparison."""
    report = next((e for e in good if e["route"] == "check" and e["result"] != "empty"), None)
    if not report or report["result"] != "PENDING":
        return
    a = report["alpha"]
    if assess(a, [report["response"]]).get("next") == evidence.path(a,PC):
        return report


def route_read(log):
    good = [e for e in log if e["response"]["status"] == 200]
    if not good:
        return "check", 0, 0
    opened = seconds(good[0]["at"])
    if all(e["result"] == "empty" for e in good):
        if len(good) < len(OPEN):
            return "check", len(good), opened + OPEN[len(good)]
        return
    pending = first_pending(good)
    if pending is None:
        return
    later = good[good.index(pending)+1:]
    if len(later)>=2 or any(e["result"] in ("PASS","FAIL","measured") for e in later):
        return
    if any(assess(e["alpha"],[e["response"]])["state"] == "rejected" for e in later if e["route"]=="check"):
        return
    start = seconds(pending["at"])
    due = seconds(later[0]["at"]) + FOLLOW_GAP if later else start + FOLLOW_FIRST
    if due >= start+AFTER:
        return
    if pending["arm"] == "refresh":
        return "check", len(OPEN)+len(later), due
    return PC, len(later), due


def route_audit(row, events):
    alpha = row["alpha"]
    log = [e for e in events if e["alpha"] == alpha]
    good = [e for e in log if e["response"].get("status")==200 and e["result"] not in {"unavailable","invalid"}]
    start = seconds(good[0]["at"]) if good else None
    full = next((e for e in good if e["route"]=="check" and e["result"]!="empty"),None)
    pending = first_pending(good)
    state = dict(row,attempts=len(log),opened=start is not None,initial=full["result"] if full else None,
                 reportSeconds=seconds(full["at"])-start if full else None,
                 pending=pending is not None,followAttempts=0,followSuccess=0,observed=False,
                 explicit=None,component=None,knownSeconds=None,qualified=False,assessment=None)
    if not pending:
        return state
    t = seconds(pending["at"])
    after = log[log.index(pending)+1:]
    captured = [e for e in after if e in good and seconds(e["at"])<=min(t+AFTER,start+FOLLOW_WINDOW)]
    proof = assess(alpha, [pending["response"]] + [e["response"] for e in captured])
    first = next((e for e in captured if e["result"] in ("PASS","FAIL","measured")),None)
    state.update(followAttempts=len(after),followSuccess=len(captured),
                 observed=bool(first or len(captured)==2 or proof["state"]=="rejected"),
                 qualified=proof["state"]=="passed",assessment=proof["state"])
    if first:
        state["knownSeconds"]=seconds(first["at"])-t
        if first["route"]==PC:
            state["component"]=evidence.value_of(alpha,PC,first["response"])
        else:
            state["explicit"]=first["result"]
    return state


def clock_read(arm, log):
    """Compare the first return visit under a common report-only budget."""
    good = [e for e in log if e["response"]["status"] == 200]
    if not good:
        return "check", 0, 0
    if good[-1]["result"] != "empty" or len(good) == 3:
        return
    delay = CLOCK_FIRST[arm] if len(good) == 1 else CLOCK_LAST
    return "check", len(good), seconds(good[0]["at"]) + delay


def clock_audit(row, events):
    """Save actual waiting time and evidence for each prespecified position."""
    a = row["alpha"]
    log = [e for e in events if e["alpha"] == a]
    good = [e for e in log if e["response"]["status"] == 200 and e["result"] not in ("invalid","unavailable")]
    out = dict(row, attempts=len(log), successful=len(good), first=None, revisitSeconds=None, reportSeconds=None,
               reportResult=None, observed=False, cappedSeconds=None, explicit=None, qualified=None)
    if not good:
        return out
    start = seconds(good[0]["response"]["at"])
    intervals = [round(seconds(e["response"]["at"]) - start, 3) for e in good]
    out.update(first=good[0]["response"]["at"], revisitSeconds=intervals[1] if len(good)>1 else None)
    report = next((e for e in good if e["result"] != "empty"), None)
    if report:
        out.update(reportSeconds=intervals[good.index(report)], reportResult=report["result"])
    within = [e for e in good if seconds(e["response"]["at"]) <= start + CLOCK_WINDOW]
    if report not in within and len(within) < 3:
        return out
    proof = assess(a, [e["response"] for e in within])
    out.update(observed=True, cappedSeconds=out["reportSeconds"] if report in within else CLOCK_WINDOW,
               explicit=out["reportResult"] in ("PASS","FAIL"), qualified=verified(a, proof))
    return out


def schedule(batch, events, now, *, routing=False):
    """Reserve the first revisit and finish due work before opening another ID."""
    if sum(e["result"] == "throttled" for e in events) >= 2:
        return
    if any(e["result"] in ("unavailable", "invalid") for e in events):
        return
    available = max((seconds(e["at"]) + max(e["retryAfter"],
                     COOLDOWN if e["result"] == "throttled" else GAP) for e in events), default=0)
    last_start = max((seconds(e["at"]) for e in events if e["route"] == "check"
                      and e["index"] == 0), default=None)
    ready = max(now, available)
    starts = max(ready, last_start + START_GAP) if last_start is not None else ready
    follow, unopened = [], []
    awaiting = 0
    for index, row in enumerate(batch):
        log = [e for e in events if e["alpha"] == row["alpha"]]
        clock = row.get("arm") in CLOCK_FIRST
        if clock:
            item = clock_read(row["arm"], log)
        else:
            item = route_read(log) if routing else next_read(log)
        if not item:
            continue
        route, n, due = item
        first = next((seconds(e["at"]) for e in log if e["response"]["status"] == 200), None)
        due = max(due, ready if first is not None else starts)
        if first is not None:
            window = CLOCK_WINDOW if clock else FOLLOW_WINDOW if routing else HORIZON
            if due >= first + window:
                continue
            if routing:
                pending = first_pending([e for e in log if e["response"]["status"]==200])
                if pending and due >= seconds(pending["at"]) + AFTER:
                    continue
        action = dict(row, route=route, index=n, due=due)
        if not log:
            unopened.append(action)
        else:
            if route == "check" and (not routing or n < len(OPEN)):
                awaiting += 1
            follow.append((due, 0 if route == "check" and n <= 1 else 1, index, action))
    if not follow:
        return unopened[0] if unopened else None
    earliest = min(follow)[0]
    if unopened and awaiting < 2 and starts + GAP < earliest:
        return unopened[0]
    early = [x for x in follow if x[1] == 0 and x[0] < earliest + GAP]
    return min(early or follow)[-1]


def audit(row, events):
    """Do not turn a high direct measurement into an explicit platform failure."""
    alpha = row["alpha"]
    log = [e for e in events if e["alpha"] == alpha]
    good = [e for e in log if e["response"].get("status") == 200
            and e["result"] not in ("unavailable", "invalid", "throttled")]
    state = dict(row, attempts=len(log), accepted=bool(good), timelyObserved=False,
                 timelyReport=False, reportAt=None, explicit=None, direct=None, firstKnown=None,
                 knownInWindow=False, passedInWindow=False, evidenceState="unobserved")
    if not good:
        return state
    start = seconds(good[0]["at"])
    within = [e for e in good if seconds(e["at"]) - start <= HORIZON]
    evidence_state = assess(alpha, [e["response"] for e in within])["state"]
    state.update(start=good[0]["at"], evidenceState=evidence_state, passedInWindow=evidence_state=="passed")
    for e in good:
        elapsed = seconds(e["at"]) - start
        if e["route"] == "check":
            if elapsed <= 180 and (e["index"] or e["result"] != "empty"):
                state["timelyObserved"] = True
            if e["result"] in ("PASS","FAIL","PENDING","ERROR","missing"):
                state.update(reportAt=elapsed, timelyReport=elapsed<=180)
            if e["result"] in ("PASS","FAIL"):
                state["explicit"] = e["result"]
        if e["route"] == PC and e["result"] == "measured":
            state["direct"] = evidence.value_of(alpha, PC, e["response"])
        if state["firstKnown"] is None and e["result"] in ("PASS","FAIL","measured"):
            state.update(firstKnown=elapsed, knownInWindow=elapsed<=HORIZON)
    return state


def acquire(folder, mod, owner, batch, stop, *, routing=False):
    events = []
    target = folder / "service-events.json"
    write(target, events)
    next_followup = time.time() + 600
    while True:
        if (folder / "STOP").exists() or time.time() + 45 >= stop:
            return "cutoff", events
        daily = daily_resume_after(OUTPUT, mod.dispatch.retry)
        item = schedule(batch, events, max(daily, time.time()), routing=routing)
        if not item:
            return "complete", events
        delay = item["due"] - time.time()
        if item["due"] + 45 >= stop:
            return "cutoff", events
        if delay > 0:
            if time.time() >= next_followup and delay > 30:
                monitor_accepted(folder, mod.research, owner)
                next_followup = time.time() + 600
                continue
            time.sleep(min(delay, 4))
            continue
        if daily_busy():
            return "daily", events
        authorize(folder)
        alpha = item["alpha"]
        intent = dict(item, requestedAt=mod.research.now())
        write(folder / "service-request.json", intent)
        response = mod.timed_check(evidence.path(alpha, item["route"]))
        outcome = result_of(alpha, item["route"], response)
        event = dict(intent, at=mod.research.now(), response=response,
                     retryAfter=mod.dispatch.retry(response), result=outcome)
        events.append(event)
        write(target, events)
        write(folder / "service-request.json", None)
        print(event["at"], item["job"], item["route"], item["index"], outcome, flush=True)
        if outcome in ("invalid", "unavailable"):
            return outcome, events
        if sum(e["result"] == "throttled" for e in events) >= 2:
            return "throttled", events


def run(folder, mod, plan):
    owner, catalog, blocked, _ = ownership(folder, mod)
    batch = screen(folder, mod, plan, plan["target"], catalog, blocked, owner)
    routing = plan.get("study") == "follow"
    clock = plan.get("study") == "clock"
    if routing:
        batch = assign_routes(batch, plan["seed"])
    if clock:
        batch = assign_routes(batch, plan["seed"], tuple(CLOCK_FIRST))
    write(folder / "service-batch.json", dict(at=mod.research.now(), batch=batch))
    close = seconds(plan["drain"])
    if routing:
        status, events = acquire(folder, mod, owner, batch, close, routing=True)
        measured = [route_audit(row, events) for row in batch]
    else:
        status, events = acquire(folder, mod, owner, batch, close)
        review = clock_audit if clock else audit
        measured = [review(row, events) for row in batch]
    write(folder / "service-results.json", dict(at=mod.research.now(), outcome=status,
          target=plan["target"], rows=measured))
    snapshot(mod, mod.load("results-state.json", []), "completed" if status == "complete" else "paused")
    if status == "complete" and time.time()+60 < close and not (folder / "STOP").exists():
        monitor_accepted(folder, mod.research, owner)


def main(args):
    folder = args.folder.resolve()
    t = authorize(folder)
    if t["slots"] != 2 or not all(x.strip() for x in (args.question, args.prediction, args.reject)):
        raise ValueError("Provide a two-slot service study with explicit decision rules")
    plan = dict(binding={k:t[k] for k in ("cycle","version","executor")}, slots=t["slots"],
                seed=t["ticket"], drain=t["drain"], target=LIMIT, dimensions=[2,3],
                question=args.question, prediction=args.prediction, rejectIf=args.reject,
                comparison="对同一批新模拟，分别核对首个成功响应后 180 秒的完整表和 1080 秒内的生产相关性证据。",
                minSharpe=1.58, minConstrainedReturn=.02, gap=GAP, startGap=START_GAP,
                cooldown=COOLDOWN, report=REPORT, direct=DIRECT, horizon=HORIZON)
    if getattr(args, "study", "timing") == "follow":
        plan.update(study="follow", report=OPEN, horizon=FOLLOW_WINDOW,
                    followWait=FOLLOW_FIRST, followGap=FOLLOW_GAP, followWindow=AFTER,
                    comparison="完整表首次生产待定后，比较相同机会下再查完整表与单查生产相关性的证据及资格。")
        del plan["direct"]
    if getattr(args, "study", "timing") == "clock":
        plan.update(study="clock", target=CLOCK_LIMIT, report=CLOCK_FIRST, last=CLOCK_LAST,
                    horizon=CLOCK_WINDOW,
                    comparison="同一预算内，首查后 210 秒或 310 秒复读完整表，仍空时均在 480 秒后再查，比较收表用时和资格证据。")
        del plan["direct"]
    open_study(folder, t, plan, "service-plan.json", run)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("question")
    cli.add_argument("prediction")
    cli.add_argument("reject")
    cli.add_argument("--study", choices=("timing","follow","clock"), default="timing")
    main(cli.parse_args())
