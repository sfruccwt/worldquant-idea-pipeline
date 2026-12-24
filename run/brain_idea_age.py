"""Compare prompt and deferred first checks within a single independently drawn study."""
import argparse
from pathlib import Path
import time

from brain_data import OUTPUT
from brain_formula_preflight import input_names
from brain_idea_checks import assess, evidence, verified
from brain_idea_extension import drain_pair
from brain_idea_opening import read, write
from brain_idea_report_probe import (authorize, measure, monitor_accepted, open_study, ownership,
                                     seconds, snapshot)
from brain_idea_search import Search
from brain_idea_service import COOLDOWN, GAP, START_GAP, result_of
from brain_prod_check import daily_busy
from brain_v5_checks import daily_resume_after


PAIRS = 4
PROMPT = 180
HELD = 600
VISITS = (0, 360, 510)
WINDOW = 600
LEAD = 120


def placement(jobs, seed):
    """Freeze all slots before simulation. Alternate check order independently of assignment."""
    if len(jobs) > PAIRS*2 or len({j["id"] for j in jobs}) != len(jobs):
        raise ValueError("Review study registration")
    slots = []
    coin = int(seed[-2], 16)
    for i in range(PAIRS):
        row = [j["id"] for j in jobs[2*i:2*i+2]]
        row += [None]*(2-len(row))
        if (coin >> i) & 1:
            row.reverse()
        pair = [dict(pair=i+1, arm=arm, job=j) for arm,j in zip(("prompt","held"),row)]
        if (i+int(seed[-1],16)) % 2:
            pair.reverse()
        slots.extend(pair)
    return slots


def retained(job):
    return bool(job and job["state"] == "complete" and (job.get("economicReview") or {}).get("retain")
                and (job.get("admission") or {}).get("coexistenceChecked"))


def next_task(slots, jobs, events, now, stop, daily=0):
    """Never delay a report to start a new simulation that can no longer fit."""
    available = max(daily, now)
    first = available
    if events:
        last = events[-1]
        gap = COOLDOWN if last["result"] == "throttled" else GAP
        available = max(available, seconds(last["at"]) + max(gap,last["retryAfter"]))
        first = max(available, max(seconds(e["at"])+START_GAP for e in events if e["index"]==0))
    pending = []
    opens = None
    for order,row in enumerate(slots):
        j = jobs.get(row["job"])
        if not j:
            continue
        log = [e for e in events if e["job"]==j["id"]]
        if log:
            if len(log)>=len(VISITS) or log[-1]["result"]!="empty":
                continue
            origin = seconds(log[0]["at"])
            due = max(available, origin+VISITS[len(log)])
            if due < origin+WINDOW and due + 45 < stop:
                pending.append((due,order,dict(row,action="check",index=len(log),due=due,alpha=j["alpha"])))
        elif opens is None:
            if row["arm"]=="prompt" and j["state"]=="planned":
                opens = dict(row,action="simulate",due=max(now,first-LEAD))
            elif retained(j):
                due = first if row["arm"]=="prompt" else max(first,seconds(j["completedAt"])+HELD)
                opens = dict(row,action="check",index=0,due=due,alpha=j["alpha"])
    follow = min(pending)[2] if pending else None
    if opens:
        lead = LEAD if opens["action"]=="simulate" else 0
        if opens["due"] + lead + WINDOW + 45 >= stop or len(pending)>=2:
            return follow
        if not follow or opens["due"] + lead + GAP < follow["due"]:
            return opens
    return follow


def result(row, jobs, events):
    j = jobs.get(row["job"])
    log = [e for e in events if e["job"]==row["job"]]
    out = dict(row, alpha=j.get("alpha") if j else None, state=j["state"] if j else "unassigned", eligible=retained(j),
               attempts=len(log), age=None, inWindow=None, elapsed=None, observed=False,
               selfResult=None, prod=None, explicit=None, qualified=None)
    if not log or log[0]["result"] in ("throttled","unavailable","invalid"):
        return out
    alpha = j["alpha"]
    start = seconds(log[0]["response"]["at"])
    age = start-seconds(j["completedAt"])
    good = [e for e in log if e["response"]["status"]==200 and e["result"] not in ("invalid","unavailable")
            and seconds(e["response"]["at"]) <= start+WINDOW]
    out.update(age=round(age,3),inWindow=(0<=age<=PROMPT if row["arm"]=="prompt" else age>=HELD))
    report = next((e for e in good if e["result"]!="empty"),None)
    if not report and len(good)<len(VISITS):
        return out
    if report:
        receipt = report["response"]
        checks = evidence.rows_of(alpha,receipt)
        out.update(elapsed=round(seconds(receipt["at"])-start,3),prod=report["result"],
                   selfResult=next((c.get("result") for c in checks if c["name"]=="SELF_CORRELATION"),None))
    proof = assess(alpha,[e["response"] for e in good])
    out.update(observed=True,explicit=out["prod"] in ("PASS","FAIL"),qualified=verified(alpha,proof))
    return out


def simulate(folder, mod, jobs, ids, owner, stop, measured):
    authorize(folder)
    if not ids or mod.dispatch.stopped() or time.time()+LEAD+WINDOW+45>=stop or daily_busy():
        return False
    selected = [j for j in jobs if j["id"] in ids]
    if len(selected)!=len(ids) or len(ids)>2 or any(j["state"]!="planned" or j.get("attempts") for j in selected):
        raise ValueError("Use only unused assignments")
    mod.fill_slots(jobs, set(ids), None, 2, stop-WINDOW-45, measured=measured)
    drain_pair(folder,mod,jobs)
    for j in selected:
        if j["state"] in {"planned","quota_stop","receipt_mismatch","throttled"} or mod.authentication_rejection(j):
            return False
        if j["state"]=="complete":
            if mod.dispatch.stopped() or time.time()+45>=stop:
                return False
            authorize(folder)
            j["admission"] = dict(status="study", alpha=j["alpha"])
            measure(mod,j,owner)
            snapshot(mod,jobs,"screening")
    return True


def perform(folder, mod, owner, slots, jobs, events, stop, measured):
    by_id = {j["id"]:j for j in jobs}
    held = [s["job"] for s in slots if s["arm"]=="held" and s["job"]]
    for i in range(0,len(held),2):
        if not simulate(folder,mod,jobs,held[i:i+2],owner,stop,measured):
            return "dispatch_paused"
    followup = time.time()+HELD
    while True:
        if mod.dispatch.stopped() or time.time()+45>=stop:
            return "cutoff"
        due = daily_resume_after(OUTPUT,mod.dispatch.retry)
        task = next_task(slots,by_id,events,time.time(),stop,due)
        if not task:
            started = {e["job"] for e in events}
            untested = any(j["state"]=="planned" or retained(j) and j["id"] not in started for j in jobs)
            return "cutoff" if untested else "complete"
        delay = task["due"]-time.time()
        if delay>0:
            if time.time()>=followup and delay>30:
                authorize(folder)
                monitor_accepted(folder,mod.research,owner)
                followup = time.time()+HELD
                continue
            time.sleep(min(delay,4))
            continue
        if daily_busy():
            return "daily"
        if task["action"]=="simulate":
            if not simulate(folder,mod,jobs,[task["job"]],owner,stop,measured):
                return "dispatch_paused"
            continue
        authorize(folder)
        intent = dict(task, requestedAt=mod.research.now(),route="check")
        write(folder/"service-request.json",intent)
        reply = mod.timed_check(evidence.path(task["alpha"],"check"))
        verdict = result_of(task["alpha"],"check",reply)
        events.append(dict(intent,at=mod.research.now(),response=reply,result=verdict,
                           retryAfter=mod.dispatch.retry(reply)))
        write(folder/"service-events.json",events)
        write(folder/"service-request.json",None)
        print(events[-1]["at"],task["job"],task["index"],verdict,flush=True)
        if verdict in {"invalid","unavailable"}:
            return verdict
        if sum(e["result"]=="throttled" for e in events)>=2:
            return "throttled"


def run(folder, mod, plan):
    owner, catalog, blocked, _ = ownership(folder,mod)
    jobs, events = [], []
    snapshot(mod,jobs,"opening")
    history = {mod.research.actual_key(r):k for k,r in catalog.items()} | blocked
    measured = {(r["settings"]["universe"],n) for r in catalog.values() for n in input_names(r["regular"]["code"])}
    search = Search(folder,mod.research,catalog,plan)
    search.seen.update(history)
    stop = seconds(plan["drain"])
    status = "paused"
    try:
        path = search.refill(jobs,2*PAIRS)
        if path:
            proposals = read(path)
            waiting = mod.register(jobs,history,[path],account_details=catalog)
            if waiting or [j["id"] for j in jobs]!=[j["id"] for j in proposals]:
                raise RuntimeError("Review the registered positions")
        slots = placement(jobs,plan["seed"])
        write(folder/"service-batch.json",dict(at=mod.research.now(),batch=slots))
        write(folder/"service-events.json",events)
        snapshot(mod,jobs,"registered")
        status = perform(folder,mod,owner,slots,jobs,events,stop,measured) if jobs else "unassigned"
    finally:
        for j in jobs:
            if j["state"] in {"planned","throttled"} and not j.get("simulation"):
                j.update(state="superseded",disposition="Study ended without another dispatch")
        snapshot(mod,jobs,"completed" if status=="complete" else "paused")
    by_id = {j["id"]:j for j in jobs}
    write(folder/"service-results.json",dict(at=mod.research.now(),outcome=status,target=PAIRS*2,
          rows=[result(s,by_id,events) for s in slots]))
    if status=="complete" and time.time()+60 < stop and not mod.dispatch.stopped():
        monitor_accepted(folder,mod.research,owner)


def main(args):
    folder=args.folder.resolve()
    t=authorize(folder)
    if t["slots"]!=2 or not all(x.strip() for x in (args.question,args.prediction,args.reject)):
        raise ValueError("Declare a two-slot study with a question, prediction and rejection conditions")
    plan=dict(binding={k:t[k] for k in ("cycle","version","executor")},slots=2,
              question=args.question,prediction=args.prediction,rejectIf=args.reject,study="age",
              comparison="同轮预先分配，比较取得模拟详情后尽快或至少等待十分钟才开始完整检查的生产终判。",
              seed=t["ticket"],drain=t["drain"],dimensions=[args.size],target=PAIRS*2,
              minSharpe=1.58,minConstrainedReturn=.02,prompt=PROMPT,held=HELD,horizon=WINDOW,
              report=VISITS,gap=GAP,startGap=START_GAP,cooldown=COOLDOWN)
    open_study(folder,t,plan,"service-plan.json",run)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("folder",type=Path)
    cli.add_argument("question")
    cli.add_argument("prediction")
    cli.add_argument("reject")
    cli.add_argument("--size",type=int,choices=(2,3),default=3)
    main(cli.parse_args())
