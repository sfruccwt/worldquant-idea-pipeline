"""Observe delayed production checks for historical ML runs without changing their status."""
import sys
import time
from pathlib import Path

from discovery_book import ev, now, read, save
from discovery_runtime import authorize, wq_runtime
from discovery_session import client, connected, epoch, retry


def select_points(trials, owner, stamp):
    """One unresolved example per trial. Use prior numerical results as readback controls."""
    known,unresolved=[],[]
    for cycle,jobs in trials:
        pending=[]
        for j in jobs:
            a=j.get("alpha")
            detail=j.get("detail") or {}
            if not a or detail.get("author")!=owner or detail.get("id")!=a or not j.get("ml"):
                continue
            path=ev.path(a,ev.PROD)
            ready=[r for r in j.get("checks",[]) if r.get("path")==path and r.get("status")==200]
            if not ready or stamp-epoch(ready[-1]["at"])<3600:
                continue
            before=[ev.value_of(a,ev.PROD,r) for r in ready]
            before=[z for z in before if z is not None]
            record=dict(cycle=cycle,task=j["id"],alpha=a,path=path,first=ready[0]["at"],
                        last=ready[-1]["at"],originalStage=j["stage"],previous=before[-1] if before else None)
            if before:
                known.append(record)
            elif j["stage"]=="expired" and all(not r.get("body") for r in ready):
                pending.append(record)
        if pending:
            unresolved.append(min(pending,key=lambda o:epoch(o["first"])))
    known.sort(key=lambda u:epoch(u["first"]))
    unresolved.sort(key=lambda u:epoch(u["first"]))
    if len(unresolved)>3:
        unresolved=[unresolved[0],unresolved[len(unresolved)//2],unresolved[-1]]
    points=known[:1]+unresolved+(known[-1:] if len(known)>1 else [])
    if len({r["alpha"] for r in points})!=len(points):
        raise ValueError("Overlapping history")
    return points


def historical_jobs(folder,history):
    for trial in history:
        if trial["kind"]!="trial" or not trial["task"].startswith("ML") or trial["interrupted"]:
            continue
        jobs=read(folder.parent/trial["folder"]/"results-state.json")
        if jobs is None or any(j["binding"]!=wq_runtime.binding(trial) for j in jobs):
            raise ValueError("Historical trial identity")
        yield trial["cycle"],jobs


def classify(point,reply):
    if reply.get("path")!=point["path"]:
        raise ValueError("Unexpected path")
    valid=ev.value_of(point["alpha"],ev.PROD,reply)
    if valid is not None:
        return dict(result="measured",value=valid)
    if reply.get("status")==200 and not reply.get("body"):
        return dict(result="empty")
    return dict(result="stop",status=reply.get("status"))


def run(folder):
    b=authorize(folder,"study")
    lane=wq_runtime.load()["B"]
    active=lane["active"]
    if active["kind"]!="study" or active["slots"] or wq_runtime.binding(active)!=b:
        raise ValueError("Require a zero-slot study")
    file=folder/"follow-up.json"
    if (folder/"follow-up-plan.json").exists() or file.exists():
        raise ValueError("Readback already attempted. Preserve the original record")
    results=[]
    gates=[]
    def gate(action,stage):
        if authorize(folder,action)!=b:
            raise ValueError("Execution identity changed")
        gates.append(dict(binding=b,at=now(),action=action,stage=stage))
        save(folder/"research-gate.json",gates)
    def checkpoint(stage):
        save(folder/"checkpoint.json",dict(binding=b,phase=stage,at=now(),inflight=[],queued=[],
             pendingAdmissions=[],readCount=len(results),simulations=0,added=[]))
    checkpoint("opening")
    try:
        with connected(folder,b):
            gate("study","identify")
            response=client.api("/users/self")
            if response.get("status")!=200:
                raise ValueError("Account unavailable")
            gate("study","schedule")
            plan=select_points(historical_jobs(folder,lane["history"]),response["body"]["id"],time.time())
            save(folder/"follow-up-plan.json",dict(binding=b,at=now(),entries=plan))
            save(file,results)
            next_at=0.
            for point in plan:
                while time.time()<next_at and time.time()<epoch(active["drain"]):
                    if authorize(folder,"study")!=b:
                        raise ValueError("Incorrect binding")
                    time.sleep(max(0,min(5,next_at-time.time())))
                if time.time()+5>=epoch(active["drain"]):
                    break
                gate("study","read_"+point["task"])
                answer=client.api(point["path"])
                outcome=classify(point,answer)
                results.append(dict(binding=b,point=point,reply=answer,**outcome))
                save(file,results)
                checkpoint("observing")
                if outcome["result"]=="stop":
                    break
                next_at=time.time()+max(120,retry(answer))
    finally:
        gate("settle","reconcile")
        receipt=read(folder/"browser-cleanup.json",{})
        checkpoint("closed" if receipt.get("closed") and receipt.get("remaining")==0 else "check_browser")


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve())
