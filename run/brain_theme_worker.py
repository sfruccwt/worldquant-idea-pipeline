"""Experiment inbox and single-owner simulation service for Theme research."""
import argparse
from collections import Counter
from datetime import datetime
import msvcrt
from pathlib import Path
import time
from urllib.parse import urlsplit

import brain_theme as theme
import brain_theme_runtime as rt
from brain_theme_history import (controls, comparison, check_comparison, observation,
                                 pair_study, recent_requests, request_key)
from brain_theme_research import prod, simulation, pnl, same_run
from brain_theme_transport import Transport
from brain_theme_trial import Trials, curves, lib, references, write

read, now = rt.read, rt.now
BANK = rt.OUTPUT / "alpha-submit-ready-40-20261121"
LIVE = {"sending", "uncertain", "running", "detail"}
PC_LOOKS = (30, 60, 165, 465)


def seconds(stamp):
    return datetime.fromisoformat(stamp).timestamp()


def retry(receipt):
    return float((receipt.get("headers") or {}).get("retry-after") or 0)


def queue(folder, kind, body, target=None):
    marker = rt.permission(folder, kind, research=True)
    if not body or not isinstance(body, list):
        raise ValueError("Use a nonempty JSON array")
    if kind == "batch":
        for p in body:
            theme.validate_fields(p)
            if p["role"] not in ("control", "candidate") or not target:
                raise ValueError("Specify role and target")
    elif kind == "lookup":
        if not all(urlsplit(p).path.startswith(("/data-fields", "/data-sets", "/operators"))
                   for p in body):
            raise PermissionError("Use the field or operator catalog")
    elif kind not in ("review","pair"):
        raise ValueError(kind)
    target_file = folder / f"input-{time.time_ns()}.json"
    write(target_file, dict(kind=kind, created=now(), origin=marker, researcher=rt.actor(),
                            target=target, items=body))
    return target_file.name


def pc_due(attempts, at):
    """Preserve V5's absolute empty-response schedule and optional second poll."""
    if not attempts:
        return 0, False
    last = attempts[-1]
    previous = seconds(last["at"])
    minimum = previous + max(60 if last["status"] == 429 else 30, retry(last))
    empty = []
    for row in reversed(attempts):
        if row["status"] != 200 or row.get("body") not in ("", None):
            break
        empty.append(seconds(row["at"]))
    if not empty:
        return minimum, False
    start = empty[-1]
    for offset in PC_LOOKS:
        if start + offset <= previous or (offset == 60 and at >= start + 90):
            continue
        return max(minimum, start + offset), offset == 60
    return max(minimum, previous + 300), False


def daily_busy():
    path = rt.OUTPUT / "brain-daily-submission/daily-submit.lock"
    if not path.exists():
        return False
    with path.open("r+b") as lock:
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            return True
        msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
    return False


def peer_due():
    state=read(rt.OUTPUT/"v5-improvement-runtime/state.json",{})
    grant=state.get("release") or {}
    if not grant.get("folder"):
        return 0
    path=rt.OUTPUT/grant["folder"]/"results-state.json"
    due=0
    for j in read(path,[]):
        for event in j.get("checkHistory",[]):
            r=event.get("response") or {}
            if r.get("at"):
                due=max(due,seconds(r["at"])+max(60 if r.get("status")==429 else 30,retry(r)))
    return due


def get_submitted(get):
    items = []
    while True:
        page = get(f"/users/self/alphas?status=ACTIVE&order=-dateSubmitted&limit=100&offset={len(items)}")
        body = page["body"]
        if page["status"] != 200 or not isinstance(body, dict) or "results" not in body:
            raise RuntimeError("Need current submitted list")
        items.extend(body["results"])
        if not body.get("next"):
            if len({a["id"] for a in items}) != len(items) or body["count"] != len(items):
                raise RuntimeError("Submitted snapshot changed")
            return dict(page, body=dict(body, results=items))
        if not body["results"]:
            raise RuntimeError("Empty intermediate page")


class Worker:
    def __init__(self, folder, api, marker):
        self.folder, self.api, self.marker = folder, api, marker
        self.grant = rt.state()["release"]
        self.trials = Trials(rt.HOME)
        self.jobs = read(folder/"results-state.json", [])
        self.bank_curve = curves(BANK)
        self.catalog_at = 0
        self.field_cache = {}
        self.pause = 0
        self.pc_after = read(rt.HOME / "pc-next.json", {}).get("after", 0)
        self.submitted = None
        self.controls = {}
        self.curve_events = read(folder/"curve-reads.json", {})
        self.pair_wait = {}

    def save(self, phase="running"):
        write(self.folder/"results-state.json", self.jobs)
        active = [j["id"] for j in self.jobs if j["state"] in LIVE]
        write(self.folder/"checkpoint.json",
              dict(at=now(), phase=phase, account=self.account, origin=self.marker,
                   accepted=sum((j.get("dispatch") or {}).get("status")==201 for j in self.jobs),
                   completed=sum(bool(j.get("detail")) for j in self.jobs), inflight=active,
                   queued=[j["id"] for j in self.jobs if j["state"]=="queued"],
                   pending=[j["id"] for j in self.jobs if j["state"] in ("waiting_pc","review_pending")],
                   outcomes=Counter(j["state"] for j in self.jobs),
                   admitted=[j["alpha"] for j in self.jobs if j["state"]=="admitted"]))

    def get(self, path, force=False):
        if path == theme.CATALOG and not force and time.time()-self.catalog_at < 45:
            return self.catalog
        if path in self.field_cache:
            return self.field_cache[path]
        if time.time() < self.pause:
            return dict(path=path, at=now(), status=429, body=None)
        response = self.api(path)
        if response["status"] == 429:
            self.pause=time.time()+max(60,retry(response))
        if path==theme.CATALOG and response["status"]==200 and isinstance(response["body"], list):
            self.catalog, self.catalog_at = response, time.time()
            write(self.folder/"catalog.json",response)
        if path.startswith("/data-fields/"):
            body = response.get("body")
            if response["status"] == 404 or (response["status"] == 200 and isinstance(body, dict)
                    and body.get("id") == urlsplit(path).path.split("/")[-1]
                    and isinstance(body.get("data"), list)):
                self.field_cache[path] = response
        return response

    def roster(self):
        self.submitted=get_submitted(self.get)
        write(self.folder/"submitted.json", self.submitted)
        return self.submitted

    def refs(self):
        return references(BANK, self.submitted, self.account)

    def series(self, alpha):
        curve = self.bank_curve(alpha)
        if curve:
            return curve
        path = rt.HOME/"daily-pnl"/f"{alpha}.json"
        if path.is_file():
            return pnl(read(path),alpha)
        events = self.curve_events.setdefault(alpha, [])
        if time.time() < self.pause or (events and time.time() < events[-1]["after"]):
            return {}
        receipt = self.get(f"/alphas/{alpha}/recordsets/daily-pnl")
        curve = pnl(receipt,alpha)
        code = receipt["status"]
        interval = 60 if code == 429 else 15
        after = time.time() + max(interval, retry(receipt)) if not curve else 0
        events.append(dict(at=receipt["at"], status=code, rows=len(curve),
                           empty=not receipt.get("body"), retryAfter=retry(receipt), after=after))
        write(self.folder/"curve-reads.json", self.curve_events)
        if curve:
            path.parent.mkdir(exist_ok=True)
            write(path,receipt)
        return curve

    def open(self):
        members={a["author"] for a in self.roster()["body"]["results"]}
        baseline={a["author"] for a in read(BANK/"submitted-current.json")["body"]["results"]}
        if len(members)!=1 or members!=baseline:
            raise RuntimeError("Unexpected account")
        self.account=next(iter(members))
        self.controls=controls(self.trials.runs,rt.state()["history"],self.account,rt.OUTPUT,read)
        write(self.folder/"controls.json",self.controls)
        themes = theme.refresh(self.get)
        opts=self.api("/simulations","OPTIONS")
        fields=opts["body"]["actions"]["POST"]["settings"]["children"]
        self.choices={k:fields[k]["choices"] for k in ("universe","delay","region","neutralization")}
        write(self.folder/"options.json",dict(at=opts["at"],status=opts["status"],body=self.choices))
        write(self.folder/"markets.json",theme.plan(themes,self.choices,now()))
        if not self.trials.runs or self.trials.runs[-1].get("end"):
            self.trials.start(self.grant["slots"],4,rt.actor())
        current=self.trials.current()
        if current["origin"]!=self.marker:
            raise RuntimeError("Unclosed previous experiment")
        known={j["id"] for j in self.jobs}
        for key,p in current["proposals"].items():
            if key not in known:
                self.jobs.append(dict(p,state="queued"))
        for j in self.jobs:
            if j["state"]=="sending":
                j["state"]="uncertain"
        self.save()

    def measurements(self):
        records=self.controls.copy()
        registered=self.trials.current()["proposals"]
        for job in self.jobs:
            d=job.get("detail")
            if (d and job["origin"]==self.marker and job["id"] in registered
                    and registered[job["id"]]["request"]==job["request"]
                    and same_run(job,d,self.grant["start"],now(),self.account)):
                records[d["id"]]=observation(self.folder.name,job,registered[job["id"]])
        return records

    def batch(self, data):
        items=data["items"]
        if any("registeredAt" in p for p in items):
            raise ValueError("Proposals need fresh registration")
        records=self.measurements()
        for p in items:
            p.update(researcher=data["researcher"],origin=self.marker)
            if set(p)-{"id","family","title","role","request","thesis","prediction",
                       "researcher","origin","source","test","designReview","formulaReview","parent",
                       "controlAlpha","changedSetting"}:
                raise ValueError("Unknown proposal fields")
            check_comparison(p,records)
        keys = [request_key(p["request"]) for p in items]
        if len(set(keys))!=len(keys) or set(keys).intersection(request_key(j["request"]) for j in self.jobs):
            raise ValueError("Repeated formula with the same settings")
        for alpha,row in self.controls.items():
            if (row["binding"]["theme"]==data["target"] and request_key(row["request"]) in keys):
                raise ValueError(f"Existing measurement {alpha}. Use it as an archived control.")
        accepted=self.trials.batch(items,data["target"],self.choices,self.get)
        self.jobs.extend(dict(p,state="queued") for p in accepted)
        return [p["id"] for p in accepted]

    def reviews(self,data):
        found=[]
        for row in data["items"]:
            j=next((j for j in self.jobs if j["id"]==row["id"]),None)
            if not j or j["researcher"]!=data["researcher"] or j.get("alpha")!=row["alpha"]:
                raise ValueError("Review only your own completed proposals")
            if j["role"]!="candidate" or not j.get("detail") or j["state"]!="review_pending":
                raise ValueError(f"{j['id']} not awaiting a review")
            if (not row["finding"].strip() or type(row["retain"])!=bool
                    or row["rejectIf"]!=j["thesis"]["rejectIf"] or data["created"]<j["completedAt"]):
                raise ValueError("Review the registered prediction after measurement")
            found.append((j,row))
        for j,row in found:
            j.update(review=dict(row,reviewedAt=data["created"]),state="assess")
        return [j["id"] for j,row in found]

    def inbox(self,draining):
        for path in sorted(self.folder.glob("input-*.json")):
            answer=self.folder/path.name.replace("input-","answer-")
            if answer.exists():
                continue
            waiting=self.pair_wait.get(path)
            if waiting and not draining and time.time()<waiting[0]:
                continue
            data=read(path)
            try:
                if (data["origin"]!=self.marker or data["researcher"] not in
                        [self.grant["executor"],*self.grant["researchers"]]):
                    raise PermissionError("Wrong release")
                if data["kind"]=="review":
                    result=self.reviews(data)
                elif draining and waiting:
                    result=waiting[1]
                elif draining:
                    raise ValueError("Dispatch closed for this release")
                elif data["kind"]=="batch":
                    result=self.batch(data)
                elif data["kind"]=="lookup":
                    result=[self.get(p) for p in data["items"]]
                elif data["kind"]=="pair":
                    records=self.measurements()
                    result=[pair_study(i,records,self.series) for i in data["items"]]
                    missing={r[k] for r in result if r["status"]=="missing_curve"
                             for k in ("left","right")}
                    if missing and time.time() < seconds(data["created"])+120:
                        due=max([self.pause,time.time()+1]+[
                            self.curve_events[a][-1]["after"] for a in missing if self.curve_events.get(a)])
                        self.pair_wait[path]=(min(due,seconds(data["created"])+120),result)
                        continue
                else:
                    raise ValueError(data["kind"])
                self.save()
                self.pair_wait.pop(path,None)
                write(answer,dict(ok=True,result=result,at=now()))
            except (KeyError,ValueError,TypeError) as exc:
                write(answer,dict(ok=False,error=str(exc),at=now()))
            break

    def dispatch(self,slots):
        if any(j["state"] in ("sending","uncertain") for j in self.jobs):
            return
        queued=[j for j in self.jobs if j["state"]=="queued"]
        running=[j["request"] for j in self.jobs if j["state"] in LIVE]
        if not queued or len(running)>=slots:
            return
        measured=recent_requests(self.controls,now())
        measured.extend(j["request"] for j in self.jobs if j.get("detail"))
        catalog=self.get(theme.CATALOG)
        if catalog["status"]!=200 or not isinstance(catalog["body"],list):
            self.pause=time.time()+max(60,retry(catalog))
            return
        selected,hold=theme.select(queued,running,measured,self.get,slots,catalog["body"],now())
        for j in queued:
            reason=hold.get(j["id"],"")
            if reason.startswith(("unknown_field:","outside_coverage:","refresh_theme")):
                j.update(state="unavailable",reason=reason)
            if reason.startswith("field_pending:"):
                self.pause=time.time()+60
        for j in selected:
            if time.time()<self.pause:
                break
            if j["origin"]!=rt.require_executor(self.folder,"dispatch"):
                raise PermissionError("Unbound proposal")
            j.update(state="sending",requestStartedAt=now())
            self.save()
            try:
                response=self.api("/simulations","POST",j["request"])
            except Exception:
                j.update(state="uncertain")
                self.save()
                raise
            j["dispatch"]=response
            code=response["status"]
            if code==201 and response["headers"].get("location"):
                j.update(state="running",simulation=urlsplit(response["headers"]["location"]).path)
            elif code==429:
                self.pause=time.time()+max(60,retry(response))
                j.update(state="queued")
                j.setdefault("throttled",[]).append(response)
            elif code in (400,422,403,401):
                j.update(state="rejected")
                if code in (401,403):
                    self.pause=time.time()+60
            else:
                j.update(state="uncertain")
            self.save()
            if j["state"]!="running":
                break

    def poll(self):
        for j in self.jobs:
            if time.time()<self.pause:
                break
            if j["state"]=="running" and not lib.simulation_poll_wait(j):
                receipt=self.get(j["simulation"])
                j.setdefault("pollReceipts",[]).append(receipt)
                j["progress"]=receipt
                body=receipt.get("body")
                if receipt["status"]==200 and isinstance(body,dict):
                    if body.get("alpha"):
                        j.update(alpha=body["alpha"],state="detail")
                    elif body.get("status") in ("ERROR","FAILED","FAIL"):
                        j.update(state="failed")
                    elif body.get("status") in ("COMPLETE","WARNING"):
                        j.update(state="uncertain")
                self.save()
            if j["state"]=="detail" and time.time()>=j.get("detailDue",0):
                response=self.get("/alphas/"+j["alpha"])
                detail=response.get("body")
                if response["status"]==200 and isinstance(detail,dict) and detail.get("is"):
                    if detail["id"]!=j["alpha"] or detail["author"]!=self.account:
                        raise RuntimeError("Account or ID changed")
                    j.update(detail=detail,completedAt=now(),state="assess")
                    j["match"]=theme.evidence(detail,self.catalog["body"],j["completedAt"])
                    j["quality"],j["failures"]=simulation(detail)
                    if j.get("controlAlpha"):
                        j["comparison"]=comparison(j,self.measurements())
                else:
                    j["detailDue"]=time.time()+max(15,retry(response))
                self.save()

    def assess(self,j,pc=None):
        if pc and prod(j["alpha"],pc)[0]=="passed":
            self.roster()
            self.get(theme.CATALOG,force=True)
        result=self.trials.record(j,get=self.get,references=self.refs,curve=self.series,
                                  pc=pc,review=j.get("review"))
        status=result["status"]
        j["result"]=result
        if status in ("pc_pending","pc_empty","pc_limited","pc_unavailable"):
            j.update(state="waiting_pc")
        elif status=="missing_curve":
            j.update(state="assess",assessDue=time.time()+60)
        else:
            j.update(state=status)
        self.save()

    def pc(self):
        at=time.time()
        if at<self.pc_after or daily_busy():
            return
        choices=[]
        for j in self.jobs:
            if j["state"]!="waiting_pc":
                continue
            polls=j.get("prodHistory",[])
            if polls and at-seconds(polls[0]["at"])>=1500:
                j["state"]="pc_timeout"
                self.save()
                continue
            due,spare=pc_due(polls,at)
            if due<=at:
                choices.append((spare,due,j))
        if not choices:
            return
        self.pc_after=max(self.pc_after,peer_due())
        if at<self.pc_after:
            return
        j=min(choices,key=lambda x:x[:2])[2]
        rt.require_executor(self.folder,"admit")
        receipt=self.get(f"/alphas/{j['alpha']}/correlations/prod")
        j.setdefault("prodHistory",[]).append(receipt)
        self.pc_after=time.time()+max(60 if receipt["status"]==429 else 30,retry(receipt))
        write(rt.HOME/"pc-next.json",dict(after=self.pc_after))
        j["state"]="assess"
        self.save()
        if time.time()>=self.pause:
            self.assess(j,receipt)

    def run(self):
        self.open()
        while True:
            config=read(self.folder/"slot-allocation.json",{})
            valid=(rt.role(rt.state())=="executor" and rt.in_scope(config,self.grant)
                   and not (self.folder/"STOP").exists())
            drain,end=rt.window(config,self.grant)
            finished=not valid or bool(rt.quota_pause_reason()) or time.time()>=end
            draining=finished or not config.get("slots") or time.time()>=drain
            if time.time()>=self.pause:
                self.poll()
                if not finished:
                    try:
                        self.inbox(draining)
                        if not draining:
                            self.dispatch(config["slots"])
                        for j in self.jobs:
                            if (j["state"]=="assess" and time.time()>=j.get("assessDue",0)
                                    and time.time()>=self.pause):
                                self.assess(j,(j.get("prodHistory") or [None])[-1])
                        if time.time()>=self.pause:
                            self.pc()
                    except PermissionError:
                        if (time.time()<drain and rt.role(rt.state())=="executor"
                                and not (self.folder/"STOP").exists() and not rt.quota_pause_reason()):
                            raise
            if draining:
                if any(j["state"] in ("uncertain","sending") for j in self.jobs):
                    self.save("reconcile")
                    raise RuntimeError("Reconcile uncertain simulations before closing")
                if not any(j["state"] in LIVE for j in self.jobs):
                    if finished or not any(j["state"] in ("waiting_pc","review_pending","assess")
                                           for j in self.jobs):
                        break
            time.sleep(.6)
        for j in self.jobs:
            if j["state"]=="queued":
                j["state"]="not_dispatched"
            elif j["state"]=="assess" and j.get("completedAt") and seconds(j["completedAt"])>=end:
                j["state"]="late_control" if j["role"]=="control" else "late_result"
        self.save("completed")


    def readback(self):
        """Finish original receipt reads after dispatch closes. No admission or new work."""
        check=read(self.folder/"checkpoint.json")
        trial=self.trials.current()
        if (check["origin"]!=self.marker or trial["origin"]!=self.marker
                or trial["producer"]!=rt.actor() or self.grant["start"]!=trial["start"]):
            raise PermissionError("No open trial for this executor")
        self.account=check["account"]
        self.catalog=read(self.folder/"catalog.json")
        self.controls=read(self.folder/"controls.json",{})
        while True:
            if any(j["state"] in ("uncertain","sending") for j in self.jobs):
                self.save("reconcile")
                raise RuntimeError("Reconcile unknown dispatch receipts before readback")
            if not any(j["state"] in ("running","detail") for j in self.jobs):
                break
            self.poll()
            time.sleep(.6)
        for j in self.jobs:
            if j["state"]=="queued":
                j["state"]="not_dispatched"
            elif j["state"]=="assess":
                j["state"]="unreviewed_tail"
        self.save("completed")


def execute(folder, *, readback=False):
    marker=rt.require_executor(folder,"readback" if readback else "run")
    with (folder/"worker.lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        if not readback and read(folder/"checkpoint.json",{}).get("phase")=="completed":
            raise ValueError("Already closed")
        worker=Worker(folder,Transport(folder,readback=readback),marker)
        if readback:
            worker.trials.current()
        with worker.api:
            if readback:
                worker.readback()
            else:
                worker.run()
        worker.trials.close()


def main():
    cli=argparse.ArgumentParser()
    cmds=cli.add_subparsers(dest="command",required=True)
    cmds.add_parser("run")
    cmds.add_parser("readback")
    for action in ("batch","lookup","review","pair"):
        sub=cmds.add_parser(action)
        sub.add_argument("input",type=Path)
        if action=="batch":
            sub.add_argument("target")
    args=cli.parse_args()
    grant=(rt.state() or {}).get("release")
    if not grant:
        cli.error("No released experiment")
    folder=rt.OUTPUT/grant["folder"]
    if args.command in ("run","readback"):
        execute(folder,readback=args.command=="readback")
    else:
        print(queue(folder,args.command,read(args.input),getattr(args,"target",None)))


if __name__=="__main__":
    main()
