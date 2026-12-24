"""Run the claimed B experiment. One browser page serves all work in this process."""
from collections import Counter
from contextlib import contextmanager
from datetime import datetime
import importlib.util
import msvcrt
import os
from pathlib import Path
import subprocess
import sys
import time

from discovery_runtime import ROOT, authorize, wq_runtime
from discovery_book import (
    account_pairs, admit, bank, compatible, ev, history, key, now, overlaps, proof_state, read, save,
)
from discovery_search import propose
from brain_formula_preflight import local_rejection

spec = importlib.util.spec_from_file_location("factor_client", ROOT / "run/brain-factor-library.py")
client = importlib.util.module_from_spec(spec)
spec.loader.exec_module(client)
client.read = read
NODE = ROOT.parent / "research-reach/runtime/node/node.exe"
LIVE = {"running", "sending", "awaiting_detail", "uncertain"}
PENDING = {"pnl", "check", "prod", "ready"}


def epoch(s):
    return datetime.fromisoformat(s).timestamp()


def retry(reply):
    return float(reply.get("headers", {}).get("retry-after") or 0)


@contextmanager
def connected(folder, binding):
    log = folder / f"transport-{time.time_ns()}.log"
    client.OUT = folder
    with log.open("w", encoding="utf-8") as stream:
        proc = subprocess.Popen([str(NODE), str(ROOT / "run/brain-factor-library-runner.mjs"), str(folder)],
                                stdout=stream, stderr=stream, creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            save(folder / "worker.json", dict(pid=os.getpid(), transport=proc.pid, at=now(), binding=binding))
            for _ in range(125):
                if proc.poll() is not None:
                    raise RuntimeError("Connection stopped, see " + log.name)
                if "browser_ready" in log.read_text(encoding="utf-8", errors="replace"):
                    break
                time.sleep(1)
            else:
                raise TimeoutError("Timed out opening the work page")
            yield
        finally:
            if proc.poll() is None:
                save(folder / "command.json", dict(id=f"close-{time.time_ns()}", action="finish"))
                proc.wait(timeout=100)
            print("cleanup", read(folder / "browser-cleanup.json"), flush=True)


def route_attempts(job, route):
    return [r for r in job.get("checks", []) if r["status"] == 200 and r["path"].endswith("/" + route)]


def next_review(jobs, stamp):
    """Use mature requests first. A slow response keeps a place in the queue."""
    candidates = [j for j in jobs if j.get("stage") in PENDING and j.get("due", 0) <= stamp]
    ready = next((j for j in candidates if j["stage"] == "ready"), None)
    if ready:
        return ready
    due = {"check": 0, "prod": 0}
    last_opened = None
    last_limit = None
    for j in jobs:
        first = next(iter(route_attempts(j, "check")), None)
        if first:
            last_opened = max(last_opened or 0, epoch(first["at"]))
        for r in j.get("checks", []):
            route = r["path"].split("/")[-1]
            at = epoch(r["at"])
            due[route] = max(due[route], at + max(30, retry(r)))
            if r["status"] == 429:
                for name in due:
                    due[name] = max(due[name], at + max(60, retry(r)))
                if route == "check":
                    last_limit = max(last_limit or 0, at)

    spacing = 120 if last_limit is not None and stamp - last_limit < 600 else 60
    new_after = last_opened + spacing if last_opened is not None else 0

    def priority(j):
        route = j["stage"]
        attempts = route_attempts(j, route)
        nearest = 0 if j.get("ml") else j["nearest"][0]["r"]
        m = j["detail"]["train"]
        quality = min(m["sharpe"], 3.5) + .25*min(m["fitness"], 3) - 4*max(0, nearest-.48)
        if attempts:
            return (0, j.get("due", 0), -quality, j["completedAt"])
        return (1 if route == "prod" else 2, 0, -quality, j["completedAt"])

    queued = [j for j in candidates if j["stage"] in due and due[j["stage"]] <= stamp and
              (j["stage"] == "prod" or stamp >= new_after or route_attempts(j, "check"))]
    if queued:
        return min(queued, key=priority)
    return next((j for j in candidates if j["stage"] == "pnl"), None)


def review_delay(step, stage, accepted):
    """Seconds to wait for an asynchronous check, counted from the last response."""
    if step != stage:
        return 0
    if not accepted:
        return 60
    intervals = (150, 240, 300, 360) if step == "check" else (60, 120, 180, 240)
    return intervals[min(accepted, len(intervals)) - 1]


class Session:
    def __init__(self, folder):
        self.folder = folder
        self.binding = authorize(folder, "settle")
        self.trial = wq_runtime.load()["B"]["active"]
        self.drain = epoch(self.trial["drain"])
        self.end = epoch(self.trial["end"])
        self.jobs = read(folder / "results-state.json", [])
        if any(j["binding"] != self.binding for j in self.jobs):
            raise ValueError("Mismatched work directory")
        self.paused = False
        self.dispatch_after = 0
        self.history_keys = set()
        self.parents = {}
        self.queue = []
        self.snap = {}
        self.peak = read(folder / "checkpoint.json", {}).get("peak", 0)

    def allowed(self, action):
        if self.paused:
            return False
        try:
            if authorize(self.folder, action) != self.binding:
                raise RuntimeError("Binding changed")
            return True
        except ValueError:
            if time.time() < (self.end if action == "admit" else self.drain):
                self.paused = True
            return False

    def guard(self):
        line = wq_runtime.load()["B"]
        q = read(wq_runtime.HOME / "quota.json")
        if (line.get("hold") or (self.folder / "STOP").exists() or not q or
                q.get("status") not in ("watching", "retrying") or q.get("remainingPercent", 0) <= 5 or
                q["validUntil"] <= time.time()):
            self.paused = True
        allocation = read(self.folder / "slot-allocation.json")
        return 0 if self.paused else min(4, allocation["slots"], self.trial["slots"])

    def live(self):
        return [j for j in self.jobs if j["state"] in LIVE]

    def pending(self):
        return [j for j in self.jobs if j.get("stage") in PENDING]

    def checkpoint(self, phase="running"):
        live = [j["id"] for j in self.live()]
        self.peak = max(self.peak, len(live))
        info = dict(phase=phase, at=now(), binding=self.binding, inflight=live, peak=self.peak,
                    pendingAdmissions=[j["id"] for j in self.pending()], queued=[],
                    reasons=dict(Counter(j.get("stage", j["state"]) for j in self.jobs)),
                    added=[j["alpha"] for j in self.jobs if j.get("stage") == "admitted"])
        save(self.folder / "results-state.json", self.jobs)
        save(self.folder / "checkpoint.json", info)
        if info["reasons"] != self.snap:
            print(now(), info["reasons"], flush=True)
            self.snap = info["reasons"]

    def startup_get(self, url):
        for _ in range(4):
            if not self.allowed("study"):
                raise ValueError("Only settlement remains")
            reply = client.api(url)
            if reply["status"] != 429:
                return reply
        raise RuntimeError("Throttled during account refresh")

    def prepare(self):
        owner = self.startup_get("/users/self")["body"]["id"]
        if {r["author"] for r in read(bank.BANK / "submitted-current.json")["body"]["results"]} != {owner}:
            raise RuntimeError("Different account")
        self.record = history(self.folder, self.startup_get, owner)
        self.parents = {d["id"]:d for d in self.record["rows"]}
        self.history_keys = {key(d) for d in self.parents.values() if epoch(d["dateCreated"]) < epoch(self.trial["start"])}
        submitted = bank.refresh_submitted(self.startup_get)
        _, active = bank.reference(current_idea=True)
        for a in [r["id"] for r in submitted] + [r["alpha"] for r in active]:
            if not bank.curve(a, self.startup_get):
                raise RuntimeError("Missing peer PnL " + a)
        if not self.allowed("study"):
            return
        self.queue, info = propose(self.parents, submitted, active, self.trial, bank.policy().tools)
        save(self.folder / "search.json", dict(binding=self.binding, **info))
        used = {j["request"]["regular"] for j in self.jobs}
        self.queue = [p for p in self.queue if p["request"]["regular"] not in used]
        print(now(), "new proposals", len(self.queue), flush=True)

    def dispatch(self):
        item = self.queue.pop(0)
        if not self.allowed("dispatch") or time.time() >= self.drain - 1:
            return
        request = item["request"]
        job = dict(item, id=f"B{self.trial['cycle']}-{len(self.jobs)+1}", role="candidate",
                   state="sending", binding=self.binding, registeredAt=now())
        self.jobs.append(job)
        rejection = local_rejection(request)
        if rejection:
            job.update(state="rejected", dispatch=rejection)
            return
        command = f"dispatch-{time.time_ns()}"
        job.update(dispatchCommand=command, requestStartedAt=now())
        self.checkpoint()
        if not self.allowed("dispatch") or time.time() >= self.drain or len(self.live()) > self.guard():
            job.update(state="withdrawn")
            return
        save(self.folder / "command.json", dict(id=command, action="api",
             request=dict(path="/simulations", method="POST", body=request)))
        for _ in range(145):
            receipt = read(self.folder / (command + ".json"))
            if receipt:
                break
            time.sleep(.5)
        client.last_request_at = time.monotonic()
        self.accept(job, receipt)

    def accept(self, job, reply):
        job["dispatch"] = reply
        code = (reply or {}).get("status")
        if code == 201 and reply["headers"].get("location"):
            job.update(state="running", simulation=reply["headers"]["location"].split("/")[-1])
        elif code in (400, 401, 403, 422, 429):
            job.update(state="rejected")
            if code in (401, 403):
                self.paused = True
            if code == 429:
                client.cooldown_until = time.monotonic() + max(30, retry(reply))
        else:
            job.update(state="uncertain")
            self.paused = True
        self.dispatch_after = time.time() + max(1, retry(reply or {}) if code != 201 else 1)

    def settle(self, job):
        authorize(self.folder, "settle")
        if job["state"] == "running":
            reply = client.api("/simulations/" + job["simulation"])
            job["progress"] = reply
            body = reply.get("body")
            if isinstance(body, dict) and body.get("alpha"):
                job.update(alpha=body["alpha"], state="awaiting_detail", due=time.time()+retry(reply))
            elif isinstance(body, dict) and body.get("status") in ("ERROR","FAIL","FAILED","CANCELLED"):
                job.update(state="error", completedAt=now())
            elif isinstance(body, dict) and body.get("status") == "COMPLETE":
                job.update(state="uncertain")
                self.paused = True
        elif job["state"] == "awaiting_detail":
            reply = client.api("/alphas/" + job["alpha"])
            body = reply.get("body")
            if reply["status"] == 200 and isinstance(body, dict) and body.get("is"):
                job.update(state="complete", detail=body, completedAt=now())
                reason = compatible(job, self.record, self.trial)
                if not reason and key(body) in self.history_keys:
                    reason = "duplicate"
                job.update(stage=reason or "pnl", due=0)
            else:
                job["due"] = time.time() + max(8, retry(reply))

    def review(self, job):
        a = job["alpha"]
        step = job["stage"]
        if not self.allowed("admit"):
            return
        if step == "ready":
            job["stage"] = admit(self.folder, job, self.trial, self.history_keys, self.parents)
            job["admission"] = dict(alpha=a, status=job["stage"], at=now())
            return
        if step == "pnl":
            path = self.folder / "daily-pnl" / (a + ".json")
            path.parent.mkdir(exist_ok=True)
            reply = client.api(f"/alphas/{a}/recordsets/daily-pnl")
            body = reply.get("body")
            if (reply["status"] != 200 or not isinstance(body,dict) or
                    body.get("schema",{}).get("name") != "daily-pnl" or not body.get("records")):
                job["due"] = time.time()+max(6,retry(reply))
                return
            save(path,reply)
            bank.policy().tools.evidence._curves[a] = path
            submitted, active = bank.reference(current_idea=True)
            pairs = account_pairs(job, submitted, active)
            save(self.folder / ("peers-" + a + ".json"), dict(alpha=a,binding=self.binding,pairs=pairs))
            job["nearest"] = pairs[:2]
            job.update(stage="conflict" if overlaps(pairs) else "check", due=0)
            return
        route = "check" if step == "check" else ev.PROD
        reply = client.api(ev.path(a, route))
        logs = job.setdefault("checks", [])
        logs.append(reply)
        stage = proof_state(job)
        accepted = len(route_attempts(job, step))
        if step == stage == "prod" and reply["status"] == 200 and accepted % 4 == 0:
            stage = "check"
        delay = review_delay(step, stage, accepted)
        job.update(stage=stage, due=time.time() + max(delay, retry(reply)))

    def run(self):
        if not (self.folder / "attribution.json").exists():
            save(self.folder / "attribution.json", {})
        for j in self.live():
            if j["state"] in ("sending","uncertain"):
                self.accept(j, read(self.folder / (j["dispatchCommand"] + ".json")))
        self.record = read(self.folder / "consultant-history.json", {})
        self.parents = {d["id"]:d for d in self.record.get("rows", [])}
        self.history_keys = {key(d) for d in self.parents.values() if epoch(d["dateCreated"]) < epoch(self.trial["start"])}
        self.checkpoint()
        if self.guard() and time.time() < self.drain and self.allowed("study"):
            try:
                self.prepare()
            except ValueError:
                if not self.paused and time.time() < self.drain:
                    raise
        while True:
            slots = self.guard()
            stamp = time.time()
            if self.paused or stamp >= self.end - 2:
                for j in self.pending():
                    j.update(previousStage=j["stage"], stage="paused" if self.paused else "expired")
            live = self.live()
            due = [j for j in live if (j["state"] == "running" and client.simulation_poll_wait(j) <= 0)
                   or (j["state"] == "awaiting_detail" and j.get("due",0) <= stamp)]
            waiting = next_review(self.jobs,stamp)
            if not live and not self.pending() and (self.paused or stamp >= self.drain):
                break
            if max(client.cooldown_until, client.last_request_at+1) > time.monotonic():
                time.sleep(.25)
                continue
            if due:
                self.settle(due[0])
            elif stamp < self.drain - 1 and self.queue and len(live) < slots and stamp >= self.dispatch_after:
                self.dispatch()
            elif waiting:
                self.review(waiting)
            elif not any(j["state"] not in ("sending","uncertain") for j in live) and not self.pending() and (
                    self.paused or stamp >= self.drain):
                break
            else:
                time.sleep(.5)
                continue
            self.checkpoint()
        self.checkpoint("paused" if self.paused else "closed")


def main(folder):
    with (folder / "session.lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        session = Session(folder)
        with connected(folder, session.binding):
            session.run()


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
