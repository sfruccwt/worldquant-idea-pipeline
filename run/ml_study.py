"""Claimed B study. Keep the test period out of all research summaries."""
from pathlib import Path
import msvcrt
import sys
import time

import numpy as np
import pandas as pd

from discovery_runtime import authorize, wq_runtime
from discovery_book import ev, history, key, now, read, save
from discovery_search import detail_key
from discovery_session import Session, client, connected, epoch, retry
from ml_branch import arms as branch_arms, contrasts as branch_contrasts
from ml_between import arms as between_arms, contrasts as between_contrasts
from ml_latency import delay_arms, delay_contrasts, delay_scope, permitted, volume_catalog
from ml_short_state import sale_arms, sale_contrasts
from ml_markets import read_scope, accounting_fields
from ml_replication import arms as replicate_arms, by_market, contrasts as replicate_contrasts, inventory, markets
from ml_models import arms as python_arms
from ml_panel import arms as panel_arms
from ml_shape import arms as shape_arms, contrasts, direction_arms, direction_contrasts
from ml_attribution import spread_stats
from ml_separate import separate_arms, separate_contrasts
from ml_adjust import timing_arms, timing_contrasts
from ml_issuer import issuer_arms, issuer_contrasts, observed_arms, observed_contrasts


def development(reply):
    data = reply["body"]
    if reply["status"] != 200 or data["schema"]["name"] != "daily-pnl":
        raise ValueError("Invalid daily PnL")
    rows = [(d, p) for d, p in data["records"] if "2014-01-01" <= d < "2023-01-01"]
    s = pd.Series([p for d, p in rows], index=pd.to_datetime([d for d, p in rows]), dtype=float)
    if s.empty or not s.index.is_unique or s.isna().any():
        raise ValueError("Incomplete development series")
    return s.sort_index()


def stats(s):
    sd = float(s.std())
    annual = s.groupby(s.index.year).sum()
    return dict(days=len(s), nonzeroDays=int(s.ne(0).sum()), total=float(s.sum()), dailyVol=sd,
                meanOverVol252=float(s.mean()/sd*np.sqrt(252)) if sd > 0 else None,
                positiveYears=int((annual > 0).sum()),
                yearly={str(k): float(v) for k, v in annual.items()})


def compare(curves):
    frame = pd.concat(curves, axis=1, join="inner").dropna()
    if frame.empty:
        raise ValueError("No common observations")
    report = {}
    for part, section in [("development", frame.loc[:"2019-12-31"]),
                          ("validation", frame.loc["2020-01-01":"2022-12-31"])]:
        if len(section) < 250:
            raise ValueError("Incomplete period " + part)
        levels = {a: stats(s) for a, s in section.items()}
        diffs = {}
        for a, b in [("conditional", "fixedConditional"), ("additive", "fixedAdditive"),
                     ("conditional", "additive"), ("fixedConditional", "fixedAdditive"),
                     ("interaction", "linear"), ("interaction", "reversal"),
                     ("interaction", "dislocation"), ("linear", "reversal"), ("linear", "dislocation"),
                     *sale_contrasts(section.columns), *delay_contrasts(section.columns), *timing_contrasts(section.columns), *observed_contrasts(section.columns), *issuer_contrasts(section.columns),
                     *separate_contrasts(section.columns),
                     *replicate_contrasts(section.columns), *branch_contrasts(section.columns), *between_contrasts(section.columns),
                     *contrasts(section.columns), *direction_contrasts(section.columns)]:
            if a in section and b in section:
                delta = section[a] - section[b]
                weeks = delta.resample("W-FRI").sum(min_count=1).dropna()
                diffs[a+"-"+b] = dict(**stats(delta), weeks=len(weeks), positiveWeeks=int((weeks > 0).sum()),
                                       lagAdjusted=spread_stats(delta))
        report[part] = dict(start=section.index.min().date().isoformat(),
                            through=section.index.max().date().isoformat(), levels=levels, paired=diffs)
    return report


class Study(Session):
    def __init__(self, folder, method, observe_cycle=None):
        super().__init__(folder)
        self.method = method
        self.observe_cycle = observe_cycle
        self.followup = []
        self.next_observation = 0
        if method not in ("python", "panel", "shape", "direction", "between", "branch", "replication", "separate", "issuer", "observed", "timing", "latency", "shortstate"):
            raise ValueError("Unknown study")
        prior = read(folder / "design.json")
        if prior and prior.get("method", "python") != method:
            raise ValueError("Study already registered under another method")

    def prepare_followup(self, owner):
        """Observe delayed response availability. No qualification or admission for an earlier run."""
        trials = wq_runtime.load()["B"]["history"]
        earlier = next(t for t in trials if str(t["cycle"])==self.observe_cycle and t["kind"]=="trial")
        closed = self.folder.parent / earlier["folder"]
        source = read(closed / "results-state.json")
        for j in source:
            if j.get("stage")!="expired" or j.get("detail",{}).get("author")!=owner:
                continue
            path = ev.path(j["alpha"],ev.PROD)
            initial = next((a["at"] for a in j.get("checks",[]) if a["path"]==path and a["status"]==200),None)
            if initial and time.time() - epoch(initial) > 1800:
                self.followup.append(dict(alpha=j["alpha"],initial=initial,path=path,cycle=earlier["cycle"]))
        self.followup = self.followup[:2]
        last = read(self.folder / "later-observation.json", [])
        done = {v["alpha"] for v in last}
        self.followup = [x for x in self.followup if x["alpha"] not in done]
        if last:
            if last[-1]["reply"]["status"] != 200:
                self.followup.clear()
            wait = max(120,retry(last[-1]["reply"]))
            self.next_observation = epoch(last[-1]["reply"]["at"]) + wait

    def observe(self):
        if not self.allowed("study"):
            return
        point = self.followup.pop(0)
        response = client.api(point["path"])
        file = self.folder / "later-observation.json"
        save(file, [*read(file,[]), dict(point,binding=self.binding,reply=response)])
        self.next_observation = time.time() + max(120,retry(response))
        if response["status"] != 200:
            self.followup.clear()

    def prepare(self):
        owner = self.startup_get("/users/self")["body"]["id"]
        self.record = history(self.folder, self.startup_get, owner)
        if self.method in ("branch","replication"):
            read_scope(self.folder, self.binding, self.allowed, client.api)
        if self.method == "replication":
            scope = read(self.folder / "regional-scope.json",{})
            if scope.get("binding")!=self.binding:
                raise ValueError("Wrong market survey")
            regions = markets(scope)
            if len(regions)<2:
                raise ValueError("No other eligible market in scope")
            other = inventory(self.folder, self.binding, owner, self.startup_get)
            if all(v['reply']['status']==200 for v in scope['fields'].values()):
                accounting_fields(self.folder,self.binding,regions,self.allowed,client.api)
            self.record = dict(self.record,rows=self.record["rows"]+other["rows"])
        if self.method == "latency":
            survey = delay_scope(self.folder, self.binding, self.allowed, client.api)
            available = permitted(survey)
            if available:
                other = inventory(self.folder, self.binding, owner, self.startup_get, same_day=True)
                self.record = dict(self.record, rows=self.record["rows"] + other["rows"])
        known = {key(d) for d in self.record["rows"]}
        done = {detail_key(j["request"]) for j in self.jobs if j["state"] != "withdrawn"}
        prior = {}
        paired = {"direction":direction_arms, "between":between_arms, "branch":branch_arms,
                  "separate":separate_arms, "issuer":issuer_arms,
                  "observed":observed_arms, "timing":timing_arms, "shortstate":sale_arms}
        if self.method == "replication":
            paired[self.method] = lambda: replicate_arms(regions)
        if self.method == "latency":
            paired[self.method] = lambda: delay_arms(available)
        if self.method in paired:
            batch = paired[self.method]()
            if self.method in ("between","replication") and self.observe_cycle:
                self.prepare_followup(owner)
            existing = {key(d):d for d in self.record["rows"]
                        if epoch(d["dateCreated"]) < epoch(self.trial["start"])}
            for item in batch:
                match = existing.get(detail_key(item["request"]))
                if match and match["regular"]["code"] == item["request"]["regular"]:
                    prior[item["arm"]] = match["id"]
        elif self.method == "shape":
            batch = shape_arms(self.trial)
        else:
            batch = panel_arms() if self.method == "panel" else python_arms()
        self.queue = [item for item in batch if detail_key(item["request"]) not in known | done]
        if not (self.folder / "design.json").exists():
            save(self.folder / "design.json", dict(binding=self.binding, method=self.method, arms=batch, references=prior,
                                                    testFrom="2023-01-01", validationFrom="2020-01-01", start=now()))

    def settle(self, job):
        if job["state"] == "running":
            super().settle(job)
            return
        authorize(self.folder, "settle")
        reply = client.api("/alphas/" + job["alpha"])
        d = reply.get("body")
        if reply["status"] == 200 and isinstance(d, dict) and d.get("is"):
            exact = (d["id"] == job["alpha"] and d["author"] == self.record["account"]
                     and key(d) == detail_key(job["request"]) and not d.get("dateSubmitted")
                     and epoch(d["dateCreated"]) >= epoch(self.trial["start"]))
            job.update(state="complete", detail=d, completedAt=now(), due=0,
                       stage="curve" if exact else "identity")
        else:
            job["due"] = time.time() + max(8, retry(reply))

    def measure(self, job):
        if not self.allowed("study"):
            return
        a = job["alpha"]
        reply = client.api(f"/alphas/{a}/recordsets/daily-pnl")
        body = reply.get("body")
        if reply["status"] == 200 and isinstance(body, dict) and body.get("records"):
            path = self.folder / "daily-pnl" / (a + ".json")
            path.parent.mkdir(exist_ok=True)
            save(path, reply)
            job.update(stage="measured", measuredAt=now())
        else:
            job.update(due=time.time() + max(10, retry(reply)))

    def run(self):
        if self.trial["kind"] != "study":
            raise ValueError("Study only")
        self.record = read(self.folder / "consultant-history.json", {})
        for j in self.live():
            if j["state"] in ("sending", "uncertain"):
                self.accept(j, read(self.folder / (j["dispatchCommand"] + ".json")))
        self.checkpoint()
        if self.guard() and self.allowed("study"):
            self.prepare()
        while True:
            slots = self.guard()
            stamp = time.time()
            live = self.live()
            due = [j for j in live if (j["state"] == "running" and client.simulation_poll_wait(j) <= 0)
                   or (j["state"] == "awaiting_detail" and j.get("due", 0) <= stamp)]
            curves = [j for j in self.jobs if j.get("stage") == "curve"]
            ready = next((j for j in curves if j.get("due", 0) <= stamp), None)
            research = not self.paused and stamp < self.drain - 1
            if not any(j["state"] in ("running", "awaiting_detail") for j in live) and (
                    not research or (not curves and not self.queue)):
                break
            if max(client.cooldown_until, client.last_request_at + 1) > time.monotonic():
                time.sleep(.25)
                continue
            if due:
                self.settle(due[0])
            elif research and self.queue and len(live) < slots and stamp >= self.dispatch_after:
                before = len(self.jobs)
                self.dispatch()
                if len(self.jobs) == before:
                    continue
                j = self.jobs[-1]
                if (j.get("dispatch") or {}).get("status") == 429 and j.get("retryCount", 0) < 2:
                    self.queue.append(dict(request=j["request"], arm=j["arm"], retryCount=j.get("retryCount", 0)+1))
            elif research and ready:
                self.measure(ready)
            elif research and self.followup and stamp>=self.next_observation:
                self.observe()
            else:
                time.sleep(.5)
                continue
            self.checkpoint()
        self.checkpoint("paused" if self.paused else "closed")
        if not self.paused and self.allowed("study"):
            curves = {j["arm"]: development(read(self.folder / "daily-pnl" / (j["alpha"] + ".json")))
                      for j in self.jobs if j.get("stage") == "measured"}
            for arm,a in read(self.folder / "design.json").get("references",{}).items():
                if not self.allowed("study"):
                    return
                reply = self.startup_get(f"/alphas/{a}/recordsets/daily-pnl")
                if reply.get("status") != 200 or not (reply.get("body") or {}).get("records"):
                    continue
                path = self.folder / "daily-pnl" / (a + ".json")
                path.parent.mkdir(exist_ok=True)
                save(path,reply)
                curves[arm] = development(reply)
            if curves and self.allowed("study"):
                data = dict(regions=by_market(curves,compare)) if self.method=="replication" else compare(curves)
                save(self.folder / "development.json", dict(binding=self.binding, **data))
            if self.method == "latency" and self.allowed("study"):
                volume_catalog(self.folder, self.binding, self.allowed, client.api)


def main(folder, method="python", observe_cycle=None):
    with (folder / "session.lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        session = Study(folder, method, observe_cycle)
        if session.trial["kind"] != "study":
            raise ValueError("Study only")
        with connected(folder, session.binding):
            session.run()


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), *sys.argv[2:])
