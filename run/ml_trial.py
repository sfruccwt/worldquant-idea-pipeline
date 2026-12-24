"""One independent production run of a stock-level panel learner and its fixed controls."""
from pathlib import Path
import msvcrt
import sys
import time

from discovery_book import bank, ev, history, key, read, save
from discovery_search import detail_key
from discovery_session import Session, client, connected, epoch, retry, route_attempts
from ml_forecast import without_events
from ml_cohort import reduced_score
from ml_increment import without_news
from ml_direction import without_flow
from ml_limits import training_sample, reduced_score as limited_score
from ml_pools import proposals, constant_response
from ml_prior import contribution, restore_known
from discovery_runtime import wq_runtime
from ml_comparison import paired_report


def second_reference(spec):
    if spec["algorithm"]=="coupled_pool":
        return constant_response(spec)
    if spec["algorithm"]=="holding_limits":
        return limited_score(spec)
    if spec["algorithm"]=="cohort_ridge":
        return reduced_score(spec)
    if spec["algorithm"]=="event_residual":
        return without_news(spec)
    if spec["algorithm"]=="option_flow":
        return without_flow(spec)
    if spec["algorithm"]=="cash_events":
        return without_events(spec)
    raise ValueError("Unknown omission comparison")


def pace_check(job, step, stamp, deadline=None):
    """Collect both asynchronous receipts as soon as they can be evaluated together."""
    stage = job.get("stage")
    if stage == "prod_overlap" and step in ("prod","check") and "confirmProd" not in job:
        # Only a full, explicitly passing check can clear an excessive direct value.
        last = job["checks"][-1]
        direct = next((r for r in reversed(job["checks"]) if ev.value_of(job["alpha"], ev.PROD, r) is not None), None)
        if last["status"] == 200 and direct:
            due = max(stamp+30, epoch(direct["at"])+210)
            if deadline is not None:
                due = min(due, deadline-25)
            due = max(due, stamp+max(30, retry(last)), epoch(direct["at"])+retry(direct))
            if deadline is None or due < deadline-2:
                job.update(stage="check", confirmProd=direct["at"], due=due)
        return
    if step not in ("check","prod") or stage not in ("check","prod"):
        return
    last = job["checks"][-1]
    if last["status"] != 200:
        job.update(stage=step, due=stamp+max(60, retry(last)))
        return
    checks = route_attempts(job, "check")
    direct = route_attempts(job, "prod")
    complete = any(ev.rows_of(job["alpha"], r) for r in checks)
    if not checks:
        return
    if not direct and (not complete or stage == "prod"):
        job.update(stage="prod", due=stamp+max(30,retry(last)))
    elif not complete:
        first = epoch(checks[0]["at"])
        target = first+150 if len(checks) == 1 else stamp+180
        job.update(stage="check", due=max(target, stamp+max(30,retry(last))))
    elif stage == "prod" and direct:
        first = epoch(direct[0]["at"])
        interval = 120 if len(direct) < 4 else 180
        job["due"] = max(first+480, stamp+max(interval,retry(last)))
    elif step != stage:
        job["due"] = max(job.get("due", 0), stamp+max(30,retry(last)))


class PanelTrial(Session):
    def __init__(self, folder):
        super().__init__(folder)
        if self.trial["kind"] != "trial":
            raise ValueError("Trial only")
        self.baselines = {}
        self.initial_id = None

    def run(self):
        super().run()
        if not self.paused and self.allowed("settle"):
            report = paired_report(self.folder,self.jobs,self.parents,self.binding)
            save(self.folder / "paired.json", report)

    def prepare(self):
        owner = self.startup_get("/users/self")["body"]["id"]
        if {r["author"] for r in read(bank.BANK / "submitted-current.json")["body"]["results"]} != {owner}:
            raise RuntimeError("Different account")
        self.record = history(self.folder, self.startup_get, owner)
        self.parents = {r["id"]:r for r in self.record["rows"]}
        prior = {key(d): a for a,d in self.parents.items() if epoch(d["dateCreated"]) < epoch(self.trial["start"])}
        self.history_keys = set(prior)
        submitted = bank.refresh_submitted(self.startup_get)
        _, active = bank.reference(current_idea=True)
        for a in [r["id"] for r in submitted] + [r["alpha"] for r in active]:
            if not bank.curve(a, self.startup_get):
                raise RuntimeError("Missing reference daily PnL")
        if not self.allowed("study"):
            return
        runs = wq_runtime.load()["B"]["history"]
        origin, table = training_sample(self.folder.parent, runs)
        queued = proposals(self.trial, prior, origin, table)
        cached = {row["priorControl"]:dict(row["request"], regular=row["controlCode"])
                  for row in queued if row.get("priorControl")}
        for candidate in queued:
            comp = second_reference(candidate["ml"])
            previous = prior.get(detail_key(comp))
            if previous:
                cached[previous] = comp
        restore_known(self.folder, cached, self.parents, runs, self.allowed)
        sent = {detail_key(j["request"]) for j in self.jobs if j["state"] != "withdrawn"}
        self.queue = [p for p in queued if detail_key(p["request"]) not in sent]
        plan = dict(binding=self.binding, origin=origin, plans=queued)
        if not (self.folder / "search.json").exists():
            save(self.folder / "search.json", plan)
        elif read(self.folder / "search.json") != plan:
            raise ValueError("Population regressions or source records changed")
        for j in self.jobs:
            if j.get("alpha") and j.get("detail"):
                self.parents[j["alpha"]] = j["detail"]
                path = self.folder / "daily-pnl" / (j["alpha"] + ".json")
                if path.is_file():
                    bank.policy().tools.evidence._curves[j["alpha"]] = path
                    if j.get("control"):
                        self.baselines[detail_key(j["request"])] = j["alpha"]

        for job in reversed(self.jobs):
            if job.get("ml") and job.get("stage") in ("pnl", "check", "prod", "ready"):
                self.schedule_control(job)

    def queue_reference(self, request, label):
        target = detail_key(request)
        if any(item.get("control") and detail_key(item["request"]) == target
                                          for item in self.jobs + self.queue):
            return
        self.queue.insert(0, dict(control=True, request=request, forModel=label))

    def schedule_omission(self, job):
        spec = job["ml"]
        if not spec["priorExtra"]:
            self.queue_reference(second_reference(spec), "without-" + spec["family"])

    def schedule_control(self, job):
        # A paired measurement alone cannot become a product.
        if (not job.get("measureOnly") or job["ml"].get("fitSingle")) and job["ml"].get("algorithm") in ("coupled_pool","holding_limits","option_flow","event_residual","cash_events"):
            self.schedule_omission(job)
        if not job.get("priorControl"):
            self.queue_reference(dict(job["request"], regular=job["controlCode"]), job["id"])

    def dispatch(self):
        before = len(self.jobs)
        super().dispatch()
        if len(self.jobs) == before:
            return
        j = self.jobs[-1]
        if j.get("control"):
            j["role"] = "control"
        elif j["state"] == "running" and self.drain - time.time() < 120:
            self.schedule_control(j)
        if (j.get("dispatch") or {}).get("status") == 429 and j.get("retryCount", 0) < 2:
            new = {k:v for k,v in j.items() if k in ("control","forModel","request","ml","controlCode","priorControl")}
            self.queue.insert(0, dict(new, retryCount=j.get("retryCount", 0)+1))

    def settle(self, job):
        super().settle(job)
        if job["state"] == "complete" and job.get("ml"):
            if job["stage"] == "simulation" and job["ml"].get("pairedStart"):
                job.update(measureOnly=True, stage="pnl", due=0)
            if job["stage"] == "pnl":
                self.schedule_control(job)
        if job["state"] == "complete" and job.get("control"):
            job["role"] = "control"
            if job.get("stage") in ("pnl","simulation"):
                job.update(stage="pnl", due=0)
                self.parents[job["alpha"]] = job["detail"]

    def baseline(self, j):
        request = dict(j["request"], regular=j["controlCode"])
        token = detail_key(request)
        if token in self.baselines:
            return self.baselines[token]
        for ctrl in self.jobs:
            if ctrl.get("control") and detail_key(ctrl["request"]) == token:
                if ctrl.get("stage") == "control":
                    self.parents[ctrl["alpha"]] = ctrl["detail"]
                    return ctrl["alpha"]
        return j.get("priorControl")

    def get_daily(self, alpha):
        path = self.folder / "daily-pnl" / (alpha + ".json")
        if not path.exists():
            if not self.allowed("admit"):
                return False
            response = client.api(f"/alphas/{alpha}/recordsets/daily-pnl")
            body = response.get("body")
            if response["status"] != 200 or not isinstance(body,dict) or not body.get("records") or (
                    body.get("schema",{}).get("name") != "daily-pnl"):
                return False
            path.parent.mkdir(exist_ok=True)
            save(path, response)
        bank.policy().tools.evidence._curves[alpha] = path
        return True

    def review(self, job):
        if job.get("measureOnly"):
            if job.get("stage") != "pnl" or job["role"] != "candidate":
                raise ValueError("Inconsistent measurement task")
            source = job.get("priorControl")
            if self.get_daily(job["alpha"]) and (not source or self.get_daily(source)):
                job.update(stage="simulation", due=0)
            else:
                job.update(due=time.time()+20)
            return
        if job.get("control"):
            if self.get_daily(job["alpha"]):
                self.baselines[detail_key(job["request"])] = job["alpha"]
                job.update(stage="control", due=0)
            else:
                job.update(due=time.time()+20)
            return
        if job["stage"] == "ready":
            src = self.baseline(job)
            if not src or not self.get_daily(src):
                job.update(due=time.time()+12)
                return
            ref = self.parents[src]
            expected = dict(job["request"],regular=job["controlCode"])
            if key(ref) != detail_key(expected) or ref["regular"]["code"] != job["controlCode"]:
                raise ValueError("Wrong comparator")
            if not self.allowed("admit"):
                return
            fixed = contribution(self.folder, job["alpha"], src)
            if fixed is None or not fixed["differenceDays"]:
                job.update(stage="unverified_learning", due=0)
                return
            other = self.initial_id
            if job.get("ml",{}).get("algorithm") in ("coupled_pool","holding_limits","option_flow","event_residual","cash_events"):
                extra = second_reference(job["ml"])
                token = detail_key(extra)
                other = self.baselines.get(token) or job["ml"]["priorExtra"]
                if not other or not self.get_daily(other):
                    job.update(due=time.time()+12)
                    return
                prior = self.parents[other]
                if (key(prior)!=token or prior["regular"]["code"]!=extra["regular"] or
                        prior["author"]!=job["detail"]["author"] or other in (src,job["alpha"])):
                    raise ValueError("Wrong second comparator")
            if other:
                omission = contribution(self.folder, job["alpha"], other)
                if omission is None or not omission["differenceDays"]:
                    job.update(stage="unverified_learning", due=0)
                    return
                if job.get("ml",{}).get("algorithm")=="cash_events":
                    omission["description"] = ("直接跟随修正" if job["ml"]["basis"]=="plain" else "去掉全部现金流修正事件")
                if job.get("ml",{}).get("algorithm")=="option_flow":
                    omission["description"] = "去掉期权成交方向后按相同窗口与权重重估第一列"
                if job.get("ml",{}).get("algorithm")=="holding_limits":
                    omission["description"] = "删除第四项，按两类约束重新估计前三项"
                if job.get("ml",{}).get("algorithm")=="coupled_pool":
                    omission["description"] = "将活跃池系数占比固定为三分之一，两套模型均保持原拟合"
                job["omission"] = omission
            job["sources"] = [src]
        step = job["stage"]
        n = len(job.get("checks", []))
        super().review(job)
        if len(job.get("checks", [])) > n:
            pace_check(job, step, time.time(), self.end)


def main(folder):
    with (folder / "session.lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        trial = PanelTrial(folder)
        with connected(folder, trial.binding):
            trial.run()


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
