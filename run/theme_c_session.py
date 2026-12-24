"""Run two C simulation slots from a claimed, fixed-version trial."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import sys
import time
from urllib.parse import urlsplit
from uuid import uuid4


ROOT = next(p for p in Path(__file__).resolve().parents if (p / "research-runtime/run").is_dir())
sys.path.insert(0, str(ROOT / "run"))

import theme_c as c
from theme_continuous_runtime import authorize, wq_runtime
import brain_consultant_evidence as ev
import brain_parallel_reserve as bank
from brain_reserve_categories import WINDOW
from receipts import key, products
from theme_c_book import Reserve, check_stage, request_key, usable_curve, verify_result
from theme_c_inventory import market_key, scan
from theme_c_transport import FileRunner, factor, instant, read, retry_after, single_worker, stamp, write


ID = re.compile(r"[A-Za-z0-9_-]+")
INPUT_ROUTES = re.compile(r"/(?:operators|data-(?:sets|fields)(?:/[A-Za-z0-9_-]+)?)")
TERMINAL_ERRORS = {"ERROR", "FAIL", "FAILED", "CANCELLED"}
REVIEW = {"prepare", "check", "prod", "admit"}


class Defer(Exception):
    pass


class GuardStop(Exception):
    pass


class Session:
    def __init__(self, folder, trial, binding, transport, reserve, clock=time.time, sleep=time.sleep):
        self.folder, self.trial, self.binding = folder, trial, binding
        self.transport, self.reserve = transport, reserve
        self.clock, self.sleep = clock, sleep
        self.drain, self.end = instant(trial["drain"]), instant(trial["end"])
        self.jobs = read(folder / "results-state.json", [])
        if any(j["binding"] != binding for j in self.jobs):
            raise ValueError("Saved job belongs to another trial")
        saved = read(folder / "checkpoint.json", {})
        self.peak = saved.get("peak", 0)
        self.stop_at = saved.get("stopAt")
        self.guard_check_at = 0
        self.cooldown = saved.get("cooldownUntil", 0)
        self.last_command = 0
        self.latest = read(folder / "theme-catalog-latest.json")
        self.fields = {}
        self.curves = {}
        self.curve_due = {}
        self.account = read(folder / "account.json", {}).get("account")
        self.account_verified = False
        self.history = read(folder / "consultant-history.json", dict(account=None, scopes={}, rows=[]))
        self.history_pages = {}
        self.history_cutoffs = {}
        self.history_by_formula = self.index_history()
        self.prepared = False
        self.submitted = read(folder / "submitted-roster.json")
        self.choices = self.option_values(read(folder / "simulation-options.json"))
        if self.latest is None:
            self.latest = read(folder / "theme-catalog.json")
        self.errors = read(folder / "registration.json", {})
        self.input_modified = None

    def now(self):
        return stamp(self.clock())

    def previous(self):
        return [p for line in wq_runtime.load().values() for trial in line["history"] for p in trial["products"]]

    def live(self):
        return [j for j in self.jobs if j["state"] in c.LIVE]

    def pending(self):
        return [j for j in self.jobs if j.get("stage") in REVIEW]

    def checkpoint(self, phase="running"):
        live = self.live()
        self.peak = max(self.peak, len(live))
        write(self.folder / "results-state.json", self.jobs)
        write(self.folder / "checkpoint.json", dict(
            at=self.now(), binding=self.binding, phase=phase, peak=self.peak,
            inflight=[j["id"] for j in live], queued=[j["id"] for j in self.jobs if j["state"] == "queued"],
            pendingAdmissions=[j["id"] for j in self.pending()],
            stopAt=self.stop_at, cooldownUntil=self.cooldown,
        ))

    def flag_stop(self):
        if self.stop_at is None:
            marker = self.folder / "STOP"
            self.stop_at = min(self.clock(), marker.stat().st_mtime) if marker.exists() else self.clock()
        self.retire("stopped")
        self.checkpoint("settling")

    def retire(self, reason):
        changed = False
        for j in self.jobs:
            if j["state"] == "queued":
                j["state"] = "withdrawn"
                j["reason"] = reason
                changed = True
            if reason != "drain" and j.get("stage") in REVIEW:
                j.update(stage=reason, reason=reason)
                changed = True
        if changed:
            self.checkpoint()

    def require(self, action):
        if action != "settle":
            if self.stop_at is not None or (self.folder / "STOP").exists():
                self.flag_stop()
                raise GuardStop("Only settlement remains")
            limit = self.end if action == "admit" else self.drain
            if self.clock() >= limit:
                raise Defer("The operation window has ended")
        try:
            if authorize(self.folder, action) != self.binding:
                raise ValueError("Trial binding changed")
        except ValueError as error:
            if action != "settle":
                self.flag_stop()
            raise GuardStop(str(error)) from error

    def wait_transport(self, action):
        while True:
            self.require(action)
            if not self.transport.available():
                raise Defer("Waiting for the original command")
            wait = max(self.cooldown, self.last_command + 1) - self.clock()
            if wait <= 0:
                return
            if wait > 1.1:
                raise Defer("Platform cooldown")
            self.sleep(wait)

    def pace(self, reply):
        self.last_command = self.clock()
        if reply and reply.get("status") == 429:
            self.cooldown = max(self.cooldown, self.clock() + max(60, retry_after(reply)))
            self.checkpoint()

    def request(self, action, path, method="GET"):
        self.wait_transport(action)
        receipt = self.transport.request(uuid4().hex, method, path)
        self.pace(receipt)
        if not receipt or "error" in receipt:
            raise Defer("Browser response is pending")
        if receipt.get("status") == 401 and action != "settle":
            self.flag_stop()
            raise GuardStop("BRAIN login must be restored before new work")
        if receipt.get("status") == 429 and action != "settle":
            raise Defer("Platform cooldown")
        return receipt

    def index_history(self):
        by_formula = defaultdict(list)
        for row in self.history["rows"]:
            code, settings = json.loads(key(row))
            by_formula[code].append(settings)
        return by_formula

    def history_refresh(self, action, settings, after=None):
        market = settings["region"], settings["delay"]
        ident = market_key(market)
        coverage = self.history["scopes"].get(ident)
        if coverage and instant(coverage["through"]) > instant(after or self.trial["claimed"]):
            return
        cutoff = self.history_cutoffs.setdefault(ident, self.now())
        pages = self.history_pages.setdefault(ident, {})
        previous = None
        if coverage:
            previous = dict(coverage, rows=[row for row in self.history["rows"]
                            if (row["settings"]["region"], row["settings"]["delay"]) == market])

        def page(path):
            if path not in pages:
                pages[path] = self.request(action, path)
            return pages[path]

        try:
            scope_record = scan(page, self.account, cutoff, market, previous)
        except ValueError:
            self.history_cutoffs.pop(ident)
            self.history_pages.pop(ident)
            raise
        covered = dict(self.history["scopes"])
        new = {row["id"]: row for row in scope_record.pop("rows")}
        covered[ident] = scope_record
        merged = {row["id"]: row for row in self.history["rows"]}
        record = dict(account=self.account, scopes=covered, rows=list({**merged, **new}.values()))
        write(self.folder / "consultant-history.json", record)
        self.history = record
        self.history_by_formula = self.index_history()
        self.history_cutoffs.pop(ident)
        self.history_pages.pop(ident)

    def verify_account(self, action):
        if self.account_verified:
            return
        reply = self.request(action, "/users/self")
        if reply.get("status") != 200 or not isinstance(reply.get("body"), dict) or not reply["body"].get("id"):
            raise Defer("Cannot confirm account")
        account = reply["body"]["id"]
        if self.account and self.account != account:
            self.flag_stop()
            raise GuardStop("Browser account differs from the saved trial account")
        self.account = account
        self.account_verified = True
        write(self.folder / "account.json", dict(account=account, binding=self.binding, at=reply["at"]))

    @staticmethod
    def option_values(options):
        if options is None:
            return None
        fields = options["body"]["actions"]["POST"]["settings"]["children"]
        return {name: fields[name]["choices"] for name in ("delay", "universe")}

    def initialize(self):
        self.verify_account("study")
        first = c.round_catalog(self.folder, lambda path: self.request("study", path))
        if instant(first["at"]) < instant(self.trial["claimed"]):
            raise ValueError("Theme catalog predates this claim")
        if self.choices is None:
            options = self.request("study", "/simulations", "OPTIONS")
            if options.get("status") != 200:
                raise Defer("Simulation OPTIONS unavailable")
            self.choices = self.option_values(options)
            write(self.folder / "simulation-options.json", options)
        if not self.latest:
            self.latest = first
        self.publish_markets()
        if self.history["account"] not in (None, self.account):
            raise ValueError("Account history belongs to another account")
        self.prepared = True

    def publish_markets(self):
        plan = c.market_plan(self.latest, self.choices, self.now())
        first = read(self.folder / "theme-catalog.json")
        original = {row["id"] for row in c.catalog_body(first)}
        plan["newThemes"] = [row for row in plan["markets"] if row["theme"] not in original]
        plan["markets"] = [row for row in plan["markets"] if row["theme"] in original]
        write(self.folder / "markets.json", plan)

    def refresh_catalog(self, action):
        if self.clock() - instant(self.latest["at"]) > 60:
            receipt = self.request(action, c.theme.CATALOG)
            if receipt.get("status") != 200:
                raise Defer("The latest Theme catalog is unavailable")
            c.catalog_body(receipt)
            self.latest = receipt
            write(self.folder / "theme-catalog-latest.json", receipt)
            self.publish_markets()

    def current_target(self, job, at):
        live = c.market_plan(self.latest, self.choices, at)
        value = c.theme.bind(live["markets"], job["request"], job["themeId"])
        if value != job["themeMarket"]:
            raise ValueError("Theme rules changed")

    def read_proposals(self):
        path = self.folder / "proposals.json"
        if not path.is_file() or self.input_modified == path.stat().st_mtime_ns:
            return
        modified = path.stat().st_mtime_ns
        seen = {j["id"] for j in self.jobs}
        queued = {request_key(j["request"]) for j in self.jobs}
        first = read(self.folder / "theme-catalog.json")
        for source in read(path, []):
            if not isinstance(source, dict) or not isinstance(source.get("id"), str):
                continue
            ident = source["id"]
            if ident in seen:
                continue
            try:
                self.require("study")
                if not ID.fullmatch(ident) or source["role"] not in ("candidate", "control"):
                    raise ValueError("Invalid proposal ID or role")
                if source["role"] == "candidate":
                    baselines = [source[k] for k in ("baselineAlpha", "baselineJob") if k in source]
                    if len(baselines) != 1 or not ID.fullmatch(baselines[0]) or source.get("baselineJob") == ident:
                        raise ValueError("A candidate requires one named baseline")
                request = source["request"]
                settings = request["settings"]
                if (settings["region"], settings["delay"]) == ("USA", 1) and any(
                    settings.get(k, v) != v for k, v in WINDOW.items()
                ):
                    raise ValueError("USA D1 requires the consultant window")
                if request_key(request) in queued or self.historical_request(request):
                    raise ValueError("Duplicate formula and settings")
                item = {k: source[k] for k in ("id", "role", "request", "thesis", "baselineAlpha", "baselineJob")
                        if k in source}
                job = c.register(self.folder, item, first, self.choices, source["themeId"], self.now())
                self.current_target(job, self.now())
            except (KeyError, TypeError, ValueError) as error:
                if self.errors.get(ident) != str(error):
                    self.errors[ident] = str(error)
                    write(self.folder / "registration.json", self.errors)
                continue
            self.jobs.append(job)
            seen.add(ident)
            queued.add(request_key(request))
            if ident in self.errors:
                del self.errors[ident]
                write(self.folder / "registration.json", self.errors)
            self.checkpoint()
        self.input_modified = modified

    def historical_request(self, request):
        formula, settings = json.loads(request_key(request))
        switches = ("maxTrade", "maxPosition")
        for name in switches:
            if name in request["settings"]:
                settings.setdefault(name, "OFF")
        defaults = dict.fromkeys(switches, "OFF")
        for old_settings in self.history_by_formula.get(formula, []):
            old = defaults | old_settings
            if all(n in old and old[n] == v for n, v in settings.items()):
                return True
        return False

    def research_request(self):
        tasks = read(self.folder / "research-requests.json", [])
        for task in tasks:
            name = task["id"]
            if not ID.fullmatch(name):
                continue
            target = self.folder / ("research-" + name + ".json")
            if target.exists():
                continue
            if "market" in task:
                market = task["market"]
                valid = c.market_plan(self.latest, self.choices, self.now())["markets"]
                if not any(all(row[k] == market[k] for k in ("region", "delay", "theme")) for row in valid):
                    write(target, dict(status="no_current_market", market=market, at=self.now()))
                else:
                    self.history_refresh("study", market)
                    covered = self.history["scopes"][market_key((market["region"], market["delay"]))]
                    write(target, dict(status="complete", history="consultant-history.json", coverage=covered))
                return
            path = task["path"]
            parsed = urlsplit(path)
            if not parsed.netloc and not parsed.scheme and INPUT_ROUTES.fullmatch(parsed.path):
                write(target, self.request("study", path))
                return

    def field(self, path):
        if path not in self.fields:
            reply = self.request("study", path)
            if reply.get("status") in (200, 404):
                self.fields[path] = reply
            return reply
        return self.fields[path]

    def recover_dispatches(self):
        for job in self.live():
            if job["state"] in c.UNCERTAIN:
                reply = self.transport.receipt(job["dispatchCommand"])
                if reply is not None and reply != job.get("dispatch"):
                    self.accept(job, reply)

    def accept(self, job, reply):
        status = (reply or {}).get("status")
        try:
            location = urlsplit(((reply or {}).get("headers") or {}).get("location") or "")
            valid = (status == 201 and (not location.netloc or location.netloc == "api.worldquantbrain.com")
                     and re.fullmatch(r"/simulations/[A-Za-z0-9_-]+", location.path)
                     and reply.get("path") == "/simulations"
                     and instant(reply["at"]) >= instant(job["requestStartedAt"]))
        except (KeyError, TypeError, ValueError):
            valid = False
        if valid:
            job.update(state="running", dispatch=reply, simulation=location.path)
        elif status in (400, 401, 403, 422, 429) and reply.get("path") == "/simulations":
            job.update(state="rejected", dispatch=reply)
            if status == 429:
                self.cooldown = max(self.cooldown, instant(reply["at"]) + max(60, retry_after(reply)))
            if status in (401, 403):
                self.flag_stop()
        else:
            job.update(state="uncertain", dispatch=reply)
        self.checkpoint()

    def dispatch(self, job):
        try:
            self.history_refresh("study", job["request"]["settings"])
            self.check_baseline(job)
        except ValueError as error:
            job.update(state="rejected", reason=str(error))
            self.checkpoint()
            return
        self.refresh_catalog("study")
        self.wait_transport("dispatch")
        if self.historical_request(job["request"]):
            job.update(state="rejected", reason="Historical formula/settings duplicate")
            self.checkpoint()
            return
        job.update(state="sending", dispatchCommand=uuid4().hex, requestStartedAt=self.now())
        self.checkpoint()
        try:
            self.current_target(job, self.now())
            c.before_dispatch(self.folder, job, self.jobs, self.choices)
            self.require("dispatch")
        except (ValueError, GuardStop, Defer) as error:
            job.update(state="withdrawn", reason=str(error))
            self.checkpoint()
            raise Defer(str(error)) from error
        try:
            reply = self.transport.request(job["dispatchCommand"], "POST", "/simulations", job["request"])
        except (RuntimeError, OSError):
            reply = self.transport.receipt(job["dispatchCommand"])
        self.accept(job, reply)
        self.pace(reply)

    def check_baseline(self, job):
        if job["role"] == "control":
            return
        if "baselineAlpha" in job:
            source = self.baseline(job)["settings"]
        else:
            control = next((j for j in self.jobs if j["id"] == job["baselineJob"]), None)
            if control is None or control["role"] != "control" or control["state"] in ("rejected", "withdrawn", "error"):
                raise ValueError("Register an available control before dispatch")
            source = control["request"]["settings"]
        requested = job["request"]["settings"]
        if any(source.get(k) != requested[k] for k in ("region", "delay", "universe")):
            raise ValueError("Baseline scope differs")
        baseline_basis = factor.sharpe_basis(dict(settings=source))
        requested_basis = factor.sharpe_basis(dict(settings=requested))
        for field in ("startDate", "endDate", "testPeriod"):
            if source.get(field) is not None and requested.get(field) is not None:
                if baseline_basis[field] != requested_basis[field]:
                    raise ValueError("Baseline backtest window differs: " + field)

    def settle(self, job):
        running = job["state"] == "running"
        path = job["simulation"] if running else "/alphas/" + job["alpha"]
        self.wait_transport("settle")
        c.before_settle(self.folder, job, path)
        reply = self.transport.request(uuid4().hex, "GET", path)
        self.pace(reply)
        if not reply or reply.get("path") != path:
            job["pollDue"] = self.clock() + 15
            self.checkpoint()
            return
        body = reply.get("body")
        valid = reply.get("status") == 200 and isinstance(body, dict)
        if running:
            job["lastProgress"] = reply
            if valid and body.get("status") in TERMINAL_ERRORS:
                job.update(state="error", progress=reply, completedAt=reply["at"])
            elif (valid and body.get("status") in ("COMPLETE", "WARNING")
                  and isinstance(body.get("alpha"), str) and ID.fullmatch(body["alpha"])
                  and path == "/simulations/" + body.get("id", "")):
                job.update(alpha=body["alpha"], progress=reply, state="awaiting_detail",
                           pollDue=self.clock() + retry_after(reply))
            elif valid and body.get("status") in ("COMPLETE", "WARNING"):
                job.update(state="uncertain", reason="Terminal response cannot identify the Alpha")
        elif valid and body.get("id") == job["alpha"] and body.get("is"):
            job.update(detail=body, detailReceipt=reply, completedAt=reply["at"], state="complete")
            if self.stop_at is None and self.clock() < self.end:
                try:
                    verify_result(job, self.account, self.trial, self.now())
                    if job["role"] == "candidate":
                        c.check_target(job, read(self.folder / "theme-catalog.json"), self.now())
                        job.update(stage="prepare", reviewDue=0)
                    else:
                        job["stage"] = "control"
                except (ValueError, KeyError, TypeError) as error:
                    job.update(stage="rejected", reason=str(error))
            else:
                job["stage"] = "settled_after_stop"
        else:
            job["pollDue"] = self.clock() + max(15, retry_after(reply))
        self.checkpoint()

    def poll_due(self, job):
        if job.get("pollDue", 0) > self.clock():
            return False
        if job["state"] == "awaiting_detail":
            return True
        if job["state"] != "running":
            return False
        item = {}
        for k in ("dispatch", "lastProgress"):
            if k not in job:
                continue
            receipt = job[k]
            item[k] = dict(receipt, headers={"retry-after": retry_after(receipt)})
        return factor.simulation_poll_wait(item, now=self.clock()) <= 0

    def roster(self):
        if self.submitted is None or self.clock() - instant(self.submitted["at"]) > 30:
            reply = bank.read_submitted(lambda path: self.request("admit", path))
            if {r["author"] for r in reply["body"]["results"]} != {self.account}:
                raise ValueError("Submitted account does not match")
            self.submitted = reply
            write(self.folder / "submitted-roster.json", reply)
        return self.submitted["body"]["results"]

    def curve(self, alpha):
        if alpha not in self.curves:
            candidates = [self.folder / "daily-pnl" / (alpha + ".json"),
                          bank.BANK / "daily-pnl" / (alpha + ".json")]
            for path in candidates:
                curve = usable_curve(read(path), alpha)
                if curve:
                    self.curves[alpha] = curve
                    break
        if alpha not in self.curves:
            raise LookupError(alpha)
        return self.curves[alpha]

    def warm_curve(self, alpha):
        try:
            self.curve(alpha)
            return True
        except LookupError:
            pass
        if not ID.fullmatch(alpha):
            raise ValueError("Invalid Alpha ID")
        if self.curve_due.get(alpha, 0) > self.clock():
            raise Defer("Waiting for daily PnL")
        reply = self.request("admit", f"/alphas/{alpha}/recordsets/daily-pnl")
        curve = usable_curve(reply, alpha)
        if not curve:
            self.curve_due[alpha] = self.clock() + max(30, retry_after(reply))
            raise Defer("Daily PnL is pending")
        path = self.folder / "daily-pnl" / (alpha + ".json")
        path.parent.mkdir(exist_ok=True)
        write(path, reply)
        self.curves[alpha] = curve
        return False

    def baseline(self, job):
        if "baselineJob" in job:
            source = next((j for j in self.jobs if j["id"] == job["baselineJob"]), None)
            if source is None or source["state"] in c.LIVE | {"queued"}:
                raise Defer("Waiting for the recorded control")
            if source["role"] != "control" or source.get("stage") != "control":
                raise ValueError("Control was unsuccessful")
            return source["detail"]
        source = next((r for r in self.history["rows"] if r["id"] == job["baselineAlpha"]), None)
        if source is None:
            raise ValueError("Recorded baseline is outside the account history")
        if instant(source["dateCreated"]) >= instant(job["registeredAt"]):
            raise ValueError("Historical baseline did not exist at registration")
        return source

    def review(self, job):
        self.require("admit")
        self.verify_account("admit")
        self.refresh_catalog("admit")
        self.current_target(job, self.now())
        c.check_target(job, read(self.folder / "theme-catalog.json"), self.now())
        stage = job["stage"]
        alpha = job["alpha"]
        if stage in ("check", "prod"):
            route = "check" if stage == "check" else ev.PROD
            if stage == "check":
                last_check = max((instant(r["at"]) for j in self.jobs for r in j.get("checks", [])
                                  if r.get("path", "").endswith("/check")), default=0)
                if last_check + 60 > self.clock():
                    job["reviewDue"] = last_check + 60
                    return
            reply = self.request("admit", ev.path(alpha, route))
            job.setdefault("checks", []).append(reply)
            changed = check_stage(job)
            delay = (120 if stage == "check" else 60) if changed == stage else 0
            job.update(stage=changed, reviewDue=self.clock() + max(delay, retry_after(reply)))
            return

        baseline = self.baseline(job)
        if not factor.comparable_sharpe(job["detail"], baseline):
            raise ValueError("Baseline market or IS basis differs")
        submitted = self.roster()
        with bank.reserve_transaction():
            data = self.reserve.snapshot()
        self.reserve.validate_submitted(data, submitted, self.account)
        active = self.reserve.peers(data, submitted, job["detail"]["settings"])
        for ident in [alpha, baseline["id"], *(d["id"] for d in submitted), *(r["alpha"] for r in active)]:
            if not self.warm_curve(ident):
                return
        if stage == "prepare":
            job.update(stage="check", reviewDue=0)
            return
        self.history_refresh("admit", job["detail"]["settings"], after=job["completedAt"])
        self.refresh_catalog("admit")
        self.reserve.admit(job, self.trial, self.history, submitted, baseline, self.curve,
                           self.previous(), self.now, self.current_target)

    def work(self):
        self.recover_dispatches()
        guard_due = self.clock() >= self.guard_check_at or (self.folder / "STOP").exists()
        if self.stop_at is None and self.clock() < self.end and guard_due:
            try:
                self.require("admit")
                self.guard_check_at = self.clock() + 3
            except GuardStop:
                pass
        if self.clock() >= self.drain:
            self.retire("drain")
        if self.clock() >= self.end:
            self.retire("expired")

        if self.stop_at is not None and self.clock() >= self.stop_at + 100:
            return False
        due = next((j for j in self.live() if self.poll_due(j)), None)
        if due:
            self.settle(due)
            return True
        live = self.live()
        can_settle = any(j["state"] not in c.UNCERTAIN or
                         self.clock() < instant(j["requestStartedAt"]) + 120 for j in live)
        if self.clock() >= self.drain and not can_settle and not self.pending():
            return False
        if self.stop_at is not None or self.clock() >= self.end:
            return can_settle

        if self.clock() < self.drain:
            if not self.prepared:
                self.initialize()
            self.refresh_catalog("study")
            self.read_proposals()
            allocation = read(self.folder / "slot-allocation.json")["slots"]
            if len(self.live()) < min(2, allocation) and any(j["state"] == "queued" for j in self.jobs):
                jobs, hold = c.ready(self.folder, self.jobs, [], self.field, self.now())
                for job in self.jobs:
                    reason = hold.get(job["id"], "")
                    if reason.startswith(("unknown_field:", "outside_coverage:", "refresh_theme")):
                        job.update(state="rejected", reason=reason)
                        self.checkpoint()
                if jobs:
                    self.dispatch(jobs[0])
                    return True
            if not self.pending():
                self.research_request()
        job = next((j for j in self.jobs if j.get("stage") in REVIEW and j["reviewDue"] <= self.clock()), None)
        if job:
            try:
                self.review(job)
            except (Defer, LookupError):
                job["reviewDue"] = self.clock() + 5
            except ValueError as error:
                job.update(stage="rejected", reason=str(error))
            self.checkpoint()
        return True

    def run(self):
        if not (self.folder / "attribution.json").exists():
            write(self.folder / "attribution.json", {})
        self.checkpoint()
        while True:
            try:
                if not self.work():
                    break
            except Defer:
                pass
            except GuardStop:
                if self.stop_at is not None and not self.live():
                    break
                # The settlement gate can also be revoked. Keep those requests outstanding.
                if self.stop_at is None or self.clock() >= self.stop_at + 100:
                    raise
            self.sleep(.5)
        self.checkpoint("settling" if self.live() else "closed")


def main(folder):
    folder = folder.resolve()
    binding = authorize(folder, "settle")
    trial = wq_runtime.load()["C"]["active"]
    if trial["kind"] != "trial" or trial["slots"] != 2:
        raise ValueError("A claimed C trial with two slots is required")
    with single_worker(folder):
        transport = FileRunner(folder)
        reserve = Reserve(ROOT, folder)
        session = Session(folder, trial, binding, transport, reserve)
        session.recover_dispatches()
        reserve.recover(session.jobs)
        session.checkpoint()
        old_worker = read(folder / "worker.json")
        old_close = read(folder / "browser-cleanup.json", {})
        if old_worker and not (old_close.get("closed") and old_close.get("remaining") == 0
                               and instant(old_close["at"]) >= instant(old_worker["at"])):
            raise RuntimeError("Confirm the previous worker's browser closure before reconnecting")
        try:
            if session.live() or session.pending() or session.clock() < session.drain:
                action = "settle" if session.live() else "admit" if session.pending() else "study"
                session.require(action)
                transport.start(binding, lambda: (folder / "STOP").exists() and not session.live())
            session.run()
        except (GuardStop, Defer):
            if session.live():
                raise
        finally:
            try:
                session.require("admit")
            except (GuardStop, Defer):
                pass
            if session.clock() >= session.end:
                session.retire("expired")
            deadline = session.stop_at + 180 if session.stop_at is not None else None
            try:
                transport.close(deadline)
            finally:
                session.recover_dispatches()
                session.checkpoint("needs_reconciliation" if session.live() else "closed")
        if session.live():
            raise RuntimeError("Pending simulations or uncertain acceptance remain in checkpoint.json")
        result = products(ROOT, dict(trial, closed=session.now()), session.jobs, session.previous())
        write(folder / "products-preview.json", result)
        print(f"{len(result)} products passed common reconciliation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    main(parser.parse_args().folder)
