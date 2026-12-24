"""Keep C's platform checks and curve reads independent until the admission transaction."""

import brain_parallel_reserve as bank
import theme_c as c
from theme_c_review_reads import Read, ReferenceArchive, ReviewReads, platform_next, verified_curve, verify_original
from theme_c_transport import factor, instant, read, retry_after, write


class QueuedReview:
    def __init__(self, session, defer):
        self.session = session
        self.defer = defer
        self.folder = session.folder
        self.path = self.folder / "review-reads.json"
        self.events = read(self.path, [])
        if any(event["binding"] != session.binding for event in self.events):
            raise ValueError("Review reads belong to another C round")
        self.reads = ReviewReads(self.events)
        self.snapshot = None
        self.snapshot_until = 0
        self.reference_ids = set()
        self.curves = {}
        self.waiting = read(self.folder / "review-blockers.json", {})
        config = read(self.folder / "reference-cache.json", {})
        manifest = read(session.reserve.root / config["manifest"]) if config.get("manifest") else {}
        self.archive = ReferenceArchive(session.reserve.root, (manifest or {}).get("entries", {}))

    def curve(self, alpha):
        if alpha not in self.curves:
            job = next((job for job in self.session.jobs if job.get("alpha") == alpha), None)
            paths = [self.folder / "daily-pnl" / f"{alpha}.json"]
            if job is None:
                paths.append(bank.BANK / "daily-pnl" / f"{alpha}.json")
            for path in paths:
                try:
                    curve, metadata = verify_original(path, alpha)
                except (OSError, ValueError):
                    continue
                if job is None or instant(metadata["receiptAt"]) >= instant(job["completedAt"]):
                    self.curves[alpha] = curve
                    break
            if alpha not in self.curves and job is None and alpha in self.reference_ids:
                curve = self.archive.load(alpha)
                if curve:
                    self.curves[alpha] = curve
        if alpha not in self.curves:
            raise LookupError(alpha)
        return self.curves[alpha]

    def missing(self, ids):
        missing = set()
        for alpha in ids:
            try:
                self.curve(alpha)
            except LookupError:
                missing.add(alpha)
        return missing

    def remember_waiting(self, waiting):
        if waiting != self.waiting:
            write(self.folder / "review-blockers.json", waiting)
            self.waiting = waiting

    def references(self, jobs, submitted):
        s = self.session
        if self.snapshot is None or s.clock() >= self.snapshot_until:
            with bank.reserve_transaction():
                self.snapshot = s.reserve.snapshot()
            self.snapshot_until = s.clock() + 30
        try:
            s.reserve.validate_submitted(self.snapshot, submitted, s.account)
        except LookupError as error:
            s.submitted = None
            self.snapshot_until = 0
            raise self.defer(str(error)) from error
        submitted_ids = {row["id"] for row in submitted}
        required = {}
        for job in jobs:
            settings = (job.get("detail") or job["request"])["settings"]
            peers = s.reserve.peers(self.snapshot, submitted, settings)
            required[job["id"]] = submitted_ids | {row["alpha"] for row in peers}
        self.reference_ids = set().union(*required.values())
        return required

    def read_one(self, task, action):
        s = self.session
        reply = s.request(action, task.path, return_throttle=True)
        at = s.clock()
        valid = reply.get("path") == task.path and reply.get("at")
        receipt = {k: reply[k] for k in ("at", "path", "status", "headers") if k in reply} if valid else {}
        self.reads.record(task, receipt, at)
        self.events.append(dict(binding=s.binding, kind=task.kind, alpha=task.alpha, observed=at,
                                receipt=receipt))
        write(self.path, self.events)
        return reply if valid else None

    def target(self, job):
        s = self.session
        s.refresh_catalog("admit")
        s.current_target(job, s.now())
        c.check_target(job, read(self.folder / "theme-catalog.json"), s.now())

    def platform(self, task, job):
        s = self.session
        try:
            self.target(job)
            reply = self.read_one(task, "admit")
            if reply is None or reply.get("status") in (429, 503):
                return
            job.setdefault("firstAdvisorAt", reply["at"])
            job.setdefault("checks", []).append(reply)
            changed = platform_next(job, s.trial["claimed"], s.clock())
            job["stage"] = changed
            job["advisorDue"] = s.clock() + retry_after(reply)
            if changed == "admit":
                job.setdefault("platformReadyAt", s.now())
        except ValueError as error:
            job.update(stage="rejected", reason=str(error))
        finally:
            s.checkpoint()

    def fetch_curve(self, task, action):
        reply = self.read_one(task, action)
        curve = verified_curve(reply, task.alpha)
        if not curve:
            return
        current = next((j for j in self.session.jobs if j.get("alpha") == task.alpha), None)
        if current and instant(reply["at"]) < instant(current["completedAt"]):
            return
        path = self.folder / "daily-pnl" / f"{task.alpha}.json"
        path.parent.mkdir(exist_ok=True)
        write(path, reply)
        self.curves[task.alpha] = curve

    def commit(self, job, baseline):
        s = self.session
        now = s.clock()
        if job.get("reviewDue", 0) > now or job.get("advisorDue", 0) > now:
            return False
        job.setdefault("allCurvesReadAt", s.now())
        try:
            s.history_refresh("admit", job["detail"]["settings"], after=job["completedAt"])
            self.target(job)
            submitted = s.roster()
            s.reserve.admit(job, s.trial, s.history, submitted, baseline, self.curve,
                            s.previous(), s.now, s.current_target)
        except LookupError:
            self.snapshot_until = 0
            s.submitted = None
            job["reviewDue"] = s.clock() + 2
        except ValueError as error:
            job.update(stage="rejected", reason=str(error))
        finally:
            s.checkpoint()
        return True

    def work(self):
        s = self.session
        pending = s.pending()
        relevant = pending + [j for j in s.live() if j["role"] == "candidate"]
        if not relevant or (not pending and s.clock() >= s.drain):
            self.remember_waiting({})
            return False
        action = "admit" if pending else "study"
        s.verify_account(action)
        stage_to_route = {"prepare": "check", "check": "check", "prod": "prod"}
        by_alpha = {j["alpha"]: j for j in pending}
        checks = {Read(stage_to_route[j["stage"]], j["alpha"]):
                  max(instant(j["completedAt"]), j.get("advisorDue", 0))
                  for j in pending if j["stage"] in stage_to_route}
        for job in pending:
            if job["stage"] == "prod":
                checks[Read("check", job["alpha"], 1)] = max(instant(job["completedAt"]),
                                                            job.get("advisorDue", 0))
        task = self.reads.pick(checks, s.clock())
        if task:
            self.platform(task, by_alpha[task.alpha])
            return True

        submitted = s.roster(action)
        by_job = self.references(relevant, submitted)
        offers = {Read("curve", a, 2): instant(s.trial["claimed"]) for a in self.missing(self.reference_ids)}
        waiting = {}
        for job in pending:
            alpha = job["alpha"]
            try:
                baseline = s.baseline(job)
                if not factor.comparable_sharpe(job["detail"], baseline):
                    raise ValueError("Baseline market or IS basis differs")
            except self.defer:
                waiting[alpha] = dict(stage=job["stage"], baseline="pending")
                continue
            except ValueError as error:
                job.update(stage="rejected", reason=str(error))
                s.checkpoint()
                continue
            own = self.missing((alpha, baseline["id"]))
            for a in own:
                offers.pop(Read("curve", a, 2), None)
                offers[Read("curve", a, 1)] = instant(job["completedAt"])
            missing = own | self.missing(by_job[job["id"]])
            waiting[alpha] = dict(stage=job["stage"], missing=sorted(missing))
            if job["stage"] == "admit" and not missing and self.commit(job, baseline):
                self.remember_waiting(waiting)
                return True
        self.remember_waiting(waiting)
        task = self.reads.pick(offers, s.clock())
        if task:
            self.fetch_curve(task, action)
            return True
        return False
