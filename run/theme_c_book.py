"""C reserve admission and paired daily PnL evidence."""

from copy import deepcopy
from datetime import date, timedelta
from math import fsum
from statistics import StatisticsError, correlation

import theme_c
from brain_consultant import decision
import brain_consultant_evidence as ev
import brain_parallel_reserve as bank
from brain_reserve_categories import CURRENT_IDEA_FILE, category, scope
from brain_theme_research import pnl
from receipts import check_pairs, check_platform, key
from theme_c_transport import factor, instant, read, write


def request_key(request):
    return key(dict(regular=dict(code=request["regular"]), settings=request["settings"]))


def agrees(request, detail):
    return (detail.get("type") == request["type"] == "REGULAR"
            and (detail.get("regular") or {}).get("code") == request["regular"]
            and all(detail["settings"].get(k) == v for k, v in request["settings"].items()))


def verify_result(job, account, trial, at):
    detail, progress = job["detail"], job["progress"]
    body = progress["body"]
    settings = detail["settings"]
    times = [instant(s) for s in (trial["claimed"], job["registeredAt"], job["requestStartedAt"],
                                  job["dispatch"]["at"], progress["at"], job["completedAt"], at)]
    created = instant(detail["dateCreated"])
    if not (times == sorted(times) and times[2] < instant(trial["drain"])
            and times[2] - 1 <= created <= times[-2] and created >= instant(trial["start"])
            and detail["author"] == account and detail["id"] == job["alpha"] == body["alpha"]
            and not detail.get("dateSubmitted")
            and progress["path"] == job["simulation"] == "/simulations/" + body.get("id", "")
            and body.get("type") == "REGULAR" and body.get("regular") == job["request"]["regular"]
            and isinstance(body.get("settings"), dict)
            and all(settings.get(k) == v for k, v in body["settings"].items())
            and agrees(job["request"], detail)
            and settings["instrumentType"] == "EQUITY" and settings["simulationMode"] == "FULL"):
        raise ValueError("Simulation and Alpha detail do not match")
    if (settings["region"], settings["delay"]) == ("USA", 1) and not scope(settings):
        raise ValueError("USA D1 requires the consultant window")
    if job["role"] == "candidate":
        if body["status"] != "COMPLETE" or decision(detail["is"]["checks"], simulation=True) != "passed":
            raise ValueError("Simulation quality")


def check_stage(job):
    alpha = job["alpha"]
    facts = {}
    for reply in job.get("checks", []):
        ev.merge(alpha, facts, reply)
    if "failed" in facts:
        raise ValueError("Platform check failed")
    full = facts.get("check", {})
    rows = ev.rows_of(alpha, full)
    if (decision(rows, simulation=True) != "passed"
            or not any(c["name"] == "DATA_DIVERSITY" and c["result"] == "PASS" for c in rows)):
        return "check"
    prod = ev.correlation_state(alpha, facts, ev.PROD, None)
    if prod == "rejected":
        raise ValueError("Production correlation failed")
    if prod != "passed":
        return "prod" if prod == ev.PROD else "check"
    direct = {ev.PROD: facts[ev.PROD]} if ev.PROD in facts else {}
    job.update(fullCheck=full, advisorEvidence=dict(alpha=alpha, fullCheck=full, direct=direct))
    return "admit"


def usable_curve(reply, alpha):
    curve = pnl(reply or {}, alpha)
    if any(date.fromisoformat(day).isoformat() != day for day in curve):
        raise ValueError("Invalid daily PnL date")
    return curve


def pair(one, other, group, curve):
    x, y = curve(one["id"]), curve(other["id"])
    days = sorted(x.keys() & y.keys())
    if group == "submitted":
        end = date.fromisoformat(one["settings"]["endDate"])
        try:
            start = end.replace(year=end.year - 4)
        except ValueError:
            start = date(end.year - 4, 2, 28)
        days = [d for d in days if str(start + timedelta(days=1)) <= d <= str(end)]
    r = None
    if len(days) >= 500:
        try:
            r = correlation([x[d] for d in days], [y[d] for d in days])
        except StatisticsError:
            pass
    a, b = one["is"].get("sharpe"), other["is"].get("sharpe")
    same = factor.comparable_sharpe(one, other)
    forward = factor.correlation_allowed(r, a, b, same)
    reverse = group == "reserve" and factor.correlation_allowed(r, b, a, same)
    return dict(against=other["id"], group=group, days=len(days), r=r, comparable=same,
                candidateSharpe=a, counterpartSharpe=b, forward=forward,
                allowed=forward or reverse, start=days[0] if days else None, end=days[-1] if days else None)


def attribution(folder, job, baseline, curve):
    d = job["detail"]
    if baseline["id"] == d["id"] or not factor.comparable_sharpe(d, baseline):
        raise ValueError("Baseline must be a distinct Alpha on the same market and IS basis")
    x, y = curve(d["id"]), curve(baseline["id"])
    day_range = (d["is"]["startDate"], d["settings"]["endDate"])
    days = sorted(day for day in x.keys() & y.keys() if day_range[0] <= day <= day_range[1])
    if len(days) < 500:
        raise ValueError("Attribution needs 500 paired trading days")
    left, right = fsum(x[d] for d in days), fsum(y[d] for d in days)
    delta = fsum(x[d] - y[d] for d in days)
    name = "paired-" + job["alpha"] + ".json"
    write(folder / name, dict(alpha=job["alpha"], baseline=baseline["id"], start=days[0], end=days[-1],
                              days=len(days), candidatePnL=left, baselinePnL=right, difference=delta,
                              candidateRequest=job["request"], baselineSettings=baseline["settings"],
                              baselineFormula=(baseline.get("regular") or {}).get("code"),
                              daily=[[d, x[d], y[d]] for d in days]))
    return dict(period=f"{days[0]} 至 {days[-1]}，{len(days)} 个共同交易日",
                summary=f"按同期平台日盈亏，候选合计 {left:.2f}，参照 {baseline['id']} 合计 {right:.2f}，差额 {delta:+.2f}。",
                evidence=name)


class Reserve:
    def __init__(self, root, folder):
        self.root = root
        self.folder = folder
        self.master = bank.BANK / "representatives.json"
        self.current = bank.BANK / "分类" / CURRENT_IDEA_FILE
        self.regional = root / "output/research-runtime-v2/regional.json"
        self.paths = dict(master=self.master, current=self.current, regional=self.regional)

    def snapshot(self):
        data = {name: read(path, [] if name == "regional" else None) for name, path in self.paths.items()}
        if data["current"] != [row for row in data["master"] if category(row) == CURRENT_IDEA_FILE]:
            raise ValueError("Consultant reserve and category are out of sync")
        data["submitted"] = read(bank.BANK / "submitted-current.json")["body"]["results"]
        return data

    @staticmethod
    def peers(data, submitted, settings):
        ids = {d["id"] for d in submitted}
        same_market = lambda row: all(row["detail"]["settings"][f] == settings[f] for f in ("region", "delay"))
        return [r for r in data["current"] + [r for r in data["regional"] if same_market(r)] if r["alpha"] not in ids]

    @staticmethod
    def validate_submitted(data, submitted, account):
        if {d["author"] for d in submitted} != {account}:
            raise ValueError("Submitted account changed")
        if not {d["id"] for d in data["submitted"]} <= {d["id"] for d in submitted}:
            raise LookupError("Submitted roster changed during review")

    def finish_local(self, job, transaction):
        report = transaction["report"]
        write(self.folder / ("admission-" + job["alpha"] + ".json"), report)
        notes = read(self.folder / "attribution.json", {})
        notes[job["alpha"]] = transaction["note"]
        write(self.folder / "attribution.json", notes)
        job.update(stage="admitted", admission=dict(status="admitted", at=report["asOf"]))
        write(self.folder / ("admission-intent-" + job["alpha"] + ".json"), dict(transaction, closed=True))

    def recover(self, jobs):
        paths = list(self.folder.glob("admission-intent-*.json"))
        if not paths:
            return
        by_alpha = {job.get("alpha"): job for job in jobs if job["role"] == "candidate"}
        with bank.reserve_transaction():
            for path in paths:
                txn = read(path)
                if txn.get("rolledBack"):
                    continue
                job = by_alpha[txn["report"]["alpha"]]
                if txn["report"]["binding"] != job["binding"]:
                    raise ValueError("Admission intent binding mismatch")
                if txn.get("closed"):
                    job.update(stage="admitted", admission=dict(status="admitted", at=txn["report"]["asOf"]))
                    continue
                lists = {name: read(self.paths[name], []) for name in txn["changes"]}
                comparisons = []
                for name, changes in txn["changes"].items():
                    present = {row["alpha"]: row for row in lists[name]}
                    for alpha, change in changes.items():
                        if present.get(alpha) not in (change["before"], change["after"]):
                            raise ValueError("Reserve row changed during recovery: " + alpha)
                        comparisons.append(present.get(alpha) == change["after"])
                if all(comparisons):
                    self.finish_local(job, txn)
                else:
                    for name, changes in txn["changes"].items():
                        original = [changes[row["alpha"]]["before"] if row["alpha"] in changes else row
                                    for row in lists[name]]
                        write(self.paths[name], [row for row in original if row is not None])
                    write(path, dict(txn, rolledBack=True))

    def admit(self, job, trial, history, submitted, baseline, curve, previous, now, live_target):
        alpha, detail = job["alpha"], job["detail"]
        note = attribution(self.folder, job, baseline, curve)
        with bank.reserve_transaction():
            data = self.snapshot()
            self.validate_submitted(data, submitted, detail["author"])
            token = key(detail)
            known = [d for d in history["rows"] if d["id"] != alpha]
            known += [*submitted, *(r["detail"] for r in data["master"] + data["regional"])]
            if (any(d["id"] == alpha or (d.get("regular") and key(d) == token) for d in known)
                    or any(p["alpha"] == alpha or p["key"] == token for p in previous)):
                raise ValueError("Historical Alpha or formula/settings duplicate")
            active = self.peers(data, submitted, detail["settings"])
            pairs = [pair(detail, d, "submitted", curve) for d in submitted]
            pairs += [pair(detail, r["detail"], "reserve", curve) for r in active]
            at = now()
            report_name = self.folder / ("admission-" + alpha + ".json")
            report_path = report_name.relative_to(self.root).as_posix()
            report = dict(alpha=alpha, asOf=at, status="admitted", action="new",
                          binding=job["binding"], pairs=pairs)
            admission = dict(active=True, asOf=at, submittedIds=sorted(d["id"] for d in submitted),
                             report=report_path, sources=[report_path], researchRoute="currentIdea",
                             platformCheckRequired=True, referenceScope="submitted_current_idea_regional",
                             highCorrelationExceptions=[p for p in pairs if p["r"] is not None and p["r"] >= .70])
            nearest = max((p for p in pairs if p["group"] == "submitted" and p["r"] is not None),
                          key=lambda p: p["r"], default=None)
            if not nearest:
                raise ValueError("Submitted daily PnL overlap is insufficient")
            row = {k: job[k] for k in ("alpha", "binding", "detail", "request", "id", "state",
                                       "advisorEvidence", "fullCheck", "themeId")}
            row.update(reserveByAlpha=True, family="theme-" + alpha, formula=job["request"]["regular"],
                       reserveOrder=1 + max((r.get("reserveOrder") or 0 for r in data["master"]), default=0),
                       reservePredecessors=sorted(p["against"] for p in pairs if p["group"] == "reserve"
                                                  and p["r"] is not None and p["r"] >= .70 and p["forward"]),
                       metrics=detail["is"], reserveAdmission=admission,
                       researchEvidence=dict(submissionVerified=True, attribution=note, localSelfMax=nearest["r"],
                                             submittedCompared=len(submitted),
                                             localSelfCheck=dict(result="PASS", alpha=alpha,
                                                                 submittedIds=admission["submittedIds"],
                                                                 nearest=nearest["against"],
                                                                 minimumDays=min(p["days"] for p in pairs
                                                                                 if p["group"] == "submitted"))))
            check_platform(alpha, row, dict(trial, closed=at))
            try:
                check_pairs(alpha, pairs, admission, {d["id"]: d for d in submitted},
                            {r["alpha"]: r for r in [*active, row]})
            except ValueError:
                write(report_name, dict(report, status="conflict"))
                raise
            local = scope(detail["settings"])
            table_names = ("master", "current") if local else ("regional",)
            predecessors = {p["against"] for p in pairs if p["group"] == "reserve" and not p["forward"]}
            admission["precedes"] = sorted(predecessors)
            changed, updated = {}, {}
            for name in table_names:
                changed[name] = {alpha: dict(before=None, after=row)}
                updated[name] = deepcopy(data[name])
                for old, new in zip(data[name], updated[name]):
                    if local and new["alpha"] in predecessors:
                        new["reservePredecessors"] = sorted(set(new.get("reservePredecessors", [])) | {alpha})
                        changed[name][new["alpha"]] = dict(before=old, after=new)
                updated[name].append(row)
            txn = dict(report=report, note=note, changes=changed)
            intent = self.folder / ("admission-intent-" + alpha + ".json")
            live_target(job, at)
            write(intent, txn)
            theme_c.before_admit(self.folder, job, at)
            try:
                for name, rows in updated.items():
                    write(self.paths[name], rows)
                if any(read(self.paths[name]) != rows for name, rows in updated.items()):
                    raise RuntimeError("Reserve readback mismatch")
            except Exception:
                for name in table_names:
                    write(self.paths[name], data[name])
                raise
            self.finish_local(job, txn)
