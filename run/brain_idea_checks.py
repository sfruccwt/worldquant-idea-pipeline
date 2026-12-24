"""Consultant checks during an independent Idea trial."""
from importlib.util import module_from_spec, spec_from_file_location

import brain_check_queue as queue
import brain_consultant as rules
from brain_data import ROOT
from brain_prod_check import BUDGET, GAP

_spec = spec_from_file_location("consultant_receipts", ROOT / "run/brain_consultant_evidence.py")
evidence = module_from_spec(_spec)
_spec.loader.exec_module(evidence)
PC = evidence.PROD


def assess(alpha, receipts):
    """Only a complete report plus a qualified production result can clear this stage."""
    facts = {}
    for receipt in receipts:
        evidence.merge(alpha, facts, receipt)
    report = facts.get("check")
    pending = dict(state="pending", alpha=alpha, next=evidence.path(alpha, "check"))
    if "failed" in facts:
        return dict(state="rejected", alpha=alpha, fullCheck=facts["failed"])
    if not report:
        return pending
    rows = evidence.rows_of(alpha, report)
    results = {r["name"]: r.get("result") for r in rows}
    if (len(rows) != len(results) or results.get("DATA_DIVERSITY") != "PASS"
            or rules.decision(rows, simulation=True) != "passed"):
        return pending
    verdict = evidence.correlation_state(alpha, facts, PC, None)
    if verdict == "rejected":
        measured = facts.get(PC)
        # A high measurement cannot grant an exception. Only the platform's report can.
        if (measured and results.get(PC) == "PENDING"
                and queue.seconds(measured["at"]) > queue.seconds(report["at"])):
            return pending
        return dict(state="correlation_review", alpha=alpha, fullCheck=report, direct=measured)
    if verdict != "passed":
        if verdict == PC:
            pending["next"] = evidence.path(alpha, PC)
        return pending
    direct = {} if results.get(PC) == "PASS" else {PC: facts[PC]}
    return dict(state="passed", source="local_self", alpha=alpha, fullCheck=report, direct=direct)


def verified(alpha, proof):
    return (proof.get("state") == "passed" and proof.get("alpha") == alpha
            and proof == assess(alpha, [proof["fullCheck"], *proof["direct"].values()]))


def record(alpha, proof, pairs):
    """Use the same submitted pairs as the locked admission, including Sharpe exceptions."""
    own = [p for p in pairs if p["group"] == "submitted"]
    if (not verified(alpha, proof) or not own
            or any(p["r"] is None or p["days"] < 500 or not p["allowed"] for p in pairs)):
        raise ValueError("Incomplete consultant comparison")
    nearest = max(own, key=lambda p: p["r"])
    local = dict(alpha=alpha, submittedIds=sorted(p["against"] for p in own),
                 nearest=nearest["against"], minimumDays=min(p["days"] for p in own),
                 result="PASS", highCorrelations=[p for p in own if p["r"] >= .70])
    checks = {r["name"]: r for r in evidence.rows_of(alpha, proof["fullCheck"])}
    pc = (evidence.value_of(alpha, PC, proof["direct"][PC]) if PC in proof["direct"]
          else checks[PC].get("value"))
    return dict(alpha=alpha, source=proof["source"], dataDiversity=checks["DATA_DIVERSITY"],
                prodMax=pc, selfMax=checks.get(evidence.SELF, {}).get("value"),
                localSelfMax=nearest["r"], submittedCompared=len(own),
                localSelfCheck=local, submissionVerified=True)


def routes(row, now, last_report=None, allow_refresh=True):
    """One production request can run alongside an accepted, unfinished report."""
    alpha = row["alpha"]
    history = row.get("checkHistory", [])
    report = evidence.path(alpha, "check")
    prod = evidence.path(alpha, PC)
    proof = assess(alpha, [h["response"] for h in history])
    if proof["state"] != "pending":
        yield -3, 0, None
        return
    target = proof["next"]
    events = [h for h in history if h["response"].get("path") == target]
    if not events:
        if target == prod:
            yield -1, queue.seconds(history[-1]["at"]) + GAP, prod
        else:
            yield 1, queue.seconds(row["economicReview"]["reviewedAt"]), report
        return
    last = events[-1]
    overlap = last_report not in ("PASS", "FAIL")
    if (overlap and target == report and queue.blank(last)
            and not any(h["response"].get("path") == prod for h in history)
            and not any(evidence.rows_of(alpha, h["response"]) for h in events)):
        available = queue.seconds(last["at"]) + max(GAP, last.get("retryAfter") or 0)
        if now >= available:
            yield -1, available, prod
    blanks = [h for h in events if queue.blank(h)]
    started = any(h.get("status") == 200 for h in events)
    if last.get("status") == 429:
        delay = 60
    elif target == report and queue.blank(last):
        if len(blanks) == 1:
            delay = 310 if last_report in ("PENDING", "ERROR") else 120
        elif len(blanks) == 2:
            age = queue.seconds(last["at"]) - queue.seconds(blanks[0]["at"])
            delay = max(120, 310 - age)
        else:
            delay = 300
    elif target == prod:
        delay = 60 if len(blanks) <= 1 else 150 if len(blanks) == 2 else 300
    else:
        delay = 120
    due = queue.seconds(last["at"]) + max(delay, last.get("retryAfter") or 0)
    # Recheck one previously pending report in place of a repeated blank production query.
    if target == prod and queue.blank(last) and len(blanks) >= 2:
        reports = [h for h in history if h["response"].get("path") == report]
        first = next((h for h in reports if evidence.rows_of(alpha, h["response"])), None)
        if first and queue.seconds(last["at"]) > queue.seconds(first["at"]):
            reread = reports[-1]
            if reread is not first:
                due = max(due, queue.seconds(reread["at"]) + max(300, reread.get("retryAfter") or 0))
            elif allow_refresh:
                refresh_at = max(due, queue.seconds(first["at"]) + max(310, first.get("retryAfter") or 0))
                if now >= refresh_at:
                    yield -2, refresh_at, report
                    return
    if now >= due:
        order = -2 if started else 0
        # A late first success after throttling can expire before the next recovery probe.
        if not started and target == report and row.get("advisorStarted") is not None:
            if now + 300 >= row["advisorStarted"] + BUDGET:
                order = 2
        yield order, due, target


def check_health(jobs, now):
    """Only successful starts occupy the rolling window. Throttles control the next probe."""
    health = queue.health(jobs, now)
    events = queue.history_events(jobs)
    limited = 0
    for _, _, event, _ in reversed(events):
        if event.get("status") != 429:
            break
        limited += 1
    if limited:
        wait = (60, 90, 150, 300)[min(limited, 4) - 1]
        due = events[-1][0] + max(wait, events[-1][2].get("retryAfter") or 0)
        health["nextProbeAt"] = max(health["nextProbeAt"], due)
    health["recentStarts"] = sum(fresh and event.get("status") == 200 and t > now - 300
                                 for t, _, event, fresh in events)
    health["consecutiveThrottles"] = limited
    first_reports = {}
    for _, key, event, _ in events:
        if PC in (event.get("verdicts") or {}):
            first_reports.setdefault(key, event["verdicts"][PC])
    # A report obtained after production was measured cannot establish how quickly a cold report returns.
    early = {r["alpha"] for r in jobs if r.get("alpha") and r.get("checkHistory")
             and r["checkHistory"][0]["response"].get("path") == evidence.path(r["alpha"], PC)}
    health["latestReport"] = next((first_reports[k] for k in reversed(first_reports) if k not in early), None)
    return health


def first_measurement(row, health, now, deadline):
    """When the report stalls, give production a head start before requesting a report."""
    alpha = row["alpha"]
    prod = evidence.path(alpha, PC)
    report = evidence.path(alpha, "check")
    history = row.get("checkHistory", [])
    if any(h["response"].get("path") == report for h in history):
        return
    latest = health["latestReport"]
    started = [h for h in history if h["status"] == 200]
    if not history:
        if ((latest in ("PENDING", "ERROR") or latest is None and health["recentStarts"] > 0)
                and now + 540 + 310 + 2 * GAP < deadline):
            return [(1, queue.seconds(row["economicReview"]["reviewedAt"]), prod)]
        return
    last = history[-1]
    prior = queue.seconds(last["at"])
    retry = max(GAP, last.get("retryAfter") or 0)
    if not started or last["status"] == 429:
        return [(0, prior + max(60, retry), report)]
    ready = evidence.value_of(alpha, PC, last["response"]) is not None
    first = queue.seconds(started[0]["at"])
    if (ready or now + 310 + 2 * GAP >= deadline or latest in ("PASS", "FAIL")
            or prior - first >= 540):
        return [(-2, prior + retry, report)]
    early = (started[0].get("schedule") or {}).get("firstLook") == "early"
    if early and len(started) == 1 and queue.blank(last) and now < first + 90 and retry < 90:
        return [(-1, first + retry, prod)]
    waits = [90, 310, 540]
    if latest in ("PENDING", "ERROR"):
        waits = [540]
    elif early and len(started) > 1:
        waits = [310, 540]
    target = next(age for age in waits if age > prior - first)
    return [(-1, max(first + target, prior + retry), prod)]


def choose(jobs, now, deadline=float("inf")):
    health = check_health(jobs, now)
    if now < health["nextProbeAt"]:
        return
    active = [row for row in jobs if queue.can_probe(row)]
    waiting = set()
    for row in active:
        report = evidence.path(row["alpha"], "check")
        latest = next((h for h in reversed(row.get("checkHistory", []))
                       if h.get("status") == 200 and h["response"].get("path") == report), None)
        if latest and queue.blank(latest):
            waiting.add(row["id"])
    limit = len(waiting) >= health["newLimit"] or health["recentStarts"] >= health["newLimit"]
    limit = limit or (health["consecutiveThrottles"] > 0 and bool(waiting))
    # Reserve the time to read a new report before the trial closes.
    first_wait = 310 if health["latestReport"] in ("PENDING", "ERROR") else 120
    limit = limit or now + first_wait + GAP >= deadline
    options = []
    for row in active:
        if now < row.get("checkDue", 0):
            continue
        if limit and row["id"] not in waiting and queue.fresh(row, now):
            continue
        choices = first_measurement(row, health, now, deadline)
        if choices is None:
            allow_refresh = len(waiting) < health["newLimit"] and not health["consecutiveThrottles"]
            choices = routes(row, now, health["latestReport"], allow_refresh)
        for order, due, url in choices:
            if (url and url.endswith("/check") and row["id"] not in waiting
                    and (len(waiting) >= health["newLimit"] or waiting and health["consecutiveThrottles"])
                    and not any(h.get("status") == 200 and h["response"].get("path") == url
                                for h in row.get("checkHistory", []))):
                continue
            if due <= now:
                quality = queue.score(row)[:2] if not row.get("checkHistory") else (0, 0)
                options.append((order, quality, due, row["id"], url, row))
    if options:
        order, _, due, _, url, row = min(options)
        row["advisorPath"] = url
        row["advisorSchedule"] = dict(route=url, due=due, priority=order, selected=now)
        if not row.get("checkHistory") and url == evidence.path(row["alpha"], PC):
            # Assign before seeing this reply. Preserve the arm across restarts and missed windows.
            index = sum(1 for j in jobs if j.get("checkHistory") and
                        (j["checkHistory"][0].get("schedule") or {}).get("firstLook"))
            cycle = (row.get("binding") or {}).get("cycle", 0)
            early = (index + index // 2 + cycle) % 2 == 0
            row["advisorSchedule"].update(firstLook="early" if early else "usual", pair=index // 2 + 1)
        return row


def next_review(job, get):
    previous = [h["response"] for h in job.get("checkHistory", [])]
    proof = assess(job["alpha"], previous)
    if proof["state"] != "pending":
        return proof, None
    receipt = get(job.pop("advisorPath", None) or proof["next"])
    return assess(job["alpha"], [*previous, receipt]), receipt
