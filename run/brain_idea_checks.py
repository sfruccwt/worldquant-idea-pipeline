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


FIRST_REPORT = 310
DIRECT_DELAY = 100
REVISIT = 660


def routes(row, now, *, allow_refresh=True):
    """Collect complete reports first. Limit direct probes when the service is silent."""
    alpha = row["alpha"]
    history = row.get("checkHistory", [])
    report = evidence.path(alpha, "check")
    prod = evidence.path(alpha, PC)
    proof = assess(alpha, [h["response"] for h in history])
    if proof["state"] != "pending":
        yield -3, 0, None
        return
    reports = [h for h in history if h["response"].get("path") == report]
    singles = [h for h in history if h["response"].get("path") == prod]
    if not reports:
        yield 1, queue.seconds(row["economicReview"]["reviewedAt"]), report
        return
    last = reports[-1]
    prior = queue.seconds(last["at"])
    accepted = [e for e in reports if e["status"] == 200]
    if not accepted:
        delay = max(60, last.get("retryAfter") or 0)
        started = row.get("advisorStarted")
        order = 2 if started is not None and now + FIRST_REPORT >= started + BUDGET else 0
        yield order, prior + delay, report
        return
    first = accepted[0]
    start = queue.seconds(first["at"])
    completed = [e for e in accepted if evidence.rows_of(alpha, e["response"])]
    full = completed[0] if completed else None
    measured = next((e for e in singles if evidence.value_of(alpha, PC, e["response"]) is not None), None)
    collecting = queue.blank(accepted[-1])
    if proof["next"] == report or (full and collecting):
        if last["status"] == 429:
            delay = 60
        elif full or len(accepted) == 1:
            delay = FIRST_REPORT
        else:
            delay = 150 if len(accepted) == 2 else 300
        if collecting or allow_refresh:
            yield -2, prior + max(delay, last.get("retryAfter") or 0), report
        if measured or full or not queue.blank(last):
            return
    if not singles:
        if full:
            yield -1, prior + max(GAP, last.get("retryAfter") or 0), prod
        else:
            yield 0, start + max(DIRECT_DELAY, first.get("retryAfter") or 0), prod
        return
    direct = singles[-1]
    then = queue.seconds(direct["at"])
    retry = max(GAP, direct.get("retryAfter") or 0)
    if direct["status"] == 429:
        yield 0, then + max(60, retry), prod
        return
    blanks = [e for e in singles if queue.blank(e)]
    if len(blanks) <= 1:
        yield -1, then + retry, prod
    elif len(completed) == 1 and len(blanks) == 2:
        # The two routes share a clock even when the first two direct responses arrive before the report.
        due = max(then + retry, queue.seconds(full["at"]) + REVISIT)
        if (reports[0].get("schedule") or {}).get("lateRead") == "report":
            if last["status"] == 429:
                due = max(due, prior + max(60, last.get("retryAfter") or 0))
            if allow_refresh:
                yield 0, due, report
        else:
            yield 0, due, prod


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
    return health


def first_check(options, jobs, now):
    """Alternate available age groups without keeping an otherwise free channel idle."""
    best = min(options)
    if best[0] != 1 or best[-1].get("checkHistory"):
        return best, None
    groups = {}
    for item in options:
        row = item[-1]
        if item[0] != 1 or row.get("checkHistory") or not row.get("completedAt"):
            continue
        age = now - queue.seconds(row["completedAt"])
        if 0 <= age <= 180:
            arm = "prompt"
        elif age >= 600:
            arm = "held"
        else:
            continue
        if arm not in groups or item < groups[arm]:
            groups[arm] = item
    if len(groups) != 2 or not any(best is item for item in groups.values()):
        return best, None
    index = sum(bool((events[0].get("schedule") or {}).get("ageChoice"))
                for job in jobs if (events := job.get("checkHistory")))
    cycle = (best[-1].get("binding") or {}).get("cycle", 0)
    selected = ("held", "prompt")[(index+cycle) % 2]
    record = dict(position=index+1, selected=selected, original=best[-1]["id"],
                  alternatives={k:v[-1]["id"] for k,v in groups.items()})
    return groups[selected], record


def choose(jobs, now, deadline=float("inf")):
    health = check_health(jobs, now)
    if now >= deadline or now < health["nextProbeAt"]:
        return
    active = [row for row in jobs if queue.can_probe(row)
              and (row.get("advisorStarted") is None or now < row["advisorStarted"] + BUDGET)]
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
    limit = limit or now + FIRST_REPORT + GAP >= deadline
    options = []
    for row in active:
        if now < row.get("checkDue", 0):
            continue
        if limit and row["id"] not in waiting and queue.fresh(row, now):
            continue
        allow_refresh = len(waiting) < health["newLimit"] and not health["consecutiveThrottles"]
        for order, due, url in routes(row, now, allow_refresh=allow_refresh):
            if due <= now:
                quality = queue.score(row)[:2] if not row.get("checkHistory") else (0, 0)
                options.append((order, quality, due, row["id"], url, row))
    if options:
        selected, comparison = first_check(options, jobs, now)
        order, _, due, _, url, row = selected
        row["advisorPath"] = url
        row["advisorSchedule"] = dict(route=url, due=due, priority=order, selected=now)
        if comparison:
            row["advisorSchedule"]["ageChoice"] = comparison
        if not row.get("checkHistory") and url:
            index = sum(bool(j.get("checkHistory")) for j in jobs)
            cycle = (row.get("binding") or {}).get("cycle", 0)
            refresh = (index + index // 2 + cycle) % 2 == 0
            row["advisorSchedule"].update(lateRead="report" if refresh else "direct",
                                          pair=index // 2 + 1)
        return row


def next_review(job, get):
    previous = [h["response"] for h in job.get("checkHistory", [])]
    proof = assess(job["alpha"], previous)
    if proof["state"] != "pending":
        return proof, None
    receipt = get(job.pop("advisorPath", None) or proof["next"])
    return assess(job["alpha"], [*previous, receipt]), receipt
