"""Consultant checks during an independent Idea trial."""
from importlib.util import module_from_spec, spec_from_file_location

import brain_check_queue as queue
import brain_consultant as rules
from brain_data import ROOT
from brain_prod_check import GAP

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
        return dict(state="correlation_review", alpha=alpha, fullCheck=report, direct=facts.get(PC))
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


def routes(row, now):
    """Collect due reports first. Start production only after the report was accepted."""
    alpha = row["alpha"]
    history = row.get("checkHistory", [])
    report = evidence.path(alpha, "check")
    prod = evidence.path(alpha, PC)
    replies = [h["response"] for h in history]
    proof = assess(alpha, replies)
    if proof["state"] != "pending":
        yield -3, 0, None
        return
    full = [h for h in history if h["response"].get("path") == report]
    singles = [h for h in history if h["response"].get("path") == prod]
    has_table = any(evidence.rows_of(alpha, h["response"]) for h in full)
    has_prod = any(evidence.value_of(alpha, PC, h["response"]) is not None for h in singles)
    if not full:
        yield 1, queue.seconds(row["economicReview"]["reviewedAt"]), report
        return
    started = next((h for h in full if h.get("status") == 200), None)
    if proof["next"] == report:
        last = full[-1]
        delay = 310 if queue.blank(last) else 120
        due = queue.seconds(last["at"]) + max(delay, last.get("retryAfter") or 0)
        if now >= due:
            yield -2 if started else 0, due, report
    if not started:
        return
    if (has_table and proof["next"] != prod) or (has_prod and not has_table):
        return
    if not singles:
        yield -1 if has_table else 0, queue.seconds(started["at"]) + GAP, prod
        return
    last = singles[-1]
    blanks = sum(queue.blank(h) for h in singles)
    delay = GAP if blanks <= 1 else 105 if blanks == 2 else 300
    if last.get("status") == 429:
        delay = max(120, delay)
    due = queue.seconds(last["at"]) + max(delay, last.get("retryAfter") or 0)
    if now >= due:
        yield -2 if has_table else 2, due, prod


def choose(jobs, now):
    health = queue.health(jobs, now)
    if now < health["nextProbeAt"]:
        return
    active = [row for row in jobs if queue.can_probe(row)]
    # A blank report remains in progress even after it leaves the rolling start window.
    waiting = set()
    for row in active:
        report = evidence.path(row["alpha"], "check")
        latest = next((h for h in reversed(row.get("checkHistory", []))
                       if h.get("status") == 200 and h["response"].get("path") == report), None)
        if latest and queue.blank(latest):
            waiting.add(row["id"])
    options = []
    for row in active:
        if now < row.get("checkDue", 0):
            continue
        if (row["id"] not in waiting and queue.fresh(row, now)
                and (len(waiting) >= 3 or health["recentStarts"] >= health["newLimit"])):
            continue
        for order, due, url in routes(row, now):
            if due <= now:
                quality = queue.score(row)[:2] if not row.get("checkHistory") else (0, 0)
                options.append((order, quality, due, row["id"], url, row))
    if options:
        order, _, due, _, url, row = min(options)
        row["advisorPath"] = url
        row["advisorSchedule"] = dict(route=url, due=due, priority=order, selected=now)
        return row


def next_review(job, get):
    previous = [h["response"] for h in job.get("checkHistory", [])]
    proof = assess(job["alpha"], previous)
    if proof["state"] != "pending":
        return proof, None
    receipt = get(job.pop("advisorPath", None) or proof["next"])
    return assess(job["alpha"], [*previous, receipt]), receipt
