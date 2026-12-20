"""Evidence checks for a Theme trial. The producer owns all BRAIN requests."""
from datetime import date, timedelta
from decimal import Decimal
import json
import math
import re
from statistics import correlation
from urllib.parse import urlparse

from brain_theme import active, evidence, instant, rule, single_detail

BASIC = {"LOW_SHARPE", "LOW_FITNESS", "LOW_TURNOVER", "HIGH_TURNOVER",
         "CONCENTRATED_WEIGHT", "LOW_SUB_UNIVERSE_SHARPE"}
STABILITY = {"IS_LADDER_SHARPE", "LOW_2Y_SHARPE"}
LABELS = {"CLUSTER_TEST", "POOL_ORTHOGONAL", "MATCHES_PYRAMID", "MATCHES_THEMES",
          "OSMOSIS_ALLOCATION", "HT_TURNOVER", "HT_HIGH_TURNOVER_RETURNS_RATIO"}
SUBMISSION = {"PROD_CORRELATION", "SELF_CORRELATION", "DATA_DIVERSITY"}
BASIS = ("instrumentType", "region", "universe", "delay", "startDate", "endDate",
         "testPeriod", "simulationMode")


def simulation(detail):
    checks = detail["is"]["checks"]
    failed, missing = [], []
    for c in checks:
        name, result = c["name"], c.get("result")
        if name == "REGULAR_SUBMISSION" or result == "PASS":
            continue
        if result == "FAIL":
            failed.append(name)
        elif not ((name in LABELS and result == "WARNING")
                  or (name in SUBMISSION and result in ("ERROR", "PENDING"))):
            missing.append(name)
    names = {c["name"] for c in checks}
    missing.extend(sorted(BASIC - names))
    if not names & STABILITY:
        missing.append("stability")
    if failed:
        return "simulation_failed", failed
    return ("simulation_pending", missing) if missing else ("passed", [])


def formula_key(detail):
    s = dict(detail["settings"])
    s["testPeriod"] = re.sub("0[MD]", "", s.get("testPeriod") or "P0Y")
    code = "".join(re.findall(r'"[^"]*"|\x27[^\x27]*\x27|[^\s]', detail["regular"]["code"]))
    return code, json.dumps(s, sort_keys=True)


def same_run(job, detail, start, now, account):
    sent = job["dispatch"]
    progress = job["progress"]
    done = progress["body"]
    path = urlparse(sent["headers"]["location"]).path
    s = detail["settings"]
    req = job["request"]
    times = [instant(t) for t in (start, job["registeredAt"], job["requestStartedAt"],
                                  sent["at"], progress["at"], job["completedAt"], now)]
    return (times == sorted(times) and sent["status"] == 201 and progress["status"] == 200
            and account and detail["author"] == account
            and path == "/simulations/" + done["id"] and done["status"] in {"COMPLETE", "WARNING"}
            and done["alpha"] == job["alpha"] == detail["id"]
            and req["type"] == detail["type"] == done["type"] == "REGULAR"
            and req["regular"].strip() == done["regular"].strip() == detail["regular"]["code"].strip()
            and all(s.get(k) == v for k, v in req["settings"].items())
            and s["instrumentType"] == "EQUITY" and s["simulationMode"] == "FULL"
            and s["startDate"] == "2014-01-01" and s["endDate"] == "2023-12-31"
            and instant(detail["dateCreated"]).timestamp() >= times[2].timestamp() - 1
            and instant(detail["dateCreated"]) <= times[-1])


def better(a, b):
    def basis(d):
        return [d["settings"].get(k) for k in BASIS] + [d["is"].get("startDate")]
    if None in basis(a) or basis(a) != basis(b):
        return False
    x, y = a["is"].get("sharpe"), b["is"].get("sharpe")
    return (x is not None and y is not None and y > 0
            and Decimal(str(x)) >= Decimal("1.10") * Decimal(str(y)))


def pnl(receipt, alpha, *, archived_daily=False):
    path = "/alphas/" + alpha + "/recordsets/daily-pnl"
    body = receipt.get("body")
    if not isinstance(body, dict) or not isinstance(body.get("records"), list):
        return {}
    identified = (receipt.get("path") == path and (body.get("schema") or {}).get("name") == "daily-pnl")
    if receipt.get("status") != 200 or not (identified or archived_daily):
        return {}
    return {day: value for day, value in body["records"]
            if type(value) in (float, int) and math.isfinite(value)}


def coexist(detail, submitted, reserve, curve):
    """Submitted references precede the candidate. Reserves allow either order."""
    x = curve(detail["id"])
    end = date.fromisoformat(detail["settings"]["endDate"])
    start = end.replace(year=end.year - 4) + timedelta(days=1)
    pairs = []
    if not x:
        return "missing_curve", [detail["id"]]
    for group, pool in (("submitted", submitted), ("reserve", reserve)):
        for other in pool:
            key = other["id"]
            y = curve(key)
            if not y:
                return "missing_curve", [key]
            days = x.keys() & y.keys()
            if group == "submitted":
                days = {d for d in days if str(start) <= d <= str(end)}
            if len(days) < 500:
                return "insufficient_overlap", [key]
            try:
                r = correlation([x[d] for d in days], [y[d] for d in days])
            except ValueError:
                return "undefined_correlation", [key]
            if not math.isfinite(r):
                return "undefined_correlation", [key]
            reverse = group == "reserve" and better(other, detail)
            if r >= .70 and not (better(detail, other) or reverse):
                return "conflict", [key, r]
            pairs.append(dict(against=key, group=group, r=r, days=len(days),
                              candidateFirst=r >= .70 and reverse))
    return "passed", pairs


def prod(alpha, receipt):
    path = f"/alphas/{alpha}/correlations/prod"
    if not receipt or receipt.get("path") != path:
        return "pc_pending", path
    if receipt.get("status") == 429:
        return "pc_limited", path
    if receipt.get("status") != 200:
        return "pc_unavailable", path
    body = receipt.get("body")
    if not body:
        return "pc_empty", path
    if not isinstance(body, dict) or (body.get("schema") or {}).get("name") != "prodCorrelation":
        return "pc_pending", path
    value = body.get("max")
    if type(value) not in (int, float) or not -1 <= value <= 1:
        return "pc_pending", path
    limit = min(.70, body["limit"]) if type(body.get("limit")) in (float, int) else .70
    return ("passed" if value < limit else "pc_review"), value


def evaluate(job, *, themes, start, now, account, get, submitted, latest, all_reserve,
             prior, curve, pc=None, review=None):
    """One decision. Queue PC only after all less expensive checks pass."""
    if job["role"] != "candidate":
        return "control", {}
    target = job["binding"]
    item = active(themes, now).get(target["theme"])
    if not item:
        return "inactive", {}
    if any(item[k] != target[k] for k in ("requirements", "powerPool")):
        return "rule_changed", {}
    d = single_detail(job, get)
    if not d or not d.get("is"):
        return "missing_detail", {}
    if not same_run(job, d, start, now, account):
        return "different_run", {}
    s = d["settings"]
    parsed = rule(item)
    if (not parsed or s["region"] not in parsed[0] or s["region"] != target["region"]
            or s["delay"] != parsed[1] or s["delay"] != target["delay"]):
        return "wrong_scope", {}
    match = evidence(d, themes, now)
    if target["theme"] not in match["themes"]:
        outcome = "theme_pending" if match["status"] == "pending" else "theme_miss"
        return outcome, {"match": match}
    status, names = simulation(d)
    if status != "passed":
        return status, {"checks": names}
    if job["progress"]["body"]["status"] == "WARNING":
        return "simulation_warning", {"message": job["progress"]["body"].get("message")}
    if not submitted or not all(a["author"] == account for a in submitted + latest + prior):
        return "references_pending", {}
    existing = submitted + all_reserve + latest + prior
    key = formula_key(d)
    if any(a["id"] == d["id"] or formula_key(a) == key for a in existing):
        return "duplicate", {}
    if not review or review["alpha"] != d["id"] or not review.get("finding"):
        return "review_pending", {}
    if not (instant(job["completedAt"]) <= instant(review["reviewedAt"]) <= instant(now)
            and job["thesis"].get("rejectIf") and job["thesis"]["rejectIf"] == review["rejectIf"]):
        return "review_pending", {}
    if review.get("retain") is not True:
        return "economic_rejection", {}
    status, pairs = coexist(d, submitted, latest + prior, curve)
    if status != "passed":
        return status, {"reference": pairs}
    status, value = prod(d["id"], pc)
    if status != "passed":
        return status, {"pc": value}
    if not (instant(job["completedAt"]) <= instant(pc["at"]) <= instant(now)):
        return "pc_pending", {}
    return "eligible", dict(detail=d, themes=match["themes"], target=target["theme"],
                            pairs=pairs, prodMax=value, submissionVerified=False)
