"""BRAIN Theme discovery and single-Alpha evidence for research workers."""
import re
from datetime import date, datetime, timezone
from html import unescape
from zoneinfo import ZoneInfo
from urllib.parse import urlencode

from brain_formula_preflight import LITERALS, operator_count, tokens, validate_request

ET = ZoneInfo("America/New_York")
CATALOG = "/users/self/themes"
MATCH = "MATCHES_THEMES"


def instant(s):
    dt = datetime.fromisoformat(s) if isinstance(s, str) else s
    if dt.utcoffset() is None:
        raise ValueError("Timestamp needs a time zone")
    return dt.astimezone(timezone.utc)


def active(themes, when):
    day = instant(when).astimezone(ET).date()
    return {item["id"]: item for item in themes
            if date.fromisoformat(item["startDate"]) <= day <= date.fromisoformat(item["endDate"])}


def refresh(get):
    receipt = get(CATALOG)
    body = receipt.get("body")
    if receipt.get("status") != 200 or not isinstance(body, list):
        raise RuntimeError("Theme catalog unavailable")
    return body


def rule(item):
    """Unknown conditions need a reviewed rule before dispatch."""
    text = unescape(re.sub("<[^>]+>", " ", item["requirements"]))
    text = " ".join(text.split())
    if item.get("powerPool") is False:
        m = re.fullmatch(r"Delay-(\d+) Alphas in the ([A-Z]{3}(?:(?:, | or )[A-Z]{3})*) regions?\.", text)
        if m:
            return re.split(", | or ", m[2]), int(m[1])
    if item.get("powerPool") is True:
        m = re.fullmatch(r"a Power Pool Alpha must meet all of the following: ([A-Z]{3}) region, Delay (\d+)", text)
        if m:
            return [m[1]], int(m[2])
    return None


def plan(themes, choices, when):
    """Join current requirements to the account's simulation OPTIONS."""
    markets, review = [], []
    for key, item in active(themes, when).items():
        parsed = rule(item)
        if not parsed:
            review.append({"theme": key, "reason": "requirements", "text": item["requirements"]})
            continue
        regions, delay = parsed
        for region in regions:
            def values(name):
                rows = choices[name]["instrumentType"]["EQUITY"]["region"].get(region, [])
                return [c["value"] for c in rows]
            universes = values("universe")
            if delay not in values("delay") or not universes:
                review.append({"theme": key, "reason": "market", "region": region})
                continue
            markets.append(dict(theme=key, region=region, delay=delay, universes=universes,
                                endDate=item["endDate"], powerPool=item["powerPool"],
                                requirements=item["requirements"],
                                suggested=item.get("recommendedDatasets", []),
                                multiplier=item.get("multiplier")))
    return dict(markets=markets, review=review)


def bind(markets, request, target):
    s = request["settings"]
    if (request.get("type") != "REGULAR" or s.get("instrumentType") != "EQUITY"
            or s.get("simulationMode") != "FULL"):
        raise ValueError("Expected a full regular equity simulation")
    for m in markets:
        if (m["theme"] == target and s["region"] == m["region"]
                and s["delay"] == m["delay"] and s["universe"] in m["universes"]):
            return {k: m[k] for k in ("theme", "requirements", "powerPool", "region", "delay")}
    raise ValueError("No current theme for this market and delay")


def inputs(request):
    parts = tokens(request["regular"])
    assigned = {t[0] for i, t in enumerate(parts[:-1]) if parts[i+1][0] == "="}
    return {t[0] for i, t in enumerate(parts) if t.lastgroup == "name"
            and t[0] not in assigned | LITERALS and (i+1 == len(parts) or parts[i+1][0] != "(")}


def validate_fields(proposal):
    observed = set()
    for obs in proposal["thesis"]["observations"]:
        if not obs.get("fields") or not (obs.get("meaning") or "").strip():
            raise ValueError("Missing economic observation")
        observed.update(obs["fields"])
    request = proposal["request"]
    if not observed or inputs(request) != observed:
        raise ValueError("Formula and observed fields differ")
    validate_request(request)
    if operator_count(request["regular"]) > 64:
        raise ValueError("Operator limit exceeded")


def field_keys(request):
    s = request["settings"]
    return {(s["region"], s["delay"], s["universe"], f) for f in inputs(request)}


def select(registered, running, measured, get, slots, themes, when, *, preflight=None):
    """Fill free lanes once. Reuse verified inputs within their original market."""
    live = active(themes, when)
    proven = {k for req in measured for k in field_keys(req)}
    catalog, send, hold = {}, [], {}
    if not 1 <= slots <= 8:
        raise ValueError("Invalid research slot count")
    for proposal in registered:
        if len(send) + len(running) >= slots:
            break
        target = proposal["binding"]
        item = live.get(target["theme"])
        pid = proposal["id"]
        if not item or any(item[k] != target[k] for k in ("requirements", "powerPool")):
            hold[pid] = "refresh_theme"
            continue
        unknown = field_keys(proposal["request"]) - proven
        field_types = {}
        for key in sorted(unknown):
            region, delay, universe, field = key
            if key not in catalog:
                params = urlencode(dict(instrumentType="EQUITY", region=region, delay=delay,
                                        universe=universe))
                catalog[key] = get(f"/data-fields/{field}?{params}")
            receipt = catalog[key]
            if receipt["status"] == 404:
                hold[pid] = "unknown_field:" + field
                break
            body = receipt.get("body")
            if (receipt["status"] != 200 or not isinstance(body, dict)
                    or body.get("id") != field or not isinstance(body.get("data"), list)):
                hold[pid] = "field_pending:" + field
                return send, hold
            # The detail endpoint can return every market even for a scoped query.
            if not any((row.get("region"), row.get("delay"), row.get("universe")) == key[:3]
                       for row in body["data"]):
                hold[pid] = "outside_coverage:" + field
                break
            field_types[field] = body.get("type")
        else:
            if preflight and (reason := preflight(proposal["request"], field_types)):
                hold[pid] = reason
                continue
            send.append(proposal)
    return send, hold


def rows(detail):
    return [c for c in (detail.get("is") or {}).get("checks", []) if c["name"] == MATCH]


def evidence(detail, themes, when):
    """Only explicit PASS memberships in the active catalog qualify."""
    catalog = active(themes, when)
    passed = {}
    checks = rows(detail)
    for row in checks:
        if row.get("result") != "PASS":
            continue
        for hit in row.get("themes") or []:
            key = hit.get("id")
            if key in catalog:
                item = catalog[key]
                passed[key] = dict(id=key, name=item["name"], requirements=item["requirements"],
                                   powerPool=item["powerPool"], startDate=item["startDate"],
                                   endDate=item["endDate"], multiplier=hit.get("multiplier"),
                                   catalogMultiplier=item.get("multiplier"))
    if passed:
        status = "matched"
    elif not checks or any(c.get("result") not in {"PASS", "WARNING", "FAIL"}
                           or (c.get("result") == "PASS" and not c.get("themes")) for c in checks):
        status = "pending"
    else:
        status = "unmatched"
    return dict(status=status, themes=passed)


def single_detail(job, get):
    detail = job.get("detail") or {}
    alpha = job["alpha"]
    if detail and detail.get("id") != alpha:
        raise ValueError("Unrelated Alpha detail")
    if rows(detail):
        return detail
    path = f"/alphas/{alpha}"
    response = get(path)
    d = response.get("body") or {}
    if (response.get("status") == 200 and response.get("path") == path
            and isinstance(d, dict) and d.get("id") == alpha):
        return d
    return None
