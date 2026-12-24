"""Registered contrasts in signal composition, weights, decay and neutralization."""
import argparse
import msvcrt
import os
from collections import Counter
from decimal import Decimal
from itertools import combinations, permutations
from math import isfinite
from pathlib import Path
from statistics import median
import time

from brain_consultant import decision
from brain_formula_preflight import input_names, inspect_request
from brain_idea_opening import read, write
from brain_idea_report_probe import authorize, monitor_accepted, open_study, ownership, seconds, snapshot
from brain_idea_search import Search, combine, leg, trading
from brain_idea_trial import settled_requests
from brain_v5_catalog import scenarios
from brain_v5_research import precheck
from brain_v5_runtime import current_trial
from brain_v5_selection import register
from brain_v5_session import accepted_flight, connected, verify_previous_exit, worker

ADDITION = ("base", "third")
DECAY = ("standard", "longer")
NEUTRAL = ("industry", "subindustry")
MARKET = ("industry", "market")
GROUPINGS = {"neutral": NEUTRAL, "market": MARKET}
GROUP_ARMS = set().union(*GROUPINGS.values())
WEIGHT = ("base", "half", "third")
SUBPOOL = ("subSharpe", "subLimit", "subMargin")
IS = ("maxR", "ordinary", "investable", "sharpe", "turnover", "constrainedTurnover")
TEST = ("testOrdinary", "testInvestable", "testSharpe", "testTurnover", "testConstrainedTurnover")


def extensions(pool, axis, threshold):
    """Rank additions to a specified base before either member has been measured."""
    if axis not in ("overlap", "quality") or not isfinite(threshold) or threshold < 0:
        raise ValueError("Choose overlap or quality and a nonnegative forecast gap")
    doubles = {r[1]: r for r in pool if len(r[1]) == 2}
    choices = []
    for third in pool:
        if len(third[1]) != 3:
            continue
        options = [doubles[p] for p in combinations(third[1], 2) if p in doubles]
        if not options:
            continue
        # Compare against the strongest two-signal subset under the ordinary development score.
        base = max(options)
        improvement = base[3] - third[3] if axis == "overlap" else third[2] - base[2]
        if improvement < threshold:
            continue
        if axis == "overlap" and third[2] + .10 < base[2]:
            continue
        if axis == "quality" and third[3] > base[3] + .02:
            continue
        choices.append((min(base[0], third[0]), improvement, base, third))
    return sorted(choices, reverse=True)


def prepare_pair(search, group, index):
    base, third = group[2:]
    legs = [search.sources[i] for i in base[1]]
    settings = trading(legs)
    family = f"extension-{search.cycle}-{index}"
    rows = []
    for label, record in (("base", base), ("third", third)):
        _, ids, expected, overlap = record
        chosen = [search.sources[i] for i in ids]
        signals = [r["alpha"] for r in chosen]
        code = combine([r["code"] for r in chosen])
        plan = search.plan
        rows.append(dict(
            id=f"A{search.cycle:03d}G{index:03d}{'B' if label == 'base' else 'T'}",
            binding=search.binding, role="control" if label == "base" else "candidate", family=family, block=index, arm=label,
            formula=code, settings=settings.copy(), benchmarks={k:k for k in signals},
            source="、".join(signals), title=plan["question"], prediction=plan["prediction"],
            trade="做多横截面标准分合计较高的股票、做空较低者，保留各来源原方向。",
            test=plan["comparison"],
            designReview="两个版本共用基础来源、中性化、衰减和截尾，新增一条来源后核对回测变化。",
            formulaReview="各项局部变量分别命名，先取横截面标准分再加总，缺失项按零处理。",
            forecast=dict(sharpeProxy=expected, maximumCorrelationProxy=overlap,
                          rule=plan["axis"], improvement=group[1]),
            thesis=dict(mode="predictive", comparison=plan["comparison"], rejectIf=plan["rejectIf"],
                        measurement=dict(minSharpe=plan["minSharpe"],
                                         minConstrainedReturn=plan["minConstrainedReturn"]))))
    return rows


def decay_pair(search, group, index):
    """Keep the selected signal and all other trading settings identical."""
    signal = prepare_pair(search, group, index)[1]
    out = []
    for arm, decay in zip(DECAY, (8, 12)):
        role = "control" if arm == DECAY[0] else "candidate"
        out.append(dict(signal, id=signal["id"][:-1] + f"D{decay}", arm=arm, role=role,
                        family=f"decay-{search.cycle}-{index}",
                        settings=dict(signal["settings"], decay=decay),
                        designReview="两侧使用同一组三条来源和完全相同的表达式，仅改变衰减参数。",
                        forecast=dict(signal["forecast"], contrast="decay", decay=decay)))
    return out


def neutral_pair(search, group, index):
    """Compare a registered alternative to industry grouping, holding the formula fixed."""
    signal = prepare_pair(search, group, index)[1]
    experiment = search.plan["experiment"]
    rows = []
    for arm, role in zip(GROUPINGS[experiment], ("control", "candidate")):
        rows.append(dict(signal, id=signal["id"][:-1]+arm[0].upper(), arm=arm, role=role,
                         family=f"{experiment}-{search.cycle}-{index}",
                         settings=dict(signal["settings"], decay=8, neutralization=arm.upper()),
                         designReview="三条来源、标准分权重、衰减和截尾固定，只改变中性化分组。",
                         forecast=dict(signal["forecast"], contrast=experiment, neutralization=arm.upper())))
    return rows


def weighted_expression(codes, additional):
    """Keep the three input expressions in the same order and halve only the added signal."""
    parts = [leg(code, i) for i, code in enumerate(codes)]
    if len(parts) != 3 or additional not in range(3):
        raise ValueError("Identify the additional signal in a triple")
    terms = [term for _, term in parts]
    terms[additional] = "0.5*" + terms[additional]
    return "".join(prefix for prefix, _ in parts) + "add(" + ",".join(terms) + ",filter=true)"


def weighted_group(search, group, index):
    base, full = prepare_pair(search, group, index)
    added, = set(full["benchmarks"]) - set(base["benchmarks"])
    position = list(full["benchmarks"]).index(added)
    terms = [search.sources[i]["code"] for i in group[3][1]]
    half = dict(full, id=full["id"][:-1]+"H", arm="half",
                formula=weighted_expression(terms, position),
                formulaReview="新增来源的横截面标准分乘以 0.5，两条原来源系数均为 1。")
    rows = []
    for member, weight in zip(WEIGHT, (0, .5, 1)):
        entry = {"base":base, "half":half, "third":full}[member]
        forecast = dict(entry["forecast"], additional=added, multiplier=weight)
        if member == "half":
            forecast.pop("sharpeProxy")
            forecast.pop("maximumCorrelationProxy")
        rows.append(dict(entry, forecast=forecast, family=f"weight-{search.cycle}-{index}",
                         settings=dict(entry["settings"], decay=8),
                         designReview="在同一基础组合上比较第三项系数为 0、0.5 和 1 的交易结果。"))
    return rows


def ordered_weight(rows, offset, index):
    """Rotate all six orders, including placing each arm on either side of a dispatch boundary."""
    order = list(permutations(range(3)))[(offset + index) % 6]
    return [rows[k] for k in order]


def draw(search, count):
    plan = search.plan
    pool = extensions(search.pool, plan["axis"], plan["threshold"])
    old = set(search.seen)
    experiment = plan.get("experiment", "addition")
    form = neutral_pair if experiment in GROUPINGS else {
        "addition":prepare_pair, "decay":decay_pair, "weight":weighted_group}[experiment]
    weight = experiment == "weight"
    width = 3 if weight else 2
    unique = experiment != "addition"
    prior_formulas = {k[0] for k in old if k} if unique else set()
    used, chosen, skipped = set(), [], Counter()
    offset = int(plan["seed"][-1], 16) % (6 if weight else 2)
    for group in pool:
        ids = group[3][1]
        if used.intersection(ids):
            skipped["repeatedSource"] += 1
            continue
        index = len(chosen)//width
        pair = form(search, group, index + 1)
        requests = [dict(type="REGULAR", regular=row["formula"],
                         settings=search.api.BASE_SETTINGS | row["settings"]) for row in pair]
        keys = {search.api.request_key(r) for r in requests}
        if unique and any(k[0] in prior_formulas for k in keys):
            skipped["priorFormula"] += 1
            continue
        if len(keys) != width or old.intersection(keys):
            skipped["priorRequest"] += 1
            continue
        if any(inspect_request(r)["errors"] for r in requests):
            skipped["invalid"] += 1
            continue
        if weight:
            pair = ordered_weight(pair, offset, index)
        elif (index + offset) % 2:
            pair.reverse()
        chosen.extend(pair)
        used.update(ids)
        old.update(keys)
        if unique:
            prior_formulas.update(k[0] for k in keys)
        if len(chosen) == count*width:
            break
    register(chosen)
    precheck(chosen, [], search.api.BASE_SETTINGS)
    return chosen, dict(possible=len(pool), excluded=dict(skipped), groups=len(chosen)//width,
                        distinctSources=len(used), **(dict(orderOffset=offset) if weight else dict(firstExtended=bool(offset))))


def number(value):
    return value if type(value) in (float, int) and isfinite(value) else None


def subpool(checks):
    rows = [c for c in checks if c.get("name") == "LOW_SUB_UNIVERSE_SHARPE"]
    if len(rows) != 1:
        return {}
    row = rows[0]
    value, limit = number(row.get("value")), number(row.get("limit"))
    margin = None if None in (value, limit) else float(Decimal(str(value)) - Decimal(str(limit)))
    return dict(subSharpe=value, subLimit=limit, subMargin=margin,
                subPass={"PASS":True, "FAIL":False}.get(row.get("result")))


def observation(job, snapshot, opening):
    """Keep performance, service gaps, eligibility and current-book overlap separate."""
    out = dict(job=job["id"], arm=job["arm"], state=job["state"], alpha=job.get("alpha"),
               forecast=job["forecast"], initial=None, numeric=None, maxR=None)
    if job["state"] != "complete":
        return out
    data = job["detail"]["is"]
    constrained = scenarios(data).get("investabilityConstrained", {})
    rule = job["thesis"]["measurement"]
    out.update(sharpe=number(data.get("sharpe")), turnover=number(data.get("turnover")),
               ordinary=number(data.get("returns")), investable=number(constrained.get("returns")),
               constrainedTurnover=number(constrained.get("turnover")),
               simulation=decision(data.get("checks") or [], simulation=True))
    if job["arm"] in GROUP_ARMS:
        out.update(subpool(data.get("checks") or []))
    if job["arm"] in DECAY or job["arm"] in GROUP_ARMS or "multiplier" in job["forecast"]:
        test = job["detail"].get("test") or {}
        if (test.get("startDate") == "2022-12-31" and number(data.get("bookSize"))
                and test.get("bookSize") == data["bookSize"]):
            alternative = scenarios(test).get("investabilityConstrained", {})
            out.update(testOrdinary=number(test.get("returns")), testInvestable=number(alternative.get("returns")),
                       testSharpe=number(test.get("sharpe")), testTurnover=number(test.get("turnover")),
                       testConstrainedTurnover=number(alternative.get("turnover")))
    if out["sharpe"] is not None and out["investable"] is not None:
        out["numeric"] = out["sharpe"] >= rule["minSharpe"] and out["investable"] > rule["minConstrainedReturn"]
    if snapshot:
        if snapshot["alpha"] != job["alpha"] or snapshot["binding"] != job["binding"] or snapshot["job"] != job["id"]:
            raise ValueError("Missing or inconsistent measurement identity")
        pairs = {(row["group"], row["against"]):row for row in snapshot["pairs"]}
        if len(pairs) != len(snapshot["pairs"]):
            raise ValueError("Duplicate current reference")
        valid = {k:r for k,r in pairs.items() if r["days"] >= 500 and number(r["r"]) is not None}
        if opening and opening.issubset(valid):
            out["maxR"] = max(valid[key]["r"] for key in opening)
        if any(not p["allowed"] for p in valid.values()):
            out["coexistence"] = False
        elif pairs and len(valid) == len(pairs) and not snapshot["missing"] and not snapshot["conflicts"]:
            out["coexistence"] = True
    cleared = {"passed": True, "rejected": False}.get(out["simulation"])
    gates = (out["numeric"], out.get("coexistence"), cleared)
    if False in gates:
        out["initial"] = False
    elif all(gates):
        out["initial"] = True
    return out


def metrics_for(arms):
    if arms in GROUPINGS.values():
        return IS + TEST + SUBPOOL
    return IS + TEST if arms == DECAY else IS


def paired(rows, arms=ADDITION):
    blocks = {}
    for row in rows:
        group = blocks.setdefault(row["block"], {})
        if row["arm"] in group:
            raise ValueError("Repeated arm")
        group[row["arm"]] = row
    results = []
    for idx, group in sorted(blocks.items()):
        if set(group) != set(arms):
            raise ValueError("Both assignments must remain in the study")
        left, right = (group[k] for k in arms)
        if arms == DECAY:
            if (left["formula"] != right["formula"] or left["benchmarks"] != right["benchmarks"]
                    or len(left["benchmarks"]) != 3 or left["settings"]["decay"] != 8
                    or dict(left["settings"], decay=12) != right["settings"]):
                raise ValueError("Only the decay setting may differ")
        elif arms in GROUPINGS.values():
            if (left["formula"] != right["formula"] or left["benchmarks"] != right["benchmarks"]
                    or len(left["benchmarks"]) != 3 or left["settings"]["decay"] != 8
                    or left["settings"]["neutralization"] != "INDUSTRY"
                    or dict(left["settings"], neutralization=arms[1].upper()) != right["settings"]):
                raise ValueError("Only the neutralization setting may differ")
        elif (left["settings"] != right["settings"] or len(left["benchmarks"]) != 2
              or len(right["benchmarks"]) != 3 or not set(left["benchmarks"]) < set(right["benchmarks"])):
            raise ValueError("Only the added source may differ")
        base, extra = left["outcome"], right["outcome"]
        diff = {}
        for metric in metrics_for(arms):
            if base.get(metric) is not None and extra.get(metric) is not None:
                if metric in SUBPOOL:
                    diff[metric] = float(Decimal(str(extra[metric]))-Decimal(str(base[metric])))
                else:
                    diff[metric] = extra[metric]-base[metric]
        results.append({"block":idx, arms[0]:base, arms[1]:extra, "change":diff})
    return results


def contrast(results, metric, arms=ADDITION):
    """Bounds apply to all assigned pairs, including incomplete or unread observations."""
    low = high = 0
    states = Counter()
    for pair in results:
        left, right = (pair[k].get(metric) for k in arms)
        low += int(right is True) - int(left is not False)
        high += int(right is not False) - int(left is True)
        states["unknown" if None in (left,right) else "both" if left and right
               else arms[1] if right else arms[0] if left else "neither"] += 1
    return dict(counts=dict(states), bounds=[low/len(results), high/len(results)] if results else None)


def weight_effects(entries, opening):
    blocks = {}
    for entry in entries:
        group = blocks.setdefault(entry["block"], {})
        if entry["arm"] in group:
            raise ValueError("Duplicate assignment")
        group[entry["arm"]] = entry
    groups = []
    for idx, group in sorted(blocks.items()):
        if set(group) != set(WEIGHT):
            raise ValueError("Retain all three assignments, including unsent requests")
        base, half, full = [group[k] for k in WEIGHT]
        additional = set(full["benchmarks"]) - set(base["benchmarks"])
        if (len(additional) != 1 or len(base["benchmarks"]) != 2 or len(full["benchmarks"]) != 3
                or list(half["benchmarks"]) != list(full["benchmarks"])
                or not base["settings"] == half["settings"] == full["settings"]
                or base["settings"]["decay"] != 8):
            raise ValueError("Hold both base signals and trading settings fixed")
        added, = additional
        position = list(full["benchmarks"]).index(added)
        expected_end = "add(" + ",".join(f"zscore(src{i}xout)" for i in range(3)) + ",filter=true)"
        term = f"zscore(src{position}xout)"
        expected_half = full["formula"].removesuffix(expected_end) + expected_end.replace(term, "0.5*" + term)
        if not full["formula"].endswith(expected_end) or half["formula"] != expected_half:
            raise ValueError("Only halve the added term")
        for key, value in zip(WEIGHT, (0, .5, 1)):
            meta = group[key]["forecast"]
            if meta.get("additional") != added or meta.get("multiplier") != value:
                raise ValueError("Incorrect weight or additional source")
        groups.append({"block":idx, **{k:group[k]["outcome"] for k in WEIGHT}})
    effects = {}
    for start, stop in (("base","half"), ("base","third"), ("third","half")):
        sample = []
        for g in groups:
            left, right = g[start], g[stop]
            change = {k:right[k]-left[k] for k in IS + TEST
                      if left.get(k) is not None and right.get(k) is not None}
            sample.append({"block":g["block"], start:left, stop:right, "change":change})
        effects[stop+"-"+start] = summarize(sample,(start,stop),opening,IS+TEST)
    return dict(summary=dict(groups=len(groups), comparisonUniverse=len(opening), effects=effects), groups=groups)


def report(folder, assignments, jobs):
    config = read(folder / "extension-plan.json", {})
    arms = {"decay":DECAY, **GROUPINGS}.get(config.get("experiment"), ADDITION)
    frozen = read(folder / "development.json")["comparisonUniverse"]
    opening = {(g,k) for k,g in frozen.items()}
    actual = {j["id"]:j for j in jobs}
    if len(actual) != len(jobs) or not actual.keys() <= {row["id"] for row in assignments}:
        raise ValueError("Unexpected simulation")
    entries = []
    for assigned in assignments:
        row = actual.get(assigned["id"], dict(assigned,state="unsent"))
        if any(assigned[k] != row[k] for k in ("arm","block","binding","formula","settings","benchmarks","forecast")):
            raise ValueError("Changed assignment")
        snap = read(folder / f"study-pairs-{row.get('alpha')}.json", {})
        entries.append(dict(assigned,outcome=observation(row,snap,opening)))
    if config.get("experiment") == "weight":
        data = weight_effects(entries, opening)
    else:
        results = paired(entries, arms)
        summary = summarize(results, arms, opening, metrics_for(arms))
        if arms in GROUPINGS.values():
            summary["subPass"] = contrast(results, "subPass", arms)
        data = dict(summary=summary, pairs=results)
    write(folder / "extension-results.json", data)
    return data["summary"]


def summarize(results, arms, opening, measures):
    metrics = {}
    for key in measures:
        series = [r["change"][key] for r in results if key in r["change"]]
        metrics[key] = dict(measured=len(series), median=median(series) if series else None,
                            higher=sum(x>0 for x in series), lower=sum(x<0 for x in series))
    return dict(groups=len(results), metrics=metrics, comparisonUniverse=len(opening),
                **{k:contrast(results,k,arms) for k in ("numeric","coexistence","initial")})


def measure(folder, mod, job, owner):
    """Apply the same daily series measurement to passing and failing simulations."""
    detail = job["detail"]
    api = mod.research
    if (detail["author"] != owner or detail["status"] != "UNSUBMITTED" or detail["id"] != job["alpha"]
            or api.actual_key(detail) != api.request_key(job["request"])):
        raise PermissionError("Review the account and measured request")
    if (job.get("dispatch") or {}).get("status") != 201:
        raise RuntimeError("Review the simulation receipt before comparing this pair")
    diagnostic = mod.reserve.idea_diagnostics(job, api.get)
    write(folder / f"study-pairs-{job['alpha']}.json",
          dict(diagnostic, job=job["id"], binding=job["binding"], at=api.now()))
    job["admission"] = dict(status="study", alpha=job["alpha"])


def drain_pair(folder, mod, jobs):
    """Settle every received ID before moving to the next block. Never resend an unknown."""
    unknown = {"sending", "uncertain", "unresolved"}
    checked = set()
    limit = None
    while any(j["state"] in mod.ACTIVE for j in jobs):
        if (folder / "STOP").exists() and limit is None:
            limit = time.time() + 85
        for job in jobs:
            if job["state"] not in mod.ACTIVE:
                continue
            current_trial(folder, "settle")
            if job["state"] in unknown and job["id"] not in checked:
                mod.dispatch.reconcile(job, jobs)
                checked.add(job["id"])
            if job["state"] in {"running", "awaiting_detail"}:
                mod.dispatch.receive(job, jobs)
        snapshot(mod, jobs, "measuring")
        if limit is not None and time.time() >= limit:
            break
        if not any(j["state"] in mod.ACTIVE - unknown for j in jobs):
            break
        time.sleep(3)
    if any(j["state"] in mod.ACTIVE for j in jobs):
        raise RuntimeError("Pending receipts require reconciliation")


def interrupted_read(folder, command, reason, active):
    req = command.get("request", {})
    if command.get("action") != "api" or req.get("method") != "GET":
        return False
    error = read(folder / (command["id"]+".json"), {}).get("error")
    if not error or error != str(reason) or not any(k in error for k in ("MCP request timeout", "SHARED_TOOL_FAILED")):
        return False
    targets = {"/simulations/"+j["simulation"] for j in active}
    targets.update("/alphas/"+j["alpha"] for j in active if j.get("alpha"))
    return req.get("path") in targets


def pause_on_read(folder, mod, jobs, index, reason):
    """Retain the unissued queue only for an interrupted read of a confirmed request."""
    if (folder / "extension-resume.json").exists() or mod.dispatch.stopped():
        return False
    active = [j for j in jobs if j["state"] in mod.ACTIVE]
    if not active or any(j["state"] not in {"running","awaiting_detail"} for j in active):
        return False
    if any((j.get("dispatch") or {}).get("status") != 201 or not j.get("simulation") for j in jobs[index:index+2]):
        return False
    command = read(folder / "command.json", {})
    plan = read(folder / "extension-plan.json", {})
    if not interrupted_read(folder, command, reason, active) or not plan or time.time() >= seconds(plan["drain"]):
        return False
    write(folder / "extension-interruption.json", dict(at=mod.research.now(), index=index, read=command,
          plan=plan, error=str(reason), accepted=[j["id"] for j in active]))
    return True


def resume_state(folder, mod, ticket):
    """Only the interrupted wave and its untouched successors can be continued."""
    plan = read(folder / "extension-plan.json")
    binding = {k:ticket[k] for k in ("cycle", "version", "executor")}
    original = read(folder / "worker.json")
    start = read(folder / "trial-start.json")
    if (ticket["slots"] != 2 or plan["slots"] != 2 or ticket["ticket"] != plan["seed"]
            or ticket["drain"] != plan["drain"] or time.time() >= seconds(plan["drain"])
            or ticket["start"] != start["startedAt"] or read(folder / "binding.json") != binding
            or any(r["binding"] != binding for r in (plan, original, start))):
        raise PermissionError("Review study identity and dispatch deadline")
    marker = read(folder / "extension-interruption.json", {})
    checkpoint = read(folder / "checkpoint.json")
    if (marker.get("plan") != plan or checkpoint["phase"] != "interrupted" or mod.dispatch.stopped()
            or (folder / "extension-close.json").exists() or (folder / "extension-resume.json").exists()):
        raise PermissionError("Only a single interruption in an open study may be continued")
    jobs = read(folder / "results-state.json")
    batch = read(folder / "extension-batch.json")
    index = marker["index"]
    if index < 0 or index % 2 or index >= len(jobs) or len(jobs) != len(batch):
        raise ValueError("Review original block order")
    for j,r in zip(jobs, batch):
        expected = dict(type="REGULAR",regular=r["formula"],settings=mod.research.BASE_SETTINGS | r["settings"])
        if j["binding"] != binding or any(j[k] != v for k,v in r.items()) or j["request"] != expected:
            raise ValueError("Review registered requests and settings")
    pending = accepted_flight(mod, jobs, binding)
    wave, tail = jobs[index:index+2], jobs[index+2:]
    active = [j["id"] for j in pending]
    if (active != marker["accepted"] or active != checkpoint["inflight"]
            or any(j not in wave for j in pending)
            or any(j["state"] == "planned" for j in jobs[:index])
            or checkpoint["queued"] != [j["id"] for j in tail]
            or any(j["state"] != "planned" or any(k in j for k in
                   ("attempts", "dispatch", "dispatchCommand", "requestStartedAt", "simulation")) for j in tail)):
        raise ValueError("Only untouched registered requests may follow this wave")
    for j in wave:
        if (j["state"] not in {"running", "awaiting_detail", "complete", "failed"} or
                j["dispatch"]["status"] != 201 or j["attempts"] != [j["dispatchCommand"]] or
                read(folder/(j["dispatchCommand"]+".json")) != j["dispatch"]):
            raise ValueError("Review original HTTP receipts")
    if not interrupted_read(folder, marker["read"], marker["error"], pending):
        raise ValueError("Review failed read")
    return original, plan, jobs, batch, index


def recent_requests(folder, mod, owner, jobs, plan, catalog):
    """Preserve the original peer snapshot. Recheck for overlapping work during recovery."""
    authorize(folder)
    api = mod.research
    own = {j["alpha"] for j in jobs if j["state"] == "complete"}
    recent = api.account(full=False, cutoff=catalog["cutoff"])
    if any(r["author"] != owner for r in recent.values()):
        raise PermissionError("Unexpected account in refreshed history")
    keys = {api.actual_key(r) for k,r in recent.items() if k not in own and r.get("type") == "REGULAR"}
    keys.discard(None)
    keys.update(settled_requests(folder, api))
    used = {k[0] for k in keys} if plan["experiment"] != "addition" else set()
    matches = []
    for j in jobs:
        if j["state"] == "planned":
            key = api.request_key(j["request"])
            if key in keys or key[0] in used:
                matches.append(j["id"])
    write(folder / "extension-refresh.json", dict(at=api.now(),cutoff=catalog["cutoff"],
          recent=list(recent.values()),conflicts=matches))
    return matches


def test_blocks(folder, mod, plan, owner, catalog, blocked, assignments, *, continuation=None):
    jobs, first = continuation or ([], 0)
    until = seconds(plan["drain"])
    history = {mod.research.actual_key(r): k for k, r in catalog.items()} | blocked
    measured = {(r["settings"]["universe"], name) for r in catalog.values()
                for name in input_names(r["regular"]["code"])}
    disposition = "completed"
    interrupted = False
    try:
        if not assignments:
            return "no_pairs"
        if continuation is None:
            if time.time() + 155 >= until or mod.dispatch.stopped():
                return "cutoff"
            authorize(folder)
            waiting = mod.register(jobs, history, [folder / "extension-batch.json"], account_details=catalog)
            if waiting or [j["id"] for j in jobs] != [r["id"] for r in assignments]:
                raise RuntimeError("Registration changed the paired design")
        for index in range(first, len(jobs), 2):
            group = jobs[index:index+2]
            if not (continuation and index == first):
                if time.time() + 155 >= until or mod.dispatch.stopped():
                    disposition = "cutoff"
                    break
                if not all(j["state"] == "planned" for j in group):
                    continue
                authorize(folder)
                mod.fill_slots(jobs, {j["id"] for j in group}, None, 2, until - 140, measured=measured)
            try:
                drain_pair(folder, mod, jobs)
            except RuntimeError as error:
                interrupted = pause_on_read(folder, mod, jobs, index, error)
                raise
            if any(j["state"] in {"throttled", "quota_stop", "planned", "receipt_mismatch"}
                   or mod.authentication_rejection(j) for j in group):
                disposition = "dispatch_paused"
            for j in group:
                if j["state"] != "complete":
                    continue
                if time.time() + 45 >= until or mod.dispatch.stopped():
                    disposition = "cutoff"
                    break
                authorize(folder)
                measure(folder, mod, j, owner)
                snapshot(mod, jobs, "screening")
            report(folder, assignments, jobs)
            if disposition != "completed":
                break
            if (continuation and index == first and index + 2 < len(jobs)
                    and time.time() + 155 < until and not mod.dispatch.stopped()
                    and recent_requests(folder, mod, owner, jobs, plan, read(folder / "consultant-history.json"))):
                disposition = "history_changed"
                break
            print(mod.research.now(), "Block", group[0]["block"], [j["state"] for j in group], flush=True)
            if not mod.dispatch.stopped() and time.time() + 90 < until:
                monitor_accepted(folder, mod.research, owner)
    finally:
        if not interrupted:
            for j in jobs:
                if j["state"] in {"planned", "throttled"} and not j.get("simulation"):
                    j.update(state="superseded", disposition="Paired study closed without another dispatch")
        snapshot(mod, jobs, "interrupted" if interrupted else "paused")
        report(folder, assignments, jobs)
    snapshot(mod, jobs, "completed" if disposition == "completed" else "paused")
    return disposition


def run(folder, mod, plan):
    owner, catalog, blocked, _ = ownership(folder, mod)
    authorize(folder)
    snapshot(mod, [], "opening")
    search = Search(folder, mod.research, catalog, plan)
    search.seen.update(blocked)
    assignments, flow = draw(search, plan["pairs"])
    write(folder / "extension-flow.json", dict(flow, at=mod.research.now()))
    write(folder / "extension-batch.json", assignments)
    result = test_blocks(folder, mod, plan, owner, catalog, blocked, assignments)
    write(folder / "extension-close.json", dict(at=mod.research.now(), outcome=result))


def resume(folder):
    """Read the original IDs before continuing the original preregistered order."""
    ticket = authorize(folder)
    with (folder / "campaign.lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        mod = worker(folder)
        original, plan, jobs, batch, index = resume_state(folder, mod, ticket)
        prior = read(folder / "browser-cleanup.json")
        exit_check = verify_previous_exit(folder, original, prior)
        history = read(folder / "consultant-history.json")
        account = history["account"]
        start = dict(pid=os.getpid(), startedAt=mod.research.now(), binding=plan["binding"], action="resume")
        write(folder / "extension-resume.json", dict(previous=original, cleanup=prior, exitCheck=exit_check,
              start=start, checkpoint=read(folder / "checkpoint.json"), jobs=jobs))
        write(folder / "worker.json", start)
        write(folder / "browser-cleanup.json", dict(closed=False, startedAt=start["startedAt"]))

        def proceed():
            authorize(folder)
            if mod.research.get("/users/self")["body"]["id"] != account:
                raise PermissionError("Study account changed")
            catalog = {r["id"]:r for r in history["rows"]}
            outcome = test_blocks(folder, mod, plan, account, catalog, {}, batch, continuation=(jobs, index))
            write(folder / "extension-close.json", dict(at=mod.research.now(), outcome=outcome))

        connected(folder, mod, on_ready=proceed)
        last = read(folder / "browser-cleanup.json", {})
        if not last.get("closed") or last.get("remaining") != 0 or last == prior:
            raise RuntimeError("Review recovery page closure")


def main(args):
    folder = args.folder.resolve()
    if getattr(args, "resume", False):
        if any((args.question, args.prediction, args.reject)):
            raise ValueError("Continuation uses only the recorded plan")
        return resume(folder)
    t = authorize(folder)
    if (t["slots"] != 2 or not 1 <= args.pairs <= 20 or not 0 < args.threshold < 1
            or not all(s and s.strip() for s in (args.question, args.prediction, args.reject))):
        raise ValueError("Declare a paired test, a positive development gap and a rejection condition")
    experiment = getattr(args, "experiment", "addition")
    comparison = ("固定三信号及交易设置，只将衰减从 8 改为 12，比较普通和可投资换手、收益、初筛及 Test 时段表现。"
                  if experiment == "decay" else
                  "每组在相同交易设置下增加一个信号，比较与开局名单的最高相关、可投资收益、夏普和换手。")
    if experiment == "weight":
        comparison = "两条基础信号保持单位权重，仅第三条来源的系数取 0、0.5 或 1，比较可投资收益、换手和与开局名单的最高相关。"
    if experiment == "neutral":
        comparison = "固定三信号、等权和衰减 8，行业中性化改为子行业中性化，比较子股票池夏普、门槛、余量、初筛、收益及共存。"
    if experiment == "market":
        comparison = "固定等权三信号和衰减 8，行业中性化改为市场中性化，比较可投资收益、风险、子股票池表现及共存。"
    plan = dict(binding={k:t[k] for k in ("cycle", "version", "executor")}, slots=2,
                question=args.question, prediction=args.prediction, rejectIf=args.reject,
                comparison=comparison, experiment=experiment,
                minSharpe=1.58, minConstrainedReturn=.02, dimensions=[2,3],
                drain=t["drain"], axis=args.axis, threshold=args.threshold, seed=t["ticket"], pairs=args.pairs)
    open_study(folder, t, plan, "extension-plan.json", run)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("question", nargs="?")
    cli.add_argument("prediction", nargs="?")
    cli.add_argument("reject", nargs="?")
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--experiment", choices=("addition", "decay", "weight", *GROUPINGS), default="addition")
    cli.add_argument("--pairs", type=int, default=12)
    cli.add_argument("--axis", choices=("overlap", "quality"), default="overlap")
    cli.add_argument("--threshold", type=float, default=.035)
    main(cli.parse_args())
