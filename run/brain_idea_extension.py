"""Paired marginal tests of adding a signal or changing decay for a fixed formula."""
import argparse
from collections import Counter
from itertools import combinations
from math import isfinite
from pathlib import Path
from statistics import median
import time

from brain_consultant import decision
from brain_formula_preflight import input_names, inspect_request
from brain_idea_opening import read, write
from brain_idea_report_probe import authorize, monitor_accepted, open_study, ownership, seconds, snapshot
from brain_idea_search import Search, combine, trading
from brain_v5_catalog import scenarios
from brain_v5_research import precheck
from brain_v5_runtime import current_trial
from brain_v5_selection import register

ADDITION = ("base", "third")
DECAY = ("standard", "longer")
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


def draw(search, count):
    plan = search.plan
    pool = extensions(search.pool, plan["axis"], plan["threshold"])
    old = set(search.seen)
    decay = plan.get("experiment") == "decay"
    prior_formulas = {k[0] for k in old if k} if decay else set()
    used, chosen, skipped = set(), [], Counter()
    flip = int(plan["seed"][-1], 16) % 2
    for group in pool:
        ids = group[3][1]
        if used.intersection(ids):
            skipped["repeatedSource"] += 1
            continue
        form = decay_pair if decay else prepare_pair
        pair = form(search, group, len(chosen)//2 + 1)
        requests = [dict(type="REGULAR", regular=row["formula"],
                         settings=search.api.BASE_SETTINGS | row["settings"]) for row in pair]
        keys = {search.api.request_key(r) for r in requests}
        if decay and any(k[0] in prior_formulas for k in keys):
            skipped["priorFormula"] += 1
            continue
        if len(keys) != 2 or old.intersection(keys):
            skipped["priorRequest"] += 1
            continue
        if any(inspect_request(r)["errors"] for r in requests):
            skipped["invalid"] += 1
            continue
        if (len(chosen)//2 + flip) % 2:
            pair.reverse()
        chosen.extend(pair)
        used.update(ids)
        old.update(keys)
        if decay:
            prior_formulas.update(k[0] for k in keys)
        if len(chosen) == count*2:
            break
    register(chosen)
    precheck(chosen, [], search.api.BASE_SETTINGS)
    return chosen, dict(possible=len(pool), excluded=dict(skipped), groups=len(chosen)//2,
                        distinctSources=len(used), firstExtended=bool(flip))


def number(value):
    return value if type(value) in (float, int) and isfinite(value) else None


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
    if job["arm"] in DECAY:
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
        elif (left["settings"] != right["settings"] or len(left["benchmarks"]) != 2
              or len(right["benchmarks"]) != 3 or not set(left["benchmarks"]) < set(right["benchmarks"])):
            raise ValueError("Only the added source may differ")
        base, extra = left["outcome"], right["outcome"]
        diff = {}
        for metric in IS + (TEST if arms == DECAY else ()):
            if base.get(metric) is not None and extra.get(metric) is not None:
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


def report(folder, assignments, jobs):
    config = read(folder / "extension-plan.json", {})
    arms = DECAY if config.get("experiment") == "decay" else ADDITION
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
    results = paired(entries, arms)
    metrics = {}
    for key in IS + (TEST if arms == DECAY else ()):
        series = [r["change"][key] for r in results if key in r["change"]]
        metrics[key] = dict(measured=len(series), median=median(series) if series else None,
                            higher=sum(x>0 for x in series), lower=sum(x<0 for x in series))
    summary = dict(groups=len(results), metrics=metrics, comparisonUniverse=len(opening),
                   **{k:contrast(results,k,arms) for k in ("numeric","coexistence","initial")})
    write(folder / "extension-results.json", dict(summary=summary,pairs=results))
    return summary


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


def test_blocks(folder, mod, plan, owner, catalog, blocked, assignments):
    jobs = []
    until = seconds(plan["drain"])
    history = {mod.research.actual_key(r): k for k, r in catalog.items()} | blocked
    measured = {(r["settings"]["universe"], name) for r in catalog.values()
                for name in input_names(r["regular"]["code"])}
    disposition = "completed"
    try:
        if not assignments:
            return "no_pairs"
        if time.time() + 155 >= until or mod.dispatch.stopped():
            return "cutoff"
        authorize(folder)
        waiting = mod.register(jobs, history, [folder / "extension-batch.json"], account_details=catalog)
        if waiting or [j["id"] for j in jobs] != [r["id"] for r in assignments]:
            raise RuntimeError("Registration changed the paired design")
        for index in range(0, len(jobs), 2):
            group = jobs[index:index+2]
            if time.time() + 155 >= until or mod.dispatch.stopped():
                disposition = "cutoff"
                break
            if not all(j["state"] == "planned" for j in group):
                continue
            authorize(folder)
            mod.fill_slots(jobs, {j["id"] for j in group}, None, 2, until - 140, measured=measured)
            drain_pair(folder, mod, jobs)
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
            print(mod.research.now(), "Block", group[0]["block"], [j["state"] for j in group], flush=True)
            if not mod.dispatch.stopped() and time.time() + 90 < until:
                monitor_accepted(folder, mod.research, owner)
    finally:
        for j in jobs:
            if j["state"] in {"planned", "throttled"} and not j.get("simulation"):
                j.update(state="superseded", disposition="Paired study closed without another dispatch")
        snapshot(mod, jobs, "paused")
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


def main(args):
    folder = args.folder.resolve()
    t = authorize(folder)
    if (t["slots"] != 2 or not 1 <= args.pairs <= 20 or not 0 < args.threshold < 1
            or not all(s.strip() for s in (args.question, args.prediction, args.reject))):
        raise ValueError("Declare a paired test, a positive development gap and a rejection condition")
    experiment = getattr(args, "experiment", "addition")
    comparison = ("固定三信号及交易设置，只将衰减从 8 改为 12，比较普通和可投资换手、收益、初筛及 Test 时段表现。"
                  if experiment == "decay" else
                  "每组在相同交易设置下增加一个信号，比较与开局名单的最高相关、可投资收益、夏普和换手。")
    plan = dict(binding={k:t[k] for k in ("cycle", "version", "executor")}, slots=2,
                question=args.question, prediction=args.prediction, rejectIf=args.reject,
                comparison=comparison, experiment=experiment,
                minSharpe=1.58, minConstrainedReturn=.02, dimensions=[2,3],
                drain=t["drain"], axis=args.axis, threshold=args.threshold, seed=t["ticket"], pairs=args.pairs)
    open_study(folder, t, plan, "extension-plan.json", run)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("question")
    cli.add_argument("prediction")
    cli.add_argument("reject")
    cli.add_argument("--experiment", choices=("addition", "decay"), default="addition")
    cli.add_argument("--pairs", type=int, default=12)
    cli.add_argument("--axis", choices=("overlap", "quality"), default="overlap")
    cli.add_argument("--threshold", type=float, default=.035)
    main(cli.parse_args())
