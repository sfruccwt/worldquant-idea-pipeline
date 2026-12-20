"""Measured Theme controls, including unsuccessful predictions."""
from collections import defaultdict
from math import sqrt
from statistics import correlation, mean, stdev

from brain_theme import ET, instant
from brain_theme_research import formula_key, same_run


def request_key(request):
    return formula_key(dict(regular={"code": request["regular"]}, settings=request["settings"]))


def controls(runs, history, account, output, read):
    """Keep every fixed setting and the original prediction alongside the measurement."""
    folders = {(g["start"], g["version"]): g["folder"]
               for event in history if (g := event.get("release"))}
    records = {}
    for run in runs:
        if not run.get("end") or not run.get("sameVersion"):
            continue
        folder = folders.get((run["start"], run["version"]))
        if not folder:
            continue
        jobs = read(output / folder / "results-state.json", [])
        for job in jobs:
            proposal = run["proposals"].get(job["id"])
            d = job.get("detail")
            if (not d or not proposal or job.get("origin") != run["origin"]
                    or proposal["request"] != job["request"]
                    or not same_run(job, d, run["start"], run["end"], account)):
                continue
            records[d["id"]] = observation(folder, job, proposal)
    return records


def observation(folder, job, proposal):
    d = job["detail"]
    metrics = d["is"]
    return dict(
        folder=folder, id=job["id"], role=job["role"], completedAt=job["completedAt"],
        title=proposal.get("title"), prediction=proposal["prediction"],
        thesis=proposal["thesis"], controlAlpha=proposal.get("controlAlpha"),
        changedSetting=proposal.get("changedSetting"),
        comparison=proposal["thesis"]["comparison"], rejectIf=proposal["thesis"]["rejectIf"],
        binding=proposal["binding"], request=job["request"], settings=d["settings"],
        outcome=job["state"], quality=job.get("quality"),
        warnings=job["progress"]["body"].get("message"),
        sharpe=metrics.get("sharpe"), fitness=metrics.get("fitness"),
        longCount=metrics.get("longCount"), shortCount=metrics.get("shortCount"),
        turnover=metrics.get("turnover"), bookSize=metrics.get("bookSize"),
        checks=[c for c in metrics["checks"] if c["name"] in
                ("LOW_SHARPE", "LOW_FITNESS", "LOW_SUB_UNIVERSE_SHARPE",
                 "LOW_2Y_SHARPE", "IS_LADDER_SHARPE")])



def recent_requests(records, when):
    """Return measured requests from today's ET session. Field keys enforce scope."""
    day = instant(when).astimezone(ET).date()
    return [r["request"] for r in records.values()
            if instant(r["completedAt"]).astimezone(ET).date() == day]


def check_comparison(proposal, records):
    alpha = proposal.get("controlAlpha")
    change = proposal.get("changedSetting")
    if alpha is None and change is None:
        return
    ref = records.get(alpha)
    if not ref or proposal["role"] != "candidate":
        raise ValueError("A measured control is required for this candidate")
    old, new = ref["request"], proposal["request"]
    a, b = old["settings"], new["settings"]
    same_code = request_key(old)[0] == request_key(new)[0]
    if change == "market":
        case = proposal["thesis"].get("marketCase")
        if not isinstance(case, str) or not case.strip():
            raise ValueError("Explain when the original mechanism should apply in this market")
        if (not same_code or old["type"] != new["type"] or a.keys() != b.keys()
                or a["region"] == b["region"]
                or any(a[k] != b[k] for k in a if k not in {"region", "universe"})):
            raise ValueError("Keep the original formula and trading settings for a new region")
    elif change is not None:
        if (change not in {"neutralization", "truncation", "decay"} or not same_code
                or a.keys() != b.keys() or {k for k in a if a[k] != b[k]} != {change}):
            raise ValueError("Keep the formula and change only the declared trading setting")
    elif a != b or same_code:
        raise ValueError("A signal comparison needs the same settings and a different formula")


def comparison(proposal, records):
    """Show measured differences. Platform verdicts remain authoritative."""
    alpha = proposal["controlAlpha"]
    base = records[alpha]
    observed = proposal["detail"]["is"]

    def diff(x, y):
        return round(x-y, 8) if isinstance(x, (float, int)) and isinstance(y, (float, int)) else None

    def checks(rows):
        return {(r["name"], r.get("year"), r.get("startDate"), r.get("endDate")): r.get("value")
                for r in rows if r["name"] in
                ("LOW_SUB_UNIVERSE_SHARPE", "LOW_2Y_SHARPE", "IS_LADDER_SHARPE")}

    new = checks(observed["checks"])
    prior = checks(base["checks"])
    comparable = [dict(name=k[0], year=k[1], startDate=k[2], endDate=k[3],
                       delta=diff(new[k], prior[k])) for k in new if k in prior]
    if proposal.get("changedSetting") == "market":
        def market(settings, row):
            return dict(region=settings["region"], universe=settings["universe"],
                        sharpe=row.get("sharpe"), fitness=row.get("fitness"),
                        checks=[c for c in row["checks"] if c["name"] in {
                            "LOW_SHARPE", "LOW_FITNESS", "LOW_SUB_UNIVERSE_SHARPE",
                            "LOW_2Y_SHARPE", "IS_LADDER_SHARPE"}])

        return dict(controlAlpha=alpha, changedSetting="market",
                    source=market(base["settings"], base),
                    local=market(proposal["detail"]["settings"], observed))
    return dict(controlAlpha=alpha, changedSetting=proposal.get("changedSetting"),
                sharpe=diff(observed.get("sharpe"), base.get("sharpe")),
                fitness=diff(observed.get("fitness"), base.get("fitness")),
                turnover=diff(observed.get("turnover"), base.get("turnover")),
                longCount=diff(observed.get("longCount"), base.get("longCount")),
                shortCount=diff(observed.get("shortCount"), base.get("shortCount")),
                checks=comparable)


def paired_windows(x, y, start, end):
    """Adapt the V5 paired study to local daily PnL, using common dates only."""
    dates = sorted(d for d in x.keys() & y.keys() if start <= d <= end)
    def segment(days):
        row = dict(days=len(days))
        if len(days) < 500:
            return row
        a, b = [x[d] for d in days], [y[d] for d in days]
        sx, sy = stdev(a), stdev(b)
        equal = [(u+v)/2 for u, v in zip(a, b)]
        volatility = stdev(equal)
        rho = correlation(a, b) if sx and sy else None
        left = sqrt(252)*mean(a)/sx if sx else None
        right = sqrt(252)*mean(b)/sy if sy else None
        row.update(r=rho, annualized=[left, right],
                   equalCapital=sqrt(252)*mean(equal)/volatility if volatility else None)
        # Slopes at zero weight after normalizing both series to unit volatility.
        row["addRightToLeft"] = right-rho*left if rho is not None else None
        row["addLeftToRight"] = left-rho*right if rho is not None else None
        return row

    annual = defaultdict(float)
    for d in dates:
        annual[d[:4]] += x[d] - y[d]
    def trailing(years):
        return segment([d for d in dates if int(d[:4]) >= int(end[:4])-years+1])

    split = (int(start[:4]) + int(end[:4])) // 2
    return dict(full=segment(dates), early=segment([d for d in dates if int(d[:4]) <= split]),
                late=segment([d for d in dates if int(d[:4]) > split]),
                lastTwoYears=trailing(2), lastThreeYears=trailing(3), lastFourYears=trailing(4),
                yearsAhead=sum(v > 0 for v in annual.values()), yearsObserved=len(annual))


def pair_study(item, records, curve):
    left, right = item["left"], item["right"]
    if not item["question"].strip() or left == right or left not in records or right not in records:
        raise ValueError("Specify two measured Alphas and a research question")
    a, b = records[left], records[right]
    keys = ("region", "universe", "delay", "startDate", "endDate", "simulationMode", "testPeriod")
    if (any(a["settings"][k] != b["settings"][k] for k in keys) or not a.get("bookSize")
            or a["bookSize"] != b.get("bookSize")):
        raise ValueError("Compare the same market, window, universe and book size")
    x, y = curve(left), curve(right)
    if not x or not y:
        return dict(left=left, right=right, status="missing_curve")

    def platform(record):
        return dict(sharpe=record.get("sharpe"), fitness=record.get("fitness"),
                    stability=[c for c in record.get("checks", [])
                               if c["name"] in ("IS_LADDER_SHARPE", "LOW_2Y_SHARPE")])

    return dict(left=left, right=right, status="measured",
                platform=dict(left=platform(a), right=platform(b)),
                windows=paired_windows(x, y, a["settings"]["startDate"], a["settings"]["endDate"]))
