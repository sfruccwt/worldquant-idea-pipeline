"""Measured Theme controls from closed releases, including unsuccessful predictions."""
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
            metrics = d["is"]
            records[d["id"]] = dict(
                folder=folder, id=job["id"], role=job["role"], completedAt=job["completedAt"],
                title=proposal.get("title"), prediction=proposal["prediction"],
                comparison=proposal["thesis"]["comparison"], rejectIf=proposal["thesis"]["rejectIf"],
                binding=proposal["binding"], request=job["request"], settings=d["settings"],
                outcome=job["state"], quality=job.get("quality"),
                warnings=job["progress"]["body"].get("message"),
                sharpe=metrics.get("sharpe"), fitness=metrics.get("fitness"),
                checks=[c for c in metrics["checks"] if c["name"] in
                        ("LOW_SHARPE", "LOW_FITNESS", "LOW_SUB_UNIVERSE_SHARPE",
                         "LOW_2Y_SHARPE", "IS_LADDER_SHARPE")])
    return records


def recent_requests(records, when):
    """Return measured requests from today's ET session. Field keys enforce scope."""
    day = instant(when).astimezone(ET).date()
    return [r["request"] for r in records.values()
            if instant(r["completedAt"]).astimezone(ET).date() == day]


def check_comparison(proposal, records):
    alpha = proposal.get("controlAlpha")
    if alpha is None:
        return
    ref = records.get(alpha)
    if (not ref or proposal["role"] != "candidate"
            or ref["request"]["settings"] != proposal["request"]["settings"]):
        raise ValueError("An archived control needs the same market, window and trading settings")
    if request_key(ref["request"]) == request_key(proposal["request"]):
        raise ValueError("The prediction must differ from its control")
