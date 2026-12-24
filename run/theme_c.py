"""The Theme-specific selection and guarded boundaries of a C execution."""
from pathlib import Path
import re
from urllib.parse import urlsplit

import brain_theme as theme
from theme_continuous_runtime import authorize, wq_runtime
from receipts import check_theme


LIVE = {"sending", "uncertain", "running", "awaiting_detail"}
UNCERTAIN = {"sending", "uncertain"}
RESERVED_ASSIGNMENTS = {"cap", "eps", "sales"}


def catalog_body(receipt):
    if receipt.get("path") != theme.CATALOG:
        raise ValueError("Expected the account Theme catalog")
    theme.instant(receipt["at"])
    return theme.refresh(lambda _: receipt)


def round_catalog(folder, get):
    """The first successful authorized read is the round's evidence."""
    authorize(folder, "study")
    path = Path(folder) / "theme-catalog.json"
    if path.exists():
        receipt = wq_runtime.read(path)
        catalog_body(receipt)
        return receipt
    receipt = get(theme.CATALOG)
    catalog_body(receipt)
    wq_runtime.write(path, receipt)
    return receipt


def market_plan(catalog, choices, at):
    themes = catalog_body(catalog)
    if theme.instant(catalog["at"]) > theme.instant(at):
        raise ValueError("Theme catalog is later than market selection")
    return theme.plan(themes, choices, at)


def register(folder, proposal, catalog, choices, theme_id, at):
    binding = authorize(folder, "study")
    theme.validate_fields(proposal)
    market = theme.bind(market_plan(catalog, choices, at)["markets"],
                        proposal["request"], theme_id)
    return dict(proposal, binding=binding, themeId=theme_id, themeMarket=market,
                registeredAt=at, state="queued")


def token_position(code, token):
    start = token.start()
    line = code.count("\n", 0, start) + 1
    column = start - code.rfind("\n", 0, start)
    return f"{line}:{column}"


def scoped_issue(request, field_types):
    """Reject confirmed syntax, name and direct VECTOR input errors."""
    code = request["regular"]
    matches = theme.tokens(code)
    tokens = [token[0] for token in matches]
    for left, right in zip(matches, matches[1:]):
        if left[0] == right[0] == ";":
            return f"empty_statement:{token_position(code, right)}"
    assignments = set()
    for i, token in enumerate(matches[:-1]):
        if (token.lastgroup == "name" and (i == 0 or tokens[i - 1] == ";")
                and tokens[i + 1] == "="):
            name = token[0]
            if name in RESERVED_ASSIGNMENTS:
                return f"reserved_assignment:{name}:{token_position(code, token)}"
            assignments.add(name)
    for i, name in enumerate(tokens):
        if name != "ts_backfill" or tokens[i + 1:i + 2] != ["("]:
            continue
        arg = i + 2
        if tokens[arg:arg + 2] == ["x", "="]:
            arg += 2
        if arg + 1 >= len(tokens) or tokens[arg + 1] not in {",", ")"}:
            continue
        field = tokens[arg]
        if field not in assignments and field_types.get(field) == "VECTOR":
            return "vector_requires_reduction:" + field
    return None


def ready(folder, jobs, measured, get, at):
    """Use historical coverage logic and the current C allocation."""
    binding = authorize(folder, "study")
    slots = wq_runtime.read(Path(folder) / "slot-allocation.json")["slots"]
    live = [j for j in jobs if j["state"] in LIVE]
    if not slots or any(j["state"] in UNCERTAIN for j in live):
        return [], {}
    queued = [j for j in jobs if j["state"] == "queued"]
    if any(j["binding"] != binding for j in queued + live):
        raise ValueError("Job binding does not match C")
    catalog = wq_runtime.read(Path(folder) / "theme-catalog.json")
    projected = [dict(id=j["id"], request=j["request"], binding=j["themeMarket"])
                 for j in queued]
    selected, hold = theme.select(projected, live, measured, get, min(2, slots),
                                  catalog_body(catalog), at, preflight=scoped_issue)
    selected_ids = {j["id"] for j in selected}
    return [j for j in queued if j["id"] in selected_ids], hold


def before_dispatch(folder, job, jobs, choices):
    """Call after checkpointing the send intent, immediately before POST."""
    if job["state"] != "sending":
        raise ValueError("Persist the simulation intent first")
    folder = Path(folder)
    others = [j for j in jobs if j["id"] != job["id"] and j["state"] in LIVE]
    slots = wq_runtime.read(folder / "slot-allocation.json")["slots"]
    if len(others) >= min(2, slots) or any(j["state"] in UNCERTAIN for j in others):
        raise ValueError("No free C simulation slot")
    catalog = wq_runtime.read(folder / "theme-catalog.json")
    started = theme.instant(job["requestStartedAt"])
    if theme.instant(catalog["at"]) >= started:
        raise ValueError("Theme catalog must precede the simulation")
    markets = market_plan(catalog, choices, started)["markets"]
    if theme.bind(markets, job["request"], job["themeId"]) != job["themeMarket"]:
        raise ValueError("Theme scope changed before dispatch")
    if authorize(folder, "dispatch") != job["binding"]:
        raise ValueError("Job binding does not match C")


def before_settle(folder, job, path):
    """Limit settlement to a bound accepted simulation and its own detail."""
    dispatch = job.get("dispatch") or {}
    simulation = urlsplit((dispatch.get("headers") or {}).get("location") or "").path
    if (dispatch.get("status") != 201 or simulation != job.get("simulation")
            or not re.fullmatch(r"/simulations/[A-Za-z0-9_-]+", simulation)):
        raise ValueError("Settlement requires the original accepted simulation")
    if job["state"] == "awaiting_detail":
        progress = job.get("progress") or {}
        alpha = job.get("alpha", "")
        if (progress.get("status") != 200 or progress.get("path") != simulation
                or (progress.get("body") or {}).get("alpha") != alpha
                or not re.fullmatch(r"[A-Za-z0-9_-]+", alpha) or path != "/alphas/" + alpha):
            raise ValueError("Settlement requires the simulation's own Alpha")
    elif job["state"] != "running" or path != simulation:
        raise ValueError("Outside the accepted settlement path")
    if authorize(folder, "settle") != job["binding"]:
        raise ValueError("Job binding does not match C")


def check_target(job, catalog, admitted_at):
    """Apply the same target-ID test used at C reconciliation."""
    catalog_body(catalog)
    if theme.instant(catalog["at"]) >= theme.instant(job["requestStartedAt"]):
        raise ValueError("Theme catalog must precede the simulation")
    if job["detail"].get("id") != job["alpha"]:
        raise ValueError("Different Alpha detail")
    check_theme(job, catalog, theme.instant(admitted_at))


def before_admit(folder, job, admitted_at):
    """Call under the shared reserve lock just before writing the row."""
    if job["state"] != "complete" or job["role"] != "candidate":
        raise ValueError("Only a completed candidate can be admitted")
    catalog = wq_runtime.read(Path(folder) / "theme-catalog.json")
    check_target(job, catalog, admitted_at)
    if authorize(folder, "admit") != job["binding"]:
        raise ValueError("Job binding does not match C")
