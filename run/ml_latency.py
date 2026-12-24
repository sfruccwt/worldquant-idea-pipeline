"""Compare a daily refitted return model under two information and execution schedules."""
from urllib.parse import urlencode

from discovery_book import read, save
from ml_markets import field_summary, menu
from ml_panel import SETTINGS, inspect_request

SOURCES = {"gap": ("vwap / close", {"vwap", "close"}),
           "open": ("open / close", {"open", "close"}),
           "loss": ("-returns", set())}
VARIANTS = ("joint", "base", "fixed")


def delay_scope(folder, binding, allowed, api):
    path = folder / "delay-scope.json"
    if path.exists():
        data = read(path)
        if data["binding"] != binding:
            raise ValueError("Different survey")
        return data
    data = dict(binding=binding, fields={})
    if not allowed("study"):
        return data
    answer = api("/simulations", "OPTIONS")
    data["options"] = answer
    save(path, data)
    if answer.get("status") != 200:
        return data
    config = menu(answer["body"]).get("USA", {})
    data["menu"] = config
    save(path, data)
    if ("TOP3000" not in config.get("universe", []) or "INDUSTRY" not in config.get("neutralization", [])
            or not {0, 1}.issubset(config.get("delay", []))):
        return data
    for delay in (0, 1):
        if not allowed("study"):
            break
        query = urlencode(dict(instrumentType="EQUITY", region="USA", delay=delay,
                               universe="TOP3000", limit=50, offset=0, **{"dataset.id": "pv1"}))
        reply = api("/data-fields?" + query)
        data["fields"][str(delay)] = dict(reply=reply, definitions=field_summary(reply))
        save(path, data)
        if reply["status"] != 200:
            break
    return data


def permitted(scope):
    common = []
    for delay in ("0", "1"):
        entry = scope["fields"].get(delay, {})
        if entry.get("reply", {}).get("status") != 200:
            return []
        common.append({k for k, v in entry["definitions"].items() if v["type"] == "MATRIX"})
    fields = common[0] & common[1]
    return [k for k, (_, needed) in SOURCES.items() if (needed | {"returns", "volume"}) <= fields]


def moment(pair):
    return f"ts_mean(group_mean({pair}, 1, market), 378)"


def formula(source, delay, mode):
    if delay not in (0, 1) or mode not in VARIANTS:
        raise ValueError("Unknown schedule or predictor")
    sig = SOURCES[source][0]
    lines = [f"prscore = rank({sig}) - 0.5",
             "volscore = rank(volume / ts_delay(ts_mean(volume, 20), 1)) - 0.5",
             "xx = prscore + 0 * volscore"]
    if mode != "base":
        lines.append("zz = 3 * xx * volscore")
    def finish(pred):
        return ";\n".join([*lines, pred])
    if mode == "fixed":
        return finish("xx + zz")
    lag = 1 + 3 + delay
    lines += ["payoff = ts_delay(rank(group_neutralize(ts_product(1 + returns, 3), industry)) - 0.5, 1)",
              f"oldx = ts_delay(xx, {lag}) + 0 * payoff",
              f"momxx = {moment('oldx * oldx')} + 0.008", f"momxy = {moment('oldx * payoff')}"]
    if mode == "base":
        return finish("xx * momxy / momxx")
    lines += [f"oldz = ts_delay(zz, {lag}) + 0 * payoff",
              f"momzz = {moment('oldz * oldz')} + 0.008", f"momxz = {moment('oldx * oldz')}",
              f"momzy = {moment('oldz * payoff')}",
              "bmain = momxy * momzz - momzy * momxz", "bactivity = momzy * momxx - momxy * momxz"]
    return finish("(bmain * xx + bactivity * zz) / (momxx * momzz - momxz * momxz)")


def delay_arms(available):
    arms = []
    for source in available:
        for mode in VARIANTS:
            for d in (0, 1):
                req = dict(type="REGULAR", regular=formula(source, d, mode),
                           settings=dict(SETTINGS, delay=d))
                errors = inspect_request(req)["errors"]
                if errors:
                    raise ValueError(errors)
                arms.append(dict(arm=f"{source}_{d}_{mode}", request=req))
    return arms


def delay_contrasts(names):
    for source in SOURCES:
        for d in (0, 1):
            for other in ("base", "fixed"):
                pair = (f"{source}_{d}_joint", f"{source}_{d}_{other}")
                if set(pair) <= set(names):
                    yield pair
        for mode in VARIANTS:
            pair = (f"{source}_0_{mode}", f"{source}_1_{mode}")
            if set(pair) <= set(names):
                yield pair


def volume_catalog(folder, binding, allowed, api):
    """Check whether the timing comparison can later cover short-sale activity."""
    source = read(folder / "delay-scope.json", {})
    path = folder / "volume-scope.json"
    if (path.exists() or source.get("binding") != binding or not source.get("fields")
            or any(item["reply"]["status"] != 200 for item in source["fields"].values())):
        return
    data = dict(binding=binding, rows=[])
    for dataset in ("shortinterest36", "us_short_sale", "institutions20", "shortinterest43"):
        for delay in (1, 0):
            if not allowed("study"):
                return
            query = urlencode(dict(instrumentType="EQUITY", region="USA", delay=delay,
                                   universe="TOP3000", limit=50, offset=0, **{"dataset.id":dataset}))
            receipt = api("/data-fields?" + query)
            data["rows"].append(dict(dataset=dataset, delay=delay, reply=receipt))
            save(path, data)
            if receipt["status"] not in (200, 404):
                return
