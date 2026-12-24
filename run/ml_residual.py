"""Learn the conditional forecast error of a price and option prior on stocks, one date at a time."""
from itertools import product
from random import Random

from ml_panel import SETTINGS, inspect_request
from ml_shape import inputs as original_inputs
from discovery_search import detail_key


def inputs():
    groups = original_inputs()
    groups["volumeclock"] = [
        ("ts_mean(avg_vwap_last_half / close, 5)","后半成交量时段平均成交价相对收盘价的五日均值高"),
        ("ts_mean(avg_vwap_last_quarter / close, 5)","最后四分之一成交量时段平均成交价相对收盘价的五日均值高"),
        ("ts_mean(vwap_30m_pre_close_2 / close, 5)","末三十分钟成交均价相对收盘价的五日均值高")]
    return groups


def pressures():
    return [("vwap / close", "当日收盘低于成交均价"),
            ("(high - close) / (high - low)", "收盘在日内区间偏低"),
            ("vwap_30m_pre_close_2 / close", "收盘低于最后半小时成交均价"),
            ("ts_mean(vwap / close, 3)", "近三日收盘低于成交均价")]


def regression(option, pressure, subject, horizon, window, fit=True, form='curve'):
    lines = [f"initialval = 0.008 * (rank({option}) + rank({pressure}) - 1)",
             f"pctl = rank({subject}) - 0.5"]
    if not fit:
        return ";\n".join(lines+["if_else(is_nan(pctl), NaN, initialval)"])
    if form not in ("line","curve"):
        raise ValueError(form)
    offset = horizon + 2
    lines.extend([f"outcome = ts_delay(group_rank(vwap / ts_delay(vwap, {horizon}), industry) - 0.5, 1)",
                  f"missval = outcome - ts_delay(initialval, {offset})",
                  "guardval = 0 * missval", "extent = abs(pctl)",
                  "smallpart = extent - pctl", "largepart = extent + pctl"])
    terms = ["small","large"]
    if form == "curve":
        lines.append("midpart = 1 - 2 * extent")
        terms.append("mid")
    for k in terms:
        lines.extend([f"{k}mass = ts_delay({k}part, {offset}) + guardval",
                      f"{k}pay = {k}mass * missval",
                      f"{k}fit = ts_mean(group_mean({k}pay, 1, market), {window}) / "
                      f"(ts_mean(group_mean({k}mass, 1, market), {window}) + 0.02)"])
    if form == "curve":
        lines.append("initialval + smallpart * smallfit + midpart * midfit + largepart * largefit")
    else:
        lines.append("initialval + (0.5 - pctl) * smallfit + (0.5 + pctl) * largefit")
    return ";\n".join(lines)


def pair(family, feature, press, term, h, w, form='curve'):
    x, meaning = feature
    p, pdesc = press
    quote = f"ts_backfill(implied_volatility_call_{term} - implied_volatility_put_{term}, 5)"
    controls = []
    for fit in (True, False):
        code = regression(quote,p,x,h,w,fit,form)
        req = dict(type="REGULAR",settings=dict(SETTINGS,decay=9),regular=code)
        report = inspect_request(req)
        if report["errors"]:
            raise ValueError(report)
        controls.append(req)
    meta = dict(algorithm="residual_curve",family=family,features=meaning,pressure=pdesc,form=form,
                optionDays=term,horizon=h,window=w,priorSlope=.008,massOffset=.02)
    return (*controls,meta)


PRIMARY = {"loans":"-ts_mean(vec_avg(loan_utilization_ratio_d1), 15)",
           "auction":"ts_mean(avg_vwap_to_last_price_ratio, 5)",
           "volumeclock":"ts_mean(avg_vwap_last_half / close, 5)"}


def proposals(trial, prior, limit=144):
    rng = Random(trial["ticket"])
    pools = {}
    for name,raw in inputs().items():
        options = list(product(raw, pressures(), (20,30,60,90,120)))
        rng.shuffle(options)
        if name in PRIMARY:
            first = next(e for e in options if e[0][0]==PRIMARY[name])
            options.remove(first)
            options.append(first)
        pools[name] = options
    queue, seen, paired = [], set(prior), set()
    while any(pools.values()) and len(queue)<limit:
        for name,pool in pools.items():
            if not pool or len(queue)>=limit:
                continue
            params=pool.pop()
            h,w = rng.choice((3,5)),rng.choice((252,378,504))
            matched = name not in paired
            if matched and params[0][0] == PRIMARY.get(name):
                h,w = 5,378
            forms = ["line","curve"] if matched else [rng.choice(("line","curve"))]
            choices = [pair(name,*params,h,w,form) for form in forms]
            if any(detail_key(model) in seen for model,_,_ in choices):
                continue
            paired.add(name)
            for model,base,meta in choices:
                if len(queue)>=limit:
                    break
                seen.add(detail_key(model))
                meta["pairedStart"] = matched
                queue.append(dict(request=model,ml=meta,controlCode=base["regular"],
                                  priorControl=prior.get(detail_key(base))))
    return queue
