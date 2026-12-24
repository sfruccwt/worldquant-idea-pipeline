"""Separate option quotes shared by a stock group from relative differences within that group."""
from ml_panel import SETTINGS, inspect_request


def groups():
    return {
        "fee": ("ts_mean(vec_avg(mean_loan_rate), 10)", "十日平均借券费率"),
        "clock": ("ts_mean(avg_vwap_last_half / close, 5)", "近五日后半成交量时段均价相对收盘价"),
        "use": ("ts_mean(vec_avg(loan_utilization_ratio_d1), 15)", "十五日可贷筹码使用率"),
        "activity": ("ts_mean(opt3_volumecallatm + opt3_volumeputatm, 20) / adv20",
                     "二十日平值期权成交张数相对股票成交股数"),
    }


MODES = ("split", "pooled", "fixed", "within", "between", "pressure")


def formula(proxy, mode, h=5, w=378, tenor=30, pressure="ts_mean(vwap / close, 3)"):
    if mode not in MODES:
        raise ValueError(mode)
    offset = h+2
    code = [f"stateval = rank({proxy})",
            f"displaceval = rank({pressure}) - 0.5",
            f"quoteval = rank(ts_backfill(implied_volatility_call_{tenor} - implied_volatility_put_{tenor}, 5)) - 0.5 + 0 * (stateval + displaceval)",
            "startval = 0.008 * displaceval + 0 * quoteval"]
    if mode == "pressure":
        return ";\n".join(code + ["startval"])
    if mode == "fixed":
        return ";\n".join(code + ["startval + 0.008 * quoteval"])
    code += [f"resultval = ts_delay(group_rank(vwap / ts_delay(vwap, {h}), industry) - 0.5, 1) - ts_delay(startval, {offset})"]
    if mode == "pooled":
        code += [f"pastval = ts_delay(quoteval, {offset}) + 0 * resultval",
                 f"payval = ts_mean(group_mean(pastval * resultval, 1, market), {w})",
                 f"squareval = ts_mean(group_mean(pastval * pastval, 1, market), {w})",
                 "startval + quoteval * payval / (squareval + 0.02)"]
        return ";\n".join(code)
    code += ['binsval = bucket(stateval, buckets="0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9")',
             "sharedval = group_mean(quoteval, 1, binsval)",
             "specificval = quoteval - sharedval",
             "maskval = 0 * resultval",
             f"innerold = ts_delay(specificval, {offset}) + maskval",
             f"outerold = ts_delay(sharedval, {offset}) + maskval"]
    for name, expr in [("aa","innerold * innerold"), ("bb","outerold * outerold"),
                       ("ab","innerold * outerold"), ("ay","innerold * resultval"),
                       ("by","outerold * resultval")]:
        reg = " + 0.01" if name in ("aa","bb") else ""
        code.append(f"mom{name} = ts_mean(group_mean({expr}, 1, market), {w}){reg}")
    code += ["detval = momaa * mombb - momab * momab"]
    parts = []
    if mode in ("within","split"):
        parts.append("specificval * (momay * mombb - momby * momab)")
    if mode in ("between","split"):
        parts.append("sharedval * (momby * momaa - momay * momab)")
    return ";\n".join(code + ["startval + (" + " + ".join(parts) + ") / detval"])


def arms():
    batch = []
    for name,(proxy,label) in groups().items():
        for mode in MODES:
            expr = formula(proxy,mode)
            req = dict(type="REGULAR",settings=dict(SETTINGS,decay=9),regular=expr)
            issues = inspect_request(req)["errors"]
            if issues:
                raise ValueError(issues)
            batch.append(dict(arm=name+"_"+mode,characteristic=label,request=req))
    return batch


def contrasts(columns):
    for name in groups():
        for a,b in [("split","pooled"),("split","fixed"),("pooled","fixed"),
                    ("split","within"),("split","between"),("within","pressure"),
                    ("between","pressure"),("split","pressure"),("fixed","pressure")]:
            x,z = name+"_"+a,name+"_"+b
            if x in columns and z in columns:
                yield x,z
