"""Can the bottom pressure quintile predict returns within the middle volatility group?"""
from ml_panel import SETTINGS, inspect_request


def features():
    return {"all": ("vwap / close", "全天成交均价相对收盘价"),
            "late": ("avg_vwap_last_half / close", "后半成交量时段成交均价相对收盘价")}


def branch(feature, target, shape, period=378):
    if target not in ("ranked","payoff") or shape not in ("line","step","middle","fixed"):
        raise ValueError((target,shape))
    raw = ["riskpos = rank(ts_mean(returns * returns, 20))",
           f"presspos = rank({feature}) + 0 * riskpos",
           "continuousval = presspos - 0.5",
           "quotediff = rank(implied_volatility_call_20 - implied_volatility_put_20)",
           "anchorpoint = if_else(is_nan(quotediff), 0.5, quotediff) - 0.5"]
    if shape == "fixed":
        return ";\n".join(raw+["anchorpoint + continuousval"])
    value = "ts_product(1 + returns, 5)"
    # Scaling the anchor sets the units of the prediction, independent of realized price fluctuations.
    if target == "ranked":
        raw.extend(["priorval = 0.008 * anchorpoint",f"revealed = rank({value}) - 0.5"])
    else:
        raw.extend(["priorval = 0.0016 * anchorpoint",f"revealed = normalize({value})"])
    raw.extend(["errorval = ts_delay(revealed, 1) - ts_delay(priorval, 7)",
                "pastx = ts_delay(continuousval, 7) + 0 * errorval",
                f"sxx = ts_mean(group_mean(pastx * pastx, 1, market), {period}) + 0.015",
                f"sxy = ts_mean(group_mean(pastx * errorval, 1, market), {period})"])
    if shape == "line":
        return ";\n".join(raw + ["priorval + continuousval * sxy / sxx"])
    raw.append("thresholdval = if_else(presspos < 0.2, -0.8, 0.2)")
    if shape == "middle":
        raw.append("kinkval = if_else(riskpos < 0.4, 0, if_else(riskpos < 0.7, thresholdval, 0))")
    else:
        raw.append("kinkval = thresholdval")
    raw.extend(["pastz = ts_delay(kinkval, 7) + 0 * pastx",
                f"szz = ts_mean(group_mean(pastz * pastz, 1, market), {period}) + 0.015",
                f"sxz = ts_mean(group_mean(pastx * pastz, 1, market), {period})",
                f"szy = ts_mean(group_mean(pastz * errorval, 1, market), {period})",
                "determinantval = sxx * szz - sxz * sxz",
                "priorval + (continuousval * (sxy * szz - szy * sxz) + kinkval * (szy * sxx - sxy * sxz)) / determinantval"])
    return ";\n".join(raw)


def arms():
    result=[]
    for key,(expr,label) in features().items():
        cases = [(k,s) for k in ("ranked","payoff") for s in ("middle","line","step")]
        for target,shape in cases+[("ranked","fixed")]:
            code = branch(expr,target,shape)
            req = dict(type="REGULAR",settings=dict(SETTINGS,decay=6),regular=code)
            errors = inspect_request(req)["errors"]
            if errors:
                raise ValueError(errors)
            name = key+"_"+(target+"_"+shape if shape!="fixed" else "fixed")
            result.append(dict(arm=name,characteristic=label,request=req))
    return result


def contrasts(columns):
    for key in features():
        for target in ("ranked","payoff"):
            start = key+"_"+target+"_"
            for left,right in [("middle","line"),("middle","step"),("step","line"),
                               ("middle","fixed"),("line","fixed")]:
                a=start+left
                b=key+"_fixed" if right=="fixed" else start+right
                if a in columns and b in columns:
                    yield a,b
        for shape in ("middle","line","step"):
            a,b = key+"_payoff_"+shape,key+"_ranked_"+shape
            if a in columns and b in columns:
                yield a,b
