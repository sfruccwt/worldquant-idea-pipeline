"""Fit two columns on the positions actually held and penalize changes in those exposures."""
from ml_panel import SETTINGS, inspect_request


def moves():
    return {
        "opening":("0.5 - rank((1 + returns) * open / close)","隔夜下跌"),
        "session":("rank(open / close) - 0.5","开盘至收盘下跌"),
        "auction":("rank(vwap / close) - 0.5","收盘相对成交均价偏低"),
    }


def durable():
    return {
        "earnings":("ts_delta(anl4_afv4_eps_mean, 63) / close","季度盈利预期修正"),
        "cash":("cashflow_op / cap","经营现金流收益率"),
        "options":("implied_volatility_call_60 - implied_volatility_put_60","六十日看涨看跌隐含波动率差"),
    }


def risk_code(event,slow,mode="stable",w=504,k=9,weight=4,penalty=.008):
    first=moves()[event][0]
    second=durable()[slow][0]
    rows=["daypart = "+first,
          "unusual = rank(volume / ts_delay(ts_mean(volume, 20), 1)) - 0.5",
          f"rapidval = ts_decay_linear(add(3 * daypart * unusual, 0, filter=true), {k})",
          f"slowval = ts_decay_linear(add(rank({second}) - 0.5, 0, filter=true), {k})"]
    if mode=="slow":
        return rows[-1].split(" = ",1)[1]
    if mode=="rapid":
        return ";\n".join(rows[:2]+[rows[2].split(" = ",1)[1]])
    if mode=="fixed":
        return ";\n".join(rows+["rapidval + slowval"])
    if mode not in ("stable","ordinary"):
        raise ValueError(mode)
    rows.extend(["pastret = ts_delay(group_rank(returns, industry) - 0.5, 1)",
                 "eligibleval = if_else(is_nan(pastret), 0, 1)",
                 "labelval = add(pastret, 0, filter=true)",
                 "exposea = ts_delay(rapidval, 3)",
                 "exposeb = ts_delay(slowval, 3)"])
    if mode=="stable":
        rows.extend([f"changea = {weight**.5:g} * ts_delta(exposea, 1)",f"changeb = {weight**.5:g} * ts_delta(exposeb, 1)"])
    for term,j,l in [("aa","a","a"),("bb","b","b"),("ab","a","b")]:
        block=f"expose{j} * expose{l}"
        if mode=="stable":
            block+=f" + change{j} * change{l}"
        extra=f" + {penalty:g}" if j==l else ""
        rows.append(f"fit{term} = ts_mean(group_mean({block}, eligibleval, market), {w}){extra}")
    for key in ("a","b"):
        rows.append(f"fit{key}y = ts_mean(group_mean(expose{key} * labelval, eligibleval, market), {w})")
    rows.extend(["betaone = fitay * fitbb - fitby * fitab","betatwo = fitby * fitaa - fitay * fitab",
                 "rapidval * betaone + slowval * betatwo"])
    return ";\n".join(rows)


def risk_request(event,slow,mode,**kw):
    req=dict(type="REGULAR",regular=risk_code(event,slow,mode,**kw),
             settings=dict(SETTINGS,decay=0))
    issues=inspect_request(req)["errors"]
    if issues:
        raise ValueError(issues)
    return req


def studies():
    return dict(opening="earnings",session="cash",auction="options")


def methods():
    return ("stable","ordinary","fixed","rapid","slow")


def timing_arms():
    return [dict(arm=f"{a}_{mode}",characteristic=moves()[a][1]+"与"+durable()[b][1],
                 request=risk_request(a,b,mode))
            for a,b in studies().items() for mode in methods()]


def timing_contrasts(columns):
    for a in studies():
        for mode in methods()[1:]:
            if a+"_stable" in columns and a+"_"+mode in columns:
                yield a+"_stable",a+"_"+mode
