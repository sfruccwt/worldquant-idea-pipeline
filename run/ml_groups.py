"""Stratified ridge regressions on forward relative returns, with a paired, untrained baseline."""
from random import Random
from ml_panel import SETTINGS, inspect_request
from discovery_search import detail_key


def stock_tree(left, right, term=60, horizon=5, window=252, axis="cap", slope="cross", fit=True):
    """Fit two coefficients to stock labels in each size or activity group."""
    quote = f"ts_backfill(implied_volatility_call_{term} - implied_volatility_put_{term}, 5)"
    lines = [f"jointval = rank({quote}) + rank({left}) - 1",
             f"reportval = rank({right}) - 0.5",
             "xone = jointval + reportval"]
    if not fit:
        return ";\n".join([*lines, "xone"])
    if slope == "cross":
        lines.append("xtwo = jointval * reportval")
    else:
        lines.append("xtwo = jointval - reportval")
    lines.extend([f'stateid = bucket(ts_delay(rank({axis}), {horizon+2}), range="0,1,0.5")',
                  f"yt = ts_delay(group_rank(vwap / ts_delay(vwap, {horizon}), industry) - 0.5, 1)",
                  "masky = 0 * yt",
                  f"pone = ts_delay(xone, {horizon+2}) + masky",
                  f"ptwo = ts_delay(xtwo, {horizon+2}) + masky"])
    for label, pair in [("aa", "pone * pone"), ("bb", "ptwo * ptwo"), ("ab", "pone * ptwo"),
                        ("ay", "pone * yt"), ("by", "ptwo * yt")]:
        name = "raw" + label
        offset = {"aa": " + 0.10", "bb": " + 0.0125" if slope == "cross" else " + 0.05", "ay": " + 0.001"}.get(label, "")
        lines.extend([f"{name} = {pair}",
                      f"mom{label} = ts_mean({name} - group_neutralize({name}, stateid), {window}){offset}"])
    lines.extend(["wone = momay * mombb - momby * momab", "wtwo = momby * momaa - momay * momab",
                  "(wone * xone + wtwo * xtwo) / (momaa * mombb - momab * momab)"])
    return ";\n".join(lines)


def features():
    pressure = [("vwap / close", "收盘相对成交均价偏低"),
                ("(high - close) / (high - low)", "收盘在日内区间偏低"),
                ("ts_mean(vwap / close, 3)", "近三日收盘相对成交均价偏低")]
    inputs = [
        ("forecast", "anl4_afv4_eps_mean / close", "分析师年度每股收益均值相对股价"),
        ("forecast", "anl4_afv4_cfps_mean / close", "分析师年度每股现金流均值相对股价"),
        ("forecast", "ts_delta(anl4_afv4_eps_mean, 63) / close", "近季分析师每股收益均值变化相对股价"),
        ("quality", "cashflow_op / cap", "经营现金流相对市值"),
        ("quality", "income / cap", "净利润相对市值"),
        ("quality", "operating_income / assets", "营业利润相对总资产"),
        ("quality", "(cashflow_op - income) / assets", "现金流超过利润的幅度相对总资产"),
        ("quality", "ebitda / enterprise_value", "息税折旧摊销前利润相对企业价值"),
        ("opinion", "ts_delta(vec_avg(anl4_buy), 21)", "近月买入建议数变化"),
        ("opinion", "scl12_sentiment", "社交情绪"),
        ("opinion", "-pcr_vol_60", "看跌相对于看涨的成交量偏低")]
    return pressure, inputs


def make_pair(press, extra, t, h, w, axis, slope):
    family, field, meaning = extra
    state = {"cap": "市值", "adv20": "近期日均成交量"}[axis]
    specs = dict(left=press[0],right=field,term=t,horizon=h,window=w,axis=axis,slope=slope)
    calls = [dict(type="REGULAR", settings=dict(SETTINGS,decay=10),
                  regular=stock_tree(**specs,fit=fit)) for fit in (True,False)]
    for call in calls:
        result = inspect_request(call)
        if result["errors"]:
            raise ValueError(result)
    desc = f"{t} 天看涨相对看跌隐含波动率差较大、{press[1]}、{meaning}的三个排名"
    info = dict(features=desc,family=family,horizon=h,window=w,strata=state,style=slope,
                coefficientPrior=[.01,0],penalties=[.10,.0125 if slope=="cross" else .05],
                label="industry_vwap")
    return calls[0], calls[1], info


def proposals(trial, prior, limit=120):
    rng = Random(trial["ticket"])
    pressure, choices = features()
    groups = {f: [] for f in ("forecast","quality","opinion")}
    for extra in choices:
        for press in pressure:
            for term in (20,30,60,90,120,180):
                groups[extra[0]].append((press,extra,term))
    for pool in groups.values():
        rng.shuffle(pool)
    plan, seen = [], set(prior)
    while any(groups.values()) and len(plan)<limit:
        for group in groups.values():
            if not group:
                continue
            press, extra, term = group.pop()
            score,fixed,meta = make_pair(press,extra,term,rng.choice((3,5,10)),rng.choice((252,504)),
                                         rng.choice(("cap","adv20")),rng.choice(("cross","contrast")))
            token = detail_key(score)
            if token in seen:
                continue
            seen.add(token)
            plan.append(dict(request=score,ml=meta,controlCode=fixed["regular"],
                             priorControl=prior.get(detail_key(fixed))))
    return plan
