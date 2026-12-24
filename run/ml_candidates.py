"""Draw new stock feature maps, label horizons and training windows for a claimed ML round."""
from random import Random

from discovery_search import detail_key
from ml_panel import request


def families():
    quotes = [(f"ts_backfill(implied_volatility_call_{term} - implied_volatility_put_{term}, 5)",
               f"{term} 天看涨相对看跌隐含波动率差") for term in (20,30,60,90,120,180,270,360)]
    tape = [("vwap / close","收盘低于成交均价的程度"),
            ("(high - close) / (high - low)","收盘在当日高低区间内偏低的程度"),
            ("open / close","开盘到收盘的跌幅"),
            ("ts_mean(vwap / close, 3)", "三日平均收盘偏离"),
            ("-ts_sum(returns, 4)", "四日累计跌幅")]
    value = [("cashflow_op / cap","经营现金流相对市值"),
             ("income / cap","净利润相对市值"),
             ("operating_income / assets","经营利润相对资产"),
             ("ebitda / enterprise_value","息税折旧摊销前利润相对企业价值"),
             ("equity / cap","账面权益相对市值"),
             ("(cashflow_op - income) / assets", "经营现金流超过利润的幅度相对资产")]
    activity = [("volume / adv20","当日成交量相对过去二十天均量"),
                ("ts_std_dev(returns, 20)","二十日收益波动"),
                ("scl12_sentiment","社交情绪"),
                ("ts_delta(vec_avg(anl4_buy), 21)", "近月买入建议数量变化"),
                ("-pcr_vol_60", "六十天看跌与看涨成交量比的相反数")]
    return [("quote_tape", quotes, tape), ("quote_value", quotes, value),
            ("value_tape", value, tape), ("attention_tape", activity, tape),
            ("quote_attention", quotes, activity)]


def pair(left, right, conditioned, h, w):
    x, z = f"rank({left[0]}) - 0.5", f"rank({right[0]}) - 0.5"
    extra = ""
    if conditioned:
        z = f"({z}) * (0.5 + 2 * abs(rawa))"
        extra = "，第一列排名离中位数越远，第二列幅度越大"
    score = request(x, z, horizon=h, window=w, vwap_target=True, penalty=.04, prior=.01)
    fixed = request(x, z, fit=False)
    for req in (score, fixed):
        req["settings"]["decay"] = 10
    meta = dict(features=f"{left[1]}和{right[1]}的截面排名{extra}", horizon=h, window=w,
                conditional=conditioned, penalty=.04, prior=.01, label='industry_vwap')
    return score, fixed, meta


def proposals(trial, prior, limit=120):
    rng = Random(trial["ticket"])
    pools = {}
    for name, first, second in families():
        pools[name] = [(a,b,conditional) for a in first for b in second for conditional in (True,False)]
        rng.shuffle(pools[name])
    plan, seen = [], set(prior)
    while any(pools.values()) and len(plan) < limit:
        for name, pool in pools.items():
            if not pool:
                continue
            a, b, cond = pool.pop()
            h, w = rng.choice([(3,252),(5,252),(3,504),(5,504),(10,504)])
            body, fixed, meta = pair(a,b,cond,h,w)
            token = detail_key(body)
            if token in seen:
                continue
            seen.add(token)
            plan.append(dict(request=body, ml=dict(meta, family=name), controlCode=fixed["regular"],
                             priorControl=prior.get(detail_key(fixed))))
    return plan
