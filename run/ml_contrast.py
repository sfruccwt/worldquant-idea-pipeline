"""Learn when information in the daily price should outweigh a separate stock characteristic."""
from itertools import product
from random import Random

from discovery_search import detail_key
from ml_panel import SETTINGS, inspect_request


def scoring(pressure, other, state, horizon, lookback, mode, penalty=.04):
    """Ridge regression on the spread of two observable ranks and its interaction with state."""
    if mode not in ("fixed","pooled","adaptive"):
        raise ValueError(mode)
    lines = [f"pricerankval = rank({pressure}) - 0.5",
             f"secondrankval = rank({other})",
             "secondval = if_else(is_nan(secondrankval), 0.5, secondrankval) - 0.5",
             "initialval = (pricerankval + secondval) * 0.008"]
    if mode=="fixed":
        return ";\n".join(lines+["initialval"])
    offset=horizon+2
    lines.extend(["contrastval = pricerankval - secondval",
                  f"ranktarget = group_rank(vwap / ts_delay(vwap, {horizon}), industry) - 0.5",
                  f"learnerror = ts_delay(ranktarget, 1) - ts_delay(initialval, {offset})",
                  f"pastprice = ts_delay(contrastval, {offset}) + 0 * learnerror",
                  f"firstmoment = ts_mean(group_mean(pastprice * learnerror, 1, market), {lookback})",
                  f"firstvar = ts_mean(group_mean(pastprice * pastprice, 1, market), {lookback}) + {penalty:g}"])
    if mode=="pooled":
        return ";\n".join(lines+["initialval + contrastval * firstmoment / firstvar"])
    lines.extend([f"statepos = rank({state})",
                  "conditionval = if_else(is_nan(statepos), 0, statepos * 2 - 1)",
                  f"pastjoint = pastprice * ts_delay(conditionval, {offset})",
                  f"secondmoment = ts_mean(group_mean(pastjoint * learnerror, 1, market), {lookback})",
                  f"secondvar = ts_mean(group_mean(pastjoint * pastjoint, 1, market), {lookback}) + {penalty:g}",
                  f"crossvar = ts_mean(group_mean(pastprice * pastjoint, 1, market), {lookback})",
                  "pivotval = firstvar * secondvar - crossvar * crossvar",
                  "allpart = firstmoment * secondvar - secondmoment * crossvar",
                  "statepart = secondmoment * firstvar - firstmoment * crossvar",
                  "initialval + contrastval * (allpart + conditionval * statepart) / pivotval"])
    return ";\n".join(lines)


def context():
    return {
        "liquidity":("ts_mean(volume * close, 20)","二十日平均成交金额"),
        "size":("cap","市值"),
        "activity":("ts_mean(volume, 3) / ts_mean(volume, 21)","近期相对成交量"),
        "volatility":("ts_mean(returns * returns, 20)","二十日收益均方"),
        "range":("ts_mean((high - low) / close, 10)","十日平均相对振幅"),
        "direction":("ts_sum(returns, 5)","近期五日涨幅之和")
    }


def inputs():
    quote=[(f"implied_volatility_call_{n} - implied_volatility_put_{n}",
            f"{n} 日看涨减看跌隐含波动率差") for n in (20,30,60)]
    return {"option":quote,
            "cash":[("cashflow_op / cap","经营现金流与市值比")],
            "estimate":[("anl4_afv4_eps_mean / close","一致预期每股收益与股价比")],
            "revision":[("ts_delta(anl4_afv4_eps_mean, 63) / close","预期每股收益季度变化与股价比")]}


def pair(group, second, look, horizon, window, state, mode):
    price = f"ts_mean(vwap / close, {look})"
    field, desc = context()[state]
    def build(method):
        code = scoring(price,second[0],field,horizon,window,method)
        request = dict(type="REGULAR",settings=dict(SETTINGS,decay=9),regular=code)
        errors = inspect_request(request)["errors"]
        if errors:
            raise ValueError(errors)
        return request
    meta = dict(algorithm="conditional_contrast",family=group+"_"+state,mode=mode,
                window=window,horizon=horizon,exposure=desc,priceDays=look,
                features=second[1],penalty=.04,prior=.008)
    return build(mode),build("fixed"),meta


def proposals(trial, prior, limit=135):
    """Match the first two specifications for each information source, then vary the state."""
    rng = Random(trial["ticket"])
    known = set(prior)
    answer = []
    modes = ("adaptive","pooled")
    def add(group, second, look, horizon, window, state, matched):
        batch = [pair(group,second,look,horizon,window,state,kind)
                 for kind in (modes if matched else modes[:1])]
        if any(detail_key(req) in known for req,_,_ in batch):
            return False
        for req,control,meta in batch:
            known.add(detail_key(req))
            meta["pairedStart"]=matched
            answer.append(dict(request=req,ml=meta,controlCode=control["regular"],
                               priorControl=prior.get(detail_key(control))))
        return True

    queues = {}
    for group, seconds in inputs().items():
        cases = list(product(seconds,(1,3,5),(3,5,10),(252,504)))
        rng.shuffle(cases)
        for state in ("liquidity","size"):
            for args in cases:
                if len(answer)+2>limit:
                    return answer
                if add(group,*args,state,True):
                    break
        designs = [(args,s) for args in cases for s in context()]
        rng.shuffle(designs)
        queues[group] = designs
    while len(answer)<limit and any(queues.values()):
        for group,queue in queues.items():
            while queue and len(answer)<limit:
                args,state = queue.pop()
                if add(group,*args,state,False):
                    break
    return answer
