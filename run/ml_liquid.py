"""Learn a new stock score from option pricing and the close at an observable level of liquidity."""
from itertools import product
from random import Random

from discovery_search import detail_key
from ml_panel import SETTINGS, inspect_request


def states():
    return {
        "dollar":("rank(close * usualshares)","前期成交金额"),
        "size":("rank(cap)","市值"),
        "volume":("rank(usualshares)","前期成交股数"),
        "fraction":("rank(close * usualshares / cap)","前期换手金额相对市值"),
    }


def context_score(term,scope,mode,h=5,w=378):
    loc=states()[scope][0]
    q=f"implied_volatility_call_{term} - implied_volatility_put_{term}"
    rows=["pricecol = add(rank(ts_mean(vwap / close, 3)) - 0.5, 0, filter=true)",
          "spreadcol = add(rank(implied_volatility_call_20 - implied_volatility_put_20) - 0.5, 0, filter=true)",
          "cashcol = add(rank(cashflow_op / cap) - 0.5, 0, filter=true)",
          'pricegroup = bucket(rank(add(pricecol, spreadcol, cashcol)), buckets="0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9")',
          "usualshares = ts_delay(ts_mean(volume, 20), 1)",
          "shockcol = add(rank(volume / usualshares) - 0.5, 0, filter=true)",
          "riskcol = add(rank(ts_mean(returns * returns, 20)) - 0.5, 0, filter=true)",
          "priorval = 0.02 * group_neutralize(pricecol * shockcol + spreadcol * riskcol, pricegroup)",
          f"activityval = {loc}"]
    skew="spreadcol" if term==20 else f"rank({q}) - 0.5"
    rows.append(f"observedval = add({skew}, activityval * pricecol, filter=true)")
    if mode=="constant":
        return ";\n".join(rows+["priorval + 0.004 * observedval"])
    if mode not in ("peer","activity"):
        raise ValueError(mode)
    axis="riskcol + 0.5" if mode=="peer" else "activityval"
    rows.extend([f'profilebin = bucket(ts_delay({axis}, {h+2}), buckets="0.25,0.5,0.75")',
                 f"responseval = ts_delay(group_rank(vwap / ts_delay(vwap, {h}), industry) - 0.5, 1)",
                 f"errorval = responseval - ts_delay(priorval, {h+2})",
                 f"oldsource = ts_delay(observedval, {h+2}) + 0 * errorval",
                 f"curveval = ts_mean(group_mean(oldsource * errorval, 1, profilebin), {w})",
                 f"squareval = ts_mean(group_mean(oldsource * oldsource, 1, profilebin), {w})",
                 "priorval + add(observedval * curveval / (squareval + 0.12), 0, filter=true)"])
    return ";\n".join(rows)


def context_request(term,scope,mode,h=5,w=378):
    code=context_score(term,scope,mode,h,w)
    body=dict(type="REGULAR",regular=code,settings=dict(SETTINGS,decay=9))
    issues=inspect_request(body)["errors"]
    if issues:
        raise ValueError(issues)
    return body


def contexts(rng):
    first=[(60,"dollar"),(30,"size"),(20,"fraction"),(90,"volume"),
           (10,"dollar"),(120,"fraction"),(180,"size"),(270,"dollar")]
    more=[k for k in product((10,20,30,60,90,120,180,270,360),states()) if k not in first]
    head=first.pop(0)
    rng.shuffle(first)
    rng.shuffle(more)
    return [head,*first,*more]


def proposals(trial,prior,limit=150):
    rng=Random(trial["ticket"])
    specs=list(product((3,5,10,15,21),(252,378,504)))
    specs.remove((5,378))
    rng.shuffle(specs)
    seen=set(prior)
    out=[]
    for horizon,window in [(5,378),*specs]:
        for term,scope in contexts(rng):
            learners={k:context_request(term,scope,k,horizon,window) for k in ("peer","activity")}
            if any(detail_key(req) in seen for req in learners.values()):
                continue
            if len(out)+len(learners)>limit:
                return out
            fixed=context_request(term,scope,"constant")
            state=states()[scope][1]
            start=len(out)<16
            for mode,req in learners.items():
                seen.add(detail_key(req))
                axis="二十日收益均方" if mode=="peer" else state
                meta=dict(algorithm="liquid_condition",family=f"{scope}{term}",mode=mode,
                          features=f"{term} 日看涨减看跌隐含波动率差和按{state}加权的三日收盘偏离",
                          activity=state,historyGroup=axis,horizon=horizon,window=window,
                          penalty=.12,controlSlope=.004,pairedStart=start)
                out.append(dict(request=req,ml=meta,controlCode=fixed["regular"],
                                priorControl=prior.get(detail_key(fixed))))
    return out
