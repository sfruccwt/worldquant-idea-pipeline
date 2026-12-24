"""Estimate the information in forecast changes left after predicting returns from prices."""
from itertools import product
from random import Random
import math

from discovery_book import read
from discovery_search import detail_key
from ml_forecast import load_rule, companions
from ml_panel import SETTINGS, inspect_request
from ml_revisions import event_sources


def learned_tree(root,history):
    entry=load_rule(root,history)
    source=next(x for x in history if x["cycle"]==entry["source"]["cycle"])
    doc=read(root/source["folder"]/"summary.json")["results"]["cash"]
    stats=doc["training"]["rule"]
    for side,value in zip(doc["groups"]["selection"]["leaves"],stats["value"],strict=True):
        if not math.isclose(value,side["relative"],abs_tol=1.e-10):
            raise ValueError("Event slopes do not match the training observations")
    fit=entry["fit"]
    coeff=[round(x*fit["scale"],8) for x in stats["value"]]
    if len(coeff)!=2 or not all(math.isfinite(x) for x in coeff) or coeff[0]==coeff[1]:
        raise ValueError("Unusable event partition")
    fit["leaves"]=coeff
    return entry


def prices(term):
    sample=companions(term)
    skew=sample["skew"][0]
    return {**{k:sample[k] for k in ("relative","active","near","impulse","skew","forward")},
        "day":(f"{skew} + (rank(open / close) - 0.5)","期权差及开盘相对收盘价"),
        "spot":("(rank((90 * forward_price_20 - 20 * forward_price_90) / close) - 0.5)"
                " + (rank(ts_mean(vwap / close, 3)) - 0.5)","外推合成即期价及三日收盘偏离"),
        "end":(f"{skew} + (rank(vwap_last_half / close) - 0.5)","期权差及后半场收盘偏离"),
        "intraday":(f"{skew} + (rank(ts_mean(vwap_30m_pre_close_2 / close, 3)) - 0.5)",
                    "期权差及末三十分钟偏离的三日均值")}


def reserve_code(spec,kind):
    if kind not in ("price","pooled","large","shape"):
        raise ValueError("Unknown adjustment")
    fit=spec["tree"]["fit"]
    feature=prices(spec["term"])[spec["basis"]][0]
    n=spec["memory"]
    w=spec["window"]
    h=spec["horizon"]
    source=event_sources()[fit["field"]]
    lag=h+2
    code=[f"stockval = add({feature}, 0, filter=true)",
          f"futureval = ts_delay(rank(group_neutralize(ts_product(1 + returns, {h}), {fit['peer']})) - 0.5, 1)",
          f"paststock = ts_delay(stockval, {lag}) + 0 * futureval"]
    def moment(cell):
        return f"ts_mean(group_mean({cell}, 1, market), {w})"
    code.extend([f"learnprice = {moment('paststock * futureval')} / ({moment('paststock * paststock')} + 0.03)",
                 "pricepay = stockval * learnprice"])
    if kind=="price":
        return ";\n".join(code+["pricepay"])
    code.extend([f"eventsize = add(ts_delta({source}, 1) / close, 0, filter=true)",
                 "eventabs = abs(eventsize)",
                 "actionval = if_else(eventabs >= 0.00005, if_else(eventabs < 0.1, sign(eventsize), 0), 0)"])
    if kind=="pooled":
        cash="actionval"
    else:
        code.append(f"largeval = eventabs > {fit['cut']:g}")
        if kind=="shape":
            left,right=fit["leaves"]
            cash=f"actionval * if_else(largeval, {right:.8f}, {left:.8f})"
        else:
            cash="if_else(largeval, actionval, 0)"
    code.extend([f"forecastval = ts_sum({cash}, {n})",
                 f"pastnews = ts_delay(forecastval, {lag}) + 0 * futureval"])
    ny=moment("pastnews * futureval")
    nx=moment("pastnews * paststock")
    nn=moment("pastnews * pastnews")
    code.append(f"learnupdate = ({ny} - learnprice * {nx}) / ({nn} + 0.03)")
    return ";\n".join(code+["pricepay + learnupdate * forecastval"])


def residual_request(spec,kind):
    code=reserve_code(spec,kind)
    req=dict(type="REGULAR",regular=code,settings=dict(SETTINGS,decay=9))
    issues=inspect_request(req)["errors"]
    if issues:
        raise ValueError(issues)
    return req

def without_news(spec):
    return residual_request(spec,"price")


def ordered(rng):
    front=[("relative",20),("active",30),("impulse",60),("near",30),("forward",20),
           ("spot",0),("end",30),("intraday",60)]
    more=[x for x in product(prices(20),(10,20,30,60,90,120,180,270,360))
          if x[0]!="spot" and x not in front and (x[0]!="forward" or x[1] in (60,90,120))]
    first=front.pop(0)
    rng.shuffle(front)
    rng.shuffle(more)
    cells=[first,*front,*more]
    for k in range(0,len(cells),8):
        for span,history,days in ((10,504,5),(21,504,5),(5,378,3),(21,756,10)):
            for name,term in cells[k:k+8]:
                yield name,term,span,history,days


def proposals(trial,prior,entry,limit=150):
    seen=set(prior)
    out=[]
    for name,term,n,w,h in ordered(Random(trial["ticket"])):
        if len(out)+2>limit:
            break
        label=prices(term)[name][1]
        meta=dict(algorithm="event_residual",family=f"{name}_{term}_{n}_{w}_{h}",basis=name,
                  term=term,memory=n,window=w,horizon=h,penalty=.03,tree=entry,
                  features=(f"{term} 日"+label if term else label))
        pair={k:residual_request(meta,k) for k in ("shape","large")}
        if any(detail_key(x) in seen for x in pair.values()):
            continue
        pooled=residual_request(meta,"pooled")
        meta.update(pairedStart=len(out)<16,fitSingle=len(out)<16,
                    priorExtra=prior.get(detail_key(without_news(meta))))
        for mode,req in pair.items():
            seen.add(detail_key(req))
            out.append(dict(request=req,ml=dict(meta,mode=mode),
                controlCode=pooled["regular"],priorControl=prior.get(detail_key(pooled))))
    return out
