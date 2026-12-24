"""Fit return slopes for directional option activity and stock price pressure."""
from itertools import product
from random import Random

from discovery_search import detail_key
from ml_panel import SETTINGS, inspect_request


def sources():
    return {
        "customer":("customer_trade_imbalance","客户成交笔数"),
        "ownvol":("proprietary_vol_imbalance","自营交易量"),
        "firm":("firm_trade_imbalance","公司成交笔数"),
        "broker":("broker_dealer_vol_imbalance","经纪与交易商成交量"),
        "outside":("customer_vol_imbalance_otm","客户虚值合约成交量"),
        "maker":("market_maker_trade_imbalance","做市商成交笔数"),
        "firmotm":("firm_trade_imbalance_otm","公司虚值合约成交笔数"),
        "protrade":("proprietary_trade_imbalance","自营成交笔数"),
    }


def clocks():
    return {"week":("ts_mean({field}, 5)","五日均值"),
            "month":("ts_mean({field}, 21)","二十一日均值"),
            "fortnight":("ts_mean({field}, 10)","十日均值"),
            "change":("ts_mean({field}, 5) - ts_delay(ts_mean({field}, 5), 10)","五日均值的十日变动")}


def direction_code(role,clock,term,mode,h=5,w=378,omit=False):
    flow=clocks()[clock][0].format(field=sources()[role][0])
    rows=["daypart = rank(ts_mean(vwap / close, 3)) - 0.5",
          f"quotedir = rank(implied_volatility_call_{term} - implied_volatility_put_{term}) - 0.5",
          "firstcol = add(daypart, 0.75 * quotedir, filter=true)",
          f"secondcol = add(rank({flow}) - 0.5, 0, filter=true)"]
    if omit:
        rows.pop()
    if mode=="fixed":
        if omit:
            raise ValueError("Missing second column in direct score")
        return ";\n".join(rows+["firstcol + secondcol"])
    if mode not in ("liquid","all"):
        raise ValueError(mode)
    rows.extend([f"outcomeval = ts_delay(group_rank(vwap / ts_delay(vwap, {h}), industry) - 0.5, 1)",
                 f"pastx = ts_delay(firstcol, {h+2}) + 0 * outcomeval",
                 f"pastz = ts_delay(secondcol, {h+2}) + 0 * outcomeval"])
    if omit:
        rows.pop()
    weight="1"
    if mode=="liquid":
        rows.append("typicalshares = ts_delay(ts_mean(volume, 20), 1)")
        rows.append(f"dayweight = ts_delay(add(rank(typicalshares * close), 0.1, filter=true), {h+2})")
        weight="dayweight"
    for termname,cell in (("xx","pastx * pastx"),("zz","pastz * pastz"),("xz","pastx * pastz"),
                          ("xy","pastx * outcomeval"),("zy","pastz * outcomeval")):
        if omit and termname not in ("xx","xy"):
            continue
        penalty=" + 0.03" if termname in ("xx","zz") else ""
        if termname=="xy":
            penalty=" + 0.0003"
        rows.append(f"moment{termname} = ts_mean(group_mean({cell}, {weight}, market), {w}){penalty}")
    if omit:
        return ";\n".join(rows+["momentxy / momentxx * firstcol"])
    rows.extend(["leftcoef = momentxy * momentzz - momentzy * momentxz",
                 "rightcoef = momentzy * momentxx - momentxy * momentxz",
                 "normalizer = momentxx * momentzz - momentxz * momentxz",
                 "(leftcoef * firstcol + rightcoef * secondcol) / normalizer"])
    return ";\n".join(rows)


def direction_request(role,clock,term,mode,h=5,w=378):
    body=dict(type="REGULAR",regular=direction_code(role,clock,term,mode,h,w),settings=dict(SETTINGS,decay=9))
    issues=inspect_request(body)["errors"]
    if issues:
        raise ValueError(issues)
    return body


def without_flow(spec):
    code=direction_code(spec["source"],spec["clockKey"],spec["term"],spec["mode"],
                        spec["horizon"],spec["window"],omit=True)
    req=dict(type="REGULAR",regular=code,settings=dict(SETTINGS,decay=9))
    issues=inspect_request(req)["errors"]
    if issues:
        raise ValueError(issues)
    return req


def channels(rng):
    lead=[("customer","week",60),("ownvol","fortnight",30),("firm","month",20),
          ("outside","change",90),("maker","week",30),("broker","month",60),
          ("protrade","change",20),("firmotm","fortnight",90)]
    more=[x for x in product(sources(),clocks(),(10,20,30,60,90,120)) if x not in lead]
    head=lead.pop(0)
    rng.shuffle(lead)
    rng.shuffle(more)
    return [head,*lead,*more]


def proposals(trial,prior,limit=150):
    rng=Random(trial["ticket"])
    windows=[(5,378),(3,252),(10,504),(15,378),(5,504)]
    combos=channels(rng)
    seen=set(prior)
    out=[]
    for band in range(0,len(combos),8):
        for h,w in windows:
            for role,clock,term in combos[band:band+8]:
                learners={k:direction_request(role,clock,term,k,h,w) for k in ("liquid","all")}
                if any(detail_key(req) in seen for req in learners.values()):
                    continue
                if len(out)+len(learners)>limit:
                    return out
                fixed=direction_request(role,clock,term,"fixed")
                start=len(out)<16
                for mode,req in learners.items():
                    seen.add(detail_key(req))
                    meta=dict(algorithm="option_flow",family=f"{role}_{clock}_{term}_{h}_{w}",mode=mode,
                              features=sources()[role][1],clock=clocks()[clock][1],term=term,
                              horizon=h,window=w,penalty=.03,priorFirst=.01,pairedStart=start)
                    meta.update(source=role,clockKey=clock,fitSingle=len(out)<4)
                    meta["priorExtra"]=prior.get(detail_key(without_flow(meta)))
                    out.append(dict(request=req,ml=meta,controlCode=fixed["regular"],
                                    priorControl=prior.get(detail_key(fixed))))
    return out
