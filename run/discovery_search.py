"""Discover diversified implementations of historical stock selection rules."""
from collections import Counter
import re
from datetime import datetime

import numpy as np
import pandas as pd

from brain_formula_preflight import local_rejection
from brain_reserve_categories import scope
from receipts import key


def standardized(values):
    centered = values - values.mean(axis=0)
    return centered / np.maximum(np.linalg.norm(centered,axis=0),1.e-10)


def signature(code):
    return re.sub(r"\s+", "", code)


def implementations(d):
    """Translate the same relative ordering into different holdings and holding periods."""
    old = d["settings"]
    code = d["regular"]["code"]
    neutral = old["neutralization"]
    decay = int(old["decay"])
    fast = max(0, min(decay-2, round(decay*.5)))
    slow = min(18, max(decay+3,round(1.6*decay)))
    horizon = slow if d["train"]["turnover"] > .16 or decay < 3 else fast
    alternate = "SUBINDUSTRY" if neutral == "INDUSTRY" else "INDUSTRY"
    broad = "MARKET" if neutral != "MARKET" else "SUBINDUSTRY"
    variations = [
        ("horizon", neutral, horizon, old["truncation"]),
        ("peer", alternate, decay, old["truncation"]),
        ("peer_horizon", alternate, horizon, old["truncation"]),
        ("broad", broad, decay, old["truncation"]),
        ("breadth", neutral, decay, .01 if old["truncation"] > .015 else .035),
    ]
    for strategy,group,days,cap in variations:
        s = {k:v for k,v in old.items() if k not in ("startDate","endDate","maxTrade","maxPosition")}
        s.update(neutralization=group,decay=days,truncation=cap,testPeriod="P1Y")
        yield strategy,dict(type="REGULAR",regular=code,settings=s)


def detail_key(request):
    settings = dict(request["settings"],startDate="2014-01-01",endDate="2023-12-31")
    return key(dict(regular=dict(code=request["regular"]),settings=settings))


def propose(parents, submitted, reserve, trial, tools):
    rng = np.random.default_rng(int(trial["ticket"],16))
    refs = [r["id"] for r in submitted] + [r["alpha"] for r in reserve]
    known = {key(d) for d in parents.values()}
    pool = []
    for a,d in parents.items():
        s, m = d["settings"],d.get("train")
        if (not scope(s) or s.get("universe") != "TOP3000" or not tools.curve(a)
                or not m or s.get("testPeriod") not in ("P1Y","P1Y0M0D")
                or any(s.get(k,"OFF")!="OFF" for k in ("maxTrade","maxPosition"))
                or (m.get("sharpe") or 0) < 1.25 or (m.get("fitness") or 0) < .85
                or not (.01 < (m.get("turnover") or 0) < .70)
                or datetime.fromisoformat(d["dateCreated"]) >= datetime.fromisoformat(trial["start"])):
            continue
        pool.append(a)
    cols = {}
    for a in dict.fromkeys([*refs,*pool]):
        if tools.curve(a):
            p = tools.evidence.series(a).loc["2014-01-01":"2022-12-30"]
            if len(p) >= 500 and p.std() > 0:
                cols[a] = p
    pool = [a for a in pool if a in cols]
    ref_ids = [a for a in refs if a in cols]
    info = dict(available=len(pool),references=len(refs),referenceCurves=len(ref_ids))
    if not pool or not ref_ids:
        return [], info
    panel = pd.DataFrame(cols).sort_index()
    train = panel[pool+ref_ids].fillna(0)
    n = len(pool)
    # Keep the early years for long-window comparisons. Use the common late years for older submissions.
    x = standardized(train.to_numpy())
    y = standardized(train.loc["2020":].to_numpy())
    corr = x[:,:n].T @ x[:,:n]
    late = y[:,:n].T @ y[:,:n]
    cross = y[:,:n].T @ y[:,n:]
    full = x[:,:n].T @ x[:,n:]
    nearest = np.maximum(cross.max(axis=1),full.max(axis=1))
    risk = train.loc["2020":].iloc[:,:n]
    sr_recent = (risk.mean()/risk.std().replace(0,np.nan)).fillna(0).to_numpy()*np.sqrt(252)
    options = []
    for i,a in enumerate(pool):
        d = parents[a]
        m = d["train"]
        strength = min(3.8,m["sharpe"]) + .28*min(3,m["fitness"]) + .24*min(3.2,sr_recent[i])
        strength -= 4.5*max(0,nearest[i]-.52) + .8*max(0,m["turnover"]-.25)
        alternatives = []
        for strategy,req in implementations(d):
            if detail_key(req) in known or local_rejection(req):
                continue
            bonus = {
                "horizon":.18, "peer":.12, "peer_horizon":.07, "broad":-.16, "breadth":-.22
            }[strategy]
            if nearest[i] > .66 and strategy in ("peer","peer_horizon","broad"):
                bonus += .38
            alternatives.append((bonus + rng.normal(0,.10), strategy, req))
        if alternatives:
            gain, strategy, request = max(alternatives,key=lambda opt:opt[0])
            options.append((strength+gain+rng.normal(0,.11),i,strategy,request))
    options.sort(key=lambda opt:-opt[0])
    info["shortlist"] = len(options)
    queue, used, selected = [],set(),[]
    for cap in (.55,.64,.72,.82,.92,.99):
        for score,i,strategy,request in options:
            token = signature(request["regular"])
            if token in used or nearest[i] >= cap+.04:
                continue
            if selected and max(corr[i,selected].max(),late[i,selected].max()) >= cap:
                continue
            selected.append(i)
            used.add(token)
            queue.append(dict(request=request, sources=[pool[i]], strategy=strategy,
                              proxyOverlap=float(nearest[i]), priority=float(score)))
            if len(queue) >= 140:
                break
        if len(queue) >= 140:
            break
    info.update(distinct=len(queue),methods=dict(Counter(item["strategy"] for item in queue)))
    return queue,info
