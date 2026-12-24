"""Construct single cross-sectional scores from independent historical trades."""
from collections import Counter
import re
import numpy as np
import pandas as pd
from brain_formula_preflight import local_rejection
from brain_reserve_categories import scope


def compile_score(codes, weights):
    """Keep local variable scope separate. An absent leg contributes zero to the centered rank."""
    definitions, legs = [], []
    for i,(code,weight) in enumerate(zip(codes,weights)):
        parts = [p.strip() for p in code.split(";") if p.strip()]
        names = [re.match(r"^(\w+)\s*=",p)[1] for p in parts[:-1]]
        local = {v:f"leg{i}v{j}" for j,v in enumerate(names)}
        parts = [re.sub(r"\b\w+\b",lambda m:local.get(m[0],m[0]),p) for p in parts]
        definitions.extend(parts[:-1])
        legs.append(f"{weight:.2f}*(rank({parts[-1]})-0.5)")
    return ";\n".join([*definitions, "add(" + ",".join(legs) + ",filter=true)"])


def corr_matrix(data):
    centered = data - data.mean(axis=0)
    norm = np.sqrt((centered**2).sum(axis=0))
    scaled = centered / np.maximum(norm, 1.e-10)
    return scaled.T @ scaled


def propose(parents, submitted, reserve, trial, tools):
    # The account's one-year test segment is excluded from generation and ranking.
    rng = np.random.default_rng(int(trial["ticket"],16))
    pool = []
    for a,d in parents.items():
        s, reg = d["settings"],d["regular"]
        code = reg["code"].strip()
        if (not scope(s) or s.get("universe") != "TOP3000" or not tools.curve(a)
                or not d.get("train") or s.get("testPeriod") not in ("P1Y","P1Y0M0D")
                or (d["train"].get("sharpe") or 0) < .65 or (d["train"].get("fitness") or 0) < .20
                or (d["train"].get("turnover") or 1) > .73 or (reg.get("operatorCount") or 0) > 28
                or "//" in code or "/*" in code or "leg0v" in code or "filter=true)" in code
                or any(not re.match(r"^\s*\w+\s*=",p) for p in code.rstrip(";").split(";")[:-1])):
            continue
        pool.append(a)
    def merit(a):
        m = parents[a]["train"]
        return min(m["sharpe"],3) + .32*min(m["fitness"],2) - .20*m["turnover"]
    pool.sort(key=merit, reverse=True)
    refs = [r["id"] for r in submitted] + [r["alpha"] for r in reserve]
    cols = {}
    for a in dict.fromkeys([*refs,*pool]):
        if tools.curve(a):
            p = tools.evidence.series(a).loc["2014-01-01":"2022-12-30"]
            if len(p) >= 500 and p.std() > 0:
                cols[a] = p
    pool = [a for a in pool if a in cols]
    info = dict(available=len(pool), references=len(refs), referenceCurves=sum(a in cols for a in refs))
    if len(pool) < 3:
        return [],info
    df = pd.DataFrame(cols).fillna(0).sort_index()
    values = df[pool].to_numpy()
    corr = corr_matrix(values)
    selected = []
    for i in range(len(pool)):
        if not selected or corr[i,selected].max() < .82:
            selected.append(i)
        if len(selected) >= 140:
            break
    pool = [pool[i] for i in selected]
    n = len(pool)
    info["distinct"] = n
    if n < 3:
        return [],info
    ref_ids = [a for a in refs if a in cols]
    full = df[pool+ref_ids]
    data = full.to_numpy()
    recent = full.loc["2020":].to_numpy()
    cm = corr_matrix(data)
    tail = corr_matrix(recent)
    vol = data[:,:n].std(axis=0)
    sr = data[:,:n].mean(axis=0)/vol*np.sqrt(252)
    last = recent[:,:n].mean(axis=0)/np.maximum(recent[:,:n].std(axis=0),.001)*np.sqrt(252)
    scale = np.clip(np.median(vol)/vol,.5,2)
    known = {re.sub(r"\s+","",r["regular"]["code"]) for r in parents.values()}
    individual = np.maximum(cm[:n,n:].max(axis=1),tail[:n,n:].max(axis=1)) if ref_ids else np.zeros(n)
    quality = np.array([merit(a) for a in pool])
    # Historical single-trade overlap is more reliable than the linear mixture proxy.
    anchor = quality - 3.5*np.maximum(individual-.52,0)
    options = []
    # Search many low-overlap tuples, and keep disjoint candidates near the front of the queue.
    for count in (2,3,4):
        draws = np.unique(np.sort(rng.integers(n,size=(16000,count)),axis=1),axis=0)
        draws = draws[(np.diff(draws,axis=1)>0).all(axis=1)]
        if not len(draws):
            continue
        pair = cm[draws[:,:,None],draws[:,None,:]]
        good = (pair - np.eye(count)).max(axis=(1,2)) < .47
        draws, pair = draws[good],pair[good]
        if not len(draws):
            continue
        risk = np.sqrt(np.maximum(.1,pair.sum(axis=(1,2))))
        recent_risk = np.sqrt(np.maximum(.1,tail[draws[:,:,None],draws[:,None,:]].sum(axis=(1,2))))
        pred = sr[draws].sum(axis=1)/risk
        stability = last[draws].sum(axis=1)/recent_risk
        similar = np.zeros(len(draws))
        if ref_ids:
            similar = np.maximum((cm[:n,n:][draws].sum(axis=1)/risk[:,None]).max(axis=1),
                                 (tail[:n,n:][draws].sum(axis=1)/recent_risk[:,None]).max(axis=1))
        score = .38*np.minimum(pred,3.4) + .22*np.minimum(stability,3.4) - 2.6*np.maximum(similar-.53,0)
        score += .32*anchor[draws].max(axis=1) + .18*anchor[draws].mean(axis=1)
        score += rng.normal(0,.075,len(draws)) - .04*count
        for idx in np.argsort(-score)[:1400]:
            if pred[idx] < 1.65 or similar[idx] > .80:
                continue
            options.append((float(score[idx]), draws[idx],float(risk[idx]),float(pred[idx]),float(similar[idx])))
    info["shortlist"] = len(options)
    queue, seen, usage = [],[],Counter()
    for bound in (.55,.66,.76,.87):
        for score, indices, risk, predicted, overlap in sorted(options,key=lambda o:-o[0]):
            if max(usage[i] for i in indices) >= max(1,len(queue)//6+1):
                continue
            if seen and max(c[indices].sum()/risk for c in seen) >= bound:
                continue
            ids = [pool[i] for i in indices]
            rows = [parents[i] for i in ids]
            code = compile_score([d["regular"]["code"] for d in rows],scale[indices])
            token = re.sub(r"\s+","",code)
            if token in known:
                continue
            neutral = Counter(d["settings"]["neutralization"] for d in rows).most_common()[0][0]
            decay = int(np.clip(round(np.median([d["settings"]["decay"] for d in rows])),1,8))
            settings = dict(instrumentType="EQUITY",region="USA",universe="TOP3000",delay=1,decay=decay,
                            neutralization=neutral,truncation=.04,pasteurization="ON",unitHandling="VERIFY",
                            nanHandling="OFF",language="FASTEXPR",visualization=False,testPeriod="P1Y",simulationMode="FULL")
            request = dict(type="REGULAR",regular=code,settings=settings)
            if local_rejection(request):
                continue
            known.add(token)
            seen.append(cm[indices,:n].sum(axis=0)/risk)
            usage.update(indices)
            queue.append(dict(request=request,sources=ids,proxySharpe=predicted,proxyOverlap=overlap,priority=score))
            if len(queue) >= 130:
                return queue,info
    return queue,info
