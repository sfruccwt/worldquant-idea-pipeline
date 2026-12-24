"""Fit sparse equity predictors from the observed daily cross-sectional training moments."""
from datetime import datetime
from itertools import combinations, product
from random import Random

import numpy as np

from discovery_book import read
from discovery_search import detail_key
from ml_boost_expression import boost_request
from ml_boost_verify import check_boost

LABELS = dict(move="三日回撤", close="三日收盘偏离", skew="认购认沽波动率差",
              cash="经营现金流收益率", forward="近月合成远期", spot="外推合成即期价",
              slope="合成远期斜率", liquid="成交金额", risk="近期波动", volume="异常成交")
PENALTY = .12


def training_sample(root, runs):
    """A checked original study is the only source of stock observations."""
    r, = [x for x in runs if x["task"].split()[0] == "ML37" and x.get("closed")
          and x["kind"] == "study" and not x["interrupted"] and x["slots"] == 0]
    folder = root / r["folder"]
    origin = {k:r[k] for k in ("cycle", "version", "executor")}
    execution = read(folder / "execution.json")
    verification = read(folder / "aggregate-verification.json")
    checkpoint = read(folder / "checkpoint.json")
    cleanup = read(folder / "browser-cleanup.json")
    if not (read(folder / "binding.json") == origin == execution["binding"] ==
            verification["binding"] == checkpoint["binding"]
            and cleanup["closed"] and cleanup["remaining"] == 0
            and execution["status"] == "complete" and execution["accountMatched"]
            and verification["status"] == "verified" and checkpoint["verified"]
            and (execution["region"], execution["delay"], execution["universe"]) == ("USA", 1, "TOP3000")
            and execution["through"] < "2023" and __debug__):
        raise ValueError("Unverified stock research input")
    gates = read(folder / "research-gate.json")
    start, end = (datetime.fromisoformat(r[k]) for k in ("claimed","drain"))
    if not gates or not any(q["action"]=="study" for q in gates) or any(
            q["binding"]!=origin or datetime.fromisoformat(q["at"])<start
            or (q["action"]!="settle" and datetime.fromisoformat(q["at"])>=end) for q in gates):
        raise ValueError("Unverified training window")
    report = read(folder / "summary.json")
    evidence = check_boost(report, read(folder / "by-month.json"))
    if report["peer"] != "industry" or not report.get("fieldReads"):
        raise ValueError("Expected the historical industry panel")
    # Only the prespecified transfer decision uses the two later development periods.
    frozen = {}
    for name, flag, first, other in (("joint", "promote", "simple", "first"),
                                    ("separate", "promoteSeparate", "before", "single")):
        if evidence[flag]:
            alternatives=[first,other,"signed" if name=="joint" else "common"]
            frozen[name]=dict(support=[step["term"] for step in report["fit"][name]["steps"]],
                              terms=evidence["terms"][name],
                              controls={a:evidence["terms"][a] for a in alternatives})
    table = report["training"]
    identity = dict(source=origin, keys=table["keys"], days=table["days"],
                    observations=table["samples"], cells=table["cells"], frozen=frozen)
    return identity, table


def unpack(table):
    keys = table["keys"]
    n = len(keys)
    if [tuple(v) for v in table["cells"]] != [(y,g) for y in (2014,2015,2016) for g in ("inside","small")]:
        raise ValueError("Expected three early years and two universes")
    i, j = np.triu_indices(n)
    gram = np.zeros((6,n,n))
    gram[:,i,j] = gram[:,j,i] = np.asarray(table["upper"])
    c = np.asarray(table["xy"], dtype=float)
    if (len(set(keys))!=n or c.shape!=(6,n) or not np.isfinite(c).all() or
            not np.isfinite(gram).all() or np.min(table["days"])<160):
        raise ValueError("Incomplete early daily moments")
    return keys, gram, c


def transform(keys, gram, adjusted):
    eye = np.eye(len(keys))
    if not adjusted:
        return eye
    common = np.array([float(k in ("cash","close","skew")) for k in keys])
    cov = gram.mean(axis=0) @ common
    if common.sum()!=3 or common@cov <= 1.e-8:
        raise ValueError("Missing common stock direction")
    return eye - np.outer(common, cov / (common@cov))


def group_grid():
    # First row is the unweighted benchmark. Every group always retains positive mass.
    masks = np.array(list(product((1.,0.), repeat=6))[:-1])
    return .5 / 6 + .5 * masks / masks.sum(axis=1, keepdims=True)


def coefficients(gram, c):
    """Vectorized ridge fits under 63 choices of group weights."""
    diagonal = np.diag(gram.mean(axis=0))
    if min(diagonal) < 1.e-8:
        return
    rules = group_grid()
    systems = np.einsum("ag,gjk->ajk", rules, gram) + PENALTY*np.diag(diagonal)
    response = rules @ c
    b = np.linalg.solve(systems, response[:,:,None])[:,:,0]
    gains = 2*b@c.T - np.einsum("ai,gij,aj->ag", b, gram, b)
    objective = .5*gains.mean(axis=1)+.5*gains.min(axis=1)-PENALTY*((b*b)@diagonal)
    chosen = int(objective.argmax())
    return [dict(beta=b[k], grid=k, weights=rules[k].tolist(), gains=gains[k].tolist(),
                 criterion=float(objective[k])) for k in (chosen,0)]


def expand(keys, loadings, weights):
    vector = loadings @ weights
    return {k:float(v) for k,v in zip(keys,vector,strict=True) if abs(v)>1.e-14}


def explain(support):
    return "、".join(" × ".join(LABELS[q] for q in k.split("_")) for k in support)


def estimate(sample, support, adjusted):
    keys, gram, c = sample
    loadings = transform(keys,gram,adjusted)[:,[keys.index(k) for k in support]]
    results = coefficients(loadings.T@gram@loadings, c@loadings)
    if not results:
        return
    fit = {}
    for mode, model in zip(("stress","equal"), results, strict=True):
        terms = expand(keys, loadings, model.pop("beta"))
        if not terms:
            return
        fit[mode] = dict(terms=terms, **model)
    return fit


def matched(sample, support, adjusted):
    fit = estimate(sample, support, adjusted)
    if not fit or fit["stress"]["grid"]==0:
        return
    simple = estimate(sample, support[:2], adjusted)
    if not simple:
        return
    keys,gram,c = sample
    columns = transform(keys,gram,adjusted)[:,[keys.index(k) for k in support]]
    fixed = expand(keys, columns, np.ones(len(support)))
    if not fixed:
        return
    return dict(adjusted=adjusted, support=support, models=fit, fixed=fixed,
                reduced=simple["equal"]["terms"], controlName="同样的四列等权同向",
                secondName="删除两个交互项，重估等组权主列", bridge="")


def transfers(sample, identity):
    for name, group in identity["frozen"].items():
        support=group["support"]
        adjusted=name=="separate"
        fit=estimate(sample,support,adjusted)
        if not fit:
            continue
        fit["equal"]=dict(terms=group["terms"],grid=None)
        seen={detail_key(boost_request(x["terms"])) for x in fit.values()}
        controls=[]
        labels=dict(simple="只用主列逐步学习",first="只保留首项",before="用相同权重保留原始列",
                    single="只保留投影后的首项",signed="只学方向并对各项等波动",common="三列共同方向")
        for key,terms in group["controls"].items():
            if not terms:
                continue
            code=detail_key(boost_request(terms))
            if code not in seen:
                controls.append((terms,labels[key]))
                seen.add(code)
        if len(controls)>=2:
            yield dict(adjusted=adjusted,support=support,models=fit,fixed=controls[0][0],
                       reduced=controls[1][0],controlName=controls[0][1],secondName=controls[1][1],
                       bridge=name)

def choose(sample, identity, rng):
    yield from transfers(sample, identity)
    a = [k for k in sample[0] if "_" not in k]
    pools = {}
    for lhs,rhs in combinations(a, 2):
        for adjusted in (False,True):
            entries=[]
            for i,j in product(("liquid","risk","volume"), repeat=2):
                design=matched(sample,[lhs,rhs,lhs+"_"+i,rhs+"_"+j],adjusted)
                if design:
                    entries.append(design)
            if entries:
                pools[(lhs,rhs,adjusted)]=sorted(entries,key=lambda q:q["models"]["stress"]["criterion"],
                                                 reverse=True)
    def best(key):
        return pools[key][0]["models"]["stress"]["criterion"]
    while pools:
        used=set()
        current=set(pools)
        adjust=False
        while current:
            choices=[k for k in pools if k in current and k[2]==adjust]
            if not choices:
                choices=[k for k in pools if k in current]
            eligible=[k for k in choices if k[:2] not in used] or choices
            group=rng.choice(sorted(eligible,key=best,reverse=True)[:3])
            used.add(group[:2])
            current.remove(group)
            adjust=not group[2]
            yield pools[group].pop(0)
            if not pools[group]:
                del pools[group]


def reduced_score(spec):
    return boost_request(spec["reduced"])


def proposals(trial, prior, identity, table, limit=150):
    sample=unpack(table)
    taken=set()
    previous=set(prior)
    reserved=set()
    out=[]
    for cell in choose(sample,identity,Random(trial["ticket"])):
        if len(out)+2>limit:
            break
        models=cell["models"]
        request={k:boost_request(m["terms"]) for k,m in models.items()}
        codes={detail_key(r) for r in request.values()}
        if len(codes)!=2 or not codes.isdisjoint(previous|taken|reserved):
            continue
        fixed=boost_request(cell["fixed"])
        extra=reduced_score(cell)
        controls={detail_key(r) for r in (fixed,extra)}
        if len(controls)!=2 or not controls.isdisjoint(taken|codes):
            continue
        reserved.update(controls)
        taken.update(codes)
        support=cell["support"]
        label=cell["bridge"] or ("adjusted" if cell["adjusted"] else "raw")
        group=label+"_"+"_".join(support)
        first=len(out)<16
        for mode,body in request.items():
            meta={k:v for k,v in cell.items() if k!="models"}
            meta.update(algorithm="cohort_ridge",family=group,mode=mode,penalty=PENALTY,
                        fit=models[mode],features=("直转 " if cell["bridge"] else "")+
                        ("移除共同方向的" if cell["adjusted"] else "原始") + explain(support),
                        origin=identity["source"],window=int(sum(table["days"][::2])),
                        horizon=1,pairedStart=first,fitSingle=first,priorExtra=prior.get(detail_key(extra)))
            out.append(dict(request=body,ml=meta,controlCode=fixed["regular"],
                            priorControl=prior.get(detail_key(fixed))))
    return out
