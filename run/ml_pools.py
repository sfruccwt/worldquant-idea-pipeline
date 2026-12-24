"""Jointly estimate stock responses in the full market and in the liquid subset."""
from itertools import combinations, product
from random import Random

import numpy as np

from discovery_search import detail_key
from ml_limits import explain
from ml_margin import exposure_stats, families, unpack_margin
from ml_margin_expression import margin_request
from ml_panel import inspect_request


def system(row,idx):
    take=np.ix_(idx,idx)
    gram=row["gram"][take]
    scale=gram.trace()
    if np.min(gram.diagonal())<1.e-8:
        return None
    h=gram+.15*np.diag(gram.diagonal())
    for key,penalty in (("risk",1.),("shift",.5)):
        v=row[key][take]
        if v.trace()<1.e-12:
            return None
        h+=penalty*scale/v.trace()*v
    return h,row["xy"][idx],gram


def estimate(keys,rows,support):
    idx=[keys.index(k) for k in support]
    left,right=[system(q,idx) for q in rows[:2]]
    if left is None or right is None:
        return None
    a,u,m=left
    b,v,n=right
    regularizer=.5*np.diag((m+n).diagonal())
    lhs=np.block([[a+regularizer,-regularizer],[-regularizer,b+regularizer]])
    both=np.linalg.solve(lhs,np.r_[u,v]).reshape(2,-1)
    shared=(2*both[0]+both[1])/3
    if np.min(abs(np.vstack([both,shared])))<=1.e-10 or np.max(abs(both[0]-both[1]))<1.e-9:
        return None
    target=[]
    for col,row,check in zip(both,rows[:2],rows[2:],strict=True):
        x=np.zeros(len(keys))
        x[idx]=col
        train,confirm=exposure_stats([row,check],x)
        if train["improvement"]<=0:
            return None
        target.append(dict(fit=train,check=confirm))
    merit=min(t["check"]["annualRatio"] for t in target)
    return dict(support=list(support),full=dict(zip(support,map(float,both[0]))),
                liquid=dict(zip(support,map(float,both[1]))),shared=dict(zip(support,map(float,shared))),
                blocks=target,criterion=float(merit))


def enumerate_groups(keys,rows):
    choices=[]
    for parts in combinations(families(),3):
        for group in product(*parts):
            inputs={k.split("_")[0] for k in group}
            if "move" in inputs or not set(group).issubset(keys) or len(inputs)!=3:
                continue
            model=estimate(keys,rows,group)
            if model is not None and model["criterion"]>0:
                choices.append(model)
    return sorted(choices,key=lambda v:-v["criterion"])


def interleave(entries):
    """Alternate positive shared slopes and at least one negative shared slope."""
    pools=([],[])
    for entry in entries:
        changes=any(x<0. for x in entry["shared"].values())
        pools[int(changes)].append(entry)
    for i in range(max(map(len,pools))):
        for pool in pools:
            if i<len(pool):
                yield pool[i]


def ordering(archive,ticket):
    keys,rows=unpack_margin(archive)
    pending=enumerate_groups(keys,rows)
    gram=(rows[0]["gram"]+rows[1]["gram"])/2
    rng=Random(ticket)
    while pending:
        prior=[]
        group=[]
        later=[]
        for record in interleave(pending):
            coef=np.asarray([record["shared"].get(k,0.) for k in keys])
            view=coef/np.sqrt(coef@gram@coef)
            if any(abs(view@gram@z)>.72 for z in prior):
                later.append(record)
            else:
                group.append(record)
                prior.append(view)
        shuffled=[]
        for i in range(0,len(group),5):
            block=group[i:i+5]
            rng.shuffle(block)
            shuffled.extend(block)
        yield from interleave(shuffled)
        pending=later


def joint_request(model,mode):
    keys=model["support"]
    if mode=="common":
        return margin_request(model["shared"])
    fixed=margin_request({k:1. for k in keys})
    if mode=="fixed":
        return fixed
    if mode not in ("gate","smooth"):
        raise ValueError(mode)
    declarations=fixed["regular"].split(";\n")[:-1]
    if not any(x.startswith("charvalliquid = ") for x in declarations):
        declarations.append("charvalliquid = add(rank(close * ts_delay(ts_mean(volume, 20), 1)) - 0.5, 0, filter=true)")
    for i,key in enumerate(keys):
        factors=" * ".join("charval"+k for k in key.split("_"))
        declarations.append(f"signalpart{i} = {factors}")
    scale=max(abs(x) for k in ("full","liquid") for x in model[k].values())
    def part(k):
        weights=[(3 if "_" in key else 1)*model[k][key]/scale for key in keys]
        seq=[]
        for i,w in enumerate(weights):
            sign=(" - " if w<0 else " + ") if i else ("-" if w<0 else "")
            number=f"{abs(w):.10f}"
            if float(number)==0:
                raise ValueError("Zero loading after rounding")
            seq.append(f"{sign}{number} * signalpart{i}")
        return "".join(seq)
    declarations+=["fullscore = "+part("full"),"liquidscore = "+part("liquid")]
    if mode=="gate":
        declarations.append("if_else(charvalliquid > 0.1666666667, liquidscore, fullscore)")
    else:
        declarations.extend(["liqrank = charvalliquid + 0.5","fullscore + liqrank * liqrank * (liquidscore - fullscore)"])
    request=dict(fixed,regular=";\n".join(declarations))
    errors=inspect_request(request)["errors"]
    if errors:
        raise ValueError(errors)
    return request


def constant_response(spec):
    return joint_request(spec["fit"],"common")


def proposals(trial,prior,origin,table,limit=150):
    skip=set(prior)
    controls=set()
    library=[]
    for model in ordering(table,trial["ticket"]):
        if len(library)+2>limit:
            return library
        arms={m:joint_request(model,m) for m in ("gate","smooth","fixed","common")}
        keys={m:detail_key(q) for m,q in arms.items()}
        if len(set(keys.values()))!=4 or any(keys[k] in skip|controls for k in ("gate","smooth")):
            continue
        controls.update((keys["common"],keys["fixed"]))
        selected=len(library)<16
        s=model["support"]
        for mode in ("gate","smooth"):
            skip.add(keys[mode])
            meta=dict(algorithm="coupled_pool",mode=mode,family="pool_"+"_".join(s),support=s,
                      features=explain(s),horizon=1,window=origin["days"][0],origin=origin["source"],
                      fit=model,penalty=1.,pairedStart=selected,fitSingle=selected,
                      priorExtra=prior.get(keys["common"]))
            library.append(dict(ml=meta,request=arms[mode],controlCode=arms["fixed"]["regular"],
                                priorControl=prior.get(keys["fixed"])))
    return library
