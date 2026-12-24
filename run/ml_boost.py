"""Fit a short sequence of stock-level predictors across years and liquidity groups."""
import json
import numpy as np
import pandas as pd

from ml_lag import centered_rank, monthly_stats, previous
from ml_peers import peer_codes, demean_groups
from ml_innovation import innovation_legs
from ml_listed import listed_ratio


def boost_fields():
    return ["TOP3000","returns","close","volume","vwap","industry","sector",
            "implied_volatility_call_20","implied_volatility_put_20",
            "cap","cashflow_op","forward_price_20","forward_price_90"]


def stock_panel(reader):
    data=reader.get_data_frame("returns").sort_index()
    idx,cols=data.index,data.columns
    dates=pd.to_datetime(idx).tz_localize(None)
    if (len(idx)<1600 or idx.has_duplicates or cols.has_duplicates
        or dates[0]<pd.Timestamp("2014-01-01") or dates[-1]>=pd.Timestamp("2023-01-01")):
        raise ValueError("Expected historical development panel")
    def get(name):
        table=reader.members() if name=="TOP3000" else reader.get_data_frame(name)
        if not idx.equals(table.index) or not cols.equals(table.columns):
            table=table.reindex(index=idx,columns=cols)
        if name in ("industry","sector"):
            return peer_codes(table)
        return table.to_numpy(dtype=np.float32,na_value=np.nan)
    r=data.to_numpy(dtype=np.float32,na_value=np.nan)
    del data
    c=get("close")
    v=get("volume")
    active=(get("TOP3000")==1)&np.isfinite(c)&np.isfinite(v)&np.isfinite(r)&(c>0)&(v>0)
    keep=active.sum(axis=1)>=100
    if keep.sum()<1600:
        raise ValueError("Insufficient active stock days")
    r,c,v,active,dates=(x[keep] for x in (r,c,v,active,dates))
    active[:21]=False
    train=dates<"2017-01-01"
    n=int(active[train].sum())
    if np.median(active[train].sum(axis=1))<200:
        raise ValueError("Insufficient stock coverage")
    peer=None
    stats={}
    for name in ("industry","sector"):
        try:
            z=get(name)[keep]
        except (KeyError,ValueError) as e:
            if e.args not in ((name,),("Missing field "+name,)):
                raise
            stats[name]="unavailable"
            continue
        usable=(z>0)&active
        stats[name]=float(usable[train].sum()/n)
        if peer is None and stats[name]>=.85 and np.median(z[train].max(axis=1))>1:
            peer,groups=name,z
        del z,usable
    if peer is None:
        raise ValueError("Missing industry and sector")
    features={}
    def put(name,values,must=True):
        ok=active&np.isfinite(values)
        stats[name]=float(ok[train].sum()/n)
        if stats[name]<.25 and must:
            raise ValueError("Missing stock input "+name)
        if stats[name]>=.25:
            features[name]=centered_rank(values,ok)
    with np.errstate(invalid="ignore",divide="ignore"):
        prior=previous(v,1,20)
        put("liquid",c*prior)
        put("volume",v/prior)
        del prior,v
        put("risk",r*r+19*previous(r*r,1,19))
        put("move",-(r+2*previous(r,1,2)))
        loc=get("vwap")[keep]/c
        put("close",loc+2*previous(loc,1,2))
        del loc
        put("skew",get("implied_volatility_call_20")[keep]-get("implied_volatility_put_20")[keep])
        put("cash",get("cashflow_op")[keep]/get("cap")[keep])
        near=None
        for k in ("forward_price_20","forward_price_90"):
            try:
                f=get(k)[keep]
            except (KeyError,ValueError) as e:
                if e.args not in ((k,),("Missing field "+k,)):
                    raise
                stats[k]="unavailable"
                continue
            if k=="forward_price_20":
                near=f
                put("forward",near/c,False)
            elif near is not None:
                put("spot",(90*near-20*f)/c,False)
                put("slope",(f-near)/c,False)
    inside=active&(groups>0)
    return dict(dates=dates,inside=inside,small=inside&(features["liquid"]>1/6),active=active,
                peer=peer,codes=groups,r=r,coverage=stats,X=features,removed=int((~keep).sum()))


def stock_terms(x):
    modifiers=("liquid","risk","volume")
    primary=[k for k in x if k not in modifiers]
    return primary+[a+"_"+b for a in primary for b in modifiers]


def column(x,key,sl):
    tokens=key.split("_")
    v=x[tokens[0]][sl]
    return v if len(tokens)==1 else 3*v*x[tokens[1]][sl]


def held_column(x,key,lo,hi,days=9):
    """Return rows [lo, hi), using only contemporaneous and past input rows."""
    v=column(x,key,slice(lo+1-days,hi))
    return sum((days-k)*v[days-1-k:len(v)-k] for k in range(days))/(days*(days+1)/2)


def training_moments(base,chunk=32):
    """Store only second moments for three early years and two overlapping populations."""
    dates=base["dates"]
    x=base["X"]
    keys=stock_terms(x)
    cells=[(y,p) for y in (2014,2015,2016) for p in ("inside","small")]
    n=len(keys)
    g=np.zeros((len(cells),n,n))
    c=np.zeros((len(cells),n))
    days=np.zeros(len(cells))
    samples=np.zeros(len(cells))
    for q,(year,pop) in enumerate(cells):
        starts=np.flatnonzero((dates[2:].year==year)&(np.arange(len(dates)-2)>=29))
        if len(starts)<160:
            raise ValueError("Insufficient training dates")
        for lo in range(starts[0],starts[-1]+1,chunk):
            hi=min(starts[-1]+1,lo+chunk)
            mask=base[pop][lo:hi]
            target=base["r"][lo+2:hi+2]
            observed=mask&np.isfinite(target)&base["active"][lo+2:hi+2]
            observed&=np.array((dates[lo+2:hi+2]-dates[lo:hi]).days<=6)[:,None]
            count=observed.sum(axis=1)
            good=count>=30
            observed&=good[:,None]
            w=1/np.sqrt(np.maximum(1,count))
            lab=base["codes"][lo:hi]
            def center(y):
                return (demean_groups(y,lab,observed)*w[:,None])[observed]
            response=center(centered_rank(target,observed))
            cols=np.empty((n,observed.sum()))
            for j,k in enumerate(keys):
                cols[j]=center(held_column(x,k,lo,hi))
            g[q]+=cols@cols.T
            c[q]+=cols@response
            days[q]+=good.sum()
            samples[q]+=observed.sum()
    if np.min(days)<160:
        raise ValueError("Short daily sample")
    return dict(keys=keys,cells=cells,days=days.astype(int),samples=samples.astype(int),
                gram=g/days[:,None,None],xy=c/days[:,None])


def boost_fit(stats,rule="joint",limit=4,ratio=.65):
    keys=stats["keys"]
    gram,xy=stats["gram"],stats["xy"]
    if rule not in ("joint","mean","simple"):
        raise ValueError("Unknown group loss")
    beta=np.zeros(len(keys))
    taken=[]
    steps=[]
    for step in range(limit):
        options=[]
        grad=xy-gram@beta
        for j,k in enumerate(keys):
            if j in taken or (rule=="simple" and "_" in k):
                continue
            diag=gram[:,j,j]
            if diag.mean()<1.e-8:
                continue
            coeff=ratio*grad[:,j].mean()/diag.mean()
            gains=2*coeff*grad[:,j]-coeff**2*diag
            merit=gains.mean() if rule=="mean" else (gains.mean()+gains.min())/2
            options.append((float(merit),j,float(coeff),gains))
        if not options:
            break
        merit,j,coeff,gains=max(options,key=lambda v:v[0])
        if merit<=0:
            break
        beta[j]=coeff
        taken.append(j)
        steps.append(dict(term=keys[j],beta=coeff,gain=gains.tolist(),objective=merit))
    return dict(steps=steps,terms={keys[j]:float(beta[j]) for j in taken})


def projected_fit(stats):
    """Learn payoffs of components after removing one common stock direction in the early sample."""
    keys=stats["keys"]
    index=np.asarray([float(k in ("close","cash","skew")) for k in keys])
    if index.sum()!=3:
        raise ValueError("Three stock columns required")
    moment=stats["gram"].mean(axis=0)@index
    risk=index@moment
    if risk<=1.e-8:
        raise ValueError("No variation in the common direction")
    z=np.eye(len(keys))-np.outer(index,moment/risk)
    a=boost_fit(dict(keys=keys,gram=z.T@stats["gram"]@z,xy=stats["xy"]@z))
    def expand(steps):
        raw=np.zeros(len(keys))
        for item in steps:
            raw[keys.index(item["term"])]=item["beta"]
        projected=z@raw
        if not np.isclose(projected@moment,0.,atol=1.e-12,rtol=0.):
            raise ValueError("Nonzero training covariance")
        return {k:float(b) for k,b in zip(keys,projected) if abs(b)>1.e-14}
    return a,dict(separate=expand(a["steps"]),single=expand(a["steps"][:1]),
                  before=a["terms"],common={"close":1.,"cash":1.,"skew":1.})


def association(a,b):
    return float(np.corrcoef(a,b)[0,1]) if min(np.std(a),np.std(b))>0 else None


def frozen_models(stats):
    fitted={m:boost_fit(stats,m) for m in ("joint","mean","simple")}
    held={k:fit["terms"] for k,fit in fitted.items()}
    terms=held["joint"]
    held["first"]=dict(list(terms.items())[:1])
    held["signed"]={k:float(np.sign(v)/np.sqrt(stats["gram"][:,stats["keys"].index(k),
                                                              stats["keys"].index(k)].mean())) for k,v in terms.items()}
    fitted['separate'],extra=projected_fit(stats)
    held.update(extra)
    return fitted,held


def stock_score(base,terms):
    x=base["X"]
    s=np.zeros_like(base["r"])
    for key,b in terms.items():
        s+=b*column(x,key,slice(None))
    s[base["dates"]<"2017-01-01"]=0
    return s


def boost_study(reader):
    base=stock_panel(reader)
    stats=training_moments(base)
    fit,held=frozen_models(stats)
    dates=base["dates"]
    valid=(dates[:-2]>="2019-01-01")&(dates[2:]<"2023-01-01")
    check=(dates[:-2]>="2017-01-01")&(dates[2:]<"2019-01-01")
    if valid.sum()<850 or check.sum()<410:
        raise ValueError("Short evaluation calendar")
    months,idx=np.unique(dates[2:][valid].strftime("%Y-%m"),return_inverse=True)
    year=np.array([s[:4] for s in months])
    def sums(v):
        return np.bincount(idx,weights=v[valid],minlength=len(months))
    n=len(stats["keys"])
    i,j=np.triu_indices(n)
    moments=dict(keys=stats["keys"],cells=stats["cells"],days=stats["days"].tolist(),
                 samples=stats["samples"].tolist(),xy=stats["xy"].tolist(),
                 upper=stats["gram"][:,i,j].tolist())
    result=dict(peer=base["peer"],coverage=base["coverage"],removed=base["removed"],days=len(dates),
                fit=fit,terms=held,positions={},difference={},training=moments)
    data={}
    for name,t in held.items():
        score=stock_score(base,t)
        for tag in ("","_liquid"):
            legs=innovation_legs(base,score,liquid=bool(tag))
            key=name+tag
            y=legs["bp"]
            data[key]=sums(y)
            data[key+"_long"]=sums(legs["buy"])
            result["positions"][key]=dict(checkBp=float(y[check].sum()),validationBp=float(y[valid].sum()),
                checkRatio=listed_ratio(y[check]),validationRatio=listed_ratio(y[valid]),
                live=int(legs["live"][valid].sum()),days=int(valid.sum()),monthly=monthly_stats(data[key],year),
                turnover=float(legs["turn"][valid].mean()),missing=float(legs["missing"][valid].mean()),
                longBp=float(legs["buy"][valid].sum()),shortBp=float(legs["sell"][valid].sum()))
    for tag in ("","_liquid"):
        for other in ("first","mean","simple","signed"):
            ref=other+tag
            result["difference"][ref]=monthly_stats(data["joint"+tag]-data[ref],year)
    result["promote"]=bool(any("_" in k for k in held["joint"])
        and all(result["positions"]["joint"+tag]["checkRatio"]>0
            and result["positions"]["joint"+tag]["validationRatio"]>0
            and result["difference"]["first"+tag]["mean"]>0
            and result["difference"]["simple"+tag]["mean"]>0 for tag in ("","_liquid")))
    result["association"]={}
    advance=len(fit["separate"]["steps"])>=2
    for tag in ("","_liquid"):
        value=data["separate"+tag]
        for other in ("before","single","joint","common"):
            ref=other+tag
            result["difference"]["separate_"+ref]=monthly_stats(value-data[ref],year)
        for method in ("joint","before","separate"):
            result["association"][method+tag]=association(data[method+tag],data["common"+tag])
        rho=result["association"]["separate"+tag]
        pos=result["positions"]["separate"+tag]
        advance=(advance and pos["checkRatio"]>0 and pos["validationRatio"]>=.8
                 and result["difference"]["separate_single"+tag]["mean"]>0
                 and rho is not None and abs(rho)<=.5)
    result["promoteSeparate"]=bool(advance)
    df=pd.DataFrame(data,index=months)
    if len(df)!=48 or not np.isfinite(df.to_numpy()).all():
        raise ValueError("Incomplete monthly history")
    result["byMonth"]=dict(index=list(df.index),columns=list(df.columns),data=df.round(9).values.tolist())
    return result
