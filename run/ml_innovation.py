"""Measure the return from stock-level innovations when the initial score is not traded."""
import json
import numpy as np
import pandas as pd

from ml_lag import centered_rank, previous, monthly_stats
from ml_peers import choose_peers, demean_groups, peer_codes
from ml_listed import listed_periods, listed_ratio


def innovation_fields():
    return ["TOP3000","returns","close","volume","vwap","industry","sector",
            "implied_volatility_call_20","implied_volatility_put_20",
            "cashflow_op","cap","anl4_afv4_eps_mean"]


def innovation_groups():
    return {"trading":["trading"],"options":["options"],"revision":["revision"],
            "two":["trading","options"],"three":["trading","options","revision"]}


def origin_bins(score,active):
    rank=centered_rank(score,active)+.5
    group=np.searchsorted(np.arange(1,10)/10,rank,side="right").astype(np.int32)
    return np.where(active,group+1,0)


def innovation_base(reader):
    data=reader.get_data_frame("returns").sort_index()
    d=pd.to_datetime(data.index).tz_localize(None)
    if len(d)<1000 or d.has_duplicates or d[0]<pd.Timestamp("2014-01-01") or d[-1]>=pd.Timestamp("2023-01-01"):
        raise ValueError("Development observations only")
    def get(name):
        frame=reader.members() if name=="TOP3000" else reader.get_data_frame(name)
        if not frame.index.equals(data.index) or not frame.columns.equals(data.columns):
            frame=frame.reindex(index=data.index,columns=data.columns)
        if name in ("industry","sector"):
            return peer_codes(frame)
        return frame.to_numpy(dtype=np.float32,na_value=np.nan)
    ret=data.to_numpy(dtype=np.float32,na_value=np.nan)
    c=get("close")
    v=get("volume")
    active=(get("TOP3000")==1)&np.isfinite(ret)&np.isfinite(c)&np.isfinite(v)&(c>0)&(v>0)
    active[:63]=False
    early=d<"2019-01-01"
    peer,groups,checked=choose_peers(get,d,active)
    if peer=="market" or np.median(active[early].sum(axis=1))<200:
        raise ValueError("Historical classification and membership required")
    inside=active&(groups>0)
    evidence={}
    def factor(name,z):
        valid=active&np.isfinite(z)
        evidence[name]=float(valid[early].sum()/active[early].sum())
        if evidence[name]<.1:
            raise ValueError("Insufficient coverage "+name)
        return centered_rank(z,valid)
    with np.errstate(divide="ignore",invalid="ignore"):
        average=previous(v,1,20)
        liquid=inside&(centered_rank(c*average,active)>1/6)
        a=factor("activity",v/average)
        del v,average
        raw=get("vwap")/c
        p=factor("pressure",raw+2*previous(raw,1,2))
        del raw
        g=factor("gap",get("implied_volatility_call_20")-get("implied_volatility_put_20"))
        f=factor("yield",get("cashflow_op")/get("cap"))
        anchor=.008*(p+g+f)
        bins=origin_bins(anchor,active)
        x={"trading":demean_groups(p*a,bins,active)}
        del p,f,a
        risk=ret*ret
        u=factor("risk",risk+19*previous(risk,1,19))
        x["options"]=demean_groups(g*u,bins,active)
        del g,risk,u
        eps=get("anl4_afv4_eps_mean")
        change=np.full_like(eps,np.nan)
        change[63:]=(eps[63:]-eps[:-63])/c[63:]
        revised=factor("revision",change)
        x["revision"]=demean_groups(revised,bins,active)
    return dict(dates=d,active=active,inside=inside,small=liquid,group=peer,codes=groups,
                groupCoverage=checked,X=x,coverage=evidence,r=ret,anchor=anchor,close=c)


def innovation_fit(base,h=5,window=378):
    """Same innovation and rolling loss whether or not we add the anchor on the trade date."""
    c=base["close"]
    n=len(c)-h-1
    if n<=window or h<1 or window<2:
        raise ValueError("Short stock panel")
    with np.errstate(divide="ignore",invalid="ignore"):
        gain=c[h+1:]/c[1:1+n]
    valid=base["active"][h+1:]&np.isfinite(gain)&(c[1:1+n]>0)
    error=centered_rank(gain,valid)-base["anchor"][:n]
    valid&=base["active"][:n]
    count=valid.sum(axis=1)
    def moment(a,b):
        m=np.einsum("ij,ij,ij->i",a[:n],b[:n],valid,dtype=float)/np.maximum(1,count)
        series=pd.Series(m).where(count>=180).reindex(range(len(c)))
        return series.rolling(window,min_periods=int(.8*window)).mean().shift(h+2).fillna(0.).to_numpy()
    betas={}
    for k,x in base["X"].items():
        penalty=.02 if k=="revision" else .005
        betas[k]=moment(x,error)/(moment(x,x)+penalty)
    return betas


def innovation_legs(base,score,liquid=False,decay=9):
    eligible=base["small" if liquid else "inside"][:-2]
    smooth=score[:-2]*decay
    for j in range(1,decay):
        smooth[j:]+=score[:-j-2]*(decay-j)
    w=demean_groups(smooth,base["codes"][:-2],eligible)
    gross=np.abs(w).sum(axis=1,dtype=float)
    w*=2/np.where(gross>1.e-8,gross,np.inf)[:,None]
    future=base["r"][2:]
    missing=~np.isfinite(future)
    ret=np.where(missing,0.,future)
    long=1.e4*np.einsum("ij,ij->i",np.maximum(0,w),ret,dtype=float)
    short=1.e4*np.einsum("ij,ij->i",np.minimum(0,w),ret,dtype=float)
    lost=np.einsum("ij,ij->i",np.abs(w),missing,dtype=float)/2
    turn=np.zeros(len(w))
    turn[1:]=np.abs(w[1:]-w[:-1]).sum(axis=1,dtype=float)/4
    return dict(bp=long+short,buy=long,sell=short,missing=lost,turn=turn,live=gross>1.e-8)


def innovation_score(base,betas,keys):
    learned=np.zeros_like(base["anchor"])
    directed=np.zeros_like(learned)
    for k in keys:
        x=base["X"][k]
        learned+=x*betas[k].astype(np.float32)[:,None]
        directed+=x*(1/np.sqrt(12.) if k=="revision" else 1.)
    return learned,directed


def innovation_correlate(a,b):
    if min(a.std(),b.std())<1.e-8:
        return None
    return float(np.corrcoef(a,b)[0,1])


def study_innovations(reader):
    base=innovation_base(reader)
    train,val=listed_periods(base)
    coefs=innovation_fit(base)
    years=base["dates"][2:].year
    month=base["dates"][2:][val].strftime("%Y-%m")
    profiles={}
    sums={}
    views={}
    for short,key in [(False,""),(True,"_small")]:
        r=innovation_legs(base,base["anchor"],short)
        views[key]=r["bp"][val]
        sums["anchor"+key]=views[key]
    for name,keys in innovation_groups().items():
        learned,directed=innovation_score(base,coefs,keys)
        details={}
        for method,x in (("pure",learned),("fixed",directed),("add",learned+base["anchor"])):
            for smaller,suffix in [(False,""),(True,"_small")]:
                r=innovation_legs(base,x,smaller)
                pnl=r["bp"]
                v=pnl[val]
                identity=method+suffix
                sums[name+"_"+identity]=v
                details[identity]=dict(trainRatio=listed_ratio(pnl[train]),validRatio=listed_ratio(v),
                  yearlyTrain=[listed_ratio(pnl[train&(years==q)]) for q in range(2016,2019)],
                  correlation=innovation_correlate(v,views[suffix]),missing=float(r["missing"][val].mean()),
                  turn=float(r["turn"][val].mean()),live=int(r["live"][val].sum()))
                if method=="pure" and not smaller:
                    sums[name+"_buy"]=r["buy"][val]
                    sums[name+"_sell"]=r["sell"][val]
        profiles[name]=details
    table=pd.DataFrame(sums,index=month).groupby(level=0).sum().round(7)
    year=np.array([int(m[:4]) for m in table.index])
    stats={k:monthly_stats(table[k],year) for k in table}
    for name in innovation_groups():
        for suffix in ("","_small"):
            q=table[name+"_pure"+suffix]
            for k in ("fixed","add"):
                stats[name+"_vs_"+k+suffix]=monthly_stats(q-table[name+"_"+k+suffix],year)
            stats[name+"_above_anchor"+suffix]=monthly_stats(table[name+"_add"+suffix]-table["anchor"+suffix],year)
    detail=json.loads(table.rename_axis("month").reset_index().to_json(orient="split",double_precision=7,index=False))
    weights={}
    for k,z in coefs.items():
        v=z[:-2][val]
        weights[k]=dict(median=float(np.median(v)),positive=float((v>0).mean()),sd=float(np.std(v)))
    return dict(fieldReads=reader.evidence,coverage=base["coverage"],group=base["group"],
                groupCoverage=base["groupCoverage"],trainDates=int(train.sum()),validDates=int(val.sum()),
                trainThrough=str(base["dates"][2:][train][-1].date()),
                firstValid=str(base["dates"][:-2][val][0].date()),lastValid=str(base["dates"][2:][val][-1].date()),
                profiles=profiles,weights=weights,stats=stats,byMonth=detail)
