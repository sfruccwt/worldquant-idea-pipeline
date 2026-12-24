"""Stock-level return labels that follow the intended holding weights, for use in BRAIN Labs."""
import numpy as np
import pandas as pd
from ml_peers import peer_codes, demean_groups, choose_peers
from ml_lag import centered_rank, previous, monthly_stats, masks


def path_features():
    return {
        "pricing":["pressure","gap","revision"],
        "disclosure":["pressure","revision","insiders","sales"],
        "expectation":["gap","revision","insiders","sales"],
        "combined":["pressure","gap","revision","insiders","sales"],
    }


def path_fields():
    return ["TOP3000","returns","close","volume","vwap","industry","sector",
            "implied_volatility_call_20","implied_volatility_put_20","anl4_afv4_eps_mean",
            "buy_to_total_amount_ratio_1yr","actual_vs_predicted_surprise_pct_quarterly_revenue_long"]


def read_path(reader):
    r=reader.get_data_frame("returns").sort_index()
    d=pd.to_datetime(r.index).tz_localize(None)
    if len(d)<700 or d.has_duplicates or d[0]<pd.Timestamp("2014-01-01") or d[-1]>=pd.Timestamp("2023-01-01"):
        raise ValueError("Require development dates")
    index,columns=r.index,r.columns
    def get(name):
        frame=reader.members() if name=="TOP3000" else reader.get_data_frame(name)
        if not frame.index.equals(index) or not frame.columns.equals(columns):
            frame=frame.reindex(index=index,columns=columns)
        if name in ("industry","sector"):
            return peer_codes(frame)
        return frame.to_numpy(dtype=np.float32)
    ret=r.to_numpy(dtype=np.float32)
    del r
    close=get("close")
    vol=get("volume")
    active=(get("TOP3000")==1)&np.isfinite(close)&(close>0)&np.isfinite(vol)&(vol>0)&np.isfinite(ret)
    liquid=active&(centered_rank(close*previous(vol,1,20),active)>1/6)
    del vol
    grouping,groups,checked=choose_peers(get,d,active)
    early=d<"2019-01-01"
    x={}
    coverage={}
    def add(key,raw):
        ok=np.isfinite(raw)&active
        coverage[key]=float(ok[early].sum()/max(1,active[early].sum()))
        if coverage[key]<.05:
            raise ValueError("Insufficient signal coverage")
        x[key]=centered_rank(raw,ok)[:-2]
    with np.errstate(invalid="ignore",divide="ignore"):
        price=get("vwap")/close
        pressure=price+previous(price,1,2)*2
        pressure[:2]=np.nan
        add("pressure",pressure)
        del price,pressure
        add("gap",get("implied_volatility_call_20")-get("implied_volatility_put_20"))
        eps=get("anl4_afv4_eps_mean")
        move=np.full_like(eps,np.nan)
        move[63:]=(eps[63:]-eps[:-63])/close[63:]
        add("revision",move)
        del move,eps
    add("insiders",get("buy_to_total_amount_ratio_1yr"))
    add("sales",get("actual_vs_predicted_surprise_pct_quarterly_revenue_long"))
    return dict(dates=d[:-2],ends=d[2:],active=active[:-2],universe=active,
                groups=groups,liquid=liquid[:-2],returns=ret,future=ret[2:],
                valid=active[:-2]&np.isfinite(ret[2:]),coverage=coverage,
                grouping=grouping,groupCoverage=checked,X=x)


def path_target(base,kind):
    shapes={"first":[1],"early":[5,4,3,2,1],"flat":[1,1,1,1,1],"late":[1,2,3,4,5]}
    weights=shapes[kind]
    h=len(weights)
    n=len(base["returns"])-1-h
    y=np.zeros((n,base["returns"].shape[1]),dtype=np.float32)
    for j,w in enumerate(weights):
        y+=base["returns"][2+j:2+j+n]*w
    y/=sum(weights)
    peers=base["groups"][1+h:]
    membership=base["universe"][1+h:]
    valid=membership&np.isfinite(y)
    rank=centered_rank(y,valid)
    residual=demean_groups(rank,peers,valid)
    usable=valid&(peers>0)&base["active"][:n]
    return residual,usable,h


def learn_path(base,kind,w=378):
    """Gradient of the cross-sectional squared loss at zero. Last realized outcome is t-1."""
    y,mask,h=path_target(base,kind)
    size=mask.sum(axis=1)
    coefficients={}
    for key,x in base["X"].items():
        moment=np.einsum("ij,ij,ij->i",x[:len(y)],y,mask,dtype=np.float64)/np.maximum(1,size)
        m=pd.Series(moment).where(size>=200).reindex(range(len(x)))
        coefficients[key]=m.rolling(w,min_periods=int(.8*w)).mean().shift(h+2).fillna(0.).to_numpy()
    return coefficients


def path_score(x,weights,keys):
    score=np.zeros_like(x[keys[0]],dtype=np.float32)
    for k in keys:
        if weights is None:
            score+=x[k]
        else:
            score+=x[k]*weights[k].astype(np.float32)[:,None]
    return score


def path_earned(base,score,liquid=False):
    selected=base["liquid" if liquid else "active"]
    groups=base["groups"][:-2]
    decayed=score*5
    for k in range(1,5):
        decayed[k:]+=score[:-k]*(5-k)
    w=demean_groups(decayed,groups,selected)
    gross=np.abs(w).sum(axis=1,dtype=float)
    w*=2/np.where(gross>1.e-8,gross,np.inf)[:,None]
    missing=~np.isfinite(base["future"])
    daily=1.e4*np.where(missing,0,w*base["future"]).sum(axis=1,dtype=float)
    net=np.zeros(len(w))
    net[1:]=np.abs(w[1:]-w[:-1]).sum(axis=1,dtype=float)/4
    return dict(bp=daily,turn=net,live=gross>1.e-8,missing=(np.abs(w)*missing).sum(axis=1,dtype=float)/2)


def path_ratio(x):
    s=x.std(ddof=1)
    if len(x)<80 or s<1.e-6:
        raise ValueError("Insufficient variation")
    return float(np.sqrt(252)*x.mean()/s)


def select_path(base,weights):
    train,_=masks(base)
    years=np.asarray(base["ends"].year)
    evidence={}
    for name,keys in path_features().items():
        score=path_score(base["X"],weights,keys)
        ratios={}
        for liquid,scope in ((False,"all"),(True,"liquid")):
            v=path_earned(base,score,liquid)
            ratios[scope]=[path_ratio(v["bp"][train&(years==year)]) for year in (2016,2017,2018)]
        evidence[name]=dict(fields=keys,ratios=ratios,worst=min(ratios["all"]+ratios["liquid"]))
    return max(evidence,key=lambda k:evidence[k]["worst"]),evidence


def path_metrics(base,chosen,weights):
    _,hold=masks(base)
    keys=path_features()[chosen]
    measures={}
    details={}
    x=base["X"]
    for indicator in ("pressure","gap","revision"):
        measures[indicator]=path_earned(base,x[indicator])["bp"][hold]
    for name,coef in weights.items():
        score=path_score(x,coef,keys)
        v=path_earned(base,score)
        daily=v["bp"][hold]
        liquid=path_earned(base,score,True)["bp"][hold]
        measures[name]=daily
        measures[name+"_liquid"]=liquid
        record=dict(dailyRatio=path_ratio(daily),liquidRatio=path_ratio(liquid),
                    meanMissing=float(v["missing"][hold].mean()),meanTurn=float(v["turn"][hold].mean()),
                    live=int(v["live"][hold].sum()),
                    correlation={k:float(np.corrcoef(measures[k],daily)[0,1]) for k in ("pressure","gap","revision")})
        if coef is not None:
            record["coef"]={k:[float(np.median(coef[k][hold])),float((coef[k][hold]>0).mean())] for k in keys}
        details[name]=record
    month=base["ends"][hold].strftime("%Y-%m").to_numpy()
    sums=pd.DataFrame(dict(month=month,days=1,**measures)).groupby("month").sum().round(7)
    years=np.array([m[:4] for m in sums.index])
    stats={k:monthly_stats(sums[k].to_numpy(),years) for k in measures}
    for comparator in ("first","late","flat","fixed"):
        for suffix in ("","_liquid"):
            delta=sums["early"+suffix]-sums[comparator+suffix]
            stats["above_"+comparator+suffix]=monthly_stats(delta.to_numpy(),years)
    rows=sums.reset_index()
    return dict(observed=details,stats=stats,monthCount=len(sums),
                byMonth=dict(columns=rows.columns.tolist(),data=rows.to_numpy().tolist()))


def study_path(reader):
    base=read_path(reader)
    train,hold=masks(base)
    if train.sum()<400 or hold.sum()<400:
        raise ValueError("Short development sample")
    weights={kind:learn_path(base,kind) for kind in ("early","flat","late","first")}
    chosen,grid=select_path(base,weights["early"])
    weights["fixed"]=None
    metrics=path_metrics(base,chosen,weights)
    metrics.update(coverage=base["coverage"],chosen=chosen,candidates=grid,
                   grouping=base["grouping"],groupCoverage=base["groupCoverage"],
                   fieldReads=reader.evidence,trainDays=int(train.sum()),evaluationDates=int(hold.sum()),
                   selectionThrough=str(base["ends"][train].max().date()),
                   evaluateFrom=str(base["dates"][hold].min().date()),
                   evaluateThrough=str(base["ends"][hold].max().date()))
    return metrics
