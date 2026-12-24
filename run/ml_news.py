"""Fit return-tail classifiers from information in company news, revisions and insider reports."""
import json
import numpy as np
import pandas as pd


def sources():
    return dict(
        surprise=["actual_vs_predicted_surprise_pct_annual_earnings_long",
                  "actual_vs_predicted_surprise_pct_quarterly_revenue_long"],
        cuts=["analyst_count_decreasing_annual_eps_30d_long",
              "analyst_count_decreasing_next_quarter_eps_30d_long",
              "analyst_count_decreasing_annual_eps_7d_long",
              "analyst_count_decreasing_next_quarter_eps_7d_long"],
        answers=["count_negative_profitability_answer","count_negative_cashflow_answer",
                 "count_negative_leverage_answer","answer_chunk_count"],
        insiders=["buy_to_total_amount_ratio_1mo","buy_to_total_amount_ratio_1yr"])


def news_panel(panel):
    """All label horizons are separated. Drop the training period crossing the calendar cut."""
    ret=panel.get_data_frame("returns").sort_index()
    dates=pd.to_datetime(ret.index).tz_localize(None)
    if not dates.is_monotonic_increasing or dates[-1]>=pd.Timestamp("2023-01-01"):
        raise ValueError("Development dates only")
    r=ret.to_numpy(dtype=np.float32)
    s=np.arange(63,len(ret)-11,10)
    s=s[(dates[s+11]-dates[s]).days<=21]

    def values(frame):
        return frame.reindex(index=ret.index,columns=ret.columns).to_numpy(dtype=np.float32)

    members=values(panel.members())[s]==1
    def get(name):
        return values(panel.get_data_frame(name))
    price=get("close")[s]
    vol=get("volume")
    amount=price*sum(vol[s-l] for l in range(1,21))/20
    cap=get("cap")[s]
    seen=members & np.isfinite(price) & (price>0) & np.isfinite(r[s]) & (vol[s]>0) & np.isfinite(vol[s])
    seen &= np.isfinite(cap) & (cap>0)
    del vol
    def ranks(x):
        ok=seen & np.isfinite(x)
        return pd.DataFrame(np.where(ok,x,np.nan)).rank(axis=1,pct=True).to_numpy(dtype="float32")
    groups=np.ceil(np.nan_to_num(ranks(cap))*5).astype(int)-1
    liquid=ranks(amount)>2/3
    future=np.ones_like(price,dtype=float)
    for k in range(2,12):
        future*=1+r[s+k]
    future=np.where(seen&np.isfinite(future),future-1,np.nan)
    x={}
    missing={}
    def add(name,level):
        x[name]=ranks(level)-.5
    def optional(name):
        try:
            return get(name)[s]
        except (ValueError,KeyError,TypeError,AttributeError) as exc:
            missing[name]=type(exc).__name__
            return None
    forecast=get("anl4_afv4_eps_mean")
    add("eps_change",(forecast[s]-forecast[s-63])/np.where(price>0,price,np.nan))
    del forecast,r
    for family,fields in sources().items():
        if family=="answers":
            length=optional(fields[-1])
            if length is None:
                continue
            length=np.where(length>0,length,np.nan)
            for i,key in enumerate(fields[:-1]):
                a=optional(key)
                if a is not None:
                    add("answer"+str(i),a/length)
            del length
        elif family=="cuts":
            for i in (0,1):
                total=optional(fields[i])
                latest=optional(fields[i+2])
                if total is not None:
                    add("cuts"+str(i),total)
                if total is not None and latest is not None:
                    add("recent"+str(i),latest-total*(7/30))
        else:
            for i,key in enumerate(fields):
                a=optional(key)
                if a is not None:
                    add(family+str(i),a)
    return x,groups,future,liquid,dates[s],dates[s+11],missing

def target(future,groups):
    """Upper versus lower local quintile. Middle observations have no class."""
    out=np.full(future.shape,np.nan,dtype="float32")
    for k in range(5):
        rank=pd.DataFrame(np.where(groups==k,future,np.nan)).rank(axis=1,pct=True).to_numpy()
        out[rank>.8]=1
        out[rank<=.2]=0
    return out


def features(panel,groups,train):
    active=groups>=0
    n=(train[:,None]&active).sum()
    idx=np.arange(len(groups))[:,None]*5+np.maximum(groups,0)
    denominator=np.maximum(1,np.bincount(idx.ravel(),active.ravel(),minlength=len(groups)*5))
    coverage={}
    fields={}
    for name,raw in panel.items():
        usable=np.isfinite(raw)&active
        frac=(usable & train[:,None]).sum()/n
        z=np.where(usable,raw,0)
        mean=np.bincount(idx.ravel(),z.ravel(),minlength=len(groups)*5)/denominator
        centered=np.where(active,z-mean[idx],0).astype("float32")
        rms=float(np.sqrt((centered[train]**2).sum()/n))
        coverage[name]=dict(trainingShare=float(frac),trainingRMS=rms)
        if frac>=.05 and rms>=.02:
            fields[name]=centered
    if "eps_change" not in fields or len(fields)<3:
        raise ValueError("Insufficient coverage of news predictors")
    return fields,coverage


def ridge_logit(x,y,w,lam=.01):
    beta=np.zeros(x.shape[1])
    for i in range(25):
        p=1/(1+np.exp(-np.clip(x@beta,-30.,30.)))
        grad=x.T@(w*(p-y))+lam*beta
        hessian=(x.T*(w*p*(1-p)))@x + lam*np.eye(len(beta))
        step=np.linalg.solve(hessian,grad)
        beta-=step
        if max(abs(step))<1e-8:
            return beta
    raise ValueError("No convergence")


def fit_news(panel,groups,future,dates,ends):
    train=(ends<pd.Timestamp("2019-01-01"))&(np.isfinite(future).sum(axis=1)>=200)
    if train.sum()<30:
        raise ValueError("Not enough training dates")
    fields,coverage=features(panel,groups,train)
    keys=list(fields)
    y=target(future,groups)
    dates_ix,stocks=np.nonzero(train[:,None]&np.isfinite(y))
    labels=y[dates_ix,stocks].astype(float)
    category=dates_ix*2+labels.astype(int)
    counts=np.bincount(category)
    weights=1/counts[category]
    weights/=weights.sum()
    x=np.column_stack([v[dates_ix,stocks] for v in fields.values()]).astype(float)
    beta=ridge_logit(x,labels,weights)
    families=[["surprise0","surprise1"],["cuts0","cuts1","recent0","recent1"],
              ["answer0","answer1","answer2"],["insiders0","insiders1"]]
    reduced=["eps_change"]
    importance={name:float(abs(b)*coverage[name]["trainingRMS"]) for name,b in zip(keys,beta)}
    for names in families:
        available=[name for name in names if name in keys]
        if available:
            reduced.append(max(available,key=importance.get))
    sparse=ridge_logit(x[:,[keys.index(k) for k in reduced]],labels,weights)
    base=ridge_logit(x[:,[keys.index("eps_change")]],labels,weights)
    equal={k:(-1. if k.startswith(("cuts","recent","answer")) else 1.) for k in keys}
    models=dict(full=dict(zip(keys,beta.tolist())),compact=dict(zip(reduced,sparse.tolist())),
                revision=dict(eps_change=float(base[0])),fixed=dict(eps_change=1.),equal=equal)
    return dict(models=models,contribution=importance,coverage=coverage,trainDates=int(train.sum()),
                lastTrainingLabel=str(ends[train].max().date()),trainingTails=len(labels),
                trainHigh=int(labels.sum())),fields

def sides(score,groups,future,upper,liquid=None):
    gross=np.zeros((2,len(score)))
    ok=groups>=0
    if liquid is not None:
        ok &= liquid
    for k in range(5):
        rows=np.flatnonzero((groups==k)&ok)
        n=len(rows)//5
        if not n:
            continue
        for leg,sign in enumerate((1,-1)):
            v=sign*score[rows]
            edge=np.partition(v,len(v)-n)[len(v)-n]
            high,tied=v>edge,v==edge
            gross[leg,rows]=(high + tied*((n-high.sum())/tied.sum()))/n
    valid=np.isfinite(future)
    if min(gross[:,valid].sum(axis=1))<=0:
        raise ValueError("Missing return on one side")
    gross/=gross.sum(axis=1,keepdims=True)
    loss=1-gross[:,valid].sum(axis=1)
    normalized=gross[:,valid]/(1-loss)[:,None]
    pnl=1.e4*(normalized@future[valid]-np.mean(future[ok&valid]))
    hit=100.*(normalized@upper[valid])
    return [*pnl,pnl[0]-pnl[1],hit[0]-hit[1],*loss,*(gross>0).sum(axis=1)]


def news_stats(values,years):
    z=values-values.mean()
    var=z@z+2*sum((1-i/5)*(z[i:]@z[:-i]) for i in range(1,5))
    return dict(mean=float(values.mean()),hac4=float(np.sqrt(max(0,var))/len(z)),
                annual={str(k):float(values[years==k].mean()) for k in np.unique(years)})


def evaluate_news(panel,groups,future,liquid,dates,ends,missing):
    fit,fields=fit_news(panel,groups,future,dates,ends)
    validation=(dates>=pd.Timestamp("2019-01-01"))&(ends<pd.Timestamp("2023-01-01"))
    validation &= (groups>=0).sum(axis=1)>=200
    validation &= np.isfinite(future).sum(axis=1)>=100
    dates_ix=np.flatnonzero(validation)
    if len(dates_ix)<25:
        raise ValueError("Too few validation observations")
    top=target(future,groups)==1
    labels=["long","short","gap","hit","missingLong","missingShort","nLong","nShort","liquid"]
    cols=["date","end","eligible","observed"]
    for key in fit["models"]:
        cols.extend(key+"_"+suffix for suffix in labels)
    data=[]
    for t in dates_ix:
        row=[str(dates[t].date()),str(ends[t].date()),int((groups[t]>=0).sum()),int(np.isfinite(future[t]).sum())]
        for name,beta in fit["models"].items():
            score=sum(fields[k][t]*coef for k,coef in beta.items())
            result=sides(score,groups[t],future[t],top[t])
            result.append(sides(score,groups[t],future[t],top[t],liquid[t])[2])
            row.extend(round(float(v),7) for v in result)
        data.append(row)
    summary={}
    table=pd.DataFrame(data,columns=cols)
    years=ends[validation].year.to_numpy()
    for key in fit["models"]:
        values={k:table[key+"_"+k].to_numpy() for k in labels}
        for reference in ("fixed","revision","full","equal"):
            if key!=reference:
                values["vs_"+reference]=values["gap"]-table[reference+"_gap"].to_numpy()
        summary[key]={label:news_stats(v,years) for label,v in values.items()}
    return dict(**fit,missing=missing,results=summary,validationDates=len(data),
                firstValidation=data[0][0],lastValidationLabel=data[-1][1],
                byDate=dict(columns=cols,data=data))
