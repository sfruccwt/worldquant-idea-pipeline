"""Learn the weight on a stock's current and past observations from realized label histories."""
import numpy as np
import pandas as pd


def studies():
    return {
        "reports":["mean_composite_sentiment_score","mean_event_sentiment_score",
                   "mean_news_impact_projection"],
        "social":["scl12_sentiment","snt_social_value","scl12_buzz","snt_social_volume"],
        "options":["pcr_oi_20","pcr_vol_20","iv_gap20"],
    }


def centered_rank(v,mask):
    out=np.zeros_like(v,dtype=np.float32)
    for start in range(0,len(v),96):
        rows=slice(start,start+96)
        values=v[rows]
        frame=pd.DataFrame(np.where(mask[rows]&np.isfinite(values),values,np.nan))
        out[rows]=(frame.rank(axis=1,pct=True)-.5).fillna(0).to_numpy(dtype=np.float32)
    return out


def previous(x,offset,width):
    """Average observations from offset through offset + width - 1 days ago."""
    out=np.zeros_like(x)
    if offset<1 or width<1:
        raise ValueError("Require prior days")
    for i in range(offset,offset+width):
        if i<len(x):
            out[i:]+=x[:-i]
    return out/width


def load_days(reader):
    r=reader.get_data_frame("returns").sort_index()
    d=pd.to_datetime(r.index).tz_localize(None)
    if d.has_duplicates or not d.is_monotonic_increasing or d[0]<pd.Timestamp("2014-01-01") or d[-1]>=pd.Timestamp("2023-01-01"):
        raise ValueError("Research period only")

    index,columns=r.index,r.columns
    def aligned(table):
        if table.index.equals(index) and table.columns.equals(columns):
            return table.to_numpy(dtype=np.float32)
        return table.reindex(index=index,columns=columns).to_numpy(dtype=np.float32)
    def get(name):
        return aligned(reader.get_data_frame(name))

    close=get("close")
    vol=get("volume")
    prior=previous(vol,1,20)
    universe=(aligned(reader.members())==1)&np.isfinite(close)&(close>0)&np.isfinite(vol)&(vol>0)
    ret=r.to_numpy(dtype=np.float32)
    del r
    universe &= np.isfinite(ret)
    liquid=universe & (centered_rank(close*prior,universe)>1/6)
    del vol, prior
    s=np.arange(len(d)-2)
    future=ret[2:].copy()
    del ret
    future[~universe[:-2]]=np.nan
    future[(d[s+2]-d[s]).days>6]=np.nan
    valid=np.isfinite(future)
    target=centered_rank(future,valid)
    base=dict(dates=d[:-2],ends=d[2:],active=universe[:-2],liquid=liquid[:-2],
              future=future,valid=valid,target=target)
    with np.errstate(divide="ignore",invalid="ignore"):
        price=centered_rank(get("vwap")/close,universe)[:-2]
    del close

    def feature(name):
        if name=="iv_gap20":
            value=get("implied_volatility_call_20")-get("implied_volatility_put_20")
        else:
            value=get(name)
        valid=universe&np.isfinite(value)
        count=valid[:-2].sum(axis=1)
        return centered_rank(value,valid)[:-2],count
    return base,price,feature


def fit_filter(x,lag,target,valid,lookback=252,penalty=.02):
    """Rows for s predict s+2. The model used at t can use the row for t-3 at the latest."""
    n=valid.sum(axis=1)
    def moment(a,b):
        s=np.einsum("ij,ij,ij->i",a,b,valid,dtype=np.float64)/np.maximum(n,1)
        days=pd.Series(s).where(n>=200)
        return days.rolling(lookback,min_periods=int(.8*lookback)).mean().shift(3).fillna(0).to_numpy()
    a=moment(x,x)+penalty
    b=moment(lag,lag)+penalty
    c=moment(x,lag)
    d=moment(x,target)
    e=moment(lag,target)
    det=a*b-c*c
    return (d*b-e*c)/det,(a*e-d*c)/det,d/a


def earned(x,universe,future):
    """Five linearly decaying scores. Unit long and short capital fixed before returns."""
    score=x.astype(np.float32,copy=True)*5
    for k in range(1,5):
        score[k:]+=x[:-k]*(5-k)
    score*=universe
    mean=score.sum(axis=1,dtype=float)/np.maximum(universe.sum(axis=1),1)
    score-=mean[:,None]
    score*=universe
    gross=np.abs(score).sum(axis=1,dtype=float)
    scale=2/np.where(gross>1.e-8,gross,1)
    scale[gross<=1.e-8]=0.
    score*=scale[:,None]
    # All scores and weights precede the missing-return calculation.
    pnl=np.nansum(score*future,axis=1,dtype=float)*1.e4
    miss=np.sum(np.abs(score)*(~np.isfinite(future)),axis=1,dtype=float)/2
    turnover=np.zeros(len(pnl))
    turnover[1:]=np.abs(score[1:]-score[:-1]).sum(axis=1,dtype=float)/4
    return dict(bp=pnl,missing=miss,turn=turnover,live=gross>1.e-8)


def masks(base):
    dates,ends=base["dates"],base["ends"]
    enough=(base["active"].sum(axis=1)>=200)&(base["valid"].sum(axis=1)>=200)
    select=(dates>=pd.Timestamp("2016-01-01")) & (ends<pd.Timestamp("2019-01-01")) & enough
    valid=(dates>=pd.Timestamp("2019-01-01")) & (ends<pd.Timestamp("2023-01-01")) & enough
    return select,valid


def select_feature(base,load,names):
    select,_=masks(base)
    end=np.flatnonzero(select)[-1]+1
    early=select[:end]
    bins=[early&(base["ends"][:end].year==yr) for yr in (2016,2017,2018)]
    if any(g.sum()<100 for g in bins):
        raise ValueError("Insufficient training for lag estimates")
    available=base["active"][:end]
    labels=base["future"][:end]
    ranking=[]
    skipped={}
    best=None
    for name in names:
        try:
            full,count=load(name)
        except (ValueError,KeyError,TypeError,AttributeError) as error:
            skipped[name]=type(error).__name__
            continue
        share=float(count[:end][early].sum()/available[early].sum())
        if share<.02:
            skipped[name]="Coverage below 2%"
            continue
        x=full[:end]
        for offset,width in ((1,5),(6,15)):
            past=previous(x,offset,width)
            a,b,_=fit_filter(x,past,base["target"][:end],base["valid"][:end])
            trained=x*a.astype("f")[:,None]+past*b.astype("f")[:,None]
            perf=earned(trained,available,labels)
            rates=[]
            for block in bins:
                v=perf["bp"][block]
                if perf["live"][block].mean()<.9 or v.std(ddof=1)<=0:
                    break
                rates.append(float(np.sqrt(252)*v.mean()/v.std(ddof=1)))
            if len(rates)!=3:
                continue
            rule=dict(field=name,offset=offset,width=width,trainingCoverage=share,
                      trainAnnualRatios=rates,weakest=min(rates))
            ranking.append(rule)
            if best is None or best[0]["weakest"]<rule["weakest"]:
                best=(rule,full)
    return best,ranking,skipped


def monthly_stats(a,year):
    """Mean and autocorrelation-adjusted uncertainty for non-overlapping monthly sums."""
    values=np.array(a,dtype=float)
    u=values-values.mean()
    var=u@u+2*sum((1-i/4)*(u[i:]@u[:-i]) for i in range(1,4))
    return dict(mean=float(values.mean()),se3=float(np.sqrt(max(0.,var))/len(u)),
                annual={str(y):float(values[year==y].sum()) for y in np.unique(year)})


def validate_lag(base,x,rule):
    lag=previous(x,rule["offset"],rule["width"])
    a,b,c=fit_filter(x,lag,base["target"],base["valid"])
    active=base["active"]
    future=base["future"]
    def apply(score):
        return earned(score,active,future)
    direction=-1 if rule["field"].startswith("pcr_") else 1
    model=x*a.astype("f")[:,None]+lag*b.astype("f")[:,None]
    trained=apply(model)
    returns=dict(trained=trained["bp"],current=apply(x*c.astype("f")[:,None])["bp"],
                 raw=apply(direction*x)["bp"],change=apply(direction*(x-lag))["bp"],
                 liquid=earned(model,base["liquid"],future)["bp"])
    coef=dict(current=a,prior=b,only=c)
    return returns,coef,trained


def monthly_record(base,price,load,group_names=None):
    train,hold=masks(base)
    if train.sum()<400 or hold.sum()<400:
        raise ValueError("Require training and evaluation dates")
    months=base["ends"][hold].strftime("%Y-%m").to_numpy()
    benchmark=earned(price,base["active"],base["future"])["bp"][hold]
    monthly=pd.DataFrame(dict(month=months,days=1,price=benchmark)).groupby("month").sum().round(7)
    found={}
    evidence={}
    missing={}
    for family,names in (group_names or studies()).items():
        best,rules,skip=select_feature(base,load,names)
        evidence[family]=rules
        missing.update(skip)
        if best is None:
            continue
        rule,x=best
        ret,coef,exposure=validate_lag(base,x,rule)
        fields={k:u[hold] for k,u in ret.items()}
        totals=pd.DataFrame(dict(month=months,**fields)).groupby("month").sum().round(7)
        year=np.array([a[:4] for a in totals.index])
        result={k:monthly_stats(totals[k].to_numpy(),year) for k in ret}
        for key in ("current","raw","change"):
            result["against_"+key]=monthly_stats((totals.trained-totals[key]).to_numpy(),year)
        daily=fields["trained"]
        summary=dict(liveSessions=int(exposure["live"][hold].sum()),
                     meanMissing=float(exposure["missing"][hold].mean()),
                     meanTurnover=float(exposure["turn"][hold].mean()),
                     medianCoef={k:float(np.median(z[hold])) for k,z in coef.items()},
                     positiveShare={k:float((z[hold]>0).mean()) for k,z in coef.items()})
        if daily.std()>0:
            summary["dailyRatio"]=float(np.sqrt(252)*daily.mean()/daily.std(ddof=1))
            if benchmark.std()>0:
                summary["vsPressure"]=float(np.corrcoef(benchmark,daily)[0,1])
        found[family]=dict(rule=rule,stats=result,observed=summary)
        monthly=monthly.join(totals.add_prefix(family+"_"))
        del best,x
    if not found:
        raise ValueError("No supported lag model")
    monthly=monthly.reset_index()
    rows=dict(columns=monthly.columns.tolist(),data=monthly.to_numpy().tolist())
    return dict(chosen=found,candidates=evidence,missing=missing,
                trainDays=int(train.sum()),selectionThrough=str(base["ends"][train].max().date()),
                evaluateFrom=str(base["dates"][hold].min().date()),evaluateThrough=str(base["ends"][hold].max().date()),
                evaluationDates=int(hold.sum()),monthCount=len(monthly),byMonth=rows)


def study_lag(reader):
    base,price,load=load_days(reader)
    result=monthly_record(base,price,load)
    result["fieldReads"]=reader.evidence
    result["labelCounts"]=dict(rows=len(base["dates"]),columns=price.shape[1],
                               trainingPositions=int(base["valid"][masks(base)[0]].sum()),
                               validationPositions=int(base["valid"][masks(base)[1]].sum()))
    return result
