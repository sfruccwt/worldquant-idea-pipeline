"""Separate the effects of training, stocks selected, weighting and holding period."""
import numpy as np
import pandas as pd
from ml_news import news_stats, ridge_logit, sides, sources, target
from ml_peers import choose_peers, demean_groups, peer_codes


def bridge_fields():
    src=sources()
    return ["TOP3000","returns","close","volume","cap","industry","sector",
            "anl4_afv4_eps_mean",src["insiders"][1],src["cuts"][1],src["cuts"][3],
            src["surprise"][1]]


def daily_bridge(reader):
    table=reader.get_data_frame("returns").sort_index()
    index,columns=table.index,table.columns
    dates=pd.to_datetime(index).tz_localize(None)
    if dates.has_duplicates or dates[0]<pd.Timestamp("2014-01-01") or dates[-1]>=pd.Timestamp("2023-01-01"):
        raise ValueError("Development dates only")
    r=table.to_numpy(dtype=np.float32)
    del table
    def get(name):
        frame=reader.members() if name=="TOP3000" else reader.get_data_frame(name)
        if not frame.index.equals(index) or not frame.columns.equals(columns):
            frame=frame.reindex(index=index,columns=columns)
        if name in ("industry","sector"):
            return peer_codes(frame)
        return frame.to_numpy(dtype=np.float32)

    price=get("close")
    vol=get("volume")
    cap=get("cap")
    member=get("TOP3000")==1
    active=member&np.isfinite(price)&(price>0)&np.isfinite(vol)&(vol>0)&np.isfinite(r)
    active &= np.isfinite(cap)&(cap>0)
    del vol
    grouping,peers,coverage=choose_peers(get,dates,active)

    def ranks(v):
        out=np.empty_like(v,dtype=np.float32)
        for start in range(0,len(r),100):
            ix=slice(start,start+100)
            z=np.where(active[ix]&np.isfinite(v[ix]),v[ix],np.nan)
            out[ix]=pd.DataFrame(z).rank(axis=1,pct=True).to_numpy(dtype=np.float32)
        return out

    size=np.ceil(np.nan_to_num(ranks(cap))*5).astype(np.int32)
    del cap
    x={}
    def add(name,v):
        pct=ranks(v)-.5
        pct[~np.isfinite(pct)]=0
        x[name]=demean_groups(pct,size,active)

    forecast=get("anl4_afv4_eps_mean")
    delta=np.full_like(forecast,np.nan)
    delta[63:]=(forecast[63:]-forecast[:-63])/np.where(price[63:]>0,price[63:],np.nan)
    add("eps_change",delta)
    del forecast,price,delta
    src=sources()
    add("insiders1",get(src["insiders"][1]))
    total=get(src["cuts"][1])
    recent=get(src["cuts"][3])
    add("recent1",recent-total*(7/30))
    del total,recent
    add("surprise1",get(src["surprise"][1]))
    return dict(X=x,r=r,active=active,member=member,size=size,peers=peers,dates=dates,
                grouping=grouping,groupCoverage=coverage)


def holding_returns(r,rows):
    y=np.ones((len(rows),r.shape[1]),dtype=float)
    for i in range(2,12):
        y*=1+r[rows+i]
    return np.where(np.isfinite(y),y-1,np.nan)


def fixed_fit(b,dates):
    """Match the original dates and the size-stratified loss of the compact classifier."""
    y=holding_returns(b["r"],dates)
    g=b["size"][dates]-1
    y[g<0]=np.nan
    train=(b["dates"][dates+11]<pd.Timestamp("2019-01-01"))&(np.isfinite(y).sum(axis=1)>=200)
    labels=target(y,g)
    ix,ticker=np.nonzero(train[:,None]&np.isfinite(labels))
    classes=labels[ix,ticker].astype(float)
    cells=2*ix+classes.astype(int)
    weight=1./np.bincount(cells)[cells]
    weight/=weight.sum()
    matrix=np.column_stack([x[dates[ix],ticker] for x in b["X"].values()]).astype(float)
    beta=ridge_logit(matrix,classes,weight)
    gradient=matrix.T@(weight*(classes-.5))
    last=int(dates[train].max()+11)
    return beta,gradient,dict(trainDates=int(train.sum()),trainingTails=len(ix),
                              lastLabel=str(b["dates"][last].date()))


def gradients(b,keep_member):
    """One row for each feature day. Its last return is available eleven days later."""
    r=b["r"]
    moments=np.full((len(r),len(b["X"])),np.nan)
    for start in range(0,len(r)-11,96):
        ix=np.arange(start,min(start+96,len(r)-11))
        g=b["size"][ix]-1
        y=holding_returns(r,ix)
        if keep_member:
            y[~b["member"][ix+11]]=np.nan
        good=(g>=0)&np.isfinite(y)
        label=target(y,g)
        signs=np.where(np.isfinite(label),2.*label-1.,0.)
        n=good.sum(axis=1)
        for j,x in enumerate(b["X"].values()):
            total=np.einsum("ij,ij->i",x[ix],signs,dtype=float)
            moments[ix,j]=np.where(n>=200,total/np.maximum(1,n),np.nan)
    return moments


def mature(moments,window):
    return pd.DataFrame(moments).rolling(window,min_periods=int(window*.8)).mean().shift(12).fillna(0).to_numpy()


def slopes(b,keep_member=True,window=378):
    return mature(gradients(b,keep_member),window)


def early_gradients(moments,dates,origin):
    """Hold the last training date fixed while changing the cadence and history length."""
    valid=origin[(dates[origin+11]<pd.Timestamp("2019-01-01"))&np.isfinite(moments[origin]).all(axis=1)]
    stop=int(valid[-1])+1
    start=int(valid[0])
    if stop-start<378:
        raise ValueError("Insufficient daily history")
    full=np.arange(start,stop)
    samples={"rebalanced":valid,"frequent":full,"short":full[-378:]}
    info={}
    vectors={}
    for k,rows in samples.items():
        rows=rows[np.isfinite(moments[rows]).all(axis=1)]
        vectors[k]=moments[rows].mean(axis=0)
        info[k]=dict(n=len(rows),first=str(dates[rows[0]].date()),last=str(dates[rows[-1]+11].date()))
    return vectors,info


def tilted(x,beta):
    out=np.zeros_like(next(iter(x.values())))
    for i,v in enumerate(x.values()):
        out+=v*beta[:,i].astype(np.float32)[:,None]
    return out


def dense_gap(score,ret,peers,ok):
    z=demean_groups(score,peers,ok)
    denom=np.abs(z).sum(axis=1,dtype=float)
    scaled=z*(2./np.where(denom>1.e-9,denom,np.inf))[:,None]
    return 1.e4*np.nansum(scaled*ret,axis=1)

def quintile_weight(score,groups):
    """Equal origin-size buckets. Split weight at tied boundaries."""
    legs=np.zeros((2,len(score)))
    for k in range(1,6):
        loc=np.flatnonzero(groups==k)
        number=len(loc)//5
        if not number:
            continue
        for leg,side in enumerate((1,-1)):
            v=side*score[loc]
            cutoff=np.partition(v,len(v)-number)[len(v)-number]
            higher=v>cutoff
            tied=v==cutoff
            legs[leg,loc]=(higher+tied*((number-higher.sum())/tied.sum()))/number
    sums=legs.sum(axis=1)
    if sums.min()<=0:
        return np.zeros_like(score)
    return legs[0]/sums[0]-legs[1]/sums[1]


def ranked_gap(v,groups,future):
    return np.array([1.e4*np.nansum(quintile_weight(a,g)*y) for a,g,y in zip(v,groups,future)])


def trade_path(b,pred,days,tail=False):
    ix=np.arange(days[0]-5,days[-1]+10)
    if tail:
        z=np.array([quintile_weight(pred[i],b["size"][i]) for i in ix],dtype=np.float32)
    else:
        z=pred[ix]
    out=z[5:]*6
    for lag in range(1,6):
        out+=z[5-lag:-lag]*(6-lag)
    dates=ix[5:]
    daily=dense_gap(out,b["r"][dates+2],b["peers"][dates],b["active"][dates])
    idx=days[:,None]+np.arange(10)-days[0]
    return daily[idx].sum(axis=1)


def bridge_metrics(b):
    dates=b["dates"]
    origin=np.arange(63,len(dates)-11,10)
    origin=origin[(dates[origin+11]-dates[origin]).days<=21]
    beta,start,fit=fixed_fit(b,origin)
    days=origin[dates[origin]>=pd.Timestamp("2019-01-01")]
    if len(days)<40 or fit["lastLabel"]>=str(dates[days[0]].date()):
        raise ValueError("Time split")
    size=b["size"][days]
    future=holding_returns(b["r"],days)
    future[size==0]=np.nan
    selected=((size>0).sum(axis=1)>=200)&(np.isfinite(future).sum(axis=1)>=100)
    days=days[selected]
    size=size[selected]
    future=future[selected]
    active=size>0
    data={}
    x=b["X"]
    first=sum(x[k][days]*float(v) for k,v in zip(x,beta))
    upper=target(future,size-1)==1
    data["original"]=np.array([sides(v,g-1,y,z)[2] for v,g,y,z in zip(first,size,future,upper)])
    data["zero"]=ranked_gap(first,size,future)
    gradient=sum(x[k][days]*float(v) for k,v in zip(x,start))
    data["gradient"]=ranked_gap(gradient,size,future)
    raw=gradients(b,False)
    fixed,times=early_gradients(raw,dates,origin)
    if times["rebalanced"]["n"]!=fit["trainDates"] or times["short"]["last"]!=fit["lastLabel"]:
        raise ValueError("Mismatched training endpoints")
    fit["fixedWindows"]=times
    for k,w in fixed.items():
        prediction=sum(x[col][days]*float(v) for col,v in zip(x,w))
        data[k]=ranked_gap(prediction,size,future)
    pre=mature(raw,378)
    data["rolling"]=ranked_gap(tilted(x,pre)[days],size,future)
    observations=gradients(b,True)
    weights=mature(observations,378)
    score=tilted(x,weights)
    data["eligible"]=ranked_gap(score[days],size,future)
    data["weighted"]=dense_gap(score[days],future,size,active)
    data["neutral"]=dense_gap(score[days],future,b["peers"][days],active)
    data["daily"]=trade_path(b,score,days)
    data["daily_select"]=trade_path(b,score,days,True)
    equal=sum((-1 if k=="recent1" else 1)*v for k,v in x.items())
    data["equal"]=trade_path(b,equal,days)
    del equal
    stable=mature(observations,1008)
    data["long_window"]=trade_path(b,tilted(x,stable),days)
    frozen=np.tile(beta,(len(dates),1))
    frozen[dates<=pd.Timestamp(fit["lastLabel"])]=0
    data["frozen"]=trade_path(b,tilted(x,frozen),days)
    changes={k:float((weights[days,i]*beta[i]<0).mean()) for i,k in enumerate(x)}
    shares={}
    for key,params in [("initial",beta[None,:]),("rolling",weights[days]),("long",stable[days])]:
        total=np.abs(params).sum(axis=1,keepdims=True)
        q=params/np.where(total>0,total,1)
        shares[key]={k:dict(signed=float(q[:,i].mean()),absolute=float(abs(q[:,i]).mean()),
                            negative=float((q[:,i]<0).mean())) for i,k in enumerate(x)}
    date=dates[days].strftime("%Y-%m-%d").to_numpy()
    end=dates[days+11].strftime("%Y-%m-%d").to_numpy()
    years=dates[days+11].year.to_numpy()
    df=pd.DataFrame(dict(date=date,end=end,**data)).round(7)
    stats={k:news_stats(df[k].to_numpy(),years) for k in data}
    chain=["original","zero","gradient","rebalanced","frequent","short","rolling","eligible","weighted","neutral","daily"]
    contrasts=list(zip(chain[1:],chain[:-1]))+[("daily_select","daily"),("daily","equal"),("long_window","daily"),("frozen","daily")]
    for a,c in contrasts:
        stats[a+"_minus_"+c]=news_stats((df[a]-df[c]).to_numpy(),years)
    return dict(training=fit,grouping=b["grouping"],coverage=b["groupCoverage"],
                opposite=changes,coefficients=shares,validation=len(df),stats=stats,
                byDate=dict(columns=df.columns.tolist(),data=df.to_numpy().tolist()))


def study_bridge(reader):
    result=bridge_metrics(daily_bridge(reader))
    result["fieldReads"]=reader.evidence
    return result
