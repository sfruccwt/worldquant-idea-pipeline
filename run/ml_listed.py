"""Point-in-time stock selection in a smaller equity universe using realized cross sections."""
import json
import numpy as np
import pandas as pd
from ml_lag import centered_rank, monthly_stats, previous
from ml_peers import peer_codes, choose_peers, demean_groups


def listed_markets():
    return {"TWN":("TOP500","TOP100"),"HKG":("TOP800","TOP500")}


def requested_columns(region):
    primary,narrow=listed_markets()[region]
    return [primary,"returns","close","volume","vwap","cap","industry","sector",
            "cashflow_op","assets","anl4_afv4_eps_mean",narrow]


class ListedPanel:
    """Use the official stock membership indicator and a separate smaller universe when available."""
    def __init__(self,brain,region):
        self.region=region
        self.brain=brain
        self.universe,self.small=listed_markets()[region]
        self.frames={}
        self.evidence={}

    def read(self,name):
        if name not in requested_columns(self.region) or name in self.evidence:
            raise ValueError("Unexpected field or duplicate read")
        marker=name in (self.universe,self.small)
        field=self.brain.get_data_field(name) if marker else name
        t=self.brain.get_data_frame(field,region=self.region,delay=1,universe=self.universe,
                                    dates=[(">","2013-12-31"),("<","2023-01-01")])
        if not isinstance(t,pd.DataFrame) or t.empty:
            raise ValueError("Missing field "+name)
        d=pd.to_datetime(t.index).tz_localize(None)
        t=t.loc[(d>="2014-01-01")&(d<"2023-01-01")].sort_index()
        if t.empty or t.index.has_duplicates or t.columns.has_duplicates:
            raise ValueError("Invalid development history")
        item=dict(days=len(t),columns=t.shape[1],first=str(pd.Timestamp(t.index[0]).date()),
                  last=str(pd.Timestamp(t.index[-1]).date()))
        if marker:
            if not t.isin([0,1]).where(t.notna(),True).all().all():
                raise ValueError("Membership must use binary values")
            n=t.eq(1).sum(axis=1)
            item.update(minMembers=int(n.min()),medianMembers=float(n.median()),maxMembers=int(n.max()))
        self.evidence[name]=item
        self.frames[name]=t


def listed_pairs():
    return dict(
        cash_price=[("cash","pressure"),("cash","quiet"),("efficiency","pressure"),("efficiency","reversal")],
        forecast=[("revision","pressure"),("revision","cash"),("forecast","quiet"),("revision","momentum")],
        trading=[("pressure","quiet"),("pressure","momentum"),("reversal","quiet"),("reversal","momentum")])


def listed_inputs(reader):
    """Derive features, peer levels and investable masks before any forecasting."""
    r=reader.frames["returns"]
    dates=pd.to_datetime(r.index).tz_localize(None)
    if (len(dates)<1000 or dates[0]<pd.Timestamp("2014-01-01") or dates[-1]>=pd.Timestamp("2023-01-01")
            or not dates.is_monotonic_increasing or dates.has_duplicates):
        raise ValueError("Research dates only")
    def get(name):
        tab=reader.frames[name].reindex(index=r.index,columns=r.columns)
        if name in ("industry","sector"):
            return peer_codes(tab)
        return tab.to_numpy(dtype=np.float32,na_value=np.nan)
    y=get("returns")
    c=get("close")
    v=get("volume")
    early=dates<"2019-01-01"
    member=get(reader.universe)==1
    invest=member&np.isfinite(y)&np.isfinite(c)&np.isfinite(v)&(v>0)&(c>0)
    group,g,groups=choose_peers(get,dates,invest)
    invest&=g>0
    invest[:64]=False
    if np.median(invest[early].sum(axis=1))<150:
        raise ValueError("Insufficient historical membership")
    smaller=reader.small
    if smaller in reader.frames:
        liquid=(get(smaller)==1)&invest
    if smaller not in reader.frames or np.median(liquid[early].sum(axis=1))<50:
        smaller="turnover_proxy"
        liquid=invest&(centered_rank(c*previous(v,1,20),invest)>1/6)
    ranked={}
    coverage={}
    den=max(1,invest[early].sum())
    def add(name,z):
        valid=invest&np.isfinite(z)
        coverage[name]=float(valid[early].sum()/den)
        if coverage[name]>=.20:
            ranked[name]=centered_rank(z,valid)
    with np.errstate(divide="ignore",invalid="ignore"):
        p=get("vwap")/c
        add("pressure",p+2*previous(p,1,2))
        add("quiet",-v/previous(v,1,20))
        add("reversal",-(y+2*previous(y,1,2)))
        add("momentum",previous(y,5,60))
        if "cashflow_op" in reader.frames:
            cash=get("cashflow_op")
            if "cap" in reader.frames:
                add("cash",cash/get("cap"))
            if "assets" in reader.frames:
                add("efficiency",cash/get("assets"))
        if "anl4_afv4_eps_mean" in reader.frames:
            e=get("anl4_afv4_eps_mean")
            add("forecast",e/c)
            u=np.full_like(e,np.nan)
            u[63:]=(e[63:]-e[:-63])/c[63:]
            add("revision",u)
    return dict(X=ranked,active=invest,small=liquid,smallName=smaller,dates=dates,group=group,codes=g,
                groupCoverage=groups,coverage=coverage,r=y,region=reader.region,universe=reader.universe)


def listed_target(base,h=5):
    if h<1 or h+1>=len(base["r"]):
        raise ValueError("Label horizon")
    n=len(base["r"])-h-1
    y=np.zeros_like(base["r"][:n])
    for j in range(h):
        y+=base["r"][j+2:j+2+n]
    valid=base["active"][h+1:]&np.isfinite(y)
    z=demean_groups(centered_rank(y,valid),base["codes"][h+1:],valid)
    return z,valid&base["active"][:n]


def listed_fit(x,z,label,valid,h=5,window=378):
    """Daily moments, shifted after the last outcome and penalized independently of sample size."""
    if len(x)!=len(label)+h+1 or x.shape!=z.shape:
        raise ValueError("Label dates and signal dates do not align")
    n=len(valid)
    count=valid.sum(axis=1)
    def moment(a,b):
        v=np.einsum("ij,ij,ij->i",a[:n],b[:n],valid,dtype=float)/np.maximum(1,count)
        out=pd.Series(v).where(count>=100).reindex(range(len(x)))
        out=out.rolling(window,min_periods=int(.8*window)).mean().shift(h+2)
        return out.fillna(0).to_numpy()
    a=moment(x,x)+.02
    b=moment(z,z)+.02
    cross=moment(x,z)
    u=moment(x,label)
    v=moment(z,label)
    det=a*b-cross*cross
    return dict(left=(b*u-cross*v)/det,right=(a*v-cross*u)/det,
                singleLeft=u/a,singleRight=v/b)


def listed_signal(x,z,weights,arm):
    def apply(col,name):
        return col*weights[name].astype(np.float32)[:,None]
    if arm=="fit":
        return apply(x,"left")+apply(z,"right")
    if arm=="fixed":
        return x+z
    if arm=="left":
        return apply(x,"singleLeft")
    if arm=="right":
        return apply(z,"singleRight")
    raise ValueError("Unknown prediction")

def listed_weights(base,score,liquid,decay=5):
    """Use the date-s constituents to earn the day s+2 return, with one dollar per side."""
    if decay<1:
        raise ValueError("Holding days")
    active=base["small" if liquid else "active"]
    smooth=score*decay
    for j in range(1,decay):
        smooth[j:]+=score[:-j]*(decay-j)
    w=demean_groups(smooth,base["codes"],active)
    gross=np.abs(w).sum(axis=1,dtype=float)
    w*=2/np.where(gross>1.e-8,gross,np.inf)[:,None]
    return w


def listed_returns(base,score,liquid):
    w=listed_weights(base,score,liquid)[:-2]
    future=base["r"][2:]
    missing=~np.isfinite(future)
    pnl=1.e4*np.einsum("ij,ij->i",w,np.where(missing,0,future),dtype=float)
    loss=np.einsum("ij,ij->i",abs(w),missing,dtype=float)/2
    gross=np.abs(w).sum(axis=1,dtype=float)
    turnover=np.zeros(len(w))
    turnover[1:]=np.abs(w[1:]-w[:-1]).sum(axis=1,dtype=float)/4
    return dict(pnl=pnl,missing=loss,turnover=turnover,active=gross>1.e-8)


def listed_periods(base):
    d=base["dates"]
    train=(d[:-2]>=pd.Timestamp("2016-01-01"))&(d[2:]<pd.Timestamp("2019-01-01"))
    validation=(d[:-2]>=pd.Timestamp("2019-01-01"))&(d[2:]<pd.Timestamp("2023-01-01"))
    if min(train.sum(),validation.sum())<480:
        raise ValueError("Short observation period")
    return train,validation


def listed_ratio(x):
    sigma=x.std(ddof=1)
    return float(x.mean()*np.sqrt(252)/sigma) if sigma>0 else 0.


def listed_select(base,labels,train,pairs=None):
    X=base["X"]
    y=base["dates"][2:].year
    selected={}
    records={}
    grid=listed_pairs() if pairs is None else pairs
    for family,columns in grid.items():
        tests={}
        for first,second in columns:
            if first not in X or second not in X:
                continue
            fit=listed_fit(X[first],X[second],*labels)
            score=listed_signal(X[first],X[second],fit,"fit")
            details={}
            criteria=[]
            for name,smaller in [("all",False),("small",True)]:
                r=listed_returns(base,score,smaller)
                v=r["pnl"]
                years=[listed_ratio(v[train&(y==year)]) for year in (2016,2017,2018)]
                overall=listed_ratio(v[train])
                days=int(r["active"][train].sum())
                details[name]=dict(years=years,ratio=overall,days=days)
                criteria.extend([overall,float(np.median(years))])
            tests[first+"_"+second]=dict(inputs=[first,second],summary=details,criterion=min(criteria))
        records[family]=tests
        if tests:
            selected[family]=max(tests,key=lambda k:tests[k]["criterion"])
    if not selected:
        raise ValueError("No pair with sufficient coverage")
    return records,selected


def listed_validate(base,labels,valid,records,selected):
    y=base["dates"][2:][valid]
    months=y.strftime("%Y-%m")
    values={}
    profiles={}
    for family,winner in selected.items():
        names=records[family][winner]["inputs"]
        x,z=[base["X"][k] for k in names]
        coef=listed_fit(x,z,*labels)
        profile={}
        for key,series in coef.items():
            v=series[:-2][valid]
            profile[key]=[float(np.median(v)),float((v>0).mean()),float(np.std(v))]
        denom=abs(coef["left"])+abs(coef["right"])
        share=abs(coef["left"])/np.where(denom>0,denom,1)
        profile["leftShare"]=[float(q) for q in np.percentile(share[:-2][valid],[10,50,90])]
        positions={}
        for arm in ("fit","fixed","left","right"):
            score=listed_signal(x,z,coef,arm)
            for suffix,small in (("",False),("_small",True)):
                name=arm+suffix
                r=listed_returns(base,score,small)
                pnl=r["pnl"][valid]
                values[family+"_"+name]=pnl
                positions[name]=dict(ratio=listed_ratio(pnl),activeDays=int(r["active"][valid].sum()),
                                     missing=float(r["missing"][valid].mean()),turnover=float(r["turnover"][valid].mean()))
        profiles[family]=dict(inputs=names,weights=profile,positions=positions)
    df=pd.DataFrame(values,index=months).groupby(level=0).sum().round(7)
    year=np.asarray([int(k[:4]) for k in df.index])
    stats={k:monthly_stats(df[k],year) for k in df}
    for family in selected:
        for suffix in ("","_small"):
            main=df[family+"_fit"+suffix]
            for arm in ("fixed","left","right"):
                values=main-df[family+"_"+arm+suffix]
                stats[family+"_vs_"+arm+suffix]=monthly_stats(values,year)
    detail=json.loads(df.rename_axis("month").reset_index().to_json(orient="split",double_precision=7,index=False))
    return profiles,stats,detail


def study_listed(reader):
    return listed_report(reader,listed_inputs(reader))


def listed_report(reader,base,pairs=None):
    train,valid=listed_periods(base)
    y=listed_target(base)
    records,winners=listed_select(base,y,train,pairs)
    profiles,stats,months=listed_validate(base,y,valid,records,winners)
    return dict(region=reader.region,universe=reader.universe,small=base["smallName"],
                group=base["group"],groupCoverage=base["groupCoverage"],fieldReads=reader.evidence,
                coverage=base["coverage"],training=records,selected=winners,profiles=profiles,
                trainDates=int(train.sum()),validDates=int(valid.sum()),
                lastSelection=str(base["dates"][2:][train][-1].date()),
                firstValid=str(base["dates"][:-2][valid][0].date()),
                lastValid=str(base["dates"][2:][valid][-1].date()),
                stats=stats,byMonth=months)


def trading_fields(region):
    return [listed_markets()[region][0],"returns","close","volume","vwap","cap","industry","sector"]


def trading_pairs():
    return dict(
        trading=listed_pairs()["trading"],
        risk=[("stability","pressure"),("stability","reversal"),
              ("stability","quiet"),("stability","momentum")],
        scale=[("smallcap","pressure"),("smallcap","quiet"),
               ("smallcap","stability"),("smallcap","momentum")])


def trading_calendar(reader):
    """Remove only rows on which nobody in the current universe can trade."""
    names=trading_fields(reader.region)
    if set(reader.frames)!=set(names):
        raise ValueError("Use the eight registered histories")
    r=reader.frames["returns"]
    dates=pd.to_datetime(r.index).tz_localize(None)
    if (not dates.is_monotonic_increasing or dates.has_duplicates or dates[0]<pd.Timestamp("2014-01-01")
            or dates[-1]>=pd.Timestamp("2023-01-01")):
        raise ValueError("Development calendar only")
    def table(k):
        return reader.frames[k].reindex(index=r.index,columns=r.columns)
    c=table("close")
    v=table("volume")
    active=table(reader.universe).eq(1)&np.isfinite(r)&np.isfinite(c)&np.isfinite(v)&c.gt(0)&v.gt(0)
    count=active.fillna(False).sum(axis=1).to_numpy(dtype=int)
    keep=count>0
    if not keep.any():
        raise ValueError("No trade dates")
    filtered=ListedPanel(reader.brain,reader.region)
    filtered.evidence=reader.evidence
    filtered.frames={k:table(k).loc[keep] for k in names}
    excluded={str(y):int(((dates.year==y)&~keep).sum()) for y in sorted(set(dates.year))}
    data=dict(rows=len(r),retained=int(keep.sum()),removed=int((~keep).sum()),
              byYear=excluded,minimum=int(count[keep].min()),median=float(np.median(count[keep])))
    return filtered,data


def trading_inputs(reader):
    kept,calendar=trading_calendar(reader)
    base=listed_inputs(kept)
    mask=base["active"]
    early=base["dates"]<pd.Timestamp("2019-01-01")
    den=max(1,mask[early].sum())
    def add(k,z):
        valid=mask&np.isfinite(z)
        share=float(valid[early].sum()/den)
        base["coverage"][k]=share
        if share>=.20:
            base["X"][k]=centered_rank(z,valid)
    r=base["r"]
    squared=r*r
    add("stability",-(squared+19*previous(squared,1,19)))
    size=kept.frames["cap"].to_numpy(dtype=np.float32,na_value=np.nan)
    add("smallcap",-size)
    calendar["afterWarmup"]=len(mask)-64
    calendar["investable"]=int(mask.any(axis=1).sum())
    calendar["smaller"]=int(base["small"].any(axis=1).sum())
    return base,calendar


def study_trading_days(reader):
    base,calendar=trading_inputs(reader)
    result=listed_report(reader,base,trading_pairs())
    result["calendar"]=calendar
    return result
