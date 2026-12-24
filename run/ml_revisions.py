"""Learn when a revision in a company's forecast is followed by relative drift or reversal."""
import numpy as np
import pandas as pd

from ml_lag import centered_rank, monthly_stats, previous
from ml_peers import choose_peers, demean_groups, peer_codes
from ml_innovation import innovation_legs
from ml_listed import listed_ratio


def event_sources():
    return {"eps":"anl4_afv4_eps_mean","cash":"anl4_afv4_cfps_mean"}


def event_fields():
    return ["TOP3000","returns","close","open","volume","vwap","industry","sector",*event_sources().values()]


def event_panel(reader):
    data=reader.get_data_frame("returns").sort_index()
    d=pd.to_datetime(data.index).tz_localize(None)
    if len(d)<1200 or d.has_duplicates or d[0]<pd.Timestamp("2014-01-01") or d[-1]>=pd.Timestamp("2023-01-01"):
        raise ValueError("Expected development rows")
    index,columns=data.index,data.columns
    def get(name):
        table=reader.members() if name=="TOP3000" else reader.get_data_frame(name)
        if not index.equals(table.index) or not columns.equals(table.columns):
            table=table.reindex(index=index,columns=columns)
        if name in ("industry","sector"):
            return peer_codes(table)
        return table.to_numpy(dtype=np.float32,na_value=np.nan)
    r=data.to_numpy(dtype=np.float32,na_value=np.nan)
    del data
    c=get("close")
    v=get("volume")
    members=get("TOP3000")==1
    active=members&np.isfinite(r)&np.isfinite(c)&(c>0)&np.isfinite(v)&(v>0)
    if np.median(active.sum(axis=1))<200:
        raise ValueError("Sparse universe")
    group,codes,coverage=choose_peers(get,d,active)
    if group=="market":
        raise ValueError("Missing contemporary industry and sector")
    keep=active.sum(axis=1)>=100
    d=d[keep]
    if not keep.all():
        r,c,v,codes,active,members=(z[keep] for z in (r,c,v,codes,active,members))
    inside=active&(codes>0)
    def rankx(x):
        return centered_rank(x,active)
    with np.errstate(invalid="ignore",divide="ignore"):
        prior=previous(v,1,20)
        liquid=inside&(rankx(c*prior)>1/6)
        features={"volume":rankx(v/prior)}
        del v,prior
        o=get("open")[keep]
        features["night"]=rankx((1+r)*o/c)
        features["day"]=rankx(c/o)
        del o
        features["close"]=rankx(c/get("vwap")[keep])
        past=np.full_like(r,np.nan)
        past[6:]=1
        for k in range(1,6):
            past[6:]*=1+r[6-k:len(d)-k]
        features["previous"]=rankx(past)
        del past
        f=np.ones_like(r)
        for k in range(2,7):
            f[:-6]*=1+r[k:len(d)-6+k]
        f-=1
        ok=np.zeros_like(active)
        ok[:-6]=inside[:-6]&np.isfinite(f[:-6])&members[6:]
        ok[:-6]&=np.array((d[6:]-d[:-6]).days<=14)[:,None]
        ok[:21]=False
        excess=demean_groups(f,codes,ok)
        label=centered_rank(excess,ok)
    return dict(dates=d,r=r,active=active,inside=inside,small=liquid,codes=codes,coverage=coverage,
                peer=group,x=features,close=c,label=label,excess=excess,observed=ok,
                access=lambda key:get(key)[keep],tradingDays=int(keep.sum()),removed=int((~keep).sum()))


def event_rows(panel,source):
    estimate=panel["access"](source)
    with np.errstate(divide="ignore",invalid="ignore"):
        delta=np.zeros_like(estimate)
        delta[1:]=(estimate[1:]-estimate[:-1])/panel["close"][1:]
    mask=np.isfinite(delta)&(np.abs(delta)>=.00005)&(np.abs(delta)<.1)&panel["inside"]
    mask[1:]&=panel["active"][:-1]
    mask[:21]=False
    i,j=np.nonzero(mask)
    sign=np.sign(delta[i,j])
    x={key:value[i,j]*(1 if key=="volume" else sign) for key,value in panel["x"].items()}
    x["amount"]=np.abs(delta[i,j])
    return dict(i=i,j=j,direction=sign,x=x,y=sign*panel["label"][i,j],ok=panel["observed"][i,j],
                bp=sign*panel["excess"][i,j]*10000,liquid=panel["small"][i,j])


def search_stump(rows,train,minimum=200):
    p=rows["y"].astype(float)
    base=p[train].mean()
    choices=[]
    for key,x in rows["x"].items():
        for cut in ((.00025,.001,.0025) if key=="amount" else (-.2,0.,.2)):
            right=x>cut
            left_n=int((train&~right).sum())
            right_n=int((train&right).sum())
            if min(left_n,right_n)<max(minimum,.1*train.sum()):
                continue
            a,b=float(p[train&~right].mean()),float(p[train&right].mean())
            gain=(left_n*(a-base)**2+right_n*(b-base)**2)/(left_n+right_n)
            choices.append(dict(feature=key,cut=cut,n=[left_n,right_n],value=[a,b],gain=float(gain)))
    if not choices:
        raise ValueError("No supported split")
    best=max(choices,key=lambda a:a["gain"])
    return dict(choices=choices,rule=best,mean=float(base))


def event_periods(dates,rows):
    i=rows["i"]
    start=dates[i]
    end=dates[np.minimum(i+6,len(dates)-1)]
    sections=[]
    for a,b in (("2014","2017"),("2017","2019"),("2019","2023")):
        use=(start>=a)&(end<b)&rows["ok"]
        if use.sum()<200:
            raise ValueError("Insufficient forecast changes: "+a)
        sections.append(use)
    return sections


def event_prediction(dates,rows,right,window=504,shrink=500):
    """For the decision at t, include event days no later than t-7."""
    i=rows["i"]
    def moments(use):
        mask=use&rows["ok"]
        def roll(v):
            z=np.bincount(i[mask],weights=v,minlength=len(dates))
            return pd.Series(z).rolling(window,min_periods=min(126,window)).sum().shift(7).fillna(0.).to_numpy()
        return roll(rows["y"][mask]),roll(None)
    total,n=moments(np.ones_like(right))
    pooled=total/np.maximum(1,n)
    fit=[]
    for mask in (~right,right):
        val,count=moments(mask)
        fit.append((val+shrink*pooled)/(count+shrink))
    return pooled,np.array(fit)


def event_monthly(x,days,midx):
    return np.bincount(midx,weights=x[days],minlength=int(midx.max())+1)


def event_experiment(panel,source):
    rows=event_rows(panel,source)
    d=panel["dates"]
    sample=event_periods(d,rows)
    train,tune,late=sample
    learned=search_stump(rows,train)
    key=learned["rule"]["feature"]
    right=rows["x"][key]>learned["rule"]["cut"]
    pooled,leaf=event_prediction(d,rows,right)
    i,j=rows["i"],rows["j"]
    score=leaf[right.astype(int),i]
    split=learned["rule"]
    result=dict(training=learned,events=len(i),labels=int(rows["ok"].sum()),
                noLabel=int((~rows["ok"]).sum()),groups={},positions={},effects={})
    fixed=np.where(right,split["value"][1],split["value"][0])
    columns={}
    for name,mask in zip(("selection","confirmation","validation"),sample):
        n=int(mask.sum())
        labels=rows["y"][mask]
        initial=float(np.mean((labels-learned["mean"])**2-(labels-fixed[mask])**2))
        updated=float(np.mean((labels-pooled[i[mask]])**2-(labels-score[mask])**2))
        groups=[]
        for k in (0,1):
            use=mask&(right==k)
            if use.sum()<50:
                raise ValueError("Rare leaf on "+name)
            groups.append(dict(n=int(use.sum()),liquid=int((rows["liquid"]&use).sum()),
                               positive=int((use&(rows["direction"]>0)).sum()),
                               gainBp=float(rows["bp"][use].mean(dtype=float)),
                               relative=float(rows["y"][use].mean(dtype=float))))
        result["groups"][name]=dict(n=n,first=str(d[i[mask]].min().date()),
                                    through=str(d[i[mask]+6].max().date()),frozenGain=initial,
                                    rollingGain=updated if name!="selection" else None,leaves=groups)
    starts=d[:-2]
    ends=d[2:]
    usable=(starts>="2017-01-01")&(ends<"2019-01-01")
    valid=(starts>="2019-01-01")&(ends<"2023-01-01")
    if usable.sum()<410 or valid.sum()<850:
        raise ValueError("Short portfolio history")
    months,midx=np.unique(ends[valid].strftime("%Y-%m"),return_inverse=True)
    year=np.array([z[:4] for z in months])
    if len(months)!=48:
        raise ValueError("Expected 48 validation months")
    for leafnum,condition in enumerate((~right,right)):
        take=late&condition
        locations=np.searchsorted(months,d[i[take]+6].strftime("%Y-%m"))
        columns[f"leaf{leafnum}_n"]=np.bincount(locations,minlength=len(months)).astype(float)
        columns[f"leaf{leafnum}_bp"]=np.bincount(locations,weights=rows["bp"][take],minlength=len(months))
        columns[f"leaf{leafnum}_rank"]=np.bincount(locations,weights=rows["y"][take],minlength=len(months))
    amounts={"direction":np.ones(len(i)),"pooled":pooled[i],"split":score}
    for tag,coef in amounts.items():
        signals=np.zeros_like(panel["r"])
        # Trading depends only on announcements and forecasts available as of that date.
        tradable=d[i]>="2017-01-01"
        signals[i[tradable],j[tradable]]=(coef*rows["direction"])[tradable]
        for smaller,suffix in ((False,""),(True,"_liquid")):
            view=innovation_legs(panel,signals,liquid=smaller,decay=9)
            a=tag+suffix
            y=view["bp"]
            bymonth=event_monthly(y,valid,midx)
            columns[a]=bymonth
            columns[a+"_long"]=event_monthly(view["buy"],valid,midx)
            result["positions"][a]=dict(earlyRatio=listed_ratio(y[usable]),lateRatio=listed_ratio(y[valid]),
                        earlyBp=float(y[usable].sum()),lateBp=float(y[valid].sum()),
                        longBp=float(view["buy"][valid].sum()),shortBp=float(view["sell"][valid].sum()),
                        days=int(valid.sum()),live=int(view["live"][valid].sum()),
                        turn=float(view["turn"][valid].mean()),lost=float(view["missing"][valid].mean()),
                        monthly=monthly_stats(bymonth,year))
        del signals
    for suffix in ("","_liquid"):
        for ref in ("pooled","direction"):
            a=ref+suffix
            result["effects"][a]=monthly_stats(columns["split"+suffix]-columns[a],year)
    result["qualified"]=bool(result["groups"]["confirmation"]["frozenGain"]>0
                            and result["groups"]["validation"]["rollingGain"]>0
                            and all(result["positions"]["split"+tag]["earlyRatio"]>0
                                and result["positions"]["split"+tag]["lateRatio"]>0
                                and result["effects"]["pooled"+tag]["mean"]>0
                                and result["effects"]["direction"+tag]["mean"]>0
                                for tag in ("","_liquid")))
    return result,pd.DataFrame(columns,index=months)


def study_events(reader):
    panel=event_panel(reader)
    summary=dict(sessionDays=panel["tradingDays"],droppedDates=panel["removed"],
                 peer=panel["peer"],coverage=panel["coverage"],results={},missing={})
    series={}
    for key,field in event_sources().items():
        try:
            stats,frame=event_experiment(panel,field)
        except (KeyError,ValueError) as e:
            missing=e.args in ((field,),("Missing field "+field,))
            sparse=(str(e).startswith(("Rare leaf on ","Insufficient forecast changes: "))
                    or str(e)=="No supported split")
            if key=="eps" or not (missing or sparse):
                raise
            summary["missing"][key]=field if missing else str(e)
            continue
        summary["results"][key]=stats
        series[key]=frame.add_prefix(key+"_")
    stats=pd.concat(series.values(),axis=1)
    if len(stats)!=48 or not np.isfinite(stats.to_numpy()).all():
        raise ValueError("Invalid monthly report")
    summary["byMonth"]=dict(index=list(stats.index),columns=list(stats.columns),data=stats.round(9).values.tolist())
    return summary
