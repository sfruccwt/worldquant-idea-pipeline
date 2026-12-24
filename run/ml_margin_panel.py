"""Cross-sectional training and cost diagnostics using historical membership."""
import numpy as np
import pandas as pd

from ml_boost import boost_fields, column, held_column, stock_panel
from ml_lag import centered_rank
from ml_peers import demean_groups
from ml_innovation import innovation_legs
from ml_margin import families, margin_choices, margin_sequence


def margin_fields():
    return boost_fields()+["assets","operating_income","anl4_afv4_eps_mean",
                           "news_short_interest","news_eod_vwap","news_ton_last",
                           "news_post_vwap","news_eod_close"]


def margin_panel(reader):
    class Capture:
        def members(self):
            return reader.members()

        def get_data_frame(self,name):
            df=reader.get_data_frame(name)
            if name=="returns":
                self.columns=df.columns
            if name in ("close","cap"):
                setattr(self,name,df)
            return df

    wrapper=Capture()
    base=stock_panel(wrapper)
    dates,x,ok=base["dates"],base["X"],base["active"]
    early=(dates<"2017-01-01")
    total=int(ok[early].sum())
    coverage=base["coverage"]
    def data(name):
        try:
            frame=getattr(wrapper,name) if name in ("close","cap") else reader.get_data_frame(name)
        except (KeyError,ValueError) as err:
            if err.args not in ((name,),("Missing field "+name,)):
                raise
            coverage[name]="unavailable"
            return None
        frame=frame.copy(deep=False)
        frame.index=pd.to_datetime(frame.index).tz_localize(None)
        frame=frame.reindex(index=dates,columns=wrapper.columns)
        return frame.to_numpy(dtype=np.float32,na_value=np.nan)

    def put(name,v):
        valid=ok&np.isfinite(v)
        coverage[name]=float(valid[early].sum()/total)
        if coverage[name]>=.25:
            x[name]=centered_rank(v,valid)

    with np.errstate(divide="ignore",invalid="ignore"):
        profit=data("operating_income")
        assets=data("assets")
        if profit is not None:
            put("income",profit/data("cap"))
            if assets is not None:
                put("operations",profit/assets)
        del profit,assets
        eps=data("anl4_afv4_eps_mean")
        if eps is not None:
            price=data("close")
            put("eps",eps/price)
            change=np.full_like(eps,np.nan)
            change[63:]=(eps[63:]-eps[:-63])/price[63:]
            put("revision",change)
            del price,change
        del eps,wrapper.close,wrapper.cap
        short=data("news_short_interest")
        if short is not None:
            put("short",-short)
        del short
        main=data("news_eod_vwap")
        origin=data("news_ton_last")
        if main is not None and origin is not None:
            put("reaction",origin/main)
        del main,origin
        after=data("news_post_vwap")
        final=data("news_eod_close")
        if after is not None and final is not None:
            put("post",after/final)
        del after,final
    return base


def margin_moments(base,decay=12,chunk=24):
    """Use the same projected scores for fitting, risk and change. No later evaluation data."""
    dates=base["dates"]
    x=base["X"]
    keys=[k for group in families() for k in group if all(j in x for j in k.split("_"))]
    n=len(keys)
    i,j=np.triu_indices(n)
    blocks=[]
    for label,first,last in (("fit","2014","2017"),("check","2017","2019")):
        for pool,raw_key in (("all","inside"),("liquid","small")):
            days=np.flatnonzero((dates[:-2]>=first)&(dates[2:]<last)&(np.arange(len(dates)-2)>=63+decay))
            if not len(days):
                raise ValueError("Missing dates")
            total=0
            products=[]
            contributions={tag:np.zeros(n) for tag in ("rank","gross","clipped")}
            gram=np.zeros((n,n))
            shift=np.zeros_like(gram)
            for lo in range(days[0],days[-1]+1,chunk):
                hi=min(days[-1]+1,lo+chunk)
                mask=base[raw_key][lo-1:hi]
                codes=base["codes"][lo-1:hi]
                num=mask[1:].sum(axis=1)
                good=(num>=30)&np.asarray((dates[lo+2:hi+2]-dates[lo:hi]).days<=6)
                if not good.any():
                    continue
                total+=int(num[good].sum())
                # The stock universe is fixed at the decision date. Unobserved returns contribute zero.
                observed=base["r"][lo+2:hi+2]
                gross=np.nan_to_num(observed,nan=0.,posinf=0.,neginf=0.)
                ranks=centered_rank(gross,mask[1:]&np.isfinite(observed))
                targets=dict(rank=ranks,gross=gross/.02,clipped=np.clip(gross,-.1,.1)/.02)
                primary="clipped" if label=="fit" else "gross"
                union=(mask[1:]|mask[:-1])&good[:,None]
                weight=1/np.sqrt(np.maximum(1,num))
                cross=np.empty((good.sum(),n))
                if label=="fit":
                    cols=np.empty((n,union.sum()))
                    diff=np.empty_like(cols)
                for pos,key in enumerate(keys):
                    signal=held_column(x,key,lo-1,hi,days=decay)
                    z=demean_groups(signal,codes,mask)
                    for tag,response in targets.items():
                        xy=np.einsum("ij,ij->i",z[1:],response,dtype=float)
                        daily=xy[good]/num[good]
                        contributions[tag][pos]+=daily.sum()
                        if tag==primary:
                            cross[:,pos]=daily
                    if label=="fit":
                        cols[pos]=(z[1:]*weight[:,None])[union]
                        diff[pos]=((z[1:]-z[:-1])*weight[:,None])[union]
                products.append(cross)
                if label=="fit":
                    gram+=cols@cols.T
                    shift+=diff@diff.T
            gradient=np.vstack(products)
            nday=len(gradient)
            if nday<(620 if label=="fit" else 415):
                raise ValueError("Insufficient stock history")
            r=dict(period=label,pool=pool,days=nday,samples=total,xy=gradient.mean(axis=0).tolist(),
                   risk=np.cov(gradient,rowvar=False,ddof=1)[i,j].tolist(),
                   targets={tag:(a/nday).tolist() for tag,a in contributions.items()})
            if label=="fit":
                r.update(gram=(gram/nday)[i,j].tolist(),shift=(shift/nday)[i,j].tolist())
            blocks.append(r)
    return dict(keys=keys,blocks=blocks,decay=decay)


def select_margin(archive):
    choices=margin_choices(archive)
    chosen=list(margin_sequence(archive,choices))[:3]
    return len(choices),chosen


def margin_score(base,terms):
    score=np.zeros_like(base["r"])
    for k,v in terms.items():
        score+=column(base["X"],k,slice(None))*np.float32(v)
    return score


def margin_study(reader):
    base=margin_panel(reader)
    if base["peer"]!="industry":
        raise ValueError("Industry required for platform comparison")
    stats=margin_moments(base)
    n,picks=select_margin(stats)
    if not picks:
        raise ValueError("No positive training fit across both populations")
    dates=base["dates"]
    use=(dates[:-2]>="2019-01-01")&(dates[2:]<"2023-01-01")
    months,idx=np.unique(dates[2:][use].strftime("%Y-%m"),return_inverse=True)
    if len(months)!=48 or use.sum()<850:
        raise ValueError("Incomplete evaluation period")
    rows={}
    def monthly(x):
        return np.bincount(idx,weights=x[use],minlength=len(months))
    positions={}
    selected=[]
    for k,group in enumerate(picks):
        held={mode:r["terms"] for mode,r in group["models"].items()}
        held["fixed"]={v:1. for v in group["support"]}
        selected.append(dict(support=group["support"],criterion=group["criterion"],terms=held))
        for mode,terms in held.items():
            score=margin_score(base,terms)
            for suffix in ("all","liquid"):
                name=f"m{k}_{mode}_{suffix}"
                result=innovation_legs(base,score,liquid=(suffix=="liquid"),decay=stats["decay"])
                gains=result["bp"][use]
                weights=result["turn"][use]
                rows[name]=monthly(result["bp"])
                rows[name+"_long"]=monthly(result["buy"])
                ratio=float(np.mean(gains)/np.std(gains,ddof=1)*np.sqrt(252)) if np.std(gains)>1.e-10 else 0.
                positions[name]=dict(bp=float(gains.sum()),ratio=ratio,days=int(use.sum()),
                     sumSquares=float(gains@gains),live=int(result["live"][use].sum()),volume=float(4*weights.sum()),
                     longBp=float(result["buy"][use].sum()),shortBp=float(result["sell"][use].sum()),
                     missing=float(result["missing"][use].mean()))
            del score
    promote=[]
    for k,pick in enumerate(selected):
        # Selection is fixed on 2017-18 before any later result. Promotion only gates the next experiment.
        def val(mode,pool):
            return positions[f"m{k}_{mode}_{pool}"]
        if pick["criterion"]>0 and all(
            val("guarded",g)["ratio"]>0 and val("guarded",g)["bp"]>val("fixed",g)["bp"]
            and val("guarded",g)["ratio"]>val("plain",g)["ratio"]
            for g in ("all","liquid")):
            promote.append(k)
    frame=pd.DataFrame(rows,index=months)
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Nonfinite stock returns")
    return dict(peer=base["peer"],days=len(dates),coverage=base["coverage"],removed=base["removed"],
                predictions=n,selected=selected,positions=positions,training=stats,promote=promote,
                byMonth=dict(index=list(frame.index),columns=list(frame.columns),data=frame.round(9).values.tolist()))
