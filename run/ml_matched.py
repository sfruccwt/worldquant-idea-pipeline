"""Learn one conditional ranking rule per family within comparable stock groups."""
import numpy as np
import pandas as pd


def feature_sets():
    return dict(trading=["activity","loss3","yesterday","drift","closeInRange","distance21","downside"],
                options=["optionSpread","optionLevel","spreadChange","levelChange"],
                fundamentals=["cashYield","forecastYield","forecastChange"])


def strata(x,universe):
    """Group stocks by current information, including stocks without a future return."""
    anchor=x["pressure3"]+x["optionSpread"]+x["cashYield"]
    score=pd.DataFrame(np.where(universe,anchor,np.nan))
    pct=score.rank(axis=1,pct=True)
    return np.ceil(pct.fillna(0).to_numpy()*10).astype(int)-1


def partial_score(value,rows,groups,labels,valid):
    """Mean forecast gain per standardized exposure, after removing differences across score bins."""
    date,stock=rows
    a=value[date,stock].astype(float)
    b=labels[date,stock].astype(float)
    idx=date*10+groups[date,stock]
    counts=np.maximum(1,np.bincount(idx))
    def center(t):
        return t-(np.bincount(idx,t)/counts)[idx]
    a,b=center(a),center(b)
    days=len(valid)
    xy=np.bincount(date,a*b,minlength=days)
    xx=np.bincount(date,a*a,minlength=days)
    return xy/np.sqrt(np.maximum(1e-20,xx*valid))


def choose(features,y,groups,dates,ends):
    blocks=[(ends<pd.Timestamp("2017-01-01")),
            (dates>=pd.Timestamp("2017-01-01"))&(ends<pd.Timestamp("2019-01-01"))]
    available=(groups>=0)&np.isfinite(y)
    n=available.sum(axis=1)
    blocks=[b & (n>=200) for b in blocks]
    if min(int(b.sum()) for b in blocks)<25:
        raise ValueError("Insufficient training dates")
    train=blocks[0]|blocks[1]
    rows=np.nonzero(train[:,None]&available)
    output={}
    for family,names in feature_sets().items():
        single,interactions=[],[]
        for name in names:
            if name not in features:
                continue
            for state in [None,"pressure3","size","volatility","dollarVolume","activity"]:
                if state==name or (state and state not in features):
                    continue
                v=features[name] if state is None else features[name]*features[state]
                stream=partial_score(v,rows,groups,y,n)
                early,late=(float(stream[b].mean()) for b in blocks)
                direction=1 if early+late>=0 else -1
                score=min(direction*early,direction*late)
                row=dict(feature=name,state=state,sign=direction,early=early,late=late,worst=score)
                (interactions if state else single).append(row)
        if single and interactions:
            interaction=max(interactions,key=lambda x:x["worst"])
            best=max(single,key=lambda x:x["worst"])
            parent=next(x for x in single if x["feature"]==interaction["feature"])
            output[family]=dict(interaction=interaction,single=best,parent=parent,
                                nInteractions=len(interactions),nLinear=len(single))
    return dict(selected=output,trainDates=[int(b.sum()) for b in blocks],trainingStocks=int(n[train].sum()),
                lastTrainingLabel=str(ends[train].max().date()))


def portfolios(group,score,eligible,returns):
    """Within each occupied bin take a fifth at each end. A tied cutoff shares the remaining weight."""
    weights=np.zeros((2,len(score)))
    for k in range(10):
        ids=np.flatnonzero((group==k)&eligible)
        if len(ids)<5:
            continue
        n=len(ids)//5
        for i,sign in enumerate((1,-1)):
            a=score[ids]*sign
            level=np.partition(a,len(ids)-n)[len(ids)-n]
            tied=a==level
            strict=a>level
            weights[i,ids]=(strict+tied*((n-strict.sum())/tied.sum()))/n
    if not weights[0].sum():
        return None
    weights/=weights.sum(axis=1,keepdims=True)
    observed=np.isfinite(returns)
    mass=weights[:,observed].sum(axis=1)
    if min(mass)<=0:
        return None
    pnl=weights[:,observed]@returns[observed]/mass
    benchmark=returns[eligible&observed].mean()
    active=(pnl-benchmark)*1.e4
    return np.array([active[0],active[1],active[0]-active[1],1-mass[0],1-mass[1],
                     np.sum(weights[0]>0),np.sum(weights[1]>0)],float)


def evaluate_rule(features,rule,t):
    z=features[rule["feature"]][t]*rule["sign"]
    return z if rule["state"] is None else z*features[rule["state"]][t]


def describe(values):
    y=np.asarray(values,dtype=float)
    dx=y-y.mean()
    variance=dx@dx+2*sum((1-h/5)*(dx[:-h]@dx[h:]) for h in range(1,5))
    return dict(mean=float(y.mean()),hac4=float(np.sqrt(max(0.,variance))/len(y)),n=len(y))


def evaluate_matched(features,y,actual,universe,dates,ends,info):
    if not info.get("universeMask"):
        raise ValueError("Historical universe membership is required")
    for name in ("pressure3","optionSpread","cashYield","dollarVolume"):
        if name not in features or not np.any(features[name]):
            raise ValueError("Required feature unavailable: "+name)
    groups=strata(features,universe)
    model=choose(features,y,groups,dates,ends)
    validation=(dates>=pd.Timestamp("2019-01-01"))&(ends<pd.Timestamp("2023-01-01"))
    validation &= (universe.sum(axis=1)>=200)&(np.isfinite(actual).sum(axis=1)>=100)
    if int(validation.sum()) < 25 or not model["selected"]:
        raise ValueError("Insufficient validation panel")
    cols=["date","end","n","observed"]
    families=list(model["selected"])
    for family in families:
        cols.extend(family+"_"+s for s in ("long","short","gap","missingLong","missingShort",
                                           "nLong","nShort","single","parent","liquid","liquidSingle"))
    data=[]
    omitted=[]
    for t in np.flatnonzero(validation):
        active=universe[t]
        liquid=active & (features["dollarVolume"][t]>1/6)
        row=[str(dates[t].date()),str(ends[t].date()),int(active.sum()),int(np.isfinite(actual[t]).sum())]
        for fam in families:
            selection=model["selected"][fam]
            pairs=[]
            for tag,mask in (("interaction",active),("single",active),("parent",active),
                             ("interaction",liquid),("single",liquid)):
                score=evaluate_rule(features,selection[tag],t)
                pairs.append(portfolios(groups[t],score,mask,actual[t]))
            if any(v is None for v in pairs):
                break
            row.extend(round(float(x),7) for x in [*pairs[0],*(p[2] for p in pairs[1:])])
        if len(row)==len(cols):
            data.append(row)
        else:
            omitted.append(row[0])
    if len(data)<25:
        raise ValueError("Too few matched samples")
    frame=pd.DataFrame(data,columns=cols)
    summary={}
    for name in families:
        a=frame[name+"_gap"]
        diffs={"vsSingle":a-frame[name+"_single"],"vsParent":a-frame[name+"_parent"],
               "liquidVsSingle":frame[name+"_liquid"]-frame[name+"_liquidSingle"]}
        fields={s:frame[name+"_"+s] for s in ("long","short","gap","parent","single","liquid","liquidSingle")}
        scores={}
        for key,x in {**fields,**diffs}.items():
            scores[key]=dict(**describe(x),annual=x.groupby(frame["end"].str[:4]).mean().to_dict())
        scores["exposure"]={s:float(frame[name+"_"+s].mean()) for s in
                            ("nLong","nShort","missingLong","missingShort")}
        summary[name]=scores
    return dict(**model,info=info,matched=summary,validationDates=len(data),
                firstDate=data[0][0],lastLabel=data[-1][1],excluded=omitted,
                byDate=dict(columns=cols,data=data))
