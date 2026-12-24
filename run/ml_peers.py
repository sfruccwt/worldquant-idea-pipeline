"""Date-specific classifications and group residuals in the research workspace."""
import numpy as np
import pandas as pd


def peer_codes(frame):
    """Compact the day-specific classifications. Code zero denotes missing affiliation."""
    idx=np.zeros(frame.shape,dtype=np.int32)
    for i in range(len(frame)):
        idx[i]=1+pd.factorize(frame.iloc[i],sort=False)[0]
    return idx


def demean_groups(values,codes,mask):
    result=np.zeros_like(values,dtype=np.float32)
    stride=int(codes.max())+1
    if stride>10000:
        raise ValueError("Unexpected group count")
    for start in range(0,len(codes),64):
        s=slice(start,start+64)
        active=mask[s]&(codes[s]>0)&np.isfinite(values[s])
        lab=codes[s]+np.arange(len(codes[s]))[:,None]*stride
        selected=lab[active]
        x=values[s][active]
        total=np.bincount(selected,x,minlength=len(codes[s])*stride)
        mean=total/np.maximum(1,np.bincount(selected,minlength=len(total)))
        result[s][active]=x-mean[selected]
    return result


def choose_peers(get,dates,active):
    grouping="market"
    groups=None
    early=dates<"2019-01-01"
    checked={}
    for name in ("industry","sector"):
        try:
            g=get(name)
        except (KeyError,ValueError) as error:
            if error.args not in [(name,),("Missing field "+name,)]:
                raise
            checked[name]="unavailable"
            continue
        coverage=float(((g[early]>0)&active[early]).sum()/max(1,active[early].sum()))
        checked[name]=coverage
        if groups is None and coverage>=.85 and np.median(g[early].max(axis=1))>=2:
            grouping,groups=name,g
        del g
    if groups is None:
        groups=np.ones_like(active,dtype=np.int32)
    return grouping,groups,checked
