"""Test the delayed event history and pooled shrinkage on balanced synthetic panels."""
import unittest
import pandas as pd
import numpy as np

from brain_formula_preflight import operator_count
from ml_event_signal import event_request,threshold_column
from ml_revisions import event_prediction
from test_slopes import rank


def setup():
    rng=np.random.default_rng(623)
    shape=(195,45)
    d=dict(close=pd.DataFrame(rng.lognormal(3,.08,shape)),
           returns=pd.DataFrame(rng.normal(0,.03,shape)),
           industry=pd.DataFrame(np.tile(np.arange(shape[1])%5,(shape[0],1))))
    for k in ("eps","cfps"):
        changes=rng.choice([-.2,-.02,0.,.004,.06],size=shape,p=[.04,.06,.76,.06,.08])
        d["anl4_afv4_"+k+"_mean"]=pd.DataFrame(changes.cumsum(axis=0))
    return d


def solve(d,mode):
    def within(x,g):
        return pd.DataFrame([x.iloc[i]-x.iloc[i].groupby(g.iloc[i]).transform("mean") for i in range(len(x))])
    def mean(x,u,m):
        return x.mul(0).fillna(0).add(x.mean(axis=1),axis=0)
    def choose(cond,x,y):
        return pd.DataFrame(np.where(cond,x,y))
    env=dict(d,add=lambda a,b,filter:a.fillna(0)+b,sign=np.sign,market=0,rank=rank,
             ts_delta=lambda x,k:x.diff(k),ts_delay=lambda x,k:x.shift(k),
             ts_product=lambda x,k:x.rolling(k).apply(np.prod,raw=True),
             ts_sum=lambda x,k:x.rolling(k,min_periods=1).sum(),
             group_neutralize=within,group_mean=mean,if_else=choose,is_nan=np.isnan,true=True,
             max=np.maximum,abs=np.abs)
    raw=event_request("eps","amount",.001,mode=mode,span=126)["regular"].split(";\n")
    for line in raw[:-1]:
        k,v=line.split(" = ")
        env[k]=eval(v,{"__builtins__":{}},env)
    return eval(raw[-1],{"__builtins__":{}},env)


class ForecastThresholdTests(unittest.TestCase):
    def test_matches_event_rows(self):
        data=setup()
        x=data["anl4_afv4_eps_mean"].diff()/data["close"]
        n,m=x.shape
        fire=(abs(x)>=.00005)&(abs(x)<.1)
        d=np.sign(x.where(fire,0.)).to_numpy()
        i,j=np.where(fire)
        side=np.abs(x.to_numpy()[i,j])>.001
        target=np.zeros_like(d)
        ret=data["returns"].to_numpy()
        for day in range(n-6):
            future=np.prod(1+ret[day+2:day+7],axis=0)
            for group in range(5):
                future[group::5]-=future[group::5].mean()
            target[day]=(pd.Series(future).rank().to_numpy()-1)/(m-1)-.5
        rows=dict(i=i,j=j,ok=i+6<n,y=d[i,j]*target[i,j])
        pooled,by=event_prediction(np.arange(n),rows,side,126,shrink=500*m/3000)
        conditional=d.copy()
        conditional[i,j]*=by[side.astype(int),i]
        for mode,expected in [("split",conditional),("centered",conditional-pooled[:,None]*d),("pooled",pooled[:,None]*d),("direction",d)]:
            np.testing.assert_allclose(solve(data,mode).to_numpy()[-48:],expected[-48:],atol=1.e-9)
        self.assertGreater(np.max(np.abs((conditional-d*pooled[:,None])[-48:])),.0001)

    def test_label_delay(self):
        d=setup()
        a=solve(d,"split")
        d["returns"].iloc[164:]=.25
        b=solve(d,"split")
        np.testing.assert_allclose(a.iloc[164],b.iloc[164])
        self.assertGreater((a.iloc[165:]-b.iloc[165:]).abs().to_numpy().max(),.00001)

    def test_scope(self):
        for src in ("eps","cash"):
            for f in ("volume","day","night","close","previous","amount"):
                cut=.001 if f=="amount" else -.2
                for method in ("split","centered","pooled","direction"):
                    req=event_request(src,f,cut,method)
                    self.assertLessEqual(operator_count(req["regular"]),64)
                    if method=="split":
                        self.assertIn(threshold_column(f),req["regular"])
        with self.assertRaises(ValueError):
            event_request("eps","amount",.07)
