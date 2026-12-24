"""Recover the daily coefficient ratio by solving the regularized stock problem directly."""
import unittest
import numpy as np
import pandas as pd

from discovery_search import detail_key
from brain_formula_preflight import operator_count
from ml_adjust import (durable, methods, moves, risk_code, risk_request, studies,
                       timing_arms, timing_contrasts)
from test_slopes import rank


def history():
    rng=np.random.default_rng(512)
    shape=(141,55)
    d={name:pd.DataFrame(rng.lognormal(0,.15,shape)) for name in (
        "volume","open","vwap","close","cashflow_op","cap","anl4_afv4_eps_mean",
        "implied_volatility_call_60","implied_volatility_put_60")}
    d["industry"]=pd.DataFrame(rng.integers(0,3,shape))
    d["returns"]=pd.DataFrame(rng.normal(0,.02,shape))
    d["returns"].iloc[::5,::11]=np.nan
    d["anl4_afv4_eps_mean"].iloc[:,::7]=np.nan
    return d


def decay(x,k):
    weights=np.arange(1,k+1)
    return x.rolling(k).apply(lambda v:v@weights/weights.sum(),raw=True)


def solve_code(code,d):
    def mean(x,w,g):
        include=w.where(x.notna(),0)
        avg=(x*include).sum(axis=1)/include.sum(axis=1)
        return x.fillna(0).mul(0).add(avg,axis=0)
    def by_group(x,g):
        def calc(i):
            local=x.iloc[i].groupby(g.iloc[i])
            return (local.rank()-1)/(local.transform("count")-1)
        return pd.DataFrame([calc(i) for i in range(len(x))])
    env=dict(d,market=0,is_nan=np.isnan,group_mean=mean,rank=rank,true=True,
             group_rank=by_group,ts_delta=lambda x,h:x.diff(h),ts_delay=lambda x,h:x.shift(h),
             ts_mean=lambda x,h:x.rolling(h,min_periods=1).mean(),ts_decay_linear=decay,
             add=lambda x,y,filter:x.fillna(0)+y,if_else=lambda x,a,b:pd.DataFrame(np.where(x,a,b)))
    lines=code.split(";\n")
    for line in lines[:-1]:
        key,expr=line.split(" = ")
        env[key]=eval(expr,{"__builtins__":{}},env)
    return eval(lines[-1],{"__builtins__":{}},env),env


def manual(d,t,w,k,weight):
    def pct(z):
        return rank(z)-.5
    move=-pct((d["returns"]+1)*d["open"]/d["close"])
    activity=pct(d["volume"]/d["volume"].rolling(20).mean().shift())
    eps=pct(d["anl4_afv4_eps_mean"].diff(63)/d["close"])
    first=(3*move*activity).fillna(0).values
    second=eps.fillna(0).values
    def x(s):
        ix=s-np.arange(k)
        return np.stack([np.average(z[ix],weights=np.arange(k,0,-1),axis=0)
                         for z in (first,second)],axis=1)
    G=np.zeros((2,2))
    v=np.zeros(2)
    for s in range(t-w-2,t-2):
        ret=d["returns"].iloc[s+2]
        by=ret.groupby(d["industry"].iloc[s+2])
        label=(by.rank()-1)/(by.transform("count")-1)-.5
        keep=label.notna()
        a=x(s)[keep]
        delta=a-x(s-1)[keep]
        G+=(a.T@a+weight*delta.T@delta)/len(a)
        v+=(a.T@label[keep].values)/len(a)
    m=G/w+.008*np.eye(2)
    coef=np.linalg.solve(m,v/w)
    return x(t)@coef,np.linalg.det(m)


class HoldingLossTests(unittest.TestCase):
    def test_daily_linear_system(self):
        d=history()
        t,w,k=125,40,9
        for mode,penalty in (("ordinary",0),("stable",4)):
            code=risk_code("opening","earnings",mode,w=w,k=k)
            values,terms=solve_code(code,d)
            per_stock,det=manual(d,t,w,k,penalty)
            self.assertGreater(det,0.)
            np.testing.assert_allclose(values.iloc[t],per_stock*det,atol=1.e-13)
            self.assertTrue((terms["fitab"].iloc[t].nunique()==1))

    def test_date_restriction(self):
        d=history()
        t=125
        code=risk_code("session","cash",w=40)
        ref,_=solve_code(code,d)
        d["returns"].iloc[t:]=5.
        for k in ("volume","open","close","cap","cashflow_op"):
            d[k].iloc[t+1:]=0.
        other,_=solve_code(code,d)
        np.testing.assert_allclose(other.iloc[t],ref.iloc[t],atol=1.e-14)
        self.assertGreater(ref.iloc[t].std(),0.)

    def test_fixed_and_each_column(self):
        d=history()
        for a,b in studies().items():
            x,z,combo=[solve_code(risk_code(a,b,m),d)[0] for m in ("rapid","slow","fixed")]
            pd.testing.assert_frame_equal(x+z,combo)

    def test_requests(self):
        batch=timing_arms()
        self.assertEqual(len({detail_key(j["request"]) for j in batch}),15)
        self.assertEqual(len(list(timing_contrasts([j["arm"] for j in batch]))),12)
        for a in moves():
            for b in durable():
                for mode in methods():
                    req=risk_request(a,b,mode)
                    self.assertEqual(req["settings"]["decay"],0)
                    self.assertLessEqual(operator_count(req["regular"]),64)
                    if mode in ("ordinary","stable"):
                        self.assertIn("ts_delay(rapidval, 3)",req["regular"])
                        self.assertIn("ts_delay(group_rank(returns, industry) - 0.5, 1)",req["regular"])
