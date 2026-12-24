"""Explicit refitting by stock, group and realization date for a state-dependent forecast."""
import unittest
import numpy as np
import pandas as pd

from discovery_search import detail_key
from brain_formula_preflight import operator_count
from ml_short_state import mixing_code, sale_arms, sale_contrasts
from test_profile import history
from test_slopes import rank


def sample():
    d=history()
    gen=np.random.default_rng(7755)
    for k in ("implied_volatility_call_60","implied_volatility_put_60"):
        d[k]=pd.DataFrame(gen.lognormal(0,.1,d["close"].shape))
    d["vwap"].iloc[::3,0:5]=np.nan
    d["cashflow_op"].iloc[::4,3:8]=np.nan
    d["volume"].iloc[::6,5:9]=np.nan
    d["implied_volatility_call_60"].iloc[::4,3:8]=np.nan
    d["reported_total_trade_share_quantity"]=pd.DataFrame(gen.lognormal(7,.9,d["close"].shape))
    d["reported_short_sale_share_quantity"]=d["reported_total_trade_share_quantity"]*gen.uniform(.15,.70,d["close"].shape)
    return d


def evaluate(code,d):
    def marketmean(x,weight,g):
        assert g==0 and weight==1
        return pd.DataFrame(np.broadcast_to(x.mean(axis=1).to_numpy()[:,None],x.shape))
    def industry(x,g,percentile):
        def transform(i):
            mask=x.iloc[i].groupby(g.iloc[i])
            if percentile:
                return (mask.rank()-1)/(mask.transform("count")-1)
            return x.iloc[i]-mask.transform("mean")
        return pd.DataFrame([transform(i) for i in range(len(x))])
    env=dict(d,rank=rank,ts_delay=lambda x,n:x.shift(n),ts_mean=lambda x,n:x.rolling(n,min_periods=1).mean(),
             ts_delta=lambda x,n:x.diff(n),ts_rank=lambda x,n:x.rolling(n).rank(pct=True),
             group_mean=marketmean,group_rank=lambda x,g:industry(x,g,True),
             group_neutralize=lambda x,g:industry(x,g,False),true=True,market=0,
             add=lambda x,y,filter=False:(x.fillna(0)+y if filter else x+y),
             max=np.maximum,min=np.minimum)
    parts=code.split(";\n")
    for row in parts[:-1]:
        k,value=row.split(" = ")
        env[k]=eval(value,{"__builtins__":{}},env)
    result=eval(parts[-1],{"__builtins__":{}},env)
    return env,result


def explicit(d,t,h,w,mode,pooled):
    def pct(x):
        return ((x.rank()-1)/(x.count()-1)-.5).fillna(0)
    def features(s):
        pr=pct((d["vwap"].iloc[s-2:s+1]/d["close"].iloc[s-2:s+1]).mean())
        vol=pct(d["volume"].iloc[s]/d["volume"].iloc[s-20:s].mean())
        a=pr*(1+3*vol)
        v=d["implied_volatility_call_60"].iloc[s]-d["implied_volatility_put_60"].iloc[s]
        b=pct(v)+pct(d["cashflow_op"].iloc[s]/d["cap"].iloc[s])
        trade=(d["reported_short_sale_share_quantity"].iloc[s-4:s+1]/d["reported_total_trade_share_quantity"].iloc[s-4:s+1]).mean()
        state=1 if pooled else 2*pct(trade)
        return .004*(a+b),state*(a-b)
    m,z=features(t)
    if mode=="frozen":
        return m.to_numpy()
    daily=[]
    for s in range(t-h-1-w,t-h-1):
        j=s+1+h
        returns=d["vwap"].iloc[j]/d["vwap"].iloc[s+1]-1.
        by=returns.groupby(d["industry"].iloc[j])
        if mode=="cash":
            y=((returns-by.transform("mean"))/.16).clip(-.5,.5)
        else:
            y=(by.rank()-1)/(by.transform("count")-1)-.5
        past,extra=features(s)
        y,extra=y[y.notna()],extra[y.notna()]
        daily.append([(extra*(y-past)).mean(),(extra**2).mean()])
    xy,xx=np.mean(daily,axis=0)
    slope=np.clip(xy/(xx+.025),-.004,.004)
    return (m+z*slope).to_numpy()


class ShortActivityTests(unittest.TestCase):
    def test_instrument_responses_and_delay(self):
        d=sample()
        h,w,t=5,51,len(d["vwap"])-4
        for mode,pooled in [("frozen",False),("ranked",True),("ranked",False),("cash",False),("cash",True)]:
            code=mixing_code("all","cash",60,mode,h,w,pooled)
            vals,obs=evaluate(code,d)
            ref=explicit(d,t,h,w,mode,pooled)
            np.testing.assert_allclose(obs.iloc[t],ref,atol=1.e-12)
            self.assertLessEqual(operator_count(code),64)
            if mode!="frozen":
                self.assertLessEqual(vals["slopeval"].abs().max().max(),.004)
                self.assertEqual("intensity" in vals,not pooled)

    def test_last_observation_and_outcome_scale(self):
        d=sample()
        code=mixing_code("all","cash",60,"cash",5,53)
        t=len(d["close"])-6
        first,a=evaluate(code,d)
        d["vwap"].iloc[t:]*=np.linspace(.55,1.5,d["vwap"].shape[1])
        later,b=evaluate(code,d)
        np.testing.assert_allclose(first["slopeval"].iloc[t],later["slopeval"].iloc[t])
        np.testing.assert_allclose(a.iloc[:t],b.iloc[:t])
        self.assertLessEqual(first["paylabel"].abs().max().max(),.5)
        self.assertTrue(first["paylabel"].iloc[::3,0:5].isna().all().all())
        self.assertGreater((a.iloc[t]-b.iloc[t]).abs().max(),1.e-6)


    def test_sale_experiment(self):
        arms=sale_arms()
        self.assertEqual(5,len({detail_key(x["request"]) for x in arms}))
        self.assertEqual(5,len(sale_contrasts({x["arm"] for x in arms})))
        self.assertEqual(1,len(sale_contrasts({"rankState","rankCommon"})))
        for arm in arms:
            code=arm["request"]["regular"]
            self.assertEqual("reported_short_sale_share_quantity" in code,arm["arm"].endswith("State"))
            self.assertEqual("315)" in code,arm["arm"]!="fixedMix")
            self.assertLessEqual(operator_count(code),64)
            self.assertEqual(arm["request"]["settings"]["testPeriod"],"P1Y")
