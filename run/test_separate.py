"""Check ranked forward labels, released cohorts, within-bin centering and paired controls."""
import unittest
import numpy as np
import pandas as pd

from brain_formula_preflight import operator_count
from discovery_search import detail_key
from ml_separate import score_code, separate_arms, separate_contrasts
from test_between import evaluate,rank


def center(series,group):
    return pd.DataFrame([row-row.groupby(group.iloc[i]).transform("mean")
                         for i,(_,row) in enumerate(series.iterrows())])


def sample():
    rng=np.random.default_rng(587)
    d={k:pd.DataFrame(rng.lognormal(.2,.1,(119,101))) for k in
       ("vwap","close","cashflow_op","cap","implied_volatility_call_20",
        "implied_volatility_put_20","volume","returns","anl4_afv4_eps_mean")}
    d["cashflow_op"].iloc[::3,::7]=np.nan
    d["implied_volatility_put_20"].iloc[:,5:15]=np.nan
    d["anl4_afv4_eps_mean"].iloc[:,14:20]=np.nan
    d["close"].iloc[::5,::13]=np.nan
    def add(*terms,filter=False):
        return sum(x.fillna(0) if filter and hasattr(x,"fillna") else x for x in terms)
    d.update(group_neutralize=center,ts_delta=lambda x,h:x.diff(h),
             industry=pd.DataFrame(rng.integers(0,5,(119,101))),add=add,true=True)
    return d


def expected(d,h,w,t,family,relative):
    def scale(x):
        return rank(x).fillna(.5)-.5
    p=scale((d["vwap"]/d["close"]).rolling(3,min_periods=1).mean())
    a=scale(d["volume"]/d["volume"].rolling(20).mean().shift())
    g=scale(d["implied_volatility_call_20"]-d["implied_volatility_put_20"])
    u=scale(d["returns"].pow(2).rolling(20).mean())
    f=scale(d["cashflow_op"]/d["cap"])
    r=scale(d["anl4_afv4_eps_mean"].diff(63)/d["close"])
    anchor=.008*(p+g+f)
    deciles=rank(anchor).apply(lambda x:np.searchsorted(np.arange(1,10)/10,x,side="right"))
    sources=[(p*a,.005),(g*u,.005)] if family=="two" else [(r,.02)]
    answer=0
    for x,penalty in sources:
        x=center(x,deciles)
        xy,xx=[],[]
        for s in range(t-h-1-w,t-h-1):
            end=s+1+h
            y=d["close"].iloc[end]/d["close"].iloc[s+1]
            y=(y.rank()-1)/(y.count()-1)-.5
            if relative:
                y-=y.groupby(d["industry"].iloc[end]).transform("mean")
            residual=y-anchor.iloc[s]
            col=x.iloc[s].where(residual.notna())
            xy.append((col*residual).mean())
            xx.append((col*col).mean())
        answer+=x.iloc[t]*np.mean(xy)/(np.mean(xx)+penalty)
    return answer,deciles.iloc[t]


class SeparateTests(unittest.TestCase):
    def test_stock_formula(self):
        d=sample()
        t,h,w=111,5,32
        for family in ("two","revision"):
            for mode in ("pure","relative"):
                code=score_code(family,h,w,mode)
                forecast=evaluate(code,d).iloc[t]
                truth,bins=expected(d,h,w,t,family,mode=="relative")
                np.testing.assert_allclose(forecast,truth,atol=1.e-11)
                np.testing.assert_allclose(forecast.groupby(bins).sum(),0,atol=1.e-11)
                changed=d["close"].copy()
                changed.iloc[t+1:]=1.e6
                np.testing.assert_allclose(evaluate(code,dict(d,close=changed)).iloc[t],
                                           forecast,atol=1.e-11)

    def test_complete_research_pairs(self):
        batch=separate_arms()
        self.assertEqual(len(set(detail_key(j["request"]) for j in batch)),13)
        arms={j["arm"]:j["request"] for j in batch}
        self.assertEqual(len(list(separate_contrasts(arms))),16)
        for k,req in arms.items():
            self.assertLessEqual(operator_count(req["regular"]),64)
            self.assertEqual(req["settings"],arms["origin"]["settings"])
            if k.endswith("_pure"):
                self.assertIn("oldval0 = ts_delay(partval0, 7)",req["regular"])
                self.assertNotIn("startval",req["regular"].split(";\n")[-1])
            elif k.endswith("_fixed"):
                self.assertNotIn("errorval",req["regular"])
        panel=sample()
        start=evaluate(arms["origin"]["regular"],dict(panel,is_nan=np.isnan,
                       if_else=lambda mask,x,y:pd.DataFrame(np.where(mask,x,y))))
        for family in ("trading","revision","options","two"):
            d=dict(panel,is_nan=np.isnan,if_else=lambda mask,x,y:pd.DataFrame(np.where(mask,x,y)))
            added=evaluate(arms[family+"_add"]["regular"],d)
            fitted=evaluate(arms[family+"_pure"]["regular"],d)
            np.testing.assert_allclose(added.iloc[85:],(start+fitted).iloc[85:],atol=1.e-11)
