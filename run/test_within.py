"""Validate the within-bin shrinkage and maturity of historical feature cohorts."""
from itertools import product
import unittest
import numpy as np
import pandas as pd

from ml_within import forecast, make_pair, learned_inputs, proposals
from brain_formula_preflight import operator_count
from discovery_search import detail_key
from test_between import evaluate, rank


def ref(d,h,window,day):
    p=rank((d["vwap"]/d["close"]).rolling(3,min_periods=1).mean()).fillna(.5)-.5
    q=rank(d["implied_volatility_call_20"]-d["implied_volatility_put_20"]).fillna(.5)-.5
    c=rank(d["cashflow_op"]/d["cap"]).fillna(.5)-.5
    initial=(p+q+c)*.008
    where=rank(initial).apply(lambda x:np.searchsorted(np.arange(1,10)/10,x,side="right"))
    v=(rank(-d["returns"].rolling(3).sum()).fillna(.5)-.5)*(rank(d["cap"]).fillna(.5)-.5)
    def signal(i):
        row=v.iloc[i]
        return row-row.groupby(where.iloc[i]).transform("mean")
    xy,xx=[],[]
    for s in range(day-h-2-window+1,day-h-1):
        future=d["close"].iloc[s+h+1]/d["close"].iloc[s+1]
        realized=(future.rank()-1)/(future.count()-1)-.5
        e=realized-initial.iloc[s]
        x=signal(s).where(e.notna())
        xy.append((x*e).mean())
        xx.append((x*x).mean())
    return initial.iloc[day]+signal(day)*np.mean(xy)/(.005+np.mean(xx))


class WithinTests(unittest.TestCase):
    def test_market_moments_and_group_formation(self):
        rng=np.random.default_rng(4321)
        data={k:pd.DataFrame(rng.uniform(.03,1,(72,147))) for k in
              ("vwap","close","cashflow_op","cap","implied_volatility_call_20","implied_volatility_put_20")}
        data["returns"]=pd.DataFrame(rng.normal(0,.02,(72,147)))
        data["cashflow_op"].iloc[::3,10:31]=np.nan
        data["implied_volatility_put_20"].iloc[:,3:7]=np.nan
        data.update(is_nan=np.isnan,if_else=lambda mask,a,b:pd.DataFrame(np.where(mask,a,b)),
                    ts_sum=lambda x,n:x.rolling(n).sum())
        day=57
        for h in (3,10):
            formula=forecast("loss3","size",h,20,"percentile",.005)
            truth=ref(data,h,20,day)
            np.testing.assert_allclose(evaluate(formula,data).iloc[day],truth,atol=1.e-12)
            new=data["returns"].copy()
            new.iloc[day+1:]=.25
            np.testing.assert_allclose(evaluate(formula,dict(data,returns=new)).iloc[day],truth,atol=1.e-12)

    def test_forecast_revision_replay(self):
        rng=np.random.default_rng(919)
        d={k:pd.DataFrame(rng.normal(1,.15,(143,161))) for k in
           ("cap","close","vwap","implied_volatility_call_20","implied_volatility_put_20",
            "cashflow_op","anl4_afv4_eps_mean")}
        d["returns"]=pd.DataFrame(rng.normal(0,.02,d["close"].shape))
        d["anl4_afv4_eps_mean"].iloc[::3,::7]=np.nan
        d["close"].iloc[::4,::11]=np.nan
        d.update(is_nan=np.isnan,if_else=lambda mask,a,b:pd.DataFrame(np.where(mask,a,b)),
                 ts_delta=lambda x,n:x.diff(n))
        day,h,window=132,5,48
        rev=rank(d["anl4_afv4_eps_mean"].diff(63)/d["close"]).fillna(.5)-.5
        pressure=rank((d["vwap"]/d["close"]).rolling(3,min_periods=1).mean()).fillna(.5)-.5
        gap=rank(d["implied_volatility_call_20"]-d["implied_volatility_put_20"]).fillna(.5)-.5
        cash=rank(d["cashflow_op"]/d["cap"]).fillna(.5)-.5
        levels=.008*(pressure+gap+cash)
        bins=rank(levels).apply(lambda x:np.searchsorted(np.arange(1,10)/10,x,side="right"))
        def within(t):
            z=rev.iloc[t]
            return z-z.groupby(bins.iloc[t]).transform("mean")
        pairs=[]
        for s in range(day-h-window-1,day-h-1):
            y=d["close"].iloc[s+h+1]/d["close"].iloc[s+1]
            e=(y.rank()-1)/(y.count()-1)-.5-levels.iloc[s]
            x=within(s).where(e.notna())
            pairs.append([(x*e).mean(),(x*x).mean()])
        xy,xx=np.mean(pairs,axis=0)
        expected=levels.iloc[day]+xy/(xx+.02)*within(day)
        body,fixed,meta=make_pair("fundamentals","cashYield","dollarVolume","forecastChange",
                                  h,window,"percentile","single")
        actual=evaluate(body["regular"],d).iloc[day]
        np.testing.assert_allclose(actual,expected,atol=1.e-12)
        np.testing.assert_allclose(evaluate(fixed["regular"],d).iloc[day],levels.iloc[day],atol=1.e-12)
        self.assertEqual(meta["single"],"forecastChange")
        self.assertGreater(np.std(actual-levels.iloc[day]),1.e-8)
        for _,group in (actual-levels.iloc[day]).groupby(bins.iloc[day]):
            self.assertAlmostEqual(group.sum(),0,10)
        alt=d["close"].copy()
        alt.iloc[day+1:]*=-1
        np.testing.assert_allclose(evaluate(body["regular"],dict(d,close=alt)).iloc[day],expected,atol=1.e-12)

    def test_signs_are_learned_at_each_date(self):
        for k,(f,g,s) in learned_inputs().items():
            for label,method in product(("percentile","industry"),("interaction","single")):
                a,b,m=make_pair(k,f,g,s,5,378,label,method)
                self.assertEqual(a["settings"],b["settings"])
                self.assertIn("pastval",a["regular"])
                self.assertNotIn("1 + returns",a["regular"])
                self.assertEqual(m["single"],s)
                self.assertIn("scorebin",a["regular"])
                self.assertIn(" + 0 * labelval",a["regular"])
                self.assertNotIn("pastval",b["regular"])
                self.assertLessEqual(operator_count(a["regular"]),64)
        ticket=dict(ticket="example")
        jobs=proposals(ticket,{})
        self.assertEqual(len({detail_key(j["request"]) for j in jobs}),len(jobs))
        self.assertEqual(sum(j["ml"]["pairedStart"] for j in jobs),2*len(learned_inputs()))
        prior=detail_key(jobs[0]["request"])
        ref=detail_key(dict(jobs[0]["request"],regular=jobs[0]["controlCode"]))
        rerun=proposals(ticket,{prior:"history",ref:"reference"})
        self.assertNotIn(prior,{detail_key(j["request"]) for j in rerun})
        self.assertTrue(all(j["priorControl"]=="reference" for j in rerun))


if __name__=="__main__":
    unittest.main()
