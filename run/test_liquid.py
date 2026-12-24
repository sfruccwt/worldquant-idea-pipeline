"""Verify both grouping procedures against direct stock-day arithmetic."""
import unittest
import numpy as np
import pandas as pd

from discovery_search import detail_key
from brain_formula_preflight import operator_count
from ml_liquid import context_score, proposals, states
from ml_profile import profile_score
from ml_attribution import learned_note
from test_issuer import parse
from test_profile import history
from test_slopes import rank


def observations():
    x=history()
    rng=np.random.default_rng(2481)
    for variant in ("call","put"):
        x["implied_volatility_"+variant+"_60"]=pd.DataFrame(rng.lognormal(-1,.5,x["vwap"].shape))
    x["implied_volatility_put_60"].iloc[::3,:22]=np.nan
    x["cashflow_op"].iloc[::2,8:18]=np.nan
    return x


class MarketActivityTests(unittest.TestCase):
    def test_score_components(self):
        x=observations()
        prior=parse(profile_score(None,"base"),x)[0]*.02
        amount=rank(x["close"]*x["volume"].rolling(20).mean().shift())
        price=rank((x["vwap"]/x["close"]).rolling(3,min_periods=1).mean())-.5
        q=(rank(x["implied_volatility_call_60"]-x["implied_volatility_put_60"])-.5).fillna(0)
        z=q+(amount*price.fillna(0)).fillna(0)
        check=parse(context_score(60,"dollar","constant"),x)[0]
        np.testing.assert_allclose(check.iloc[30:],(prior+.004*z).iloc[30:],atol=1.e-12)
        t,h,w=110,5,43
        for mode in ("peer","activity"):
            v,env=parse(context_score(60,"dollar",mode,h,w),x)
            risk=rank(x["returns"].pow(2).rolling(20).mean())
            group=risk if mode=="peer" else amount
            xx,xy=[],[]
            for s in range(t-h-1-w,t-h-1):
                g=pd.Series(np.searchsorted([.25,.5,.75],group.iloc[s],side="right")).where(group.iloc[s].notna())
                y=x["vwap"].iloc[s+h+1]/x["vwap"].iloc[s+1]
                d=y.groupby(x["industry"].iloc[s+h+1])
                e=(d.rank()-1)/(d.transform("count")-1)-.5-prior.iloc[s]
                u=z.iloc[s].where(e.notna())
                xx.append((u*u).groupby(g).transform("mean"))
                xy.append((u*e).groupby(g).transform("mean"))
            expected=prior.iloc[t]+z.iloc[t]*pd.DataFrame(xy).mean()/(pd.DataFrame(xx).mean()+.12)
            np.testing.assert_allclose(v.iloc[t],expected,atol=1.e-11)
            np.testing.assert_allclose(env["priorval"].iloc[t],prior.iloc[t],atol=1.e-12)

    def test_no_later_quotes(self):
        x=observations()
        code=context_score(60,"fraction","activity",5,45)
        baseline=parse(code,x)[0]
        for name in ("vwap","close","implied_volatility_call_60","returns","volume","cap"):
            x[name].iloc[101:]=9.
        actual=parse(code,x)[0]
        np.testing.assert_allclose(baseline.iloc[100],actual.iloc[100],atol=1.e-12)
        self.assertGreater(actual.iloc[100].std(),0.)

    def test_planned_pairs_and_repeat_exclusion(self):
        t=dict(ticket="size-test")
        v=proposals(t,{})
        self.assertEqual(len({detail_key(j["request"]) for j in v}),150)
        self.assertEqual(v[0]["ml"]["family"],"dollar60")
        self.assertEqual(len([j for j in v if j["ml"]["pairedStart"]]),16)
        self.assertEqual(set(states()),{k for k in states() for j in v if j["ml"]["family"].startswith(k)})
        for a,b in zip(v[::2],v[1::2],strict=True):
            self.assertEqual((a["ml"]["mode"],b["ml"]["mode"]),("peer","activity"))
            self.assertEqual(a["controlCode"],b["controlCode"])
            self.assertEqual(a["request"]["settings"],b["request"]["settings"])
            self.assertNotEqual(a["request"]["regular"],b["request"]["regular"])
            for j in (a,b):
                self.assertLessEqual(operator_count(j["request"]["regular"]),64)
                self.assertNotIn("profilebin",j["controlCode"])
        blocked={detail_key(j["request"]):"past" for j in v[:9]}
        new=proposals(t,blocked)
        self.assertEqual(len(new),150)
        self.assertFalse(set(blocked)&{detail_key(j["request"]) for j in new})

    def test_product_note(self):
        dates=pd.bdate_range("2014","2022-12-31")
        ref=pd.Series(np.cos(np.arange(len(dates))),index=dates)
        pair=pd.DataFrame({"model":1.3*ref+.01,"control":ref})
        for job in proposals(dict(ticket="standalone"),{},2):
            note=dict(sources=[dict(alpha="control")],paired=dict(original=ref.sum()),
                      total=pair["model"].sum(),amounts=[0.],beta=[1.],unexplained=0.)
            line=learned_note(note,pair,job["ml"])
            self.assertIn(job["ml"]["historyGroup"],line)
            self.assertIn("60 日",line)
            self.assertIn("2019 至 2022 年",line)
            self.assertIn("斜率固定",line)
            self.assertEqual(note["comparisonType"],"liquid_condition_"+job["ml"]["mode"])
            self.assertAlmostEqual(note["stockStudySplit"]["validation"]["total"],(pair.model-ref).loc["2019":].sum())
