"""Reconstruct each issuer's rolling stock cohorts and the unreleased-label boundary."""
import unittest
import numpy as np
import pandas as pd

from brain_formula_preflight import operator_count
from discovery_search import detail_key
from ml_attribution import learned_note
from ml_profile import profiles, profile_score, proposals
from test_issuer import parse
from test_separate import sample,center
from test_slopes import rank


def history():
    data=sample()
    rng=np.random.default_rng(910)
    shape=data["cap"].shape
    data["industry"]=pd.DataFrame(rng.integers(0,4,shape))
    data["cap"]=pd.DataFrame(rng.lognormal(0,.9,shape))
    return data


def profile_hand(d,t,h,w,mode):
    def pct(x):
        return rank(x).fillna(.5)-.5
    price=pct((d["vwap"]/d["close"]).rolling(3,min_periods=1).mean())
    option=pct(d["implied_volatility_call_20"]-d["implied_volatility_put_20"])
    cash=pct(d["cashflow_op"]/d["cap"])
    bins=rank(.008*(price+option+cash)).apply(lambda a:np.searchsorted(np.arange(1,10)/10,a,side="right"))
    trade=pct(d["volume"]/d["volume"].rolling(20).mean().shift())
    risk=pct(d["returns"].pow(2).rolling(20).mean())
    initial=.02*(center(price*trade,bins)+center(option*risk,bins))
    current=pct(d["anl4_afv4_eps_mean"].diff(63)/d["close"])
    cohorts=rank(d["cap"]).apply(lambda a:np.searchsorted([.25,.5,.75],a,side="right"))
    xy=[]
    xx=[]
    for s in range(t-h-1-w,t-h-1):
        end=s+h+1
        ratio=d["vwap"].iloc[end]/d["vwap"].iloc[s+1]
        future=ratio.groupby(d["industry"].iloc[end]).transform(lambda v:(v.rank()-1)/(v.count()-1))
        y=future-.5-initial.iloc[s]
        group=cohorts.iloc[s] if mode=="peer" else np.zeros(len(y))
        col=current.iloc[s].where(y.notna())
        xy.append((col*y).groupby(group).transform("mean"))
        xx.append(col.pow(2).groupby(group).transform("mean"))
    b=pd.DataFrame(xy).mean()/(pd.DataFrame(xx).mean()+.12)
    return initial.iloc[t]+current.iloc[t]*b,b


class ProfileTests(unittest.TestCase):
    def test_each_historical_peer_group(self):
        d=history()
        h,w,t=5,30,111
        for mode in ("peer","shared"):
            code=profile_score("revision",mode,h,w)
            observed,env=parse(code,d)
            truth,beta=profile_hand(d,t,h,w,mode)
            np.testing.assert_allclose(observed.iloc[t],truth,atol=1.e-11)
            np.testing.assert_allclose(env["curveval"].iloc[t]/(env["squareval"].iloc[t]+.12),beta,atol=1.e-11)
            if mode=="peer":
                self.assertGreater(beta.round(9).nunique(),25)
            else:
                self.assertEqual(beta.nunique(),1)
            later=d["vwap"].copy()
            later.iloc[t+1:]=.1
            change,_=parse(code,dict(d,vwap=later))
            np.testing.assert_allclose(change.iloc[t],truth,atol=1.e-11)

    def test_matched_formula_inventory(self):
        trial=dict(ticket="peer-path")
        pool=proposals(trial,{})
        self.assertEqual(len({detail_key(j["request"]) for j in pool}),150)
        self.assertEqual(sum(j["ml"]["pairedStart"] for j in pool),2*len(profiles()))
        for a,b in zip(pool[::2],pool[1::2],strict=True):
            self.assertEqual(a["controlCode"],b["controlCode"])
            self.assertIn("peerbin",a["request"]["regular"])
            self.assertNotIn("peerbin",b["request"]["regular"])
            self.assertNotIn("oldsource",a["controlCode"])
            self.assertEqual(a["request"]["settings"],b["request"]["settings"])
            for j in (a,b):
                self.assertLessEqual(operator_count(j["request"]["regular"]),64)
                self.assertIn(f"ts_delay(sourceval, {j['ml']['horizon']+2})",j["request"]["regular"])
                if j["ml"]["pairedStart"]:
                    self.assertEqual((j["ml"]["horizon"],j["ml"]["window"]),(5,378))
        block=detail_key(pool[0]["request"])
        source=detail_key(dict(pool[0]["request"],regular=pool[0]["controlCode"]))
        rerun=proposals(trial,{block:"previous",source:"control"})
        self.assertNotIn(block,{detail_key(x["request"]) for x in rerun})
        self.assertEqual(next(x["priorControl"] for x in rerun if x["ml"]["family"]==pool[0]["ml"]["family"]),"control")

    def test_attribution(self):
        dates=pd.bdate_range("2014","2022-12-31")
        ref=pd.Series(np.sin(np.arange(len(dates))),index=dates)
        pair=pd.DataFrame({"model":1.3*ref+.01,"control":ref})
        for job in proposals(dict(ticket="sample"),{},2):
            note=dict(sources=[dict(alpha="control")],paired=dict(original=ref.sum()),
                      total=pair["model"].sum(),amounts=[0.],beta=[1.],unexplained=0.)
            line=learned_note(note,pair,job["ml"])
            self.assertIn("居中排名",line)
            self.assertIn("2019 至 2022 年",line)
            self.assertIn("斜率固定",line)
            self.assertEqual(note["stockStudySplit"]["validation"]["days"],len(ref.loc["2019":]))
