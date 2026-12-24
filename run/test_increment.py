"""Independent stock-level calculation of the two fitted slopes and their information dates."""
import unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
import pandas as pd

from brain_formula_preflight import operator_count
from discovery_search import detail_key
from ml_increment import proposals, learned_tree, residual_request, without_news
from ml_trial import PanelTrial
from ml_attribution import learned_note
from test_event_signal import setup
from test_forecast import origin
from test_slopes import rank


def entry():
    x=origin()
    x["fit"]["leaves"]=[-.8,1.2]
    return x


def sample():
    x=setup()
    rng=np.random.default_rng(405)
    for side in ("call","put"):
        x["implied_volatility_"+side+"_20"]=pd.DataFrame(rng.uniform(.2,.6,x["close"].shape))
    x["returns"].iloc[::14,:5]=np.nan
    x["implied_volatility_call_20"].iloc[4::10,1:9]=np.nan
    return x


def evaluate(d,code):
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
             ts_mean=lambda x,k:x.rolling(k,min_periods=1).mean(),
             group_neutralize=within,group_mean=mean,if_else=choose,is_nan=np.isnan,true=True,
             max=np.maximum,abs=np.abs)
    raw=code.split(";\n")
    for line in raw[:-1]:
        k,v=line.split(" = ")
        env[k]=eval(v,{"__builtins__":{}},env)
    return eval(raw[-1],{"__builtins__":{}},env)


def manual(d,spec,kind,t):
    h=spec["horizon"]
    w=spec["window"]
    cut=spec["tree"]["fit"]["cut"]
    x=(rank(d["implied_volatility_call_20"]-d["implied_volatility_put_20"])-.5).fillna(0)
    change=d["anl4_afv4_cfps_mean"].diff()/d["close"]
    use=(change.abs()>=.00005)&(change.abs()<.1)
    large=change.abs()>cut
    z=np.sign(change.where(use,0.))
    if kind=="shape":
        a,b=spec["tree"]["fit"]["leaves"]
        z=z*np.where(large,b,a)
    if kind=="large":
        z=z*large
    z=z.rolling(spec["memory"],min_periods=1).sum()
    stats=[]
    for s in range(t-h-1-w,t-h-1):
        r=(1+d["returns"].iloc[s+2:s+h+2]).prod(axis=0,skipna=False)
        f=r-r.groupby(d["industry"].iloc[s+h+1]).transform("mean")
        y=(f.rank()-1)/(f.notna().sum()-1)-.5
        keep=y.notna()
        price=x.iloc[s,keep.to_numpy()]
        news=z.iloc[s,keep.to_numpy()]
        stats.append([(price**2).mean(),(price*y).mean(),(news**2).mean(),
                      (news*y).mean(),(news*price).mean()])
    xx,xy,zz,zy,xz=np.mean(stats,axis=0)
    first=xy/(xx+.03)
    second=(zy-first*xz)/(zz+.03) if kind!="price" else 0.
    return x.iloc[t]*first+z.iloc[t]*second


class IncrementTests(unittest.TestCase):
    def test_past_prediction_errors(self):
        spec=dict(tree=entry(),basis="skew",term=20,horizon=5,window=35,memory=10)
        d=sample()
        for kind in ("price","shape","pooled","large"):
            expr=residual_request(spec,kind)["regular"]
            result=evaluate(d,expr).iloc[132]
            np.testing.assert_allclose(result,manual(d,spec,kind,132),atol=2.e-12)
            changed={k:v.copy() for k,v in d.items()}
            changed["returns"].iloc[132:]=.99
            changed["anl4_afv4_cfps_mean"].iloc[133:]=100.
            np.testing.assert_allclose(result,evaluate(changed,expr).iloc[132],atol=2.e-12)

    def test_distinct_predeclared_controls(self):
        t=dict(ticket="examples")
        v=proposals(t,{},entry())
        self.assertEqual(len({detail_key(j["request"]) for j in v}),150)
        self.assertEqual(sum(j["ml"]["fitSingle"] for j in v),16)
        for a,b in zip(v[::2],v[1::2],strict=True):
            self.assertEqual(a["controlCode"],b["controlCode"])
            self.assertNotIn("largeval",a["controlCode"])
            self.assertEqual(without_news(a["ml"]),without_news(b["ml"]))
            self.assertNotIn("eventsize",without_news(a["ml"])["regular"])
            for e in (a,b):
                self.assertLessEqual(operator_count(e["request"]["regular"]),64)
        prior={detail_key(without_news(v[0]["ml"])):"past"}
        self.assertEqual(proposals(t,prior,entry(),limit=2)[0]["ml"]["priorExtra"],"past")
        prior[detail_key(v[0]["request"])]="known"
        self.assertEqual(proposals(t,prior,entry(),limit=2)[0]["ml"]["family"],v[2]["ml"]["family"])

    def test_both_measurements(self):
        t=PanelTrial.__new__(PanelTrial)
        t.queue=[];t.jobs=[]
        v=proposals(dict(ticket="direct"),{},entry(),limit=2)
        for j in v:
            t.schedule_control(dict(j,id="one",measureOnly=True))
        self.assertEqual(len(t.queue),2)
        self.assertIn(without_news(v[0]["ml"]),[q["request"] for q in t.queue])
        self.assertTrue(all(j["control"] for j in t.queue))

    def test_verify_original_estimates(self):
        src=entry()
        s=dict(cash=dict(training=dict(rule=dict(value=[-.02,.03])),
                         groups=dict(selection=dict(leaves=[dict(relative=-.02),dict(relative=.03)]))))
        run=dict(cycle=src["source"]["cycle"],folder="historical")
        with patch("ml_increment.load_rule",return_value=src),patch("ml_increment.read",return_value=dict(results=s)):
            out=learned_tree(Path("archive"),[run])
            self.assertEqual(len(out["fit"]["leaves"]),2)
            s["cash"]["training"]["rule"]["value"][0]=.004
            with self.assertRaises(ValueError):
                learned_tree(Path("archive"),[run])

    def test_event_note(self):
        d=pd.bdate_range("2014-01-02","2022-12-30")
        pair=pd.DataFrame(np.random.default_rng(23).normal(size=(len(d),2)),index=d)
        for j in proposals(dict(ticket="terms"),{},entry(),limit=2):
            ref=dict(paired=dict(original=0.),total=0.,amounts=[0.],beta=[0.],
                     sources=[dict(alpha="ref")],unexplained=0.)
            text=learned_note(ref,pair,j["ml"])
            self.assertIn("拟合价格预测",text)
            self.assertIn("2014 至 2016",text)
            self.assertEqual(ref["comparisonType"],"event_residual_"+j["ml"]["mode"])
            self.assertAlmostEqual(ref["stockStudySplit"]["validation"]["total"],
                                   (pair[0]-pair[1]).loc["2019":].sum())
