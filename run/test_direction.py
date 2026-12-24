"""Compare every coefficient with a direct least-squares fit on synthetic stock rows."""
import unittest
import numpy as np
import pandas as pd

from brain_formula_preflight import operator_count
from discovery_search import detail_key
from ml_attribution import learned_note
from ml_direction import direction_code, proposals, sources, without_flow
from test_profile import history
from test_slopes import rank


def tape():
    d=history()
    rng=np.random.default_rng(129)
    for k in ("implied_volatility_call_60","implied_volatility_put_60"):
        d[k]=pd.DataFrame(rng.lognormal(0,.5,d["close"].shape))
    z=pd.DataFrame(rng.uniform(-1.,1.,d["close"].shape))
    z.iloc[::2,:6]=np.nan
    z.iloc[:,11]=np.nan
    d["customer_trade_imbalance"]=z
    d["implied_volatility_call_60"].iloc[::2,:8]=np.nan
    d["vwap"].iloc[::5,3:10]=np.nan
    return d


def evaluate(code,d):
    def weighted(val,q,g):
        if isinstance(q,int):
            return val.mean(axis=1).to_frame().to_numpy()*np.ones(val.shape)
        return (val*q).sum(axis=1).div(q.where(val.notna()).sum(axis=1)).to_numpy()[:,None]*np.ones(val.shape)
    def within(x,g):
        def one(i):
            local=x.iloc[i].groupby(g.iloc[i])
            return (local.rank()-1)/(local.transform("count")-1)
        return pd.DataFrame([one(i) for i in range(len(x))])
    def add(x,y,filter):
        return x.fillna(0)+(y.fillna(0) if hasattr(y,"fillna") else y)
    env=dict(d,ts_mean=lambda x,w:pd.DataFrame(x).rolling(w,min_periods=1).mean(),
             rank=rank,ts_delay=lambda x,w:x.shift(w),group_rank=within,add=add,true=True,market=0,
             group_mean=weighted)
    body=code.split(";\n")
    for item in body[:-1]:
        k,v=item.split(" = ")
        env[k]=eval(v,{"__builtins__":{}},env)
    return eval(body[-1],{"__builtins__":{}},env)


def direct(d,t,h,w,mode,omit=False,clock="week"):
    shares=d["volume"].rolling(20).mean().shift(1)
    price=rank((d["vwap"]/d["close"]).rolling(3,min_periods=1).mean()).fillna(.5)-.5
    q=rank(d["implied_volatility_call_60"]-d["implied_volatility_put_60"])-.5
    x=price+.75*q.fillna(0)
    days=dict(week=5,fortnight=10,month=21,change=5)[clock]
    value=d["customer_trade_imbalance"].rolling(days,min_periods=1).mean()
    if clock=="change":
        value=value.diff(10)
    z=rank(value).fillna(.5)-.5
    if omit:
        z=z*0.
    if mode=="fixed":
        return x.iloc[t]+z.iloc[t]
    liquidity=rank(shares*d["close"]).fillna(0)+.1
    aug=[]
    obs=[]
    for s in range(t-h-1-w,t-h-1):
        r=d["vwap"].iloc[s+h+1]/d["vwap"].iloc[s+1]
        g=r.groupby(d["industry"].iloc[s+h+1])
        y=(g.rank()-1)/(g.transform("count")-1)-.5
        rows=np.isfinite(y)
        weight=liquidity.iloc[s] if mode=="liquid" else pd.Series(1.,index=y.index)
        scaled=np.sqrt(weight[rows].to_numpy()/(w*weight[rows].sum()))
        aug.append(np.column_stack((x.iloc[s][rows],z.iloc[s][rows]))*scaled[:,None])
        obs.append(y[rows].to_numpy()*scaled)
    aug.append(np.sqrt(.03)*np.eye(2))
    obs.append(np.sqrt(.03)*np.array([.01,0.]))
    b=np.linalg.lstsq(np.vstack(aug),np.concatenate(obs),rcond=None)[0]
    return x.iloc[t]*b[0]+z.iloc[t]*b[1]


class DirectionalTradeTests(unittest.TestCase):
    def test_weighted_fit_and_fixed_pair(self):
        d=tape()
        outputs={}
        for mode in ("liquid","all","fixed"):
            code=direction_code("customer","week",60,mode,h=5,w=42)
            outputs[mode]=evaluate(code,d).iloc[102]
            np.testing.assert_allclose(outputs[mode],direct(d,102,5,42,mode),atol=2.e-12)
        self.assertGreater((outputs["liquid"]-outputs["all"]).std(),1.e-6)

    def test_excludes_labels_ending_today_or_later(self):
        d=tape()
        code=direction_code("customer","week",60,"liquid",h=5,w=42)
        before=evaluate(code,d)
        # Future rows cannot change any score already computed.
        for name in d:
            if isinstance(d[name],pd.DataFrame):
                d[name].iloc[100:]=2
        after=evaluate(code,d)
        np.testing.assert_allclose(before.iloc[:100],after.iloc[:100],atol=1.e-13)
        # Current VWAP can affect the pressure input. It cannot change either fitted slope.
        d=tape()
        left=evaluate(code.rsplit(";\n",1)[0]+";\nleftcoef / normalizer",d)
        right=evaluate(code.rsplit(";\n",1)[0]+";\nrightcoef / normalizer",d)
        d["vwap"].iloc[99:]=1.
        for prev,k in ((left,"leftcoef"),(right,"rightcoef")):
            now=evaluate(code.rsplit(";\n",1)[0]+";\n"+k+" / normalizer",d)
            np.testing.assert_allclose(prev.iloc[99],now.iloc[99],atol=1.e-13)
        self.assertGreater((before.iloc[99]-evaluate(code,d).iloc[99]).abs().max(),1.e-6)

    def test_flow_measurements_and_unavailable_trades(self):
        d=tape()
        for period in ("fortnight","change","month"):
            code=direction_code("customer",period,60,"all",5,42)
            np.testing.assert_allclose(evaluate(code,d).iloc[102],direct(d,102,5,42,"all",clock=period),atol=2.e-12)
        d["customer_trade_imbalance"].iloc[:]=np.nan
        for mode in ("all","liquid"):
            full=direction_code("customer","week",60,mode,5,42)
            one=direction_code("customer","week",60,mode,5,42,omit=True)
            np.testing.assert_allclose(evaluate(full,d).iloc[102],evaluate(one,d).iloc[102],atol=1.e-12)

    def test_single_column_fit(self):
        d=tape()
        for mode in ("liquid","all"):
            code=direction_code("customer","week",60,mode,5,42,omit=True)
            self.assertNotIn("imbalance",code)
            self.assertNotIn("secondcol",code)
            self.assertNotIn("momentzz",code)
            result=evaluate(code,d)
            np.testing.assert_allclose(result.iloc[102],direct(d,102,5,42,mode,True),atol=2.e-12)
        with self.assertRaises(ValueError):
            direction_code("customer","week",60,"fixed",omit=True)

    def test_measurement_and_product_controls(self):
        from ml_trial import PanelTrial
        t=PanelTrial.__new__(PanelTrial)
        t.jobs=[];t.queue=[]
        jobs=proposals(dict(ticket="stock-flow"),{})
        self.assertEqual(sum(j["ml"]["fitSingle"] for j in jobs),4)
        for i in (0,1,5):
            t.schedule_control(dict(jobs[i],id=str(i),measureOnly=True))
        self.assertEqual(len(t.queue),4)
        t.schedule_control(dict(jobs[5],id="5"))
        controls={detail_key(without_flow(jobs[i]["ml"])) for i in (0,1,5)}
        self.assertEqual(len(t.queue),len(controls)+2)
        self.assertTrue(all(q["control"] for q in t.queue))
        self.assertIn(without_flow(jobs[5]["ml"]),[q["request"] for q in t.queue])
        key=detail_key(without_flow(jobs[0]["ml"]))
        reserved=proposals(dict(ticket="stock-flow"),{key:"prior"})
        self.assertEqual(reserved[0]["ml"]["priorExtra"],"prior")
        self.assertIsNone(reserved[1]["ml"]["priorExtra"])

    def test_channels(self):
        t=dict(ticket="flow-set")
        v=proposals(t,{})
        self.assertEqual(len({detail_key(j["request"]) for j in v}),150)
        self.assertEqual(len([j for j in v if j["ml"]["pairedStart"]]),16)
        self.assertEqual({j["ml"]["features"] for j in v[:16]},set(r[1] for r in sources().values()))
        for x,y in zip(v[::2],v[1::2],strict=True):
            self.assertEqual((x["ml"]["mode"],y["ml"]["mode"]),("liquid","all"))
            self.assertEqual(x["controlCode"],y["controlCode"])
            self.assertNotIn("outcomeval",x["controlCode"])
            self.assertNotIn("dayweight",y["request"]["regular"])
            self.assertNotEqual(x["request"]["regular"],y["request"]["regular"])
            for a in (x,y):
                self.assertLessEqual(operator_count(a["request"]["regular"]),64)
        blocked={detail_key(j["request"]):"prior" for j in v[:19]}
        new=proposals(t,blocked)
        self.assertEqual(len(new),150)
        self.assertFalse(set(blocked)&{detail_key(j["request"]) for j in new})

    def test_attribution(self):
        dates=pd.bdate_range("2014","2022-12-31")
        ref=pd.Series(np.cos(np.arange(len(dates))),index=dates)
        pair=pd.DataFrame({"model":1.3*ref+.01,"control":ref})
        for job in proposals(dict(ticket="direction"),{},2):
            note=dict(sources=[dict(alpha="control")],paired=dict(original=ref.sum()),
                      total=pair["model"].sum(),amounts=[0.],beta=[1.],unexplained=0.)
            line=learned_note(note,pair,job["ml"])
            self.assertIn("客户成交笔数",line)
            self.assertIn("60 日",line)
            self.assertIn("五日均值",line)
            self.assertIn("0.01",line)
            self.assertIn("2019 至 2022 年",line)
            self.assertIn("固定同一输入",line)
            self.assertEqual(note["comparisonType"],"option_flow_"+job["ml"]["mode"])
            self.assertAlmostEqual(note["stockStudySplit"]["validation"]["total"],(pair.model-ref).loc["2019":].sum())
