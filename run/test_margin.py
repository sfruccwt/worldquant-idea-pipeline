"""Synthetic checks of stock-level risk and change, validation dates and the expression export."""
import copy
import itertools
import json
import unittest

from ml_margin_verify import check_margin, label_rotation
from ml_peers import demean_groups
from ml_boost import held_column
from test_boost import ExampleStocks
from ml_margin import families, unpack_margin, margin_choices, margin_sequence
from ml_margin_panel import margin_panel, margin_moments, margin_study, margin_score
from ml_margin_expression import margin_request
from brain_formula_preflight import operator_count
import numpy as np
import pandas as pd


def extra_fields():
    reader=ExampleStocks()
    d=reader.frames
    rng=np.random.default_rng(78345)
    shape=d["close"].shape
    for key in ("operating_income","assets","news_short_interest","news_eod_vwap","news_ton_last",
                "news_post_vwap","news_eod_close","anl4_afv4_eps_mean"):
        d[key]=pd.DataFrame(rng.lognormal(0,.15,shape),index=d["close"].index)
    for k,factor in (("cashflow_op",.004),("news_short_interest",-.007),("operating_income",.002)):
        x=d[k].rank(pct=True,axis=1)-.5
        effect=x.rolling(9,min_periods=1).mean().to_numpy()
        d["returns"].iloc[2:]+=factor*effect[:-2]
    return reader


class MarginTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.feed=extra_fields()
        cls.p=margin_panel(cls.feed)
        cls.s=margin_study(cls.feed)
        cls.m=cls.s.pop("byMonth")
        cls.stats=cls.s["training"]

    def test_response_lag_and_shift(self):
        p=self.p
        dates=p["dates"]
        ix=np.flatnonzero((dates[2:]<"2017")&(np.arange(len(dates)-2)>=75))
        ix=ix[np.asarray((dates[ix+2]-dates[ix]).days<=6)]
        ix=ix[p["inside"][ix].sum(axis=1)>=30]
        a=ix[0]-1
        b=ix[-1]+1
        j=self.stats["keys"].index("short_risk")
        z=held_column(p["X"],"short_risk",a,b,days=12)
        sel=p["inside"][a:b]
        w=demean_groups(z,p["codes"][a:b],sel)
        now=w[ix-a].astype(float)
        before=w[ix-a-1].astype(float)
        y=np.clip(np.nan_to_num(p["r"][ix+2]),-.1,.1)/.02
        size=p["inside"][ix].sum(axis=1)
        payoff=(now*y).sum(axis=1)/size
        keys,blocks=unpack_margin(self.stats)
        base=blocks[0]
        self.assertAlmostEqual(base["xy"][j],payoff.mean(),places=10)
        self.assertAlmostEqual(base["risk"][j,j],np.var(payoff,ddof=1),places=10)
        self.assertAlmostEqual(base["gram"][j,j],np.mean((now**2).sum(axis=1)/size),places=9)
        self.assertAlmostEqual(base["shift"][j,j],np.mean(((now-before)**2).sum(axis=1)/size),places=9)
        self.assertEqual(len(ix),self.stats["blocks"][0]["days"])

    def test_same_stocks_three_responses(self):
        p=self.p
        dates=p["dates"]
        loc=np.flatnonzero((dates[2:]<"2017")&(np.arange(len(dates)-2)>=75))
        loc=loc[np.asarray((dates[loc+2]-dates[loc]).days<=6)]
        loc=loc[p["small"][loc].sum(axis=1)>=30]
        w=held_column(p["X"],"cash",loc[0],loc[-1]+1,days=12)[loc-loc[0]]
        mask=p["small"][loc]
        w=demean_groups(w,p["codes"][loc],mask).astype(float)
        future=p["r"][loc+2]
        pct=pd.DataFrame(np.where(mask,future,np.nan)).rank(pct=True,axis=1)
        ranked=(pct-.5).fillna(0).to_numpy()
        outcomes=dict(rank=ranked,gross=np.nan_to_num(future)/.02,
                      clipped=np.clip(np.nan_to_num(future),-.1,.1)/.02)
        c=self.stats["keys"].index("cash")
        for k,a in outcomes.items():
            answer=np.mean((a*w).sum(axis=1)/mask.sum(axis=1))
            self.assertAlmostEqual(answer,self.stats["blocks"][1]["targets"][k][c],places=8)
        data=copy.deepcopy(self.stats)
        data["blocks"][2]["targets"]["gross"][0]+=.001
        with self.assertRaises(AssertionError):
            check_margin(dict(self.s,training=data),self.m)

    def test_validation_never_enters_estimation(self):
        p=self.p
        changed=p["r"].copy()
        changed[p["dates"]>="2019-01-01"]=-.24
        test=margin_moments(dict(p,r=changed))
        self.assertEqual(self.stats,test)
        self.assertNotIn("gram",test["blocks"][-1])
        with self.assertRaisesRegex(ValueError,"historical"):
            data=extra_fields()
            data.frames["returns"].index+=pd.DateOffset(years=1)
            margin_panel(data)

    def test_unavailable_optional_and_actual_reader_failure(self):
        source=extra_fields()
        for k in ("news_short_interest","anl4_afv4_eps_mean","forward_price_90","news_ton_last"):
            del source.frames[k]
        p=margin_panel(source)
        self.assertEqual(p["coverage"]["news_short_interest"],"unavailable")
        self.assertFalse(set(("short","revision","eps","spot","slope","reaction"))&set(p["X"]))
        get=source.get_data_frame
        def blocked(k):
            if k=="news_short_interest":
                raise ValueError("Connection failure")
            return get(k)
        source.get_data_frame=blocked
        with self.assertRaisesRegex(ValueError,"Connection failure"):
            margin_panel(source)

    def test_separate_solution_and_portfolio(self):
        decoded=json.loads(json.dumps([self.s,self.m],allow_nan=False))
        proof=check_margin(*decoded)
        self.assertEqual(proof["predictions"],len(margin_choices(self.stats)))
        self.assertEqual(len(proof["deltas"]),18)
        self.assertEqual(set(proof["promote"]),set(self.s["promote"]))
        self.assertEqual(len(proof["selection"]),3)
        self.assertEqual(len(list(margin_sequence(self.stats,margin_choices(self.stats)))),proof["predictions"])
        for i,choice in enumerate(proof["selection"]):
            support=choice["support"]
            self.assertEqual(len({v.split("_")[0] for v in support}),4)
            for b in choice["blocks"]["guarded"][:2]:
                self.assertGreater(b["improvement"],0)
            self.assertLessEqual(abs(proof["trainingSimilarity"][i][i]-1),1.e-12)

    def test_label_transformation_on_matching_support(self):
        snapshot=copy.deepcopy(self.s["training"])
        raw=label_rotation(snapshot,self.s["selected"])
        for b in snapshot["blocks"][:2]:
            b["targets"]["gross"]=[-3*z for z in b["targets"]["clipped"]]
            b["targets"]["rank"]=[2*z for z in b["targets"]["clipped"]]
        alternate=label_rotation(snapshot,self.s["selected"])
        for first,alt in zip(raw,alternate):
            self.assertEqual(first["clipped"],alt["clipped"])
            self.assertEqual(alt["gross"]["signsChanged"],4)
            self.assertEqual(alt["rank"]["signsChanged"],0)
            self.assertAlmostEqual(alt["gross"]["scoreSimilarity"],-1)
            self.assertAlmostEqual(alt["rank"]["scoreSimilarity"],1)
            np.testing.assert_allclose(alt["rank"]["annualRatio"],alt["clipped"]["annualRatio"],atol=1.e-10)
            np.testing.assert_allclose(alt["rank"]["crossBps"],-np.array(alt["gross"]["crossBps"]),atol=1.e-10)
        snapshot["blocks"][3]["xy"]=[0.]*len(snapshot["keys"])
        moved=label_rotation(snapshot,self.s["selected"])
        for previous,current in zip(alternate,moved):
            for k in previous:
                self.assertEqual(previous[k]["refit"],current[k]["refit"])
                self.assertEqual(current[k]["crossBps"][1],0.)

    def test_mutations_do_not_pass(self):
        v=copy.deepcopy(self.stats)
        v["blocks"][0]["risk"][0]=-1.
        with self.assertRaisesRegex(ValueError,"second moment"):
            margin_choices(v)
        with self.assertRaises(ValueError):
            margin_choices(dict(self.stats,decay=9))
        m=copy.deepcopy(self.m)
        m["data"][0][1]+=.1
        with self.assertRaises(AssertionError):
            check_margin(self.s,m)
        s=copy.deepcopy(self.s)
        k=s["selected"][0]["support"][0]
        s["selected"][0]["terms"]["guarded"][k]+=.1
        with self.assertRaises(AssertionError):
            check_margin(s,self.m)

    def test_four_sources_export(self):
        for names in itertools.product(*families()):
            terms={k:(-2)**i for i,k in enumerate(names)}
            req=margin_request(terms)
            self.assertEqual(req["settings"]["decay"],12)
            self.assertEqual(req["settings"]["delay"],1)
            self.assertLessEqual(operator_count(req["regular"]),64)
        with self.assertRaises(ValueError):
            margin_request({"move":1.,"cash":1.})
        with self.assertRaises(ValueError):
            margin_request({"move":1.,"cash":1.,"skew":0.})

    def test_interactions_and_omissions(self):
        from test_slopes import rank
        d={k:v.iloc[-125:].copy() for k,v in self.feed.frames.items()}
        d["news_ton_last"].iloc[::5,0:13]=np.nan
        d["anl4_afv4_eps_mean"].iloc[::3,3]=np.nan
        ts={"reaction_volume":.23,"operations":-.21,"slope_risk":.06,"revision":-.96}
        code=margin_request(ts)["regular"]
        env=dict(d,rank=rank,ts_delay=lambda a,k:a.shift(k),
                 ts_mean=lambda a,k:a.rolling(k).mean(),ts_delta=lambda a,k:a.diff(k),
                 true=True,add=lambda a,b,filter:a.fillna(0)+b)
        steps=code.split(";\n")
        for step in steps[:-1]:
            name,rhs=step.split(" = ")
            env[name]=eval(rhs,{"__builtins__":{}},env)
        obs=eval(steps[-1],{"__builtins__":{}},env)
        def R(a):
            return (rank(a)-.5).fillna(0.)
        reaction=R(d["news_ton_last"]/d["news_eod_vwap"])
        operations=R(d["operating_income"]/d["assets"])
        slope=R((d["forward_price_90"]-d["forward_price_20"])/d["close"])
        revision=R(d["anl4_afv4_eps_mean"].diff(63)/d["close"])
        volume=R(d["volume"]/d["volume"].rolling(20).mean().shift(1))
        risk=R((d["returns"]**2).rolling(20).mean())
        target=.69*reaction*volume-.21*operations+.18*slope*risk-.96*revision
        np.testing.assert_allclose(obs,target/.96,atol=2.e-9)
        self.assertTrue(np.isfinite(margin_score(self.p,ts)).all())
