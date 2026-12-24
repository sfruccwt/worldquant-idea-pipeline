"""Artificial forecast revisions, missing future outcomes and out-of-period perturbations."""
import json
import unittest

import numpy as np
import pandas as pd

from ml_revisions import (study_events, event_panel, event_rows, search_stump, event_periods,
                          event_sources, event_prediction)


class Market:
    def __init__(self):
        dates=pd.bdate_range("2014-01-01","2022-12-31")
        shape=(len(dates),225)
        rng=np.random.default_rng(431)
        def f(x):
            return pd.DataFrame(x,index=dates)
        def normal():
            return rng.normal(0,.01,shape)
        price=30*np.exp(normal())
        sign=rng.choice([-1,0,1],p=[.04,.92,.04],size=shape)
        overnight=normal()
        ret=normal()
        activity=rng.random(shape)
        ret[2:]+=sign[:-2]*np.where(activity[:-2]>.5,.018,-.018)
        self.fields=dict(returns=f(ret),volume=f(100+activity*100),
                         close=f(price),open=f(price*(1+overnight)/(1+ret)),vwap=f(price/(1+normal())),
                         industry=f(rng.integers(1,6,shape)),sector=f(rng.integers(1,3,shape)),
                         TOP3000=f(np.ones(shape)))
        self.fields[event_sources()["eps"]]=f(np.cumsum(sign*.05,axis=0))
        self.fields["TOP3000"].iloc[150]=0.
        self.fields["returns"].iloc[770:790,:7]=np.nan

    def members(self):
        return self.fields["TOP3000"]

    def get_data_frame(self,key):
        return self.fields[key]


class EventTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.market=Market()
        cls.panel=event_panel(cls.market)
        cls.rows=event_rows(cls.panel,event_sources()["eps"])

    def test_double_delay_and_label_end(self):
        x=self.panel
        rows=self.rows
        i,j=rows["i"],rows["j"]
        s=i[rows["ok"]][101]
        mask=x["observed"][s]
        stock=j[(i==s)&rows["ok"]][0]
        outcome=np.prod(1+x["r"][s+2:s+7],axis=0)-1.
        code=x["codes"][s]
        mean=outcome[mask&(code==code[stock])].mean()
        self.assertAlmostEqual(x["excess"][s,stock],outcome[stock]-mean,places=6)
        self.assertFalse(rows["ok"][i>=len(x["r"])-6].any())
        train,hold,valid=event_periods(x["dates"],rows)
        self.assertLess(x["dates"][i[train]+6].max(),x["dates"][i[hold]].min())
        self.assertLess(x["dates"][i[hold]+6].max(),x["dates"][i[valid]].min())

    def test_individual_rolling_predictions(self):
        rows=self.rows
        d=self.panel["dates"]
        side=rows["x"]["volume"]>0.
        mid,tree=event_prediction(d,rows,side)
        t=1700
        used=rows["ok"]&(rows["i"]<=t-7)&(rows["i"]>t-7-504)
        mu=rows["y"][used].mean(dtype=float)
        self.assertAlmostEqual(mid[t],mu)
        for k in (0,1):
            take=used&(side==k)
            y=(rows["y"][take].sum(dtype=float)+500*mu)/(take.sum()+500)
            self.assertAlmostEqual(tree[k,t],y)
        copy=rows["y"].copy()
        copy[rows["i"]>=t-6]=1.e3
        _,changed=event_prediction(d,dict(rows,y=copy),side)
        np.testing.assert_allclose(changed[:,t],tree[:,t],atol=1.e-10)

    def test_no_selection_after_2016(self):
        rows=self.rows
        train,_,_=event_periods(self.panel["dates"],rows)
        fit=search_stump(rows,train)
        self.assertEqual(fit["rule"]["feature"],"volume")
        changed=dict(rows,y=np.where(train,rows["y"],100.))
        self.assertEqual(search_stump(changed,train),fit)

    def test_complete_monthly_disclosure(self):
        s=study_events(self.market)
        json.dumps(s,allow_nan=False)
        self.assertEqual(s["droppedDates"],1)
        self.assertIn("cash",s["missing"])
        o=s["results"]["eps"]
        self.assertEqual(len(s["byMonth"]["index"]),48)
        self.assertGreater(o["effects"]["pooled"]["mean"],0)
        self.assertTrue(o["qualified"])
        for a,p in o["positions"].items():
            idx=s["byMonth"]["columns"].index("eps_"+a)
            self.assertAlmostEqual(sum(x[idx] for x in s["byMonth"]["data"]),p["lateBp"],places=5)
            self.assertAlmostEqual(p["longBp"]+p["shortBp"],p["lateBp"])
