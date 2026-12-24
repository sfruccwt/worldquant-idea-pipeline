"""Independently recompute the coefficient grid from synthetic individual stock rows."""
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from brain_formula_preflight import operator_count
from discovery_search import detail_key
from ml_attribution import learned_note
from ml_boost import boost_study
from ml_boost_expression import boost_request
from ml_cohort import (coefficients, group_grid, proposals, estimate, training_sample,
                       unpack, transform, PENALTY)
from ml_trial import second_reference
from test_boost import ExampleStocks


def histories():
    source=dict(cycle=3,version="study",executor="worker")
    record=dict(source,kind="study",task="ML37 stock learning",closed="2017",folder="calibration",
                slots=0,interrupted=False,claimed="2017-01-01T08:00:00",drain="2017-01-01T08:30:00")
    return source,record


class CohortTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report=boost_study(ExampleStocks())
        cls.table=cls.report["training"]
        source,record=histories()
        cls.identity=dict(source=source,frozen={})
        cls.plan=proposals(dict(ticket="first"),{},cls.identity,cls.table,limit=22)

    def test_source_and_transfer(self):
        source,record=histories()
        fake={"binding.json":source,
              "research-gate.json":[dict(binding=source,at="2017-01-01T08:01:00",action="study")],
              "checkpoint.json":dict(verified=True,binding=source),
              "browser-cleanup.json":dict(closed=True,remaining=0),
              "execution.json":dict(status="complete",binding=source,accountMatched=True,
                                    region="USA",universe="TOP3000",delay=1,through="2022-12-31"),
              "aggregate-verification.json":dict(status="verified",binding=source),
              "summary.json":dict(self.report,fieldReads={k:{} for k in ExampleStocks().frames}),
              "by-month.json":self.report["byMonth"]}
        with patch("ml_cohort.read",side_effect=lambda f:fake[f.name]):
            identity,table=training_sample(Path("test"),[record])
            self.assertEqual(table,self.table)
            self.assertTrue(self.report["promote"] and self.report["promoteSeparate"])
            self.assertEqual(set(identity["frozen"]),{"separate","joint"})
            rows=proposals(dict(ticket="forward"),{},identity,table,limit=4)
            for name,arm in zip(("joint","separate"),rows[1::2],strict=True):
                self.assertEqual(arm["request"],boost_request(self.report["terms"][name]))
                self.assertEqual(arm["ml"]["bridge"],name)
                self.assertIsNone(arm["ml"]["fit"]["grid"])
            fake["browser-cleanup.json"]["remaining"]=1
            with self.assertRaises(ValueError):
                training_sample(Path("test"),[record])

    def test_group_grid_from_rows(self):
        rng=np.random.default_rng(3397)
        panels=[rng.normal(size=(47+i,4)) for i in range(6)]
        response=[a@np.array([.6,-.7,.4,(-1)**i]) for i,a in enumerate(panels)]
        g=np.asarray([a.T@a/len(a) for a in panels])
        c=np.asarray([a.T@y/len(a) for a,y in zip(panels,response)])
        choices=group_grid()
        self.assertEqual(choices.shape,(63,6))
        np.testing.assert_allclose(choices.sum(axis=1),1.)
        self.assertAlmostEqual(choices.min(),1./12)
        robust,plain=coefficients(g,c)
        penalty=PENALTY*np.diag(g.mean(axis=0))
        scores=[]
        for j,weights in enumerate(choices):
            scales=[np.sqrt(w/len(x)) for w,x in zip(weights,panels)]
            A=np.vstack([x*w for x,w in zip(panels,scales)]+[np.diag(np.sqrt(penalty))])
            b=np.concatenate([y*w for y,w in zip(response,scales)]+[np.zeros(4)])
            beta=np.linalg.lstsq(A,b,rcond=None)[0]
            d=np.asarray([(y*y-(y-x@beta)**2).mean() for x,y in zip(panels,response)])
            scores.append(.5*(d.min()+d.mean())-penalty@(beta**2))
            for method in (robust,plain):
                if method["grid"]==j:
                    np.testing.assert_allclose(method["beta"],beta,atol=1.e-12)
                    np.testing.assert_allclose(method["gains"],d,atol=1.e-12)
        self.assertEqual(plain["grid"],0)
        self.assertEqual(robust["grid"],np.argmax(scores))
        self.assertGreater(robust["criterion"],plain["criterion"])
        self.assertIsNone(coefficients(np.zeros_like(g),c))

    def test_common_projection(self):
        keys,g,c=unpack(self.table)
        v=np.array([k in ("close","cash","skew") for k in keys],float)
        h=g.mean(axis=0)
        omega=h@v
        np.testing.assert_allclose(omega@transform(keys,g,True),0.,atol=1.e-12)
        fit=estimate((keys,g,c),["skew","move","skew_liquid","move_volume"],True)
        for part in fit.values():
            vector=np.array([part["terms"].get(k,0.) for k in keys])
            self.assertAlmostEqual(vector@omega,0.,places=12)
            actual=2*c@vector-vector@g@vector
            np.testing.assert_allclose(actual,part["gains"],atol=1.e-12)
        with self.assertRaises(ValueError):
            unpack(dict(self.table,cells=[(2016,"small")]*6))

    def test_opening(self):
        rows=self.plan
        self.assertEqual(sum(x["ml"]["pairedStart"] for x in rows),16)
        self.assertEqual({r["ml"]["adjusted"] for r in rows[:8]},{True,False})
        self.assertEqual(rows,proposals(dict(ticket="first"),{},self.identity,self.table,limit=22))
        self.assertNotEqual(rows,proposals(dict(ticket="again"),{},self.identity,self.table,limit=22))
        seen=set()
        control=set()
        for k,row in enumerate(rows):
            req=row["request"]
            self.assertLessEqual(operator_count(req["regular"]),64)
            self.assertEqual(req["settings"]["delay"],1)
            self.assertEqual(req["settings"]["testPeriod"],"P1Y")
            self.assertEqual(req["settings"]["decay"],9)
            code=detail_key(req)
            self.assertNotIn(code,seen)
            seen.add(code)
            model=row["ml"]
            self.assertEqual(model["window"],sum(self.table["days"][::2]))
            self.assertEqual(model["mode"],("stress","equal")[k%2])
            self.assertEqual(model["family"],rows[k-k%2]["ml"]["family"])
            self.assertEqual(row["controlCode"],rows[k-k%2]["controlCode"])
            ref=second_reference(model)
            ctrl=dict(req,regular=row["controlCode"])
            self.assertNotEqual(detail_key(ref),detail_key(ctrl))
            control.update((detail_key(ref),detail_key(ctrl)))
        self.assertTrue(seen.isdisjoint(control))
        prev={k:"original" for k in seen|control}
        more=proposals(dict(ticket="again"),prev,self.identity,self.table,limit=26)
        self.assertGreaterEqual(len(more),16)
        self.assertFalse(set(prev)&{detail_key(r["request"]) for r in more})

    def test_note(self):
        idx=pd.bdate_range("2014-01-02","2022-12-30")
        pnl=pd.DataFrame(np.random.default_rng(167).normal(size=(len(idx),2)),index=idx)
        for row in self.plan[:2]:
            report=dict(paired=dict(original=0.),total=0.,amounts=[0.],beta=[0.],
                        sources=[dict(alpha="base")],unexplained=0.)
            note=learned_note(report,pnl,row["ml"])
            self.assertIn("2014 至 2016",note)
            self.assertIn("行业内",note)
            self.assertIn(row["ml"]["controlName"],note)
            self.assertAlmostEqual(report["stockStudySplit"]["validation"]["total"],
                                   (pnl[0]-pnl[1]).loc["2019":].sum())
