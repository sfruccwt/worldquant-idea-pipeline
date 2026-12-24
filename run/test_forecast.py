"""Validate rule selection, opening, trading scores and independent comparison receipts."""
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
import pandas as pd

from brain_formula_preflight import operator_count
from discovery_search import detail_key
from discovery_session import Session
from ml_attribution import learned_note
from ml_forecast import load_rule, selected_rule, proposals, without_events, scored, companions
from ml_panel import SETTINGS
from ml_trial import PanelTrial
from test_prior import write,series


def example():
    rule=dict(feature="amount",cut=.001,n=[600,400],value=[-.02,.03],gain=.0006)
    group=dict(selection=dict(n=1000,through="2016-12-29"),
               confirmation=dict(first="2017-01-04",through="2018-12-26",frozenGain=.00001),
               validation=dict(first="2019-01-04",through="2022-12-23",rollingGain=.00002))
    return dict(peer="industry", results=dict(cash=dict(groups=group,qualified=True,
        training=dict(choices=[rule],rule=rule),positions={x:dict(earlyRatio=.2,lateRatio=.3)
        for x in ("split","split_liquid")},effects={x:dict(mean=.1)
        for x in ("pooled","pooled_liquid","direction","direction_liquid")})))


def origin():
    return dict(fit=selected_rule(example()),source=dict(cycle=7,executor="test",version="test"))


class FundingChanges(unittest.TestCase):
    def test_rule_uses_training_leaf_scale(self):
        s=example()
        rule=selected_rule(s)
        self.assertAlmostEqual(rule["scale"],1/math.sqrt(.6*.02**2+.4*.03**2))
        s["results"]["cash"]["effects"]["pooled_liquid"]["mean"]=1000.
        self.assertEqual(selected_rule(s),rule)
        s["results"]["cash"]["effects"]["pooled_liquid"]["mean"]=-1
        with self.assertRaises(ValueError):
            selected_rule(s)

    def test_opening_is_bound_to_previous_study(self):
        with TemporaryDirectory() as root:
            path=Path(root)/"evidence"
            path.mkdir()
            b=origin()["source"]
            h=[dict(b,kind="study",slots=0,interrupted=False,closed="then",task="ML33 study",folder="evidence")]
            write(path/"binding.json",b)
            write(path/"checkpoint.json",dict(binding=b,verified=True,officialExampleConfirmed=True))
            write(path/"aggregate-verification.json",dict(binding=b,status="verified"))
            e=dict(binding=b,accountMatched=True,status="complete",region="USA",delay=1,
                   universe="TOP3000",through="2022-12-31")
            write(path/"execution.json",e)
            write(path/"summary.json",example())
            self.assertEqual(load_rule(Path(root),h),origin())
            write(path/"execution.json",dict(e,binding=dict(b,executor="another")))
            with self.assertRaises(ValueError):
                load_rule(Path(root),h)

    def test_budget_and_history(self):
        t=dict(ticket="threshold")
        a=proposals(t,{},origin())
        self.assertEqual(len(a),150)
        self.assertEqual(len({detail_key(z["request"]) for z in a}),150)
        self.assertEqual([q["ml"]["basis"] for q in a[:2]],["plain","plain"])
        self.assertEqual(sum(int(q["ml"]["pairedStart"]) for q in a),16)
        for one,two in zip(a[::2],a[1::2],strict=True):
            self.assertEqual((one["ml"]["mode"],two["ml"]["mode"]),("split","centered"))
            self.assertEqual(one["controlCode"],two["controlCode"])
            self.assertNotIn("branchval",one["controlCode"])
            self.assertEqual(without_events(one["ml"]),without_events(two["ml"]))
            for arm in (one,two):
                self.assertLessEqual(operator_count(arm["request"]["regular"]),64)
                self.assertIn("pastbranch",arm["request"]["regular"])
                self.assertNotEqual(arm["request"]["regular"],arm["controlCode"])
        previous={detail_key(x["request"]):"seen" for x in a[:7]}
        previous[detail_key(without_events(a[10]["ml"]))]="XX"
        new=proposals(t,previous,origin())
        self.assertFalse(set(previous)&{detail_key(q["request"]) for q in new})
        self.assertIn("XX",{j["ml"]["priorExtra"] for j in new})

    def test_independent_references(self):
        t=PanelTrial.__new__(PanelTrial)
        t.queue,t.jobs,t.parents,t.baselines=[],[],{},{}
        a,b=proposals(dict(ticket="same"),{},origin(),2)
        a["id"],b["id"]="01","02"
        for j in (a,b):
            t.schedule_control(j)
        self.assertEqual(len(t.queue),2)
        self.assertTrue(all(q["control"] for q in t.queue))
        codes={q["request"]["regular"] for q in t.queue}
        self.assertEqual(codes,{a["controlCode"],without_events(a["ml"])["regular"]})
        t.queue=[]
        t.schedule_control(dict(a,measureOnly=True))
        self.assertEqual([q["request"]["regular"] for q in t.queue],[a["controlCode"]])

    def test_two_admission_comparisons(self):
        job=proposals(dict(ticket="accept"),{},origin(),4)[-1]
        with TemporaryDirectory() as root:
            folder=Path(root)
            pnl=folder/"daily-pnl"
            pnl.mkdir()
            d=pd.bdate_range("2014","2022-12-30")
            ref=pd.Series(np.sin(np.arange(len(d))),index=d)
            trial=PanelTrial.__new__(PanelTrial)
            trial.allowed=lambda act: act=="admit"
            trial.get_daily=lambda i:(pnl/(i+".json")).is_file()
            trial.folder,trial.jobs,trial.initial_id=folder,[],None
            extra=without_events(job["ml"])
            trial.baselines={detail_key(extra):"prior"}
            def record(k,code):
                return dict(id=k,regular=dict(code=code),author="owner",
                            settings=dict(job["request"]["settings"],startDate="2014-01-01",endDate="2023-12-31"))
            trial.parents=dict(pooled=record("pooled",job["controlCode"]),prior=record("prior",extra["regular"]))
            write(pnl/"prior.json",series("prior",ref))
            write(pnl/"pooled.json",series("pooled",2*ref))
            with patch.object(Session,"review") as admitted:
                for v in (ref,2*ref,ref+.2):
                    j=dict(job,stage="ready",alpha="actual",priorControl="pooled",detail=dict(author="owner"))
                    write(pnl/"actual.json",series("actual",v))
                    trial.review(j)
                    if v.equals(ref) or v.equals(2*ref):
                        admitted.assert_not_called()
                        self.assertEqual(j["stage"],"unverified_learning")
                    else:
                        admitted.assert_called_once_with(j)
                        self.assertEqual(j["sources"],["pooled"])
                        self.assertEqual(j["omission"]["alpha"],"prior")
                        self.assertIn("现金流",j["omission"]["description"])

    def test_early_period_is_fitting(self):
        dates=pd.bdate_range("2014","2022-12-31")
        ref=pd.Series(np.cos(np.arange(len(dates))),index=dates)
        pair=pd.DataFrame({"model":1.3*ref+.01,"control":ref})
        for job in proposals(dict(ticket="time"),{},origin(),4):
            n=dict(sources=[dict(alpha="control")],paired=dict(original=ref.sum()),
                   total=pair["model"].sum(),amounts=[0.],beta=[1.],unexplained=0.)
            desc=learned_note(n,pair,job["ml"])
            self.assertIn("0.1%",desc)
            self.assertIn("2014 至 2016",desc)
            self.assertIn("两组并为",desc)
            self.assertEqual(n["comparisonType"],"cash_events_"+job["ml"]["mode"])
            self.assertEqual(set(n["stockStudySplit"]),{"training","confirmation","validation"})
            self.assertAlmostEqual(n["stockStudySplit"]["validation"]["total"],(pair.model-ref).loc["2019":].sum())
