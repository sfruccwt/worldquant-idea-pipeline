"""Independently verify the original fit, expressions, two controls and historical deduplication."""
import copy
from pathlib import Path
import unittest
from unittest.mock import patch

from ml_attribution import learned_note
from ml_limits import proposals, training_sample, margin_request
from ml_trial import second_reference
from discovery_search import detail_key
from ml_margin_panel import margin_fields
from brain_formula_preflight import operator_count
from test_margin import extra_fields
import numpy as np
import pandas as pd
from ml_margin_panel import margin_study


def hypothetical():
    source=extra_fields()
    d=source.frames
    rr=d["returns"]
    high=(d["news_short_interest"].rank(axis=1,pct=True)-.5)
    sales=(d["cashflow_op"]/d["cap"]).rank(axis=1,pct=True)-.5
    shock=np.random.default_rng(954).normal(0,.06,len(rr))
    rr.iloc[2:]+=(high.rolling(12,min_periods=1).mean().to_numpy()[:-2]*shock[2:,None])
    rr.iloc[2:]+=.004*sales.rolling(12,min_periods=1).mean().to_numpy()[:-2]
    return margin_study(source)


class LimitsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        report=hypothetical()
        months=report.pop("byMonth")
        report["fieldReads"]={k:{} for k in margin_fields()}
        source=dict(cycle=10,version="stock",executor="research")
        cls.record=dict(source,kind="study",task="ML40 stock",slots=0,interrupted=False,
                        claimed="2017-01-01T08:00:00",drain="2017-01-01T09:00:00",closed="2017-01-01T08:20:00",
                        folder="sample")
        data={"binding.json":source,
              "research-gate.json":[dict(binding=source,at="2017-01-01T08:02:00",action="study")],
              "browser-cleanup.json":dict(closed=True,remaining=0),
              "checkpoint.json":dict(binding=source,verified=True),
              "aggregate-verification.json":dict(binding=source,status="verified"),
              "execution.json":dict(binding=source,status="complete",accountMatched=True,officialWorkspace=True,
                                    region="USA",universe="TOP3000",delay=1,through="2022-12-31"),
              "summary.json":report,"by-month.json":months}
        for i in report["promote"]:
            for name,w in report["selected"][i]["terms"].items():
                data[f"expression-m{i}-{name}.json"]=margin_request(w)
        cls.data=data
        with patch("ml_limits.read",side_effect=lambda p:data[p.name]):
            cls.origin,cls.table=training_sample(Path("test"),[cls.record])
        cls.rows=proposals(dict(ticket="one"),{},cls.origin,cls.table,limit=46)

    def test_kept_models_match(self):
        self.assertTrue(self.origin["kept"])
        first=self.rows[:len(self.origin["kept"])*2]
        for record in first:
            source=record["ml"]["bridge"].split("_")[0]
            mode=record["ml"]["mode"]
            self.assertEqual(record["request"],self.data[f"expression-{source}-{mode}.json"])
            self.assertEqual(record["controlCode"],self.data[f"expression-{source}-fixed.json"]["regular"])
            self.assertEqual(second_reference(record["ml"]),self.data[f"expression-{source}-shorter.json"])
        self.assertTrue(all(not r["ml"]["bridge"] for r in self.rows[len(first):]))

    def test_order_and_no_duplicate_requests(self):
        self.assertEqual(len(self.rows),46)
        self.assertEqual(self.rows,proposals(dict(ticket="one"),{},self.origin,self.table,limit=46))
        self.assertNotEqual(self.rows,proposals(dict(ticket="two"),{},self.origin,self.table,limit=46))
        seen=set()
        controls=set()
        for j in range(0,len(self.rows),2):
            a,b=self.rows[j:j+2]
            self.assertEqual([a["ml"]["mode"],b["ml"]["mode"]],["guarded","plain"])
            self.assertEqual(a["ml"]["support"],b["ml"]["support"])
            self.assertEqual(a["ml"]["pairedStart"],j<16)
            self.assertEqual(a["controlCode"],b["controlCode"])
            self.assertEqual(second_reference(a["ml"]),second_reference(b["ml"]))
            for z in (a,b):
                token=detail_key(z["request"])
                self.assertNotIn(token,seen)
                seen.add(token)
                self.assertLessEqual(operator_count(z["request"]["regular"]),64)
                self.assertGreater(z["ml"]["criterion"],0)
            fixed=dict(a["request"],regular=a["controlCode"])
            subset=second_reference(a["ml"])
            self.assertNotEqual(detail_key(fixed),detail_key(subset))
            controls.update((detail_key(fixed),detail_key(subset)))
        self.assertTrue(seen.isdisjoint(controls))
        history={m:"old" for m in seen|controls}
        further=proposals(dict(ticket="next"),history,self.origin,self.table,limit=24)
        self.assertEqual(len(further),24)
        self.assertTrue(set(history).isdisjoint(detail_key(a["request"]) for a in further))

    def test_refused_check_cannot_authorize_a_study(self):
        from ml_limits import allowed_starts
        source=self.data["binding.json"]
        rejected=dict(binding=None,action="study",at="2017-01-01T08:01:00",stage="labs_inspect",denied="ValueError")
        valid=dict(self.data["research-gate.json"][0],stage="labs_inspect")
        approvals,refusals=allowed_starts([rejected,valid],source)
        self.assertEqual(approvals,[valid])
        self.assertEqual(refusals[0]["allowedAt"],valid["at"])
        for records in ([rejected],[rejected,dict(valid,stage="console_train.py")],
                        [rejected,dict(valid,binding={"executor":"wrong"})],
                        [rejected,dict(valid,at=rejected["at"])],[dict(rejected,binding=source),valid],
                        [dict(rejected,stage="console_train.py"),dict(valid,stage="console_train.py")],
                        [dict(valid,stage="console_field-00.py"),rejected,valid]):
            with self.assertRaises(ValueError):
                allowed_starts(records,source)

    def test_invalid_origin_and_gate(self):
        for part,key,bad in (("execution.json","delay",0),("checkpoint.json","verified",False),
                             ("summary.json","promote",[]),("browser-cleanup.json","remaining",1),
                             ("binding.json","executor","another")):
            data=copy.deepcopy(self.data)
            data[part][key]=bad
            with patch("ml_limits.read",side_effect=lambda p:data[p.name]):
                with self.assertRaises((ValueError,AssertionError)):
                    training_sample(Path("test"),[self.record])
        invalid=copy.deepcopy(self.data)
        invalid["research-gate.json"][0]["at"]=self.record["drain"]
        with patch("ml_limits.read",side_effect=lambda p:invalid[p.name]):
            with self.assertRaises(ValueError):
                training_sample(Path("test"),[self.record])
        with self.assertRaises(ValueError):
            proposals(dict(ticket="zero"),{},dict(self.origin,kept={}),self.table)

    def test_attribution(self):
        idx=pd.bdate_range("2014-01-02","2022-12-30")
        pnl=pd.DataFrame(np.random.default_rng(93).normal(size=(len(idx),2)),index=idx)
        for row in self.rows[:2]:
            report=dict(paired=dict(original=0.),total=0.,amounts=[0.],beta=[0.],
                        sources=[dict(alpha="reference")],unexplained=0.)
            note=learned_note(report,pnl,row["ml"])
            self.assertIn("四项等权",note)
            self.assertIn("2014 至 2016",note)
            self.assertIn("2017 至 2018",note)
            self.assertAlmostEqual(report["stockStudySplit"]["validation"]["total"],
                                   (pnl[0]-pnl[1]).loc["2019":].sum())
