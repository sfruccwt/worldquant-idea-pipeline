"""Synthetic end-to-end tests for discovery, counterfactuals and return accounting."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from discovery_book import decompose
from discovery_search import detail_key
from ml_candidates import families, pair, proposals
from ml_panel import inspect_request
from ml_attribution import learned_note
from ml_trial import PanelTrial, pace_check


class ProductionTests(unittest.TestCase):
    @staticmethod
    def late_table():
        from brain_consultant import BASIC
        from discovery_session import epoch
        from discovery_book import proof_state
        checks = [dict(name=k, result="PASS") for k in [*BASIC, "IS_LADDER_SHARPE", "DATA_DIVERSITY"]]
        checks += [dict(name="SELF_CORRELATION", result="PENDING"),
                   dict(name="PROD_CORRELATION", result="PENDING")]
        first = dict(path="/alphas/Q/check", status=200, at="2026-01-01T00:00:00+00:00",
                     body={"is": {"checks": checks}})
        direct = dict(path="/alphas/Q/correlations/prod", status=200, at="2026-01-01T00:04:00+00:00",
                      body=dict(max=.75, schema=dict(name="prodCorrelation")))
        j = dict(alpha="Q", checks=[first, direct])
        j["stage"] = proof_state(j)
        return j, epoch(direct["at"])

    def test_direct_value_needs_final_table(self):
        from copy import deepcopy
        from discovery_book import proof_state
        for verdict, stage in [("PASS","ready"),("FAIL","failed"),("PENDING","prod_overlap")]:
            j, stamp = self.late_table()
            self.assertEqual(j["stage"], "prod_overlap")
            pace_check(j,"prod",stamp,stamp+480)
            self.assertEqual((j["stage"],j["due"]),("check",stamp+210))
            self.assertNotIn("advisorEvidence", j)
            table = deepcopy(j["checks"][0])
            table["at"] = "2026-01-01T00:07:30+00:00"
            table["body"]["is"]["checks"][-1].update(result=verdict, value=.75, limit=.70)
            j["checks"].append(table)
            j["stage"] = proof_state(j)
            pace_check(j,"check",stamp+210,stamp+480)
            self.assertEqual(j["stage"],stage)
            if stage=="ready":
                self.assertIs(j["advisorEvidence"]["fullCheck"],table)
                self.assertIs(j["advisorEvidence"]["direct"]["PROD_CORRELATION"],j["checks"][1])
            else:
                self.assertNotIn("advisorEvidence",j)

    def test_final_table_respects_deadline_and_delay(self):
        for left, wait, expected in [(240,255,None),(600,280,280),(120,1,95),(30,1,None)]:
            j,stamp=self.late_table()
            j["checks"][-1]["headers"]={"retry-after":str(wait)}
            pace_check(j,"prod",stamp,stamp+left)
            if expected is None:
                self.assertEqual(j["stage"],"prod_overlap")
            else:
                self.assertEqual((j["stage"],j["due"]),("check",stamp+expected))

    def test_failed_table_is_terminal(self):
        from discovery_book import proof_state
        j,stamp=self.late_table()
        j["checks"][0]["body"]["is"]["checks"][-1]["result"]="FAIL"
        j["stage"]=proof_state(j)
        pace_check(j,"prod",stamp,stamp+600)
        self.assertEqual(j["stage"],"failed")
        self.assertNotIn("confirmProd",j)

    def test_direct_read_spacing_after_slow_response(self):
        at="2026-01-01T00:00:00+00:00"
        from discovery_session import epoch
        stamp=epoch(at)
        check=dict(path="/alphas/X/check",status=200,at=at,body={"is":{"checks":[{"name":"PROD_CORRELATION","result":"PENDING"}]}})
        item=dict(alpha="X",stage="prod",checks=[check])
        for elapsed,gap in ((0,480),(480,120),(600,120),(720,180)):
            item["checks"].append(dict(path="/alphas/X/correlations/prod",at=at,status=200,body=None))
            pace_check(item,"prod",stamp+elapsed)
            self.assertEqual(item["due"],stamp+elapsed+gap)
        item["checks"][-1]["headers"]={"retry-after":"307"}
        pace_check(item,"prod",stamp+900)
        self.assertEqual(item["due"],stamp+1207)

    def test_library_and_controls(self):
        for family, first, second in families():
            for a in first:
                for b in second:
                    for cond in (True, False):
                        model, fixed, meta = pair(a, b, cond, 3, 252)
                        self.assertLessEqual(inspect_request(model)["operatorCount"], 64)
                        self.assertEqual(model["settings"], fixed["settings"])
                        self.assertEqual(model["settings"]["decay"], 10)
                        self.assertIn("group_rank(vwap / ts_delay(vwap,", model["regular"])
                        self.assertTrue(model["regular"].startswith(fixed["regular"].rsplit(";", 1)[0]))
                        self.assertIn("normalize(", model["regular"])
                        self.assertNotIn("normalize(", fixed["regular"])
                        self.assertEqual(meta["conditional"], cond)

    def test_new_starts_and_full_history(self):
        trial = dict(ticket="sample")
        rows = proposals(trial, {}, 10)
        self.assertEqual(rows, proposals(trial, {}, 10))
        self.assertNotEqual(rows, proposals(dict(ticket="other"), {}, 10))
        past = {detail_key(r["request"]): str(i) for i,r in enumerate(rows[:3])}
        control = dict(rows[4]["request"], regular=rows[4]["controlCode"])
        past[detail_key(control)] = "prior"
        plans = proposals(trial, past, 10)
        self.assertTrue(all(detail_key(r["request"]) not in past for r in plans))
        self.assertIn("prior", {p["priorControl"] for p in plans})

    def test_matching_control_cannot_enter_bank(self):
        t = PanelTrial.__new__(PanelTrial)
        item = dict(proposals(dict(ticket="sample"), {}, 1)[0], id="X")
        t.queue, t.jobs, t.baselines, t.parents = [], [item], {}, {}
        t.schedule_control(item)
        t.schedule_control(item)
        self.assertEqual(len(t.queue), 1)
        ctrl = dict(t.queue.pop(), state="complete", alpha="Y", stage="simulation", detail={})
        t.jobs.append(ctrl)
        with patch("discovery_session.Session.settle"):
            t.settle(ctrl)
        self.assertEqual((ctrl["role"],ctrl["stage"]), ("control","pnl"))
        with patch.object(t,"get_daily",return_value=True), patch("discovery_session.admit") as admit:
            t.review(ctrl)
            admit.assert_not_called()
        self.assertEqual(t.baseline(item),"Y")
        self.assertEqual(ctrl["stage"],"control")

    def test_parallel_checks_respect_backoff(self):
        from discovery_session import epoch
        at = "2026-01-01T00:00:00+00:00"
        stamp = epoch(at)
        j = dict(stage="check", alpha="Q",checks=[dict(at=at,path="/alphas/Q/check",status=200,body=None)])
        pace_check(j, "check", stamp)
        self.assertEqual((j["stage"], j["due"]), ("prod",stamp+30))
        j["checks"].append(dict(status=429,at=at,path="/alphas/Q/correlations/prod",
                                headers={"retry-after":"90"}))
        pace_check(j,"prod",stamp+30)
        self.assertEqual(j["due"],stamp+120)
        j["checks"].append(dict(status=200,at=at,path="/alphas/Q/correlations/prod",body=None))
        pace_check(j,"prod",stamp+120)
        self.assertEqual((j["stage"],j["due"]),("check",stamp+150))

    def test_failed_paired_model_only_collects_pnl(self):
        t = PanelTrial.__new__(PanelTrial)
        item = dict(proposals(dict(ticket="sample"),{},1)[0],id="X",alpha="Q",stage="simulation",
                    role="candidate",state="complete")
        item["ml"]["pairedStart"] = True
        t.queue,t.jobs,t.baselines,t.parents=[],[item],{},{}
        with patch("discovery_session.Session.settle"):
            t.settle(item)
        self.assertTrue(item["measureOnly"])
        self.assertTrue(t.queue[0]["control"])
        with patch.object(t,"get_daily",return_value=True), patch("discovery_session.admit") as admit:
            t.review(item)
            self.assertEqual(item["stage"],"simulation")
            admit.assert_not_called()

    def test_declared_comparisons_are_bound_and_test_is_excluded(self):
        from pathlib import Path
        from ml_comparison import paired_report
        from ml_component import proposals as component_proposals
        row=component_proposals({"ticket":"synth"},{},1)[0]
        def detail(code):
            settings=dict(row["request"]["settings"],startDate="2014-01-01",endDate="2023-12-31")
            return dict(regular=dict(code=code),settings=settings)
        row.update(id="x",stage="simulation",state="complete",alpha="A",priorControl="B",
                   detail=detail(row["request"]["regular"]))
        parents={"B":detail(row["controlCode"])}
        dates=pd.bdate_range("2018-01-01","2023-01-31")
        def fake(path):
            a=path.stem
            body=dict(schema=dict(name="daily-pnl"),records=[
                [str(d.date()),(2 if a=="A" else 1) if d.year<2023 else -1e8] for d in dates])
            return dict(path="/alphas/"+a+"/recordsets/daily-pnl",body=body,status=200)
        with patch("ml_comparison.read",side_effect=fake):
            report=paired_report(Path("."),[row],parents,{"cycle":1})["comparisons"][0]
            self.assertTrue(report["beforeResults"] and report["available"])
            self.assertEqual(report["difference"],(dates.year<2023).sum())
            self.assertLess(report["validation"]["end"],"2023")
            parents["B"]["settings"]["decay"]+=1
            rejected=paired_report(Path("."),[row],parents,{})["comparisons"][0]
            self.assertEqual(rejected["reason"],"unmatched simulation")

    def test_fixed_contribution_and_time_split(self):
        dates = pd.bdate_range("2014-01-01","2022-12-30")
        x = np.random.default_rng(581).normal(size=len(dates))
        df = pd.DataFrame({"A": 1.5*x + 3, "B": x},index=dates)
        result = dict(**decompose(df), sources=[{"alpha":"B"}], paired={"original":x.sum()})
        learned_note(result, df, dict(features="两组逐股变量", horizon=3,window=252))
        self.assertAlmostEqual(result["unexplained"],3*len(df),places=6)
        self.assertAlmostEqual(result["amounts"][0],1.5*x.sum())
        p = result["fixedComparison"]
        self.assertAlmostEqual(p["total"]["total"],p["development"]["total"]+p["validation"]["total"])
        self.assertEqual(p["validation"]["years"],3)


if __name__ == "__main__":
    unittest.main()
