"""Offline tests for the independent daily PnL coverage study."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

import brain_idea_coverage as study
from brain_consultant import WINDOW
from brain_idea_opening import read, write


def receipt(alpha="short"):
    return dict(path=f"/alphas/{alpha}/recordsets/daily-pnl", status=200, headers={},
                body={"schema": {"name": "daily-pnl"}, "records": [["2022-01-03", 8], ["2022-01-04", -1]]})


class Coverage(unittest.TestCase):
    def setUp(self):
        self.settings = dict(universe="TOP3000", instrumentType="EQUITY", region="USA", delay=1,
                             testPeriod="P1Y", maxTrade="OFF", maxPosition="OFF", simulationMode="FULL",
                             nanHandling="OFF", pasteurization="ON", **WINDOW)

    def source(self, key):
        return dict(id=key, type="REGULAR", settings=self.settings, regular=dict(code="ts_mean(close,7)"),
                    train=dict(turnover=.15), test=dict(startDate="2022-12-31"))

    def test_comparable_metadata_and_existing_curves(self):
        data = {k: self.source(k) for k in "abcdefg"}
        data["b"]["settings"] = dict(self.settings, region="OTHER")
        data["c"]["regular"] = dict(code="rank(ts_mean(close,5))")
        data["d"]["test"]["startDate"] = "2022-03-01"
        data["e"]["train"]["turnover"] = .9
        data["f"]["regular"] = dict(code="// comment")
        self.assertEqual(study.eligible(data, self.settings, {"a"}, 1), ({"a": 1, "c": 2, "g": 1}, ["g"]))

    def test_daily_receipts_must_be_distinct_dates_and_same_id(self):
        self.assertEqual(study.daily("short", receipt()).sum(), 7)
        for r in (receipt("other"), dict(receipt(), status=429), dict(receipt(), body="")):
            self.assertIsNone(study.daily("short", r))
        for row in (["2022-01-03", 4], ["2022-01-05", np.inf], ["2022-02-01"], ["invalid", 3]):
            r = receipt()
            r["body"]["records"].append(row)
            self.assertIsNone(study.daily("short", r))

    def test_independent_zero_slot_study_only(self):
        for task in (None, {"kind": "study", "slots": 1}, {"kind": "trial", "slots": 4}):
            with patch.object(study, "current_trial", return_value=task), self.assertRaises(PermissionError):
                study.authorize("fake")
        task = dict(kind="study", slots=0)
        with patch.object(study, "current_trial", return_value=task):
            self.assertEqual(study.authorize("fake"), task)

    def test_throttle_and_deadline(self):
        clock = [10.]
        def advance(s):
            clock[0] += s
        retry = dict(receipt(), status=429, headers={"retry-after": "72"})
        with (TemporaryDirectory() as tmp, patch.object(study, "authorize"),
              patch.object(study, "time", SimpleNamespace(time=lambda: clock[0], sleep=advance))):
            mod = SimpleNamespace(api=Mock(side_effect=[retry, receipt()]))
            events, new = study.acquire(Path(tmp), mod, {"short": 2}, ["short"], 200.)
            self.assertEqual(len(events), 2)
            self.assertEqual(clock[0], 82.)
            self.assertEqual(set(new), {"short"})
            self.assertEqual(read(Path(tmp) / "daily-pnl/short.json"), receipt())
            mod.api.reset_mock()
            study.acquire(Path(tmp), mod, {"short": 2}, ["short"], 100.)
            mod.api.assert_not_called()

    def test_timeout_stop_while_waiting_for_a_read(self):
        clock = [5.]
        def advance(s):
            clock[0] += s
        with (TemporaryDirectory() as tmp, patch.object(study, "authorize", side_effect=PermissionError),
              patch.object(study, "time", SimpleNamespace(time=lambda: clock[0], sleep=advance))):
            mod = SimpleNamespace(api=Mock(return_value=dict(receipt(), status=202, body="")))
            with self.assertRaises(PermissionError):
                study.acquire(Path(tmp), mod, {"short": 2}, ["short"], 200.)
            self.assertEqual(mod.api.call_count, 1)
            self.assertFalse((Path(tmp) / "daily-pnl").exists())

    def test_account_refresh_and_permitted_reads_for_the_study(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = root / "alpha-idea-v5-prior"
            target = root / "study"
            write(old / "consultant-history.json", {"rows": []})
            write(target / "binding.json", {"cycle": 7})
            mod = SimpleNamespace(research=SimpleNamespace(api=Mock()), load=lambda *x: {})
            args = SimpleNamespace(folder=target, question="coverage", prediction="larger",
                                   max_ops=20, limit=120)
            def local(folder, module):
                self.assertEqual(folder, target)
                for path in ("/users/self", "/users/self/alphas?limit=100", receipt()["path"]):
                    module.research.api(path)
                for path in ("/alphas/short/check", "/alphas/short/submit", "/simulations"):
                    with self.assertRaises(PermissionError):
                        module.research.api(path)
                with self.assertRaises(PermissionError):
                    module.research.api(receipt()["path"], "POST")
            with (patch.object(study, "authorize", return_value={"kind": "study"}),
                  patch.object(study, "OUTPUT", root), patch.object(study, "worker", return_value=mod),
                  patch.object(study, "connected", side_effect=local)):
                study.main(args)
                self.assertEqual(read(target / "consultant-history.json"), {"rows": []})
                write(target / "coverage-plan.json", {})
                with self.assertRaises(ValueError):
                    study.main(args)

    def test_complete_snapshot_uses_current_reference_and_study_folder(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rng = np.random.default_rng(3)
            idx = pd.bdate_range("2014-01-01", "2023-12-29")
            paths = {k: pd.Series(rng.normal(.2, 1, len(idx)), index=idx) for k in "abcdef"}
            history = {k: self.source(k) for k in paths}
            ev = SimpleNamespace(curve=lambda k: k in "abcde", series=paths.__getitem__)
            research = SimpleNamespace(get=lambda _: {"body": {"id": "owner"}},
                                       actual_key=lambda d: d["id"], BASE_SETTINGS=self.settings)
            mod = SimpleNamespace(research=research, simulation_history=lambda _: history, load=lambda *x: {})
            args = SimpleNamespace(question="coverage", prediction="larger", max_ops=20, limit=120)
            task = dict(ticket="abc", drain="2099-01-01T00:00:00+00:00")
            with (patch.object(study, "authorize", return_value=task),
                  patch.object(study, "reference", return_value=([{"id": "a", "author": "owner"}], [])),
                  patch.object(study, "policy", return_value=SimpleNamespace(tools=SimpleNamespace(evidence=ev))),
                  patch.object(study, "check_settlements", return_value={"e": "blocked"}),
                  patch.object(study, "acquire", return_value=([dict(alpha="f")], {"f": paths["f"]}))):
                study.sample(root, mod, args)
            self.assertEqual(read(root / "coverage-plan.json")["draw"], ["f"])
            result = read(root / "coverage.json")
            self.assertEqual(result["before"]["controls"], 4)
            self.assertEqual(result["after"]["controls"], 5)
            self.assertEqual(result["downloaded"], 1)

    def test_identical_development_period_test_hidden_and_new_sources_counted(self):
        rng = np.random.default_rng(501)
        idx = pd.bdate_range("2014-01-01", "2023-12-29")
        details = {k: self.source(k) for k in "abcdef"}
        paths = {k: pd.Series(rng.normal(.16, 1, len(idx)), index=idx) for k in details}
        initial = study.compare(details, paths, self.settings, {}, {"e", "f"})
        for v in paths.values():
            v.loc["2023":] = -1e6
        self.assertEqual(study.compare(details, paths, self.settings, {}, {"e", "f"}), initial)
        self.assertEqual([initial[k]["distinct"] for k in ("before", "after")], [4, 6])
        self.assertEqual(initial["before"]["bySize"][3]["proposals"], 4)
        triples = initial["after"]["bySize"][3]
        self.assertEqual(triples["proposals"], 20)
        self.assertGreater(triples["usingNew"], 0)
        self.assertEqual(triples["separated"], len(triples["examples"]))


if __name__ == "__main__":
    unittest.main()
