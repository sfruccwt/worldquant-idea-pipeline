"""Closed trial evidence and market-specific reuse."""
import copy
import runpy
from pathlib import Path
from unittest import TestCase, main
from unittest.mock import patch

import brain_theme as theme
import brain_theme_history as history
import brain_formula_preflight as preflight


class HistoryTest(TestCase):
    def setUp(self):
        fixture = runpy.run_path(str(Path(__file__).with_name("test-brain-theme.py")))
        self.at = fixture["at"]
        example = fixture["ThemeTest"]()
        example.setUp()
        self.job = dict(example.job, state="control", origin="source")
        self.run = dict(version="commit", start=self.at(0), end=self.at(125), sameVersion=True,
                        origin="source", proposals={"p": self.job})
        self.release = [{"release":dict(version="commit", start=self.at(0), folder="trial")}]
        self.item = example.item

    def measurements(self):
        return history.controls([self.run], self.release, "account", Path("."),
                                lambda *_: [self.job])

    def test_provenance(self):
        self.assertEqual(list(self.measurements()), ["a"])
        self.run["sameVersion"] = False
        self.assertEqual(self.measurements(), {})
        self.run["sameVersion"] = True
        self.job["detail"]["author"] = "another"
        self.assertEqual(self.measurements(), {})
        self.job["detail"]["author"] = "account"
        del self.run["end"]
        self.assertEqual(self.measurements(), {})

    def test_one_day_and_same_scope(self):
        records = self.measurements()
        known = history.recent_requests(records, self.at(126))
        self.assertEqual(len(known), 1)
        self.assertFalse(history.recent_requests(records, self.at(86400)))
        calls = []
        def get(path):
            calls.append(path)
            return dict(status=404)
        self.assertTrue(theme.select([self.job], [], known, get, 2, [self.item], self.at(126))[0])
        self.assertFalse(calls)
        second = copy.deepcopy(self.job)
        second["request"]["settings"]["universe"] = "OTHER"
        self.assertFalse(theme.select([second], [], known, get, 2, [self.item], self.at(126))[0])
        self.assertEqual(len(calls), 1)

    def test_control_identity(self):
        rows = self.measurements()
        job = dict(copy.deepcopy(self.job), controlAlpha="a")
        with self.assertRaises(ValueError):
            history.check_comparison(job, rows)
        job["request"]["regular"] = "rank(test_input)"
        history.check_comparison(job, rows)
        job["request"]["settings"]["decay"] = 8
        with self.assertRaises(ValueError):
            history.check_comparison(job, rows)
        with self.assertRaises(ValueError):
            history.check_comparison(dict(job, controlAlpha="missing"), rows)

    def test_one_trading_change(self):
        self.job["request"]["settings"].update(decay=4, truncation=.03)
        self.job["detail"]["settings"].update(decay=4, truncation=.03)
        records = self.measurements()
        job = dict(copy.deepcopy(self.job), controlAlpha="a", changedSetting="decay")
        with self.assertRaises(ValueError):
            history.check_comparison(job, records)
        job["request"]["settings"]["decay"] = 8
        history.check_comparison(job, records)
        for bad in (dict(truncation=.05), dict(region="BBB"), dict(newSetting=1)):
            changed = dict(job["request"]["settings"], **bad)
            with self.assertRaises(ValueError):
                history.check_comparison(dict(job, request=dict(job["request"], settings=changed)), records)
        with self.assertRaises(ValueError):
            history.check_comparison(dict(job, changedSetting="truncation"), records)
        with self.assertRaises(ValueError):
            history.check_comparison(dict(job, controlAlpha=None), records)
        job["request"]["regular"] = "rank(test_input)"
        with self.assertRaises(ValueError):
            history.check_comparison(job, records)

    def test_compare_only_the_same_period(self):
        ref = dict(name="IS_LADDER_SHARPE", year=2, startDate="2020-01-01", value=1.1)
        j = dict(copy.deepcopy(self.job), controlAlpha="a")
        base = {"a": dict(checks=[ref], sharpe=1.36)}
        j["detail"]["is"]["checks"] = [dict(ref, value=1.24)]
        measured = history.comparison(j, base)
        self.assertEqual(measured["sharpe"], .4)
        self.assertEqual(measured["checks"][0]["delta"], .14)
        for updates in (dict(year=3), dict(startDate="2019-01-01"), dict(name="LOW_2Y_SHARPE")):
            j["detail"]["is"]["checks"] = [dict(ref, **updates)]
            self.assertEqual(history.comparison(j, base)["checks"], [])

    def test_local_parser(self):
        job = copy.deepcopy(self.job)
        job["request"]["settings"]["language"] = "FASTEXPR"
        job["request"]["regular"] = "other=rank(test_input);test_input"
        with patch.object(preflight, "operator_names", return_value=frozenset({"rank"})):
            with self.assertRaisesRegex(ValueError, "Unused variable"):
                theme.validate_fields(job)
            job["request"]["regular"] = "other=rank(test_input);other"
            theme.validate_fields(job)

if __name__ == "__main__":
    main()
