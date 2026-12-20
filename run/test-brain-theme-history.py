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
