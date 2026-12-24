"""Test the option quote decomposition and its fixed comparator across all lending conditions."""
from itertools import product
import unittest
import pandas as pd
import numpy as np
from discovery_book import decompose
from discovery_search import detail_key
from ml_lending import partitions, pressures, design, proposals
from ml_attribution import learned_note
from ml_between import groups, formula
from brain_formula_preflight import operator_count


class LendingTests(unittest.TestCase):
    def test_prior_experiment_matches_exactly(self):
        for family in ["rate", "use"]:
            field = partitions()[family][0]
            proxy = groups()["use" if family=="use" else "fee"][0]
            for mode in ("split","between"):
                fitted, common, _ = design(family,field,15 if family=="use" else 10,pressures()[0],30,5,378,mode)
                self.assertEqual(fitted["regular"],formula(proxy,mode))
                self.assertEqual(common["regular"],formula(proxy,"fixed"))

    def test_candidates_with_fixed_controls(self):
        for name,fields in partitions().items():
            for field,pressure in product(fields,pressures()):
                for mode in ("split","between"):
                    body,raw,meta=design(name,field,21,pressure,60,10,504,mode)
                    self.assertEqual(meta["mode"],mode)
                    self.assertEqual(body["settings"],raw["settings"])
                    self.assertEqual(body["settings"]["testPeriod"],"P1Y")
                    self.assertLessEqual(operator_count(body["regular"]),64)
                    self.assertTrue(body["regular"].startswith(raw["regular"].rsplit(";\n",1)[0]))
                    self.assertIn("ts_delay(startval, 12)",body["regular"])
                    self.assertIn(pressure[0],raw["regular"])
                    self.assertNotIn("resultval",raw["regular"])
                    self.assertEqual("specificval * (momay" in body["regular"], mode=="split")

    def test_sampling_matching_and_note(self):
        jobs = proposals(dict(ticket="a"),{},36)
        self.assertEqual(jobs,proposals(dict(ticket="a"),{},36))
        self.assertNotEqual(jobs,proposals(dict(ticket="b"),{},36))
        used={detail_key(j["request"]):"id" for j in jobs}
        self.assertEqual(len(used),36)
        self.assertFalse(any(detail_key(j["request"]) in used for j in proposals(dict(ticket="a"),used,30)))
        days = pd.bdate_range("2016","2022-12-30")
        f = pd.DataFrame(np.random.default_rng(73).normal(size=(len(days),2)),index=days)
        for g in partitions():
            group=[j for j in jobs if j["ml"]["family"]==g and j["ml"]["pairedStart"]]
            self.assertEqual([j["ml"]["mode"] for j in group],["split","between"])
            self.assertEqual(group[0]["controlCode"],group[1]["controlCode"])
            for j in group:
                m=j["ml"]
                note=dict(**decompose(f),sources=[dict(alpha="cmp")],paired=dict(original=f[1].sum()))
                caption=learned_note(note,f,m)
                for k in ("features","pressure","splitBy"):
                    self.assertIn(m[k],caption)
                self.assertEqual(note["comparisonType"],"fixed_quote")


if __name__ == "__main__":
    unittest.main()
