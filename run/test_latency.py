"""Check the data contract, prediction dates and direct fits on stock panels."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from discovery_search import detail_key
from ml_latency import SOURCES, delay_scope, delay_arms, delay_contrasts, formula, permitted, volume_catalog
from ml_replication import inventory
from test_increment import evaluate
from test_slopes import rank


def sample():
    rng = np.random.default_rng(3617)
    def daily():
        return pd.DataFrame(rng.lognormal(0, .04, (84, 37)))
    d = {k: daily() for k in ("open", "close", "vwap", "volume")}
    d["industry"] = pd.DataFrame(rng.integers(0, 5, (84, 37)))
    d["returns"] = daily() - 1
    d["volume"].iloc[::7, :5] = np.nan
    d["vwap"].iloc[1::4, 2:10] = np.nan
    d["returns"].iloc[2::6, 6:14] = np.nan
    return d


def direct(d, t, delay, two):
    x = rank(d["vwap"] / d["close"]) - .5
    v = rank(d["volume"] / d["volume"].shift().rolling(20, min_periods=1).mean()) - .5
    X = np.stack([x.where(v.notna()), 3*x*v], axis=-1)[:, :, :2 if two else 1]
    xy, xx = [], []
    for start in range(max(0, t-378-3-delay), t-3-delay):
        left = start + 1 + delay
        end = left + 2
        gross = (1 + d["returns"].iloc[left:end+1]).prod(min_count=3)
        adjusted = gross - gross.groupby(d["industry"].iloc[end]).transform("mean")
        y = (adjusted.rank()-1) / (adjusted.count()-1) - .5
        valid = np.isfinite(X[start]).all(axis=1) & y.notna().values
        a = X[start, valid, :]
        if len(a):
            xy.append(a.T @ y[valid].values / len(a))
            xx.append(a.T @ a / len(a))
    w = np.linalg.solve(np.mean(xx, axis=0) + .008*np.eye(X.shape[2]), np.mean(xy, axis=0))
    return X[t] @ w


class Latency(unittest.TestCase):
    def test_fitted(self):
        d = sample()
        for delay in (0, 1):
            for two in (False, True):
                guess = evaluate(d, formula("gap", delay, "joint" if two else "base"))
                for t in (43, 79):
                    np.testing.assert_allclose(guess.iloc[t], direct(d, t, delay, two), atol=1.e-12)

    def test_prediction_uses_no_unsettled_labels(self):
        d = sample()
        for delay in (0, 1):
            code = formula("gap", delay, "joint")
            alt = {k:v.copy() for k,v in d.items()}
            alt["returns"].iloc[62:] = -.1
            alt["vwap"].iloc[63:] = 9.
            np.testing.assert_allclose(evaluate(d, code).iloc[62], evaluate(alt, code).iloc[62])

    def test_design(self):
        specs = delay_arms(SOURCES)
        self.assertEqual(len({detail_key(a["request"]) for a in specs}), 18)
        self.assertEqual(len(list(delay_contrasts([s["arm"] for s in specs]))), 21)
        for name in SOURCES:
            self.assertEqual(formula(name, 0, "fixed"), formula(name, 1, "fixed"))
            self.assertEqual(formula(name, 0, "joint").replace(", 4)", ", 5)"), formula(name, 1, "joint"))

    def test_common_fields(self):
        def fields(omit):
            return dict(reply=dict(status=200), definitions={s:dict(type="MATRIX")
                        for s in {"volume", "returns", "close", "open", "vwap"} - omit})
        survey = dict(fields={"0":fields({"open"}), "1":fields(set())})
        self.assertEqual(permitted(survey), ["gap", "loss"])
        survey["fields"]["1"]["definitions"]["volume"]["type"] = "VECTOR"
        self.assertEqual(permitted(survey), [])
        self.assertFalse(permitted(dict(fields={})))

    def test_catalog_failure(self):
        replies = iter([dict(status=200, body={}), dict(status=429, body={})])
        menu = dict(USA=dict(universe=["TOP3000"], delay=[1,0], neutralization=["INDUSTRY"]))
        with TemporaryDirectory() as tmp, patch("ml_latency.menu", return_value=menu):
            survey = delay_scope(Path(tmp), {"bound":1}, lambda _:True, lambda *args:next(replies))
            self.assertEqual(list(survey["fields"]), ["0"])
            self.assertEqual(permitted(survey), [])
            with self.assertRaises(ValueError):
                delay_scope(Path(tmp), {"bound":2}, lambda _:True, lambda *args:None)

    def test_inventory(self):
        def record(code, region, delay):
            return dict(type="REGULAR", id=code, author="account", regular=dict(code="signal"),
                        settings=dict(region=region, delay=delay), dateCreated="2026-12-20T01:00:00+00:00")
        batch = [record("us0","USA",0), record("us1","USA",1), record("eu0","EUR",0), record("eu1","EUR",1)]
        def get(path):
            return dict(status=200, at="2026-12-20T02:00:00+00:00", body=dict(results=batch))
        with TemporaryDirectory() as tmp:
            root=Path(tmp)/"research-r2-B-example"
            root.mkdir()
            for flag, desired in [(True, "us0"), (False, "eu1")]:
                history = inventory(root, {}, "account", get, same_day=flag)
                self.assertEqual([v["id"] for v in history["rows"]], [desired])
            self.assertTrue((root/"same-day-inventory.json").is_file())
            self.assertTrue((root/"regional-inventory.json").is_file())

    def test_extension_metadata_only(self):
        from discovery_book import read, save
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            yes=dict(reply=dict(status=200))
            gate={"ticket":"synthetic"}
            status=iter((200,404,200,429))
            save(folder/"delay-scope.json",dict(binding=gate,fields={"0":yes,"1":yes}))
            def get(url):
                self.assertTrue(url.startswith("/data-fields?"))
                return dict(status=next(status),path=url)
            volume_catalog(folder,gate,lambda action:action=="study",get)
            items=read(folder/"volume-scope.json")["rows"]
            self.assertEqual([(r["delay"],r["reply"]["status"]) for r in items],
                             [(1,200),(0,404),(1,200),(0,429)])
            volume_catalog(folder,gate,lambda action:True,get)
