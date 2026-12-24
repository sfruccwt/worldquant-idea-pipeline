"""Synthetic-only coverage of timing, feature support, estimation and the test boundary."""
from types import SimpleNamespace
import unittest
import numpy as np
import numpy.typing as npt
import pandas as pd

from ml_models import ARMS, arms, source
from ml_study import compare, development


def forecast(name, data):
    scope = dict(np=np, npt=npt)
    program = source(name)
    compile(program, "model", "exec")
    exec(program[program.index("def pressure"):], scope)
    return scope["pressure"](data, {})


def synthetic():
    rng = np.random.default_rng(8)
    shape = (97, 480)
    r = rng.normal(0, .001, shape)
    p = rng.uniform(-1, 1, shape)
    v = rng.uniform(10, 90, shape)
    c = (1 + .015*p) * 100
    w = np.full(shape, 100.)
    u = np.ones(shape)
    for s in range(91, 4, -4):
        m = v[s-5:s].mean(axis=0)
        z = (v[s] - m) / (v[s] + m)
        r[s+3] = .06 * p[s] * z
    m = v[-6:-1].mean(axis=0)
    true = p[-1] * (v[-1] - m) / (v[-1] + m)
    return SimpleNamespace(returns=r, volume=v, close=c, vwap=w, universe=u), true


class ModelTests(unittest.TestCase):
    def test_interaction_learned(self):
        data, true = synthetic()
        score = forecast("interaction", data)
        self.assertGreater(np.corrcoef(score, true)[0, 1], .97)
        self.assertLess(abs(np.corrcoef(forecast("linear", data), true)[0, 1]), .2)
        data.returns *= -1
        self.assertLess(np.corrcoef(forecast("interaction", data), true)[0, 1], -.97)

    def test_prior_membership_and_current_support(self):
        data, _ = synthetic()
        data.universe[-1, 0] = 0
        data.vwap[-1, 1] = 0
        data.volume[-3, 2] = np.nan
        data.returns[-2, 3] = np.nan
        for arm in ARMS:
            x = forecast(arm, data)
            self.assertEqual(x.dtype, np.float32)
            self.assertTrue(np.isnan(x[:4]).all() and np.isfinite(x[4:]).all())
        data.universe[:-1] = 0
        self.assertTrue(np.isnan(forecast("interaction", data)).all())

    def test_embargo(self):
        data, _ = synthetic()
        a = forecast("interaction", data)
        data.returns[-1] += .001
        data.returns[-2] -= .001
        data.returns[-3] += .0005
        data.returns[-1] -= .0005
        b = forecast("interaction", data)
        self.assertGreater(float(np.abs(a-b).max()), 1.e-7)
        data, _ = synthetic()
        a = forecast("interaction", data)
        data.returns[-1] += .001
        data.returns[-1, 12:] -= .001
        b = forecast("interaction", data)
        self.assertLess(np.ptp((a-b)[12:]), 1e-8)
        self.assertEqual(len({str(a["request"]["settings"]) for a in arms()}), 1)

    def test_test_period_not_used(self):
        rows = [[str(d.date()), i % 13] for i, d in enumerate(pd.bdate_range("2014-01-01", "2022-12-31"))]
        rows.append(["2023-01-03", "unreadable"])
        s = development({"status": 200, "body": {"schema": {"name": "daily-pnl"}, "records": rows}})
        result = compare({"linear": s, "interaction": 2*s})
        self.assertEqual(result["validation"]["through"], "2022-12-30")
        self.assertEqual(result["development"]["through"], "2019-12-31")
        self.assertEqual(result["validation"]["paired"]["interaction-linear"]["total"],
                         result["validation"]["levels"]["linear"]["total"])


if __name__ == "__main__":
    unittest.main()
