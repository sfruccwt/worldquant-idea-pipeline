"""Synthetic stock cohorts with complete and censored future returns."""
import unittest
import numpy as np
import pandas as pd
from ml_branch import arms, branch, contrasts
from test_slopes import evaluate, rank
from brain_formula_preflight import operator_count


def reference(frame, label, shape, day, duration):
    r = frame["returns"]
    v = rank((r*r).rolling(20,min_periods=1).mean())
    pressure = rank(frame["proxy"]).where(v.notna())
    base = rank(frame["implied_volatility_call_20"]-frame["implied_volatility_put_20"]).fillna(.5)-.5
    if shape == "fixed":
        return (base+pressure-.5).iloc[day]
    anchor = (.008 if label=="ranked" else .0016)*base
    columns = [pressure-.5]
    if shape in ("step","middle"):
        z = .2-(pressure < .2).astype(float)
        if shape=="middle":
            z = z.where((v>=.4)&(v<.7),0.)
        columns.append(z)
    def features(s):
        return np.column_stack([a.iloc[s].to_numpy() for a in columns])
    xx, xy = [], []
    for s in range(day-7-duration+1,day-7+1):
        gross = (1+r.iloc[s+2:s+7]).prod(axis=0, min_count=5)
        if label=="ranked":
            y = (gross.rank()-1)/(gross.count()-1)-.5
        else:
            y = gross-gross.mean()
        x = features(s)
        e = (y-anchor.iloc[s]).to_numpy()
        ok = np.isfinite(x).all(axis=1)&np.isfinite(e)
        xx.append(x[ok].T@x[ok]/ok.sum())
        xy.append(x[ok].T@e[ok]/ok.sum())
    beta = np.linalg.solve(np.mean(xx,axis=0)+.015*np.eye(len(columns)),np.mean(xy,axis=0))
    return anchor.iloc[day].to_numpy()+features(day)@beta


class BranchTests(unittest.TestCase):
    def test_rolling_solution_and_purge(self):
        rng = np.random.default_rng(421)
        size = (85,121)
        data = {name:pd.DataFrame(rng.normal(size=size)) for name in
                ["returns","implied_volatility_call_20","implied_volatility_put_20","proxy"]}
        data["returns"] *= .018
        data["returns"].iloc[1::12,7:9] = np.nan
        data["implied_volatility_call_20"].iloc[::3,11:22] = np.nan
        data["proxy"].iloc[::5,22:25] = np.nan
        data.update(is_nan=np.isnan, normalize=lambda a:a.sub(a.mean(axis=1),axis=0),
                    ts_product=lambda a,n:a.rolling(n).apply(np.prod,raw=True))
        day=70
        for label in ("ranked","payoff"):
            for shape in ("middle","step","line","fixed"):
                code=branch("proxy",label,shape,16)
                got=evaluate(code,data).iloc[day]
                expected=reference(data,label,shape,day,16)
                np.testing.assert_allclose(got,expected,atol=1e-12)
                # Sign changes in today's return preserve current volatility and alter any unpurged label.
                alt = data["returns"].copy()
                alt.iloc[day:] *= -1
                again = evaluate(code,dict(data,returns=alt)).iloc[day]
                np.testing.assert_allclose(got,again,atol=1e-12)

    def test_matched_experiments(self):
        jobs=arms()
        self.assertEqual(len({e["request"]["regular"] for e in jobs}),14)
        self.assertEqual(len(set(contrasts({j["arm"] for j in jobs}))),26)
        for job in jobs:
            r=job["request"]
            self.assertEqual(r["settings"],jobs[0]["request"]["settings"])
            self.assertLessEqual(operator_count(r["regular"]),64)
            self.assertEqual(r["settings"]["testPeriod"],"P1Y")
            self.assertEqual("priorval" in r["regular"],not job["arm"].endswith("_fixed"))
            self.assertEqual("riskpos < 0.4" in r["regular"],job["arm"].endswith("_middle"))


if __name__ == "__main__":
    unittest.main()
