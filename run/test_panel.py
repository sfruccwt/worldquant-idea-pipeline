"""Synthetic check of the Fast Expression computations against a direct daily panel fit."""
import unittest
import numpy as np
import pandas as pd
from ml_panel import design, arms, inspect_request


def evaluate(code, data):
    # Only expressions from this module's generator and the fixed test inputs are evaluated.
    def group_rank(values, groups):
        pieces = []
        for g in np.unique(groups):
            chunk = values.loc[:,groups == g]
            pieces.append((chunk.rank(axis=1)-1)/(chunk.shape[1]-1))
        return pd.concat(pieces, axis=1).sort_index(axis=1)

    names = dict(data, rank=lambda v: (v.rank(axis=1)-1)/(v.count(axis=1)-1).to_numpy()[:, None],
                 normalize=lambda v: v.sub(v.mean(axis=1), axis=0),
                 group_rank=group_rank,
                 ts_delay=lambda v, lag: v.shift(lag), ts_mean=lambda v, n: v.rolling(n).mean(),
                 ts_sum=lambda v, n: v.rolling(n).sum(), abs=abs)
    for line in code.split(";\n")[:-1]:
        name, expr = line.split(" = ")
        names[name] = eval(expr, {"__builtins__": {}}, names)
    return eval(code.split(";\n")[-1], {"__builtins__": {}}, names)


class PanelTest(unittest.TestCase):
    def test_daily_sufficient_statistics(self):
        rng = np.random.default_rng(301)
        data = {k:pd.DataFrame(rng.normal(size=(34,80))) for k in ("returns","stocka","stockb")}
        code = design("stocka", "stockb", window=16)
        score = evaluate(code, data)
        x = np.stack([data["stocka"],data["stockb"]], axis=2)
        dates = np.arange(34-16,34)
        xfit = x[dates-5].reshape(-1,2)
        raw = sum(data["returns"].values[dates-i] for i in (1,2,3))
        y = (raw.argsort(axis=1).argsort(axis=1)/79 - .5).ravel()
        beta = np.linalg.solve(xfit.T @ xfit + len(y) * .008 * np.eye(2), xfit.T @ y)
        np.testing.assert_allclose(score.values[-1], x[-1] @ beta, atol=1e-12)
        data["returns"].iloc[-1] *= -100
        np.testing.assert_allclose(evaluate(code,data).values[-1],score.values[-1],atol=1e-12)

    def test_trading_price_target(self):
        rng = np.random.default_rng(526)
        panel = {k:pd.DataFrame(rng.uniform(.1,1.,size=(64,60))) for k in ("vwap","a","b")}
        panel["industry"] = np.repeat([0,1,2],20)
        code = design("a", "b", horizon=5, window=30, penalty=.04, prior=.01, vwap_target=True)
        output = evaluate(code, panel)
        prediction_days = np.arange(34,64)
        spot = panel["vwap"].to_numpy()
        future = spot[prediction_days-1] / spot[prediction_days-6]
        blocks = future.reshape(-1,3,20)
        y = (blocks.argsort(axis=2).argsort(axis=2)/19 - .5).ravel()
        x = np.stack([panel["a"],panel["b"]],axis=2)
        train = x[prediction_days-7].reshape(-1,2)
        lhs = train.T @ train/len(y) + .04 * np.eye(2)
        rhs = train.T @ y/len(y) + .04 * .01
        np.testing.assert_allclose(output.values[-1], x[-1] @ np.linalg.solve(lhs,rhs), atol=1e-12)
        panel["vwap"].iloc[-1] *= np.arange(1,61)
        np.testing.assert_allclose(evaluate(code,panel).values[-1], output.values[-1], atol=1e-12)

    def test_ablation_and_limits(self):
        self.assertEqual({a["arm"] for a in arms()},
                         {"conditional","additive","fixedConditional","fixedAdditive"})
        self.assertEqual(len({str(a["request"]["settings"]) for a in arms()}), 1)
        for a in arms():
            req = a["request"]
            self.assertEqual(req["settings"]["decay"], 6)
            self.assertEqual(req["settings"]["testPeriod"], "P1Y")
            self.assertEqual(set(req["settings"]),
                             {"instrumentType","region","universe","delay","language","decay",
                              "neutralization","truncation","pasteurization","unitHandling",
                              "nanHandling","visualization","testPeriod","simulationMode"})
            self.assertLessEqual(inspect_request(req)["operatorCount"],64)
            self.assertEqual("ts_delay" in req["regular"], not a["arm"].startswith("fixed"))


if __name__ == "__main__":
    unittest.main()
