"""Synthetic cross-section and time checks for the group-conditioned learner."""
import unittest
import itertools

import numpy as np
import pandas as pd
from ml_groups import features, stock_tree, make_pair, proposals
from ml_panel import inspect_request
from discovery_search import detail_key


def evaluate(code, data):
    def rank(v):
        return (v.rank(axis=1)-1)/(v.shape[1]-1)

    def industry_rank(v, g):
        pieces = [rank(v.loc[:,g == k]) for k in np.unique(g)]
        return pd.concat(pieces,axis=1).sort_index(axis=1)

    def demean(v, g):
        out = v.copy()
        for k in (0.,1.):
            piece = v.where(g==k)
            out = out.mask(g==k,piece.sub(piece.mean(axis=1),axis=0))
        return out.where(g.notna())

    def bucket(v, **kwargs):
        return (v >= .5).astype(float).where(v.notna())

    env = dict(data, rank=rank, group_rank=industry_rank, group_neutralize=demean, bucket=bucket,
               ts_delay=lambda v,n:v.shift(n), ts_mean=lambda v,n:v.rolling(n).mean(),
               ts_backfill=lambda v,n:v.ffill(limit=n))
    lines = code.split(";\n")
    for line in lines[:-1]:
        name, expr = line.split(" = ")
        env[name] = eval(expr, {"__builtins__":{}},env)
    return eval(lines[-1], {"__builtins__":{}},env)


class GroupTests(unittest.TestCase):
    def test_historical_assignment(self):
        rng = np.random.default_rng(172)
        data = {k:pd.DataFrame(rng.uniform(.1,1.,size=(34,24)))
                for k in ("implied_volatility_call_60","implied_volatility_put_60","cap","vwap","leg","opinion")}
        data["industry"] = np.repeat([1,2,3],8)
        code = stock_tree("leg","opinion",window=12)
        estimate = evaluate(code,data)
        def ranks(mat):
            return mat.argsort(axis=1).argsort(axis=1)/(mat.shape[1]-1) - .5
        joint = ranks((data["implied_volatility_call_60"]-data["implied_volatility_put_60"]).values)
        joint += ranks(data["leg"].values)
        other = ranks(data["opinion"].values)
        x = np.stack([joint+other,joint*other],axis=2)
        large = ranks(data["cap"].values)>0
        prices = data["vwap"].values
        for asset in range(24):
            gram = np.diag([.1,.0125])
            rhs = np.array([.001,0.])
            for t in range(22,34):
                s = t-7
                subset = large[s] == large[s,asset]
                block = x[s,subset]
                target = ranks((prices[t-1]/prices[t-6]).reshape(3,8)).ravel()[subset]
                gram += block.T @ block/(len(block)*12)
                rhs += block.T @ target/(len(target)*12)
            expected = x[-1,asset] @ np.linalg.solve(gram,rhs)
            self.assertAlmostEqual(expected,estimate.iloc[-1,asset],places=10)
        data["vwap"].iloc[-1] *= np.arange(1,25)
        data["cap"].iloc[-7:] *= np.arange(1,25)
        np.testing.assert_allclose(evaluate(code,data).values[-1],estimate.values[-1],atol=1e-12)

    def test_feasible_models(self):
        for p,x,k in itertools.product(*features(),["cross","contrast"]):
            body,base,meta = make_pair(p,x,20,5,252,"cap",k)
            self.assertLessEqual(inspect_request(body)["operatorCount"],64)
            self.assertEqual(body["settings"],base["settings"])
            self.assertIn("group_neutralize(",body["regular"])
            self.assertNotIn("group_neutralize(",base["regular"])
            self.assertEqual(meta["style"],k)
        pool = proposals({"ticket":"start"}, {}, 15)
        skipped = {detail_key(x["request"]):str(i) for i,x in enumerate(pool)}
        new = proposals({"ticket":"start"},skipped,15)
        self.assertTrue(all(detail_key(x["request"]) not in skipped for x in new))


if __name__ == "__main__":
    unittest.main()
