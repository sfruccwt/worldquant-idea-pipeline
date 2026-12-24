"""Reconstruct predictions directly from historical stock records and regression normal equations."""
import unittest
from itertools import product
import numpy as np
import pandas as pd

from brain_formula_preflight import operator_count
from discovery_search import detail_key
from ml_contrast import proposals, scoring, context, inputs, pair
from test_slopes import rank, evaluate


def reference(data,duration,h,day):
    price=rank(data["a"])-.5
    other=rank(data["b"]).fillna(.5)-.5
    state=2*rank(data["g"]).fillna(.5)-1
    initial=.008*(price+other)
    delta=price-other
    xq,xy=[],[]
    def regressors(i):
        return np.column_stack([delta.iloc[i],delta.iloc[i]*state.iloc[i]])
    for s in range(day-h-2-duration+1,day-h-1):
        relative=data["vwap"].iloc[s+h+1]/data["vwap"].iloc[s+1]
        group=relative.groupby(data["industry"])
        y=(group.rank()-1)/(group.transform("count")-1)-.5
        err=(y-initial.iloc[s]).to_numpy()
        features=regressors(s)
        use=np.isfinite(err)&np.all(np.isfinite(features),axis=1)
        x=features[use]
        xq.append(x.T@x/len(x))
        xy.append(x.T@err[use]/len(x))
    gram=np.mean(xq,axis=0)+.04*np.eye(2)
    target=np.mean(xy,axis=0)
    w=np.linalg.solve(gram,target)
    base=initial.iloc[day].to_numpy()
    return {"fixed":base,"pooled":base+regressors(day)[:,0]*target[0]/gram[0,0],
            "adaptive":base+regressors(day)@w}


class ContrastTests(unittest.TestCase):
    def test_delayed_industry_rank_and_interaction(self):
        rng=np.random.default_rng(245)
        data={k:pd.DataFrame(rng.uniform(1,11,(70,69))) for k in ("a","b","g","vwap")}
        data.update(industry=np.repeat([0,1,2],23),is_nan=np.isnan)
        for j,k in enumerate(("a","b","g","vwap")):
            data[k].iloc[j::4,3*j:3*j+5]=np.nan
        day=60
        for h in (3,10):
            estimates=reference(data,16,h,day)
            self.assertGreater(np.nanstd(estimates["adaptive"]-estimates["pooled"]),1.e-6)
            for mode,target in estimates.items():
                formula=scoring("a","b","g",h,16,mode)
                np.testing.assert_allclose(evaluate(formula,data).iloc[day],target,atol=1.e-11)
                later=data["vwap"].copy()
                later.iloc[day:]=rng.uniform(0,18,later.iloc[day:].shape)
                np.testing.assert_allclose(evaluate(formula,dict(data,vwap=later)).iloc[day],target,atol=1.e-11)

    def test_matched_proposals_and_operators(self):
        for group,kind in product(inputs(),context()):
            req,ref,meta=pair(group,inputs()[group][0],3,5,504,kind,"adaptive")
            self.assertLessEqual(operator_count(req["regular"]),64)
            self.assertEqual(req["settings"],ref["settings"])
            self.assertEqual(req["settings"]["testPeriod"],"P1Y")
            self.assertIn("learnerror",req["regular"])
            self.assertNotIn("learnerror",ref["regular"])
        trial=dict(ticket="example")
        queue=proposals(trial,{})
        self.assertEqual(len({detail_key(o["request"]) for o in queue}),len(queue))
        for a,b in zip(queue[:16:2],queue[1:16:2]):
            self.assertEqual(a["controlCode"],b["controlCode"])
            self.assertEqual(a["ml"]["family"],b["ml"]["family"])
            self.assertTrue(a["ml"]["pairedStart"] and b["ml"]["pairedStart"])
        first,skip=queue[0],queue[17]
        ctrl=detail_key(dict(first["request"],regular=first["controlCode"]))
        old=detail_key(skip["request"])
        again=proposals(trial,{old:"prior",ctrl:"control"})
        self.assertEqual(again[0]["priorControl"],"control")
        self.assertNotIn(old,{detail_key(o["request"]) for o in again})


if __name__=="__main__":
    unittest.main()
