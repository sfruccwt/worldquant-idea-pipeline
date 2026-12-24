"""Synthetic reference for the supervised kernel score, including unreleased labels."""
import unittest
from itertools import product
import numpy as np
import pandas as pd

from ml_component import blocks, design, proposals, pair
from discovery_search import detail_key
from brain_formula_preflight import inspect_request, operator_count


def simulate(code, panel):
    def rank(v):
        return (v.rank(axis=1)-1).div(v.count(axis=1)-1,axis=0)

    def g_rank(v, mat):
        return pd.concat([rank(v.loc[:,mat==k]) for k in np.unique(mat)],axis=1).sort_index(axis=1)

    env = dict(panel,rank=rank,group_rank=g_rank, sign=np.sign, is_nan=pd.isna,
               if_else=lambda c,x,y:y.mask(c,x),ts_delay=lambda v,n:v.shift(n),
               normalize=lambda v:v.sub(v.mean(axis=1),axis=0),
               ts_mean=lambda v,n:v.rolling(n,min_periods=1).mean(),
               ts_product=lambda v,n:v.rolling(n).apply(np.prod,raw=True))
    chunks = code.split(";\n")
    for statement in chunks[:-1]:
        key,value = statement.split(" = ")
        env[key] = eval(value,{"__builtins__":{}},env)
    return eval(chunks[-1],{"__builtins__":{}},env)


class ComponentTests(unittest.TestCase):
    def test_deployable_combinations(self):
        for family,*axes in blocks():
            for entries in axes:
                for item in entries:
                    self.assertIsInstance(item[0],str)
            extreme=max(product(*axes),key=lambda inputs:sum(operator_count(a) for a,b in inputs))
            for t in ("close","vwap"):
                for y in ("rank","class"):
                    fitted,fixed,meta=pair(family,extreme,5,504,t,y)
                    self.assertLessEqual(inspect_request(fitted)["operatorCount"],64)
                    self.assertEqual(fitted["settings"],fixed["settings"])
                    self.assertNotIn("ts_delay(",fixed["regular"])
                    self.assertIn("normalize(",fitted["regular"])
                    self.assertEqual(meta["target"],t)
        first=proposals({"ticket":"abc"},{},20)
        marked=[r["ml"]["family"] for r in first if r["ml"]["pairedStart"]]
        self.assertEqual(set(marked),{r["ml"]["family"] for r in first})
        self.assertEqual(len(marked),len(set(marked)))
        self.assertEqual(first,proposals({"ticket":"abc"},{},20))
        self.assertNotEqual(first,proposals({"ticket":"xyz"},{},20))
        past={detail_key(v["request"]):str(i) for i,v in enumerate(first)}
        new=proposals({"ticket":"abc"},past,15)
        self.assertFalse(any(detail_key(v["request"]) in past for v in new))

    def test_identity_with_past_stocks_weighted_by_similarity(self):
        rng = np.random.default_rng(711)
        fields = [(c,c) for c in ("feat1","feat2","feat3","feat4")]
        data={c:pd.DataFrame(rng.standard_normal((40,28))) for c,_ in fields}
        data["feat1"].iloc[::3,0:2]=np.nan
        data["industry"]=np.repeat(np.arange(4),7)
        data["vwap"]=pd.DataFrame(rng.uniform(20,23,size=(40,28)))
        data["returns"]=data["vwap"].pct_change()

        def rank(v):
            return (v.rank(axis=1)-1).div(v.count(axis=1)-1,axis=0)-.5

        x = np.stack([rank(data[c]).fillna(0).values for c,_ in fields],axis=2)
        w,h=18,5
        for basis,label in product(["close","vwap"],["class","rank"]):
            with self.subTest(basis=basis,label=label):
                code=design(fields,h,w,basis,label,True)
                values=simulate(code,data)
                truth=np.zeros(28)
                for end in range(39-w,39):
                    s=end-h-1
                    ratio=(data["vwap"].iloc[end]/data["vwap"].iloc[s+1]).values.reshape(4,7)
                    y=rank(pd.DataFrame(ratio)).values.ravel()
                    if label=="class":
                        y=np.sign(y)
                    similarity = x[-1] @ x[s].T
                    truth += similarity@y/(28*w)
                np.testing.assert_allclose(values.iloc[-1].values,truth,atol=1e-10)
                changed={k:v.copy() for k,v in data.items()}
                for c in ("returns","vwap"):
                    changed[c].iloc[-1,:]=rng.standard_normal(28)
                for c,_ in fields:
                    changed[c].iloc[-h-2:-1,:]=rng.standard_normal((h+1,28))
                np.testing.assert_allclose(simulate(code,changed).iloc[-1],truth,atol=1e-10)

    def test_label_reversal_changes_prediction_and_not_the_control(self):
        rng=np.random.default_rng(105)
        inputs=[(str(c),str(c)) for c in ("fa","fb","fc","fd")]
        m={c:pd.DataFrame(rng.normal(size=(50,40))) for c,_ in inputs}
        m["industry"]=np.repeat(np.arange(4),10)
        m["returns"]=.01*m["fa"].shift(2)
        for learn in (True,False):
            expr=design(inputs,1,32,"close","rank",learn)
            base=simulate(expr,m).iloc[-1]
            anti=simulate(expr,dict(m,returns=-m["returns"])).iloc[-1]
            if learn:
                self.assertGreater(base.rank().corr(m["fa"].iloc[-1].rank()),.94)
                np.testing.assert_allclose(base,-anti,atol=1e-9)
            else:
                np.testing.assert_allclose(base,anti,atol=1e-9)


if __name__=="__main__":
    unittest.main()
