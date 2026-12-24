"""Check the online residual correction and its ablation in synthetic cross sections."""
import unittest
from itertools import product

import numpy as np
import pandas as pd

from ml_residual import inputs, pair, pressures, proposals, regression
from ml_attribution import learned_note
from discovery_book import decompose
from discovery_search import detail_key
from brain_formula_preflight import operator_count


def rank(values):
    return (values.rank(axis=1)-1).div(values.count(axis=1)-1,axis=0)


def predict(code, data):
    def group_rank(values, group):
        return pd.concat([rank(values.loc[:,group==g]) for g in np.unique(group)],axis=1).sort_index(axis=1)

    def broadcast_mean(frame, unit, country):
        assert unit == 1 and country == 0
        return frame.mul(0).fillna(0).add(frame.mean(axis=1),axis=0)

    namespace = dict(data,market=0,rank=rank,abs=abs,group_rank=group_rank,group_mean=broadcast_mean,
                     if_else=lambda x,y,z:z.mask(x,y),NaN=np.nan,is_nan=pd.isna,
                     ts_delay=lambda x,n:x.shift(n),ts_mean=lambda x,n:x.rolling(n,min_periods=1).mean())
    statements = code.split(";\n")
    for line in statements[:-1]:
        name, value = line.split(" = ")
        namespace[name] = eval(value,{"__builtins__":{}},namespace)
    return eval(statements[-1],{"__builtins__":{}},namespace)


class CurveTests(unittest.TestCase):
    def test_realizable_pairs_and_history(self):
        for fam,raw in inputs().items():
            for x,p in product(raw,pressures()):
                model,fixed,meta=pair(fam,x,p,20,5,378)
                self.assertLessEqual(operator_count(model["regular"]),64)
                self.assertEqual(model["settings"],fixed["settings"])
                self.assertNotIn("outcome",fixed["regular"])
                self.assertIn(x[0],fixed["regular"])
                self.assertEqual(x[1],meta["features"])
        first=proposals(dict(ticket="a"),{},40)
        self.assertEqual(first,proposals(dict(ticket="a"),{},40))
        self.assertNotEqual(first,proposals(dict(ticket="b"),{},40))
        self.assertEqual(len({detail_key(j["request"]) for j in first}),40)
        self.assertEqual({r["ml"]["form"] for r in first if r["ml"]["pairedStart"] and
                          "avg_vwap_to_last_price_ratio" in r["request"]["regular"]},{"line","curve"})
        original=first[0]
        baseline=dict(original["request"],regular=original["controlCode"])
        control=proposals(dict(ticket="a"),{detail_key(baseline):"control"},2)
        self.assertEqual(control[0]["priorControl"],"control")
        blocked={detail_key(j["request"]):"history" for j in first}
        new=proposals(dict(ticket="a"),blocked,40)
        self.assertFalse(any(detail_key(j["request"]) in blocked for j in new))
        groups=[j["ml"]["family"] for j in new if j["ml"]["pairedStart"]]
        self.assertCountEqual(groups,list(inputs())*2)
        for fam in inputs():
            learned=[j for j in new if j["ml"]["family"]==fam and j["ml"]["pairedStart"]]
            self.assertEqual({j["ml"]["form"] for j in learned},{"curve","line"})
            self.assertEqual(len({j["controlCode"] for j in learned}),1)
            self.assertEqual(len({j["ml"]["horizon"] for j in learned}),1)
            self.assertEqual(len({j["ml"]["window"] for j in learned}),1)

    def test_direct_means_and_label_boundaries(self):
        rng=np.random.default_rng(134)
        data={k:pd.DataFrame(rng.normal(size=(61,65))) for k in ("a","b","c")}
        data["vwap"]=pd.DataFrame(rng.uniform(20,23,size=(61,65)))
        data["industry"]=np.repeat(np.arange(5),13)
        data["a"].iloc[::3,4:8]=np.nan
        data["c"].iloc[::4,:2]=np.nan
        data["vwap"].iloc[::5,10:16]=np.nan
        baseline=.008*(rank(data["a"])+rank(data["b"])-1)
        z=(rank(data["c"])-.5).to_numpy()
        mass=np.stack((abs(z)-z,1-2*abs(z),abs(z)+z),axis=2)
        sums=[]
        ratios=data["vwap"]/data["vwap"].shift(5)
        for d in range(40,60):
            target=np.full(65,np.nan)
            for group in range(5):
                ids=data["industry"]==group
                r=ratios.loc[[d],ids]
                target[ids]=rank(r).to_numpy()[0]-.5
            difference=target-baseline.iloc[d-6].to_numpy()
            keep=np.isfinite(difference)&np.isfinite(z[d-6])
            w=mass[d-6,keep]
            sums.append([np.mean(w*difference[keep,None],axis=0),w.mean(axis=0)])
        gain,share=np.mean(sums,axis=0)
        expected=baseline.iloc[-1].to_numpy()+mass[-1]@(gain/(share+.02))
        code=regression("a","b","c",5,20)
        actual=predict(code,data)
        np.testing.assert_allclose(actual.iloc[-1],expected,atol=1e-12)
        ends=gain/(share+.02)
        line=baseline.iloc[-1].to_numpy()+(.5-z[-1])*ends[0]+(.5+z[-1])*ends[2]
        straight=regression("a","b","c",5,20,True,"line")
        np.testing.assert_allclose(predict(straight,data).iloc[-1],line,atol=1e-12)
        bcode=regression("a","b","c",5,20,False)
        initial=predict(bcode,data).iloc[-1]
        np.testing.assert_allclose(initial,baseline.iloc[-1].where(np.isfinite(z[-1])),atol=1e-12)
        self.assertLess(initial.corr(actual.iloc[-1]),.95)
        data["vwap"].iloc[-1]=18.
        for name in ("a","b","c"):
            data[name].iloc[54:60]*=-1
        np.testing.assert_allclose(predict(code,data).iloc[-1],expected,atol=1e-12)

    def test_trading_difference(self):
        dates=pd.bdate_range("2018","2022-12-30")
        rng=np.random.default_rng(66)
        frame=pd.DataFrame(rng.normal(size=(len(dates),2)),index=dates)
        notes=dict(**decompose(frame),sources=[dict(alpha="prior")],paired=dict(original=frame[1].sum()))
        item=proposals(dict(ticket="z"),{},1)[0]
        result=learned_note(notes,frame,item["ml"])
        self.assertIn("两端",result)
        self.assertIn("prior",result)
        self.assertAlmostEqual(notes["tracking"]["volRatio"],(frame[0]-frame[1]).std()/frame[0].std())
        self.assertEqual(notes["tracking"]["oppositeDays"],(frame[0]*frame[1]<0).sum())
        self.assertAlmostEqual(notes["fixedComparison"]["total"]["total"],frame[0].sum()-frame[1].sum())


if __name__ == "__main__":
    unittest.main()
