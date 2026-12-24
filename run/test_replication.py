"""Check paired local calendars and the timing of both stock-level regression targets."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from brain_formula_preflight import operator_count
from ml_replication import arms, by_market, contrasts, inventory, markets, transferable
from test_slopes import rank, evaluate


def reference(data, day, target):
    x = rank((data["vwap"]/data["close"]).rolling(3).mean())-.5
    z = rank(-data["returns"].rolling(3).sum())-.5
    gram, payoff = [], []
    for s in range(day-7-377,day-6):
        values = (1+data["returns"].iloc[s+2:s+7]).prod(axis=0,min_count=5)
        if target=="return":
            y = values-values.mean()
        else:
            y = (values.rank()-1)/(values.count()-1)-.5
        obs = np.column_stack([x.iloc[s],z.iloc[s],y])
        obs = obs[np.isfinite(obs).all(axis=1)]
        matrix = obs.T@obs/len(obs)
        gram.append(matrix[:2,:2])
        payoff.append(matrix[:2,2])
    beta = np.linalg.solve(np.mean(gram,axis=0)+.015*np.eye(2),np.mean(payoff,axis=0))
    return np.column_stack([x.iloc[day],z.iloc[day]])@beta


class ReplicationTests(unittest.TestCase):
    def test_windows_labels_and_newer_prices(self):
        rng=np.random.default_rng(1029)
        size=(400,38)
        data=dict(returns=pd.DataFrame(rng.normal(0,.02,size)),close=pd.DataFrame(rng.uniform(5,60,size)),
                  ts_product=lambda x,w:x.rolling(w).apply(np.prod,raw=True),
                  ts_sum=lambda x,w:x.rolling(w).sum(),normalize=lambda x:x.sub(x.mean(axis=1),axis=0))
        data["vwap"]=data["close"]*rng.normal(1,.01,size)
        data["returns"].iloc[17::13,[5,12,25]]=np.nan
        day=393
        for target in ("percentile","return"):
            code=transferable(target)
            pred=evaluate(code,data).iloc[day]
            np.testing.assert_allclose(pred,reference(data,day,target),atol=1e-12)
            future={k:v.copy() if isinstance(v,pd.DataFrame) else v for k,v in data.items()}
            future["returns"].iloc[day+1:]=.7
            future["close"].iloc[day+1:]=1
            np.testing.assert_allclose(pred,evaluate(code,future).iloc[day],atol=1e-12)

    def test_admitted_fields_and_same_settings(self):
        rows={"returns":{"type":"MATRIX"},"close":{"type":"MATRIX"},"vwap":{"type":"MATRIX"}}
        scope=dict(menu={},fields={})
        for i,r in enumerate(["EUR","KOR","CHN"]):
            scope["menu"][r]=dict(delay=[1] if i<2 else [0],neutralization=["INDUSTRY"],universe=["TOP"])
            scope["fields"][r]=dict(universe="TOP",definitions=rows if i!=1 else dict(rows,vwap={"type":"VECTOR"}))
        plan=markets(scope)
        self.assertEqual(plan,{"USA":"TOP3000","EUR":"TOP"})
        batch=arms(plan)
        self.assertEqual(len(batch),10)
        for r in plan:
            jobs={j["arm"].split("_")[1]:j["request"] for j in batch if j["arm"].startswith(r+"_")}
            self.assertEqual(len(set(contrasts(jobs))),8)
            for j in jobs.values():
                self.assertEqual(j["settings"],jobs["fixed"]["settings"])
                self.assertEqual(j["settings"]["region"],r)
                self.assertEqual(j["settings"]["testPeriod"],"P1Y")
                self.assertLessEqual(operator_count(j["regular"]),64)

    def test_calendars(self):
        def series(start,end):
            idx=pd.bdate_range(start,end)
            return pd.Series(np.ones(len(idx)),index=idx)
        eur=series("2016-01-04","2021-12-30")
        asia=series("2015-01-01","2022-12-20")
        panel=dict(EUR_pressure=eur,EUR_fixed=eur.iloc[1:],ASI_fixed=asia,KOR_fixed=asia.iloc[:50])
        out=by_market(panel,lambda data:len(pd.concat(data,axis=1,join="inner")))
        self.assertEqual(out["EUR"],len(eur)-1)
        self.assertEqual(out["ASI"],len(asia))
        self.assertTrue(out["KOR"]["incomplete"])

    def test_boundary_and_account(self):
        def row(name,day,market="EUR"):
            return dict(id=name,author="me",regular=dict(code="r"),type="REGULAR",
                        dateCreated="2026-12-"+day+"T00:00:00+00:00",settings=dict(region=market,delay=1))
        def reply(rows,more=True):
            return dict(status=200,at="2026-12-24T00:00:00+00:00",body=dict(results=rows,next=more))
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)/"research-r2-B-one"
            d.mkdir()
            items=iter([reply([row("a","23"),row("b","22")]),
                        reply([row("b","22"),row("c","22"),row("s","15","USA")])])
            out=inventory(d,{},"me",lambda url:next(items))
            self.assertEqual({r["id"] for r in out["rows"]},{"a","b","c"})
            e=Path(tmp)/"research-r2-B-two"
            e.mkdir()
            update=inventory(e,{},"me",lambda url:reply([row("d","23"),row("a","23"),row("b","22")]))
            self.assertEqual({r["id"] for r in update["rows"]},{"a","b","c","d"})
            with self.assertRaises(ValueError):
                inventory(e,{},"them",lambda url:None)


if __name__=="__main__":
    unittest.main()
