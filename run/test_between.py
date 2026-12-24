"""Reference implementation of the within/between panel design on generated stock histories."""
import unittest
from unittest.mock import patch
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
import pandas as pd

from ml_between import MODES, arms, contrasts, formula, groups
from ml_study import Study, compare
from test_slopes import rank
from brain_formula_preflight import operator_count
from discovery_search import detail_key


def evaluate(code, panel):
    def grouped(x, weight, group):
        assert weight==1
        if type(group) is int:
            return x.fillna(0).mul(0).add(x.mean(axis=1),axis=0)
        return pd.DataFrame([x.iloc[i].groupby(group.iloc[i]).transform("mean") for i in range(len(x))])

    def sectors(x, sector):
        return pd.concat([rank(x.loc[:,sector==s]) for s in set(sector)],axis=1).sort_index(axis=1)

    def bucket(x, buckets):
        limits = [float(k) for k in buckets.split(",")]
        np.testing.assert_allclose(limits, np.arange(1,10)/10)
        return sum((x>=boundary).astype(float) for boundary in limits).where(x.notna())

    env = dict(panel, rank=rank, ts_backfill=lambda x,n:x.ffill(limit=n-1),
               group_mean=grouped, group_rank=sectors, market=0, bucket=bucket,
               ts_mean=lambda x,n:x.rolling(n,min_periods=1).mean(), ts_delay=lambda x,n:x.shift(n))
    lines = code.split(";\n")
    for line in lines[:-1]:
        name, rhs = line.split(" = ")
        env[name] = eval(rhs,{"__builtins__":{}},env)
    return eval(lines[-1],{"__builtins__":{}},env)


def reference(d, h, window):
    # In the reference, fit the ridge problem by stacking the original rows with date weights.
    p = d["vwap"]
    disp = rank((p/d["close"]).rolling(3,min_periods=1).mean()).to_numpy()-.5
    q = rank((d["implied_volatility_call_30"]-d["implied_volatility_put_30"]).ffill(limit=4)).to_numpy()-.5
    state = rank(d["proxy"]).to_numpy()
    q[~np.isfinite(state+disp)] = np.nan
    m = .008*disp + 0*q
    z = np.full_like(q,np.nan)
    for i,row in enumerate(state):
        for k in range(10):
            subset = (np.minimum(9,np.floor(10*row))==k) & np.isfinite(q[i])
            if subset.any():
                z[i,subset] = q[i,subset].mean()
    x = q-z
    feats,labels = [],[]
    end = len(p)-1-h-2
    for s in range(end-window+1,end+1):
        forward = (p.iloc[s+1+h]/p.iloc[s+1]).to_numpy()
        target = np.full_like(forward,np.nan)
        for sector in np.unique(d["industry"]):
            take = d["industry"]==sector
            vals = pd.Series(forward[take])
            target[take] = (vals.rank()-1)/(vals.count()-1)-.5
        ok = np.isfinite(target+m[s]+x[s]+z[s])
        scale = np.sqrt(ok.sum()*window)
        feats.extend(np.column_stack((x[s,ok],z[s,ok]))/scale)
        labels.extend((target[ok]-m[s,ok])/scale)
    a,b = np.asarray(feats),np.asarray(labels)
    slopes = np.linalg.solve(a.T@a+.01*np.eye(2),a.T@b)
    both = a.sum(axis=1)
    common = (both@b)/(both@both+.02)
    within,between = x[-1]*slopes[0],z[-1]*slopes[1]
    return dict(pressure=m[-1],fixed=m[-1]+.008*q[-1],pooled=m[-1]+common*q[-1],
                split=m[-1]+within+between,within=m[-1]+within,between=m[-1]+between)


class BetweenTests(unittest.TestCase):
    def test_reconstructed_ridge_and_label_timing(self):
        rng=np.random.default_rng(222)
        data={k:pd.DataFrame(rng.uniform(10,20,(47,84))) for k in
              ("vwap","close","proxy","implied_volatility_call_30","implied_volatility_put_30")}
        data["industry"]=np.repeat(np.arange(4),21)
        data["proxy"].iloc[::2,:3]=np.nan
        data["implied_volatility_call_30"].iloc[18:32,:6]=np.nan
        data["vwap"].iloc[::4,::7]=np.nan
        direct = reference(data,5,22)
        for mode in MODES:
            code = formula("proxy",mode,5,22)
            raw = evaluate(code,data).iloc[-1].to_numpy()
            np.testing.assert_allclose(raw,direct[mode],atol=2e-12)
        # Change the current price but keep all current predictors exactly the same.
        for field in ("close","vwap"):
            data[field].iloc[-1,::2] *= 2
        after = evaluate(formula("proxy","split",5,22),data).iloc[-1]
        np.testing.assert_allclose(after,direct["split"],atol=2e-12)

    def test_registered_comparisons(self):
        plans = arms()
        self.assertEqual(len(set(detail_key(plan["request"]) for plan in plans)),len(MODES)*len(groups()))
        self.assertTrue(all(operator_count(plan["request"]["regular"])<=64 for plan in plans))
        self.assertTrue(all(plan["request"]["settings"]["testPeriod"]=="P1Y" for plan in plans))
        dates=pd.bdate_range("2018-01-01","2022-12-30")
        rng=np.random.default_rng(7)
        series={plan["arm"]:pd.Series(rng.normal(size=len(dates)),index=dates) for plan in plans}
        matches = list(contrasts(series))
        self.assertEqual(len(matches),9*len(groups()))
        result = compare(series)
        for k in ("development","validation"):
            self.assertEqual(set(result[k]["paired"]),{a+"-"+b for a,b in matches})

    def test_only_expired_and_already_requested_items(self):
        with TemporaryDirectory() as temp:
            root=Path(temp)
            (root/"past").mkdir()
            (root/"new").mkdir()
            def job(a,stage,owner,seen=True):
                checks=[dict(status=200,at="2000-01-01T01:00:00+00:00",
                             path="/alphas/"+a+"/correlations/prod")] if seen else []
                return dict(alpha=a,stage=stage,detail=dict(author=owner),checks=checks)
            old=[job("done","admitted","own"),job("unknown","expired","other"),
                 job("plain","expired","own",False),job("defer","expired","own"),
                 job("pending","expired","own"),job("third","expired","own")]
            (root/"past"/"results-state.json").write_text(json.dumps(old),encoding="utf-8")
            s=object.__new__(Study)
            s.followup=[]
            s.folder=root/"new"
            s.observe_cycle="1"
            state=dict(B=dict(history=[dict(cycle=1,kind="trial",folder="past")]))
            with patch("ml_study.wq_runtime.load",return_value=state):
                s.prepare_followup("own")
            self.assertEqual([r["alpha"] for r in s.followup],["defer","pending"])

    def test_observe_once_and_stop_on_rate_limit(self):
        with TemporaryDirectory() as temp:
            s=object.__new__(Study)
            s.folder=Path(temp)
            s.binding={"cycle":2}
            s.followup=[dict(path="/test"),dict(path="/next")]
            s.allowed=lambda action: action=="study"
            start=time.time()
            with patch("ml_study.client.api",return_value=dict(status=429,headers={"retry-after":"160"})) as api:
                s.observe()
            api.assert_called_once_with("/test")
            self.assertGreaterEqual(s.next_observation,start+160)
            self.assertFalse(s.followup)
            self.assertEqual(json.loads((s.folder/"later-observation.json").read_text(encoding="utf-8-sig"))[0]["reply"]["status"],429)


if __name__ == "__main__":
    unittest.main()
