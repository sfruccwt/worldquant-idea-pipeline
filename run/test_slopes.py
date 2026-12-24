"""Recompute a two-state stock regression and check the history used for each prediction."""
import unittest
from itertools import product

import numpy as np
import pandas as pd

from ml_slopes import designs, slopes, pair, proposals
from ml_attribution import learned_note
from discovery_search import detail_key
from discovery_book import decompose
from brain_formula_preflight import operator_count


def rank(frame):
    return (frame.rank(axis=1)-1).div(frame.count(axis=1)-1,axis=0)


def evaluate(formula, panel):
    def group_mean(frame, scalar, market):
        assert market == 0 and scalar == 1
        return frame.fillna(0).mul(0).add(frame.mean(axis=1),axis=0)

    def group_rank(frame, sector):
        return pd.concat([rank(frame.loc[:,sector==s]) for s in set(sector)],axis=1).sort_index(axis=1)

    def condition(mask, yes, no):
        return pd.DataFrame(np.where(mask,yes,no),index=mask.index,columns=mask.columns)

    env = dict(panel, rank=rank, ts_backfill=lambda v,n:v.ffill(limit=n-1), group_mean=group_mean, group_rank=group_rank, market=0,
               if_else=condition, ts_mean=lambda a,w:a.rolling(w,min_periods=1).mean(),
               ts_delay=lambda a,n:a.shift(n))
    chunks = formula.split(";\n")
    for statement in chunks[:-1]:
        name,rhs = statement.split(" = ")
        env[name]=eval(rhs,{"__builtins__":{}},env)
    return eval(chunks[-1],{"__builtins__":{}},env)


def reference(panel):
    # Row 60 has last completed label 59. Horizon 3 starts row 56, using the row 55 stock.
    seq = rank(panel["f"].rolling(3,min_periods=1).mean())+rank(panel["g"].rolling(8,min_periods=1).mean())-1
    prior = 0*seq.fillna(0)
    if "implied_volatility_call_30" in panel:
        skew=panel["implied_volatility_call_30"] - panel["implied_volatility_put_30"]
        prior=.008*(rank(skew.ffill(limit=4))-.5)
    price = panel["p"].to_numpy()
    membership = rank(panel["u"]).to_numpy()
    seq = seq.where(np.isfinite(membership)).to_numpy()
    observations = []
    for s in range(36,56):
        raw=price[s+4]/price[s+1]
        y=np.full(len(raw),np.nan)
        for k in set(panel["industry"]):
            take=panel["industry"]==k
            pct=pd.Series(raw[take])
            y[take]=(pct.rank()-1)/(pct.count()-1)-.5
        y -= prior.iloc[s].to_numpy()
        ids=np.isfinite(seq[s]+y)
        size=ids.sum()
        pair=[]
        for group in (membership[s]<.5,membership[s]>=.5):
            active=group & ids
            x=seq[s,active]
            pair.append([x @ y[active]/size,x @ x/size])
        observations.append(pair)
    cov,energy=np.mean(observations,axis=0).T
    pooled=cov.sum()/(energy.sum()+.02)
    by_group=(cov+.035*pooled)/(energy+.035)
    payoff=prior.iloc[-1].to_numpy()
    return payoff+pooled*seq[-1],payoff+by_group[(membership[-1]>=.5).astype(int)]*seq[-1]


class SlopeTests(unittest.TestCase):
    def test_exact_reconstruction_with_changing_groups(self):
        rng=np.random.default_rng(929)
        panel={k:pd.DataFrame(rng.standard_normal((61,63))) for k in ["f","g","u"]}
        panel["industry"]=np.repeat(np.arange(3),21)
        panel["p"]=pd.DataFrame(rng.uniform(20,23,size=panel["f"].shape))
        panel["u"].iloc[::2,:4]=np.nan
        panel["p"].iloc[::5,8:11]=np.nan
        baseline,group=reference(panel)
        for separate,truth in [(False,baseline),(True,group)]:
            expr=slopes("f","g","u","p",3,8,3,20,separate)
            pred=evaluate(expr,panel).iloc[-1].to_numpy()
            np.testing.assert_allclose(pred,truth,atol=1e-12)
            later=panel["p"].copy()
            later.iloc[-1]=rng.uniform(111,302,size=63)
            np.testing.assert_allclose(evaluate(expr,dict(panel,p=later)).iloc[-1],truth,atol=1e-12)
        self.assertGreater(np.nanstd(group-baseline),1e-5)
        panel["implied_volatility_call_30"]=pd.DataFrame(rng.uniform(.2,.4,(61,63)))
        panel["implied_volatility_put_30"]=pd.DataFrame(rng.uniform(.2,.4,(61,63)))
        panel["implied_volatility_call_30"].iloc[38:46,:4]=np.nan
        base,local=reference(panel)
        for separate,expected in [(True,local),(False,base)]:
            code=slopes("f","g","u","p",3,8,3,20,separate,30)
            np.testing.assert_allclose(evaluate(code,panel).iloc[-1],expected,atol=1e-12)

    def test_sign_switch_is_learned(self):
        rng=np.random.default_rng(223)
        size=80
        f=pd.DataFrame(rng.normal(size=(130,size)))
        state=pd.DataFrame(np.tile(np.arange(size),(130,1)))
        cond=rank(state)>=.5
        rel=(rank(f)-.5)*np.where(cond,1,-1)
        price=(1+.03*rel.shift(2).fillna(0)).cumprod()
        panel=dict(f=f,g=f,u=state,p=price,industry=np.zeros(size))
        model=evaluate(slopes("f","g","u","p",1,1,1,100,True),panel).iloc[-1]
        for take,sign in [(cond.iloc[-1],1),(~cond.iloc[-1],-1)]:
            self.assertGreater(sign*model[take].corr(rank(f).iloc[-1,take.to_numpy()]),.999)

    def test_each_design_and_its_control(self):
        for family,f,g,z,price in designs():
            for x,y,b in product(f,g,z):
                term=30 if family.startswith("timing_") else None
                model,base,meta=pair(family,x,y,b,price,5,21,5,504,term)
                self.assertEqual(model["settings"],base["settings"])
                self.assertLessEqual(operator_count(model["regular"]),64)
                self.assertEqual(meta["splitBy"],b[1])
                self.assertNotIn("highfit",base["regular"])
                self.assertIn("highfit",model["regular"])
                self.assertEqual(model["regular"].split(";\ntopflag")[0],base["regular"].rsplit(";\n",1)[0])
        first=proposals(dict(ticket="abc"),{},20)
        self.assertEqual(first,proposals(dict(ticket="abc"),{},20))
        self.assertNotEqual(first,proposals(dict(ticket="xzy"),{},20))
        old={detail_key(j["request"]):str(i) for i,j in enumerate(first)}
        new=proposals(dict(ticket="abc"),old,20)
        self.assertFalse(any(detail_key(j["request"]) in old for j in new))
        labels=[j["ml"]["family"] for j in new if j["ml"]["pairedStart"]]
        self.assertCountEqual(labels,[b[0] for b in designs()])

    def test_attribution_names_model_and_counterfactual(self):
        dates=pd.bdate_range("2018","2022-12-30")
        frame=pd.DataFrame(np.random.default_rng(67).normal(size=(len(dates),2)),index=dates)
        for j in proposals(dict(ticket="abc"),{},6):
            note=dict(**decompose(frame),sources=[dict(alpha="cmp")],paired=dict(original=frame[1].sum()))
            summary=learned_note(note,frame,j["ml"])
            self.assertIn(j["ml"]["splitBy"],summary)
            self.assertIn("共同斜率",summary)
            self.assertEqual(note["comparisonType"],"pooled_slope")


if __name__ == "__main__":
    unittest.main()
