"""Match the borrow-bucket split and ridge slope with direct synthetic stock calculations."""
import unittest
import numpy as np
import pandas as pd

from brain_formula_preflight import operator_count
from discovery_search import detail_key
from ml_issuer import (borrowing_inputs, cross_issuer_code, issuer_arms, issuer_contrasts,
                       observed_arms, observed_contrasts)
from test_slopes import rank


def simulated():
    rng=np.random.default_rng(4739)
    d={x:pd.DataFrame(rng.lognormal(0,.5,(106,179))) for x in
       ("vwap","close","implied_volatility_call_30","implied_volatility_put_30",
        "cap","mean_loan_rate","anl4_afv4_eps_mean")}
    d["industry"]=pd.DataFrame(rng.integers(0,4,d["close"].shape))
    d["anl4_afv4_eps_mean"].iloc[:,::13]=np.nan
    d["implied_volatility_put_30"].iloc[:,::23]=np.nan
    return d


def parse(code,d,exclude_missing=False):
    def mean(x,w,g):
        if type(g) is int:
            return x.fillna(0).mul(0).add(x.mean(axis=1),axis=0)
        values=pd.DataFrame([x.iloc[i].groupby(g.iloc[i]).transform("mean") for i in range(len(x))])
        return values.where(x.notna()) if exclude_missing else values
    def by_group(x,g):
        def calc(i):
            local=x.iloc[i].groupby(g.iloc[i])
            return (local.rank()-1)/(local.transform("count")-1)
        return pd.DataFrame([calc(i) for i in range(len(x))])
    def add(*xs,filter=False):
        return sum(x.fillna(0) if filter and hasattr(x,"fillna") else x for x in xs)
    env=dict(d,market=0,is_nan=np.isnan,vec_avg=lambda x:x,group_mean=mean,rank=rank,NaN=np.nan,true=True,
             bucket=lambda x,buckets:sum((x>=float(t)).astype(float) for t in buckets.split(",")).where(x.notna()),
             group_rank=by_group,add=add,ts_delta=lambda x,h:x.diff(h),
             ts_mean=lambda x,h:x.rolling(h,min_periods=1).mean(),ts_delay=lambda x,h:x.shift(h),
             if_else=lambda x,a,b:pd.DataFrame(np.where(x,a,b)),ts_backfill=lambda x,h:x.ffill(limit=h-1))
    lines=code.split(";\n")
    for line in lines[:-1]:
        key,expr=line.split(" = ")
        env[key]=eval(expr,{"__builtins__":{}},env)
    return eval(lines[-1],{"__builtins__":{}},env),env


def reference(d,s,h):
    def pct(x):
        return (x.rank()-1)/(x.count()-1)
    fee=pct(d["mean_loan_rate"].iloc[s-9:s+1].mean())
    groups=np.searchsorted(np.arange(1,10)/10,fee,side="right")
    size=d["cap"].iloc[s]
    upper=size>size.groupby(groups).transform("median")
    gap=pct((d["implied_volatility_call_30"]-d["implied_volatility_put_30"]).iloc[s])-.5
    other=gap.where(~upper).groupby(groups).transform("mean").where(
        upper,gap.where(upper).groupby(groups).transform("mean"))
    x=(pct(other)-.5).where(gap.notna())
    p=pct((d["vwap"]/d["close"]).iloc[s-2:s+1].mean())-.5
    revision=pct((d["anl4_afv4_eps_mean"].iloc[s]-d["anl4_afv4_eps_mean"].iloc[s-63])/d["close"].iloc[s])
    base=.008*(p+.5*(revision.fillna(.5)-.5))
    if s+h+1>=len(d["vwap"]):
        return other,x,base,None
    move=d["vwap"].iloc[s+1+h]/d["vwap"].iloc[s+1]
    y=move.groupby(d["industry"].iloc[s+1+h]).transform(pct)-.5
    return other,x,base,y-base


class IssuerTests(unittest.TestCase):
    def test_other_side_and_maturity(self):
        d=simulated()
        t,h,w=99,5,22
        code=cross_issuer_code("mean_loan_rate","other",h=h,w=w)
        score,env=parse(code,d)
        other,x,base,_=reference(d,t,h)
        np.testing.assert_allclose(env["oppositeval"].iloc[t],other,atol=1.e-12)
        xy,xx=[],[]
        for s in range(t-h-1-w,t-h-1):
            _,q,_,err=reference(d,s,h)
            xy.append((q*err).mean())
            xx.append(q.pow(2).mean())
        target=base+np.mean(xy)*x/(.02+np.mean(xx))
        np.testing.assert_allclose(score.iloc[t],target,atol=1.e-12)
        change=d["vwap"].copy()
        change.iloc[t+1:]=1000
        updated,_=parse(code,dict(d,vwap=change))
        np.testing.assert_allclose(updated.iloc[t],target,atol=1.e-12)

    def test_masks_and_controls(self):
        d=simulated()
        rule=lambda k:parse(cross_issuer_code("mean_loan_rate",k,w=22),d)[0].iloc[-1]
        start=rule("start")
        for k in ("other","fixed","direct","own"):
            score=rule(k)
            self.assertTrue(score.isna().equals(start.isna()))
            self.assertGreater((score-start).std(),1.e-9)

    def test_all_cases(self):
        batch=issuer_arms()
        self.assertEqual(len(borrowing_inputs())*5,len(batch))
        self.assertEqual(len({detail_key(j["request"]) for j in batch}),len(batch))
        self.assertEqual(len(list(issuer_contrasts([j["arm"] for j in batch]))),4*len(borrowing_inputs()))
        for j in batch:
            self.assertLessEqual(operator_count(j["request"]["regular"]),64)
            self.assertEqual(j["request"]["settings"],batch[0]["request"]["settings"])

    def test_nonmissing_counts(self):
        d=simulated()
        t,h,w=99,5,22
        field="mean_loan_rate"
        old,env=parse(cross_issuer_code(field,"other",w=w),d)
        actual,new=parse(cross_issuer_code(field,"other",w=w,observed=True),d)
        np.testing.assert_allclose(new["oppositeval"],env["oppositeval"],atol=1.e-12)
        self.assertTrue((new["hasquote"]==0).any().any())
        np.testing.assert_allclose(actual.iloc[t],old.iloc[t],atol=1.e-12)
        clean,_=parse(cross_issuer_code(field,"coverage",observed=True),d)
        np.testing.assert_allclose(clean.iloc[t],env["startval"].iloc[t],atol=1.e-12)
        other,x,_,_=reference(d,t,h)
        np.testing.assert_allclose(other,new["oppositeval"].iloc[t],atol=1.e-12)
        np.testing.assert_allclose(x,new["sourceval"].iloc[t],atol=1.e-12)

    def test_empty_half(self):
        d=simulated()
        k="implied_volatility_put_30"
        d[k]=d[k].mask(d["cap"].rank(axis=1,pct=True)>.3)
        d["cap"]=pd.DataFrame(np.tile(np.arange(d[k].shape[1])+1,(len(d[k]),1)))
        d[k].iloc[:,45:]=np.nan
        _,env=parse(cross_issuer_code("mean_loan_rate","start",observed=True),d)
        self.assertTrue(env["oppositeval"].iloc[-1].isna().any())
        self.assertTrue(env["startval"].iloc[-1][env["oppositeval"].iloc[-1].isna()].isna().all())

    def test_diagnostic_arms(self):
        rows=observed_arms()
        self.assertEqual(len({detail_key(x["request"]) for x in rows}),12)
        self.assertEqual(len(list(observed_contrasts([x["arm"] for x in rows]))),10)
        for x in rows:
            code=x["request"]["regular"]
            self.assertLessEqual(operator_count(code),64)
            self.assertNotIn("NaN",code)
            if x["arm"].endswith("_coverage"):
                self.assertNotIn("oppositeval",code)
            else:
                self.assertIn("group_mean(smallmask, 1, bucketval)",code)
                self.assertIn("group_mean(largemask, 1, bucketval)",code)

    def test_missing_input_and_missing_output(self):
        d=simulated()
        field="mean_loan_rate"
        old,_=parse(cross_issuer_code(field,"start"),d,exclude_missing=True)
        corrected,_=parse(cross_issuer_code(field,"start",observed=True),d,exclude_missing=True)
        reference,_=parse(cross_issuer_code(field,"start"),d)
        self.assertTrue(old.isna().all().all())
        self.assertGreater(int(corrected.notna().sum().sum()),100)
        np.testing.assert_allclose(corrected,reference,atol=1.e-12)
