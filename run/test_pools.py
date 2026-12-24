"""Check joint fits, time separation and both deployable routes without stock records."""
from copy import deepcopy
from itertools import combinations, product
import unittest

import numpy as np
import pandas as pd

from brain_formula_preflight import operator_count
from discovery_search import detail_key
from ml_attribution import learned_note
from ml_margin import families, unpack_margin
from ml_pools import interleave, estimate, joint_request, constant_response, proposals
from ml_trial import second_reference
from test_slopes import rank


def tape():
    keys=[k for branch in families() for k in branch]
    n=len(keys)
    rng=np.random.default_rng(2015)
    rows=[]
    tri=np.triu_indices(n)
    for i in range(4):
        raw=rng.normal(size=(n,n))
        risk=raw.T@raw/n+np.eye(n)
        sample=dict(pool="liquid" if i%2 else "all",period="fit" if i<2 else "check",
                    samples=160000,days=700 if i<2 else 480,
                    xy=rng.uniform(.0003,.001,n).tolist(),risk=risk[tri].tolist())
        if i<2:
            age=rng.normal(size=(n,n))
            sample["gram"]=(age.T@age/n+np.eye(n))[tri].tolist()
            sample["shift"]=np.diag(rng.uniform(.7,1.5,n))[tri].tolist()
        rows.append(sample)
    return dict(blocks=rows,keys=keys,decay=12)


def expression(req,d):
    env=dict(d,rank=rank,ts_delay=lambda k,h:k.shift(h),
             ts_mean=lambda x,n:x.rolling(n,min_periods=1).mean(),
             add=lambda x,y,filter=False:x.fillna(0)+y if filter else x+y,
             true=True,if_else=lambda cond,x,y:x.where(cond,y))
    parts=req["regular"].split(";\n")
    for row in parts[:-1]:
        name,bod=row.split(" = ")
        env[name]=eval(bod,{"__builtins__":{}},env)
    return eval(parts[-1],{"__builtins__":{}},env)


class PoolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.input=tape()
        cls.origin=dict(source=dict(cycle=1,executor="sample",version="saved"),days=[700,700])
        cls.first=proposals(dict(ticket="one"),{},cls.origin,cls.input)

    def test_joint_stationarity(self):
        keys,rows=unpack_margin(self.input)
        for spec in self.first[:16:2]:
            fit=spec["ml"]["fit"]
            support=fit["support"]
            ids=[keys.index(k) for k in support]
            a,b=[np.asarray([fit[arm][k] for k in support]) for arm in ("full","liquid")]
            ix=np.ix_(ids,ids)
            var=.5*sum(z["gram"][ix].diagonal() for z in rows[:2])
            for u,v,z in ((a,b,rows[0]),(b,a,rows[1])):
                g=z["gram"][ix]
                derivative=g@u-z["xy"][ids]+.15*g.diagonal()*u+var*(u-v)
                for k,w in (("risk",1.),("shift",.5)):
                    m=z[k][ix]
                    derivative+=w*g.trace()/m.trace()*(m@u)
                np.testing.assert_allclose(derivative,0,atol=1.e-12)
            np.testing.assert_allclose([fit["shared"][k] for k in support],(2*a+b)/3)
            self.assertGreater(fit["criterion"],0)

    def test_selection_cannot_change_fitted_weights(self):
        keys,rows=unpack_margin(self.input)
        support=self.first[0]["ml"]["support"]
        first=estimate(keys,rows,support)
        new=deepcopy(rows)
        new[2]["xy"]*=-10.
        changed=estimate(keys,new,support)
        for name in ("full","liquid","shared"):
            self.assertEqual(first[name],changed[name])
        self.assertNotEqual(first["criterion"],changed["criterion"])

    def test_implemented_weight_for_each_stock(self):
        rng=np.random.default_rng(29)
        d={k:pd.DataFrame(rng.lognormal(0,.8,(55,52))) for k in
           ("volume","vwap","close","cap","cashflow_op","implied_volatility_call_20","implied_volatility_put_20")}
        d["cashflow_op"].iloc[::4,3:15]=np.nan
        d["volume"].iloc[::3,:5]=np.nan
        keys=["close_liquid","cash","skew"]
        profile=dict(support=keys,full=dict(zip(keys,[.01,-.02,.012])),liquid=dict(zip(keys,[.004,.009,-.008])))
        profile["shared"]={k:(2*profile["full"][k]+profile["liquid"][k])/3 for k in keys}
        for t in (31,44,53):
            def r(x):
                return ((x.rank()-1)/(x.count()-1)-.5).fillna(0)
            q=r(d["volume"].iloc[t-20:t].mean()*d["close"].iloc[t])
            z=3*q*r((d["vwap"].iloc[t-2:t+1]/d["close"].iloc[t-2:t+1]).mean())
            f=r(d["cashflow_op"].iloc[t]/d["cap"].iloc[t])
            s=r(d["implied_volatility_call_20"].iloc[t]-d["implied_volatility_put_20"].iloc[t])
            a=(.01*z-.02*f+.012*s)/.02
            b=(.004*z+.009*f-.008*s)/.02
            for mode in ("smooth","gate","common","fixed"):
                req=joint_request(profile,mode)
                score=expression(req,d).iloc[t]
                if mode=="smooth":
                    desired=a+(b-a)*(q+.5)**2
                elif mode=="gate":
                    desired=a.where(q<=1/6,b)
                elif mode=="common":
                    desired=(2*a+b)/3*.02/max(abs(x) for x in profile["shared"].values())
                else:
                    desired=z+f+s
                np.testing.assert_allclose(score,desired,atol=1.e-9)

    def test_mixed_sign_opening(self):
        def item(i,x,y,z):
            return dict(i=i,shared=dict(x=x,y=y,z=z))
        a=item(0,1.,1.,1.)
        b=item(1,-1.,1.,1.)
        c=item(2,1.,1.,-1.)
        d=item(3,.4,.6,.7)
        extra=item(4,-.1,.1,-.2)
        def order(xs):
            return [r["i"] for r in interleave(xs)]
        self.assertEqual(order([c,extra,a,d,b]),[0,2,3,4,1])
        self.assertEqual(order([b,c]),[1,2])
        self.assertEqual(order([d,a]),[3,0])
        self.assertEqual(order([]),[])

    def test_opening_and_controls(self):
        rows=self.first
        self.assertEqual(len(rows),150)
        self.assertEqual(len({detail_key(r["request"]) for r in rows}),150)
        self.assertEqual(sum(r["ml"]["fitSingle"] for r in rows),16)
        for a,b in zip(rows[::2],rows[1::2],strict=True):
            self.assertEqual(a["controlCode"],b["controlCode"])
            self.assertEqual(a["ml"]["fit"],b["ml"]["fit"])
            self.assertEqual(second_reference(a["ml"]),constant_response(b["ml"]))
        history={detail_key(rows[0]["request"]):"done",detail_key(constant_response(rows[2]["ml"])):"other"}
        rest=proposals(dict(ticket="one"),history,self.origin,self.input)
        self.assertNotIn(rows[0]["ml"]["family"],[z["ml"]["family"] for z in rest])
        self.assertEqual(rest[0]["ml"]["priorExtra"],"other")
        self.assertEqual(rest[1]["ml"]["priorExtra"],"other")
        self.assertNotEqual(rest[:16],proposals(dict(ticket="two"),history,self.origin,self.input)[:16])

    def test_exclude_short_return_reversal(self):
        keys,rows=unpack_margin(self.input)
        self.assertTrue({"move","move_volume"}.issubset(keys))
        from ml_pools import enumerate_groups
        chosen=enumerate_groups(keys,rows)
        self.assertGreater(len(chosen),0)
        for entry in chosen:
            self.assertNotIn("move",{name.split("_")[0] for name in entry["support"]})
        for plan in self.first:
            self.assertNotIn("move",{name.split("_")[0] for name in plan["ml"]["support"]})

    def test_legal_groups(self):
        for groups in combinations(families(),3):
            for q in product(*groups):
                if len({k.split("_")[0] for k in q})!=3 or any(k.split("_")[0]=="move" for k in q):
                    continue
                model=dict(support=q,full=dict(zip(q,[1.,-.2,.23])),liquid=dict(zip(q,[-.13,.7,-.16])))
                for mode in ("gate","smooth"):
                    self.assertLessEqual(operator_count(joint_request(model,mode)["regular"]),64)

    def test_attribution(self):
        idx=pd.bdate_range("2014-01-02","2022-12-30")
        pnl=pd.DataFrame(np.random.default_rng(98).normal(size=(len(idx),2)),index=idx)
        for row in self.first[:2]:
            report=dict(paired=dict(original=0.),total=0.,amounts=[0.],beta=[1.],
                        sources=[dict(alpha="control")],unexplained=0.)
            txt=learned_note(report,pnl,row["ml"])
            self.assertIn("全池和活跃池",txt)
            self.assertIn("三项正向等权",txt)
            self.assertEqual(report["comparisonType"],"coupled_pool_"+row["ml"]["mode"])
            self.assertAlmostEqual(report["stockStudySplit"]["validation"]["total"],
                                   (pnl[0]-pnl[1]).loc["2019":].sum())
