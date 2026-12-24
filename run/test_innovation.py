"""Numerical checks for prediction timing, label membership, group neutrality and earnings."""
import json
import unittest
import numpy as np
import pandas as pd

from ml_innovation import (innovation_fit, origin_bins, innovation_legs, innovation_base,
                           innovation_score, innovation_groups, study_innovations)


class Histories:
    def __init__(self):
        self.days=pd.bdate_range("2014-01-01","2022-12-31")
        self.n=228
        self.evidence={}

    def members(self):
        i,j=np.indices((len(self.days),self.n))
        return pd.DataFrame((i+j)%23!=0,index=self.days)

    def get_data_frame(self,name):
        if name=="industry":
            return pd.DataFrame(np.broadcast_to(np.arange(self.n)%7,(len(self.days),self.n)),index=self.days)
        if name=="sector":
            raise ValueError("Missing field sector")
        rng=np.random.default_rng(sum(map(ord,name)))
        x=rng.normal(0,.01,(len(self.days),self.n))
        if name!="returns":
            x+=2.
        return pd.DataFrame(x,index=self.days)


class InnovationTests(unittest.TestCase):
    def test_no_cross_bin_positions(self):
        b=innovation_base(Histories())
        self.assertEqual(b["group"],"industry")
        members=b["active"]
        self.assertFalse(members[:63].any())
        self.assertFalse((b["small"]&~members).any())
        g=origin_bins(b["anchor"],members)
        self.assertTrue(np.array_equal(g==0,~members))
        for values in b["X"].values():
            self.assertTrue((values[~members]==0).all())
            for j in (73,285,610,1594):
                totals=np.bincount(g[j],weights=values[j])
                self.assertLess(np.abs(totals).max(),1.e-6)

    def test_latest_usable_return(self):
        rng=np.random.default_rng(814)
        c=rng.lognormal(.05,.1,size=(91,224))
        anchor=rng.normal(.0,.003,c.shape)
        x=rng.normal(0,.1,c.shape)
        m=np.ones(c.shape,dtype=bool)
        m[:,::19]=False
        m[::3,1]=False
        base=dict(close=c,anchor=anchor,X=dict(trading=x,revision=x),active=m)
        h,window,t=5,24,80
        weights=innovation_fit(base,h,window)
        xy,xx=[],[]
        for s in range(t-h-1-window,t-h-1):
            end=s+h+1
            valid=m[s]&m[end]
            ratios=pd.Series(c[end]/c[s+1]).where(m[end])
            y=ratios.rank(pct=True).to_numpy()-.5-anchor[s]
            xy.append(np.mean(x[s,valid]*y[valid]))
            xx.append(np.mean(x[s,valid]**2))
        for k,a in (("trading",.005),("revision",.02)):
            self.assertAlmostEqual(weights[k][t],np.mean(xy)/(np.mean(xx)+a),7)
        changed=c.copy()
        changed[t:]=changed[t:,::-1]
        result=innovation_fit(dict(base,close=changed),h,window)
        np.testing.assert_array_equal(result["trading"][:t+1],weights["trading"][:t+1])
        self.assertNotEqual(result["trading"][t+1],weights["trading"][t+1])
        pure,fixed=innovation_score(base,weights,["trading","revision"])
        np.testing.assert_allclose(pure[t],x[t]*(weights["trading"][t]+weights["revision"][t]),rtol=1.e-6)
        np.testing.assert_allclose(fixed[t],x[t]*(1+1/np.sqrt(12)))

    def test_missing_returns_and_trade_timing(self):
        z=np.array([[1.,-1.,1.,-1.]]*12)
        future=np.zeros_like(z)
        future[2]=[.02,.01,np.nan,-.01]
        m=np.ones(z.shape,dtype=bool)
        base=dict(r=future,inside=m,codes=np.array([[1,1,2,2]]*12))
        r=innovation_legs(base,z)
        self.assertAlmostEqual(r["missing"][0],.25)
        self.assertAlmostEqual(r["buy"][0],100)
        self.assertAlmostEqual(r["sell"][0],0)
        self.assertEqual(r["bp"][1:].sum(),0)
        self.assertAlmostEqual(r["turn"].sum(),0)
        z[4:]=-1*z[4:]
        r=innovation_legs(base,z,decay=3)
        self.assertEqual(r["live"][4],False)
        self.assertTrue(r["live"][5])

    def test_paired_calendar_and_signs(self):
        q=study_innovations(Histories())
        json.dumps(q,allow_nan=False)
        self.assertLess(q["trainThrough"],"2019")
        self.assertGreaterEqual(q["firstValid"],"2019")
        self.assertLess(q["lastValid"],"2023")
        table=pd.DataFrame(**q["byMonth"])
        self.assertEqual(table.shape,(48,43))
        self.assertEqual(set(q["profiles"]),set(innovation_groups()))
        for name in q["profiles"]:
            np.testing.assert_allclose(table[name+"_buy"]+table[name+"_sell"],
                                       table[name+"_pure"],atol=1.1e-7)
            gap=table[name+"_add"]-table["anchor"]
            self.assertAlmostEqual(q["stats"][name+"_above_anchor"]["mean"],gap.mean())
            self.assertAlmostEqual(q["stats"][name+"_vs_fixed"]["mean"],
                                   table[name+"_pure"].mean()-table[name+"_fixed"].mean())


if __name__=="__main__":
    unittest.main()
