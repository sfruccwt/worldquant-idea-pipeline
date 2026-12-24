"""Check the date mapping, cross-sectional estimation and grouped portfolio with generated histories."""
import json
import unittest

import numpy as np
import pandas as pd
from ml_listed import (ListedPanel, listed_fit, listed_inputs, listed_target, listed_weights,
                       listed_periods, listed_select, listed_pairs, requested_columns, study_listed)


class LocalMarket:
    def __init__(self):
        self.dates=pd.bdate_range("2013-12-30","2023-01-04")
        self.rows=len(self.dates)
        self.names=218
        self.sent=[]

    def get_data_field(self,name):
        assert name.startswith("TOP")
        return name

    def get_data_frame(self,name,region,delay,universe,dates):
        assert (region,delay,universe)==("TWN",1,"TOP500")
        assert dates==[(">","2013-12-31"),("<","2023-01-01")]
        self.sent.append(name)
        i,j=np.indices((self.rows,self.names))
        if name=="TOP500":
            data=(i+3*j)%17!=0
        elif name=="TOP100":
            data=(i+j)%3==0
        elif name in ("industry","sector"):
            data=(j+i//80)%8
        else:
            rng=np.random.default_rng(sum(map(ord,name)))
            data=rng.normal(0,.01,(self.rows,self.names))
            if name!="returns":
                data+=10.
        return pd.DataFrame(data,index=self.dates)


def make_reader(skip=()):
    r=ListedPanel(LocalMarket(),"TWN")
    for name in requested_columns("TWN"):
        if name not in skip:
            r.read(name)
    return r


class ListedTests(unittest.TestCase):
    def test_universe_and_fallback(self):
        r=make_reader(("TOP100","industry","assets","cashflow_op","anl4_afv4_eps_mean"))
        self.assertEqual(r.evidence["returns"]["first"],"2014-01-01")
        self.assertLess(r.evidence["returns"]["last"],"2023-01-01")
        b=listed_inputs(r)
        self.assertEqual(b["group"],"sector")
        self.assertEqual(b["smallName"],"turnover_proxy")
        self.assertEqual(set(b["X"]),{"pressure","quiet","reversal","momentum"})
        self.assertFalse(b["active"][:64].any())
        self.assertFalse((b["small"]&~b["active"]).any())
        with self.assertRaises(ValueError):
            r.read("returns")
        r.frames["returns"].loc[pd.Timestamp("2024-01-01")]=0.
        with self.assertRaises(ValueError):
            listed_inputs(r)

    def test_mature_ridge(self):
        rng=np.random.default_rng(1517)
        n,m,h,w,t=75,160,5,19,48
        x,z,r=rng.normal(0,.3,(3,n,m)).astype(np.float32)
        r[::7,::12]=np.nan
        codes=rng.integers(1,5,(n,m))
        valid=rng.random((n,m))>.06
        b=dict(r=r,codes=codes,active=valid)
        label,seen=listed_target(b,h)
        coef=listed_fit(x,z,label,seen,h,w)
        answer=np.eye(2)*.02
        rhs=np.zeros(2)
        for s in range(t-w-h-1,t-h-1):
            end=s+h+1
            y=pd.Series(r[s+2:end+1].sum(axis=0)).where(valid[end])
            order=y.rank(pct=True)-.5
            target=order-order.groupby(codes[end]).transform("mean")
            use=target.notna().to_numpy()&valid[s]
            np.testing.assert_array_equal(seen[s],use)
            np.testing.assert_allclose(label[s,use],target[use],atol=1.e-6)
            left=np.column_stack([x[s,use],z[s,use]]).astype(float)
            answer+=left.T@left/(w*use.sum())
            rhs+=left.T@target[use].to_numpy()/(w*use.sum())
        np.testing.assert_allclose([coef["left"][t],coef["right"][t]],np.linalg.solve(answer,rhs),atol=1.e-6)
        r[t:]=rng.normal(0,.9,(n-t,m))
        modified=listed_fit(x,z,*listed_target(b,h),h,w)
        for name in coef:
            np.testing.assert_allclose(coef[name][:t+1],modified[name][:t+1],atol=1.e-10)

    def test_weight_totals_and_missing_future(self):
        rng=np.random.default_rng(714)
        active=rng.random((75,130))>.02
        codes=rng.integers(1,5,active.shape)
        x=rng.normal(size=active.shape)
        b=dict(active=active,codes=codes,small=active)
        w=listed_weights(b,x,False)
        np.testing.assert_allclose(abs(w).sum(axis=1),2,atol=1.e-6)
        for k in range(1,5):
            np.testing.assert_allclose(np.where(codes==k,w,0).sum(axis=1),0,atol=1.e-6)
        self.assertFalse(w[~active].any())
        x[52:]=0
        np.testing.assert_array_equal(w[:52],listed_weights(b,x,False)[:52])

    def test_early_choice(self):
        r=make_reader()
        b=listed_inputs(r)
        train,validation=listed_periods(b)
        self.assertLess(b["dates"][2:][train][-1],b["dates"][:-2][validation][0])
        records,selected=listed_select(b,listed_target(b),train)
        r.frames["returns"].loc["2019":]=-.03*r.frames["returns"].loc["2019":]
        result=study_listed(r)
        self.assertEqual(result["training"],records)
        self.assertEqual(result["selected"],selected)
        self.assertEqual(set(selected),set(listed_pairs()))
        self.assertEqual(result["small"],"TOP100")
        self.assertEqual(len(result["byMonth"]["data"]),48)
        self.assertEqual(len(result["stats"]),42)
        json.dumps(result,allow_nan=False)


if __name__=="__main__":
    unittest.main()
