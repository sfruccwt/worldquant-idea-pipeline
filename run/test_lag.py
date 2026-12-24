"""Synthetic tests of information timing, missing returns, and discovery inside the training period."""
import json
import unittest
import numpy as np
import pandas as pd
from ml_lag import fit_filter, previous, earned, load_days, monthly_record, centered_rank


class LagTests(unittest.TestCase):
    def test_centered_ranks_use_only_current_valid_cross_section(self):
        v=np.tile([5.,5.,4.,1.,-1.],(205,1))
        mask=v>0
        np.testing.assert_allclose(centered_rank(v,mask),np.tile([.375,.375,0,-.25,0],(205,1)))

    def test_training_clock(self):
        rng=np.random.default_rng(7)
        x=rng.uniform(-.5,.5,(38,240))
        z=previous(x,1,5)
        y=.12*x-.24*z
        ok=np.ones_like(x,dtype=bool)
        beta=fit_filter(x,z,y,ok,lookback=20,penalty=.000001)
        self.assertAlmostEqual(beta[0][-1],.12,4)
        self.assertAlmostEqual(beta[1][-1],-.24,4)
        # At row 29 the latest feature date is row 26 and its label is realized at row 28.
        perturbed=y.copy()
        perturbed[27:]*=-1
        changed=fit_filter(x,z,perturbed,ok,lookback=20,penalty=.000001)
        for now,alt in zip(beta,changed):
            np.testing.assert_array_equal(now[:30],alt[:30])
        self.assertNotEqual(beta[0][30],changed[0][30])

    def test_portfolio_precedes_missingness(self):
        x=np.array([[-1.,0.,1.],[-1.,0.,1.]])
        future=np.array([[.001,np.nan,.004],[np.nan,0.,.004]])
        out=earned(x,np.ones_like(x,dtype=bool),future)
        np.testing.assert_allclose(out["bp"],[30,40])
        np.testing.assert_allclose(out["missing"],[0,.5])
        np.testing.assert_allclose(out["turn"],0)

    def test_delays_and_membership(self):
        rng=np.random.default_rng(9)
        dates=pd.bdate_range("2017-04-01",periods=65)
        ret=rng.normal(0.,.01,(65,230))
        data={f:pd.DataFrame(np.ones_like(ret),index=dates) for f in ("close","vwap","volume","TOP3000")}
        data["returns"]=pd.DataFrame(ret,index=dates)
        data["TOP3000"].iloc[0,2]=0
        class Source:
            def members(self):
                return data["TOP3000"]
            def get_data_frame(self,name):
                return data[name]
        base,price,load=load_days(Source())
        self.assertFalse(base["active"][0,2])
        self.assertTrue(np.isnan(base["future"][0,2]))
        self.assertAlmostEqual(base["future"][0,0],ret[2,0],7)
        self.assertEqual(price[0,2],0)
        self.assertEqual(load("volume")[1][0],229)

    def test_locked_choice_and_months(self):
        rng=np.random.default_rng(82)
        dates=pd.bdate_range("2014-01-01","2022-12-29")
        shape=(len(dates)-2,250)
        active=np.ones(shape,dtype=bool)
        x=rng.uniform(-.5,.5,shape).astype("f")
        other=rng.uniform(-.5,.5,shape).astype("f")
        y=previous(x,1,5)+rng.normal(0,.1,shape).astype("f")
        base=dict(dates=dates[:-2],ends=dates[2:],future=.01*y,active=active,
                  target=y,valid=active,liquid=active)
        def load(k):
            if k=="absent":
                raise KeyError(k)
            return (x if k=="today" else other),active.sum(axis=1)
        names={"news":["absent","today","other"]}
        result=monthly_record(base,other,load,names)
        json.dumps(result,allow_nan=False)
        v=result["chosen"]["news"]
        self.assertEqual((v["rule"]["field"],v["rule"]["width"]),("today",5))
        self.assertGreater(v["stats"]["against_current"]["mean"],0.)
        self.assertEqual(result["monthCount"],48)
        self.assertLess(result["selectionThrough"],result["evaluateFrom"])
        self.assertEqual(result["missing"]["absent"],"KeyError")
        changed=base.copy()
        altered=np.where((dates[2:].year>=2019)[:,None],other,y)
        changed.update(target=altered,future=.01*altered)
        after=monthly_record(changed,other,load,names)
        self.assertEqual(result["candidates"],after["candidates"])
        self.assertEqual(v["rule"],after["chosen"]["news"]["rule"])
        self.assertNotEqual(v["stats"],after["chosen"]["news"]["stats"])


if __name__=="__main__":
    unittest.main()
