"""Verify the return path, missing outcomes, date ordering and selection on generated stock data."""
import json
import unittest
import numpy as np
import pandas as pd
from ml_path import (demean_groups, learn_path, path_target, path_earned, peer_codes,
                     path_features, study_path)


class PathTests(unittest.TestCase):
    def test_industry_centering(self):
        codes=peer_codes(pd.DataFrame([["a","b","a","b",None],["c","c","d",None,"d"]]))
        x=np.array([[1.,2.,3.,4.,6.],[-1.,2.,0.,4.,np.nan]])
        mask=np.ones_like(codes,dtype=bool)
        mask[0,1]=False
        expected=[[-1.,0,1.,0,0],[-1.5,1.5,0,0,0]]
        np.testing.assert_allclose(demean_groups(x,codes,mask),expected)

    def test_first_and_last_weight(self):
        data=np.zeros((10,4))
        data[1]=[1.,3.,-1.,-2.]
        data[2,0]=.02
        data[6,1]=.02
        data[7,1]=.2
        base=dict(returns=data,groups=np.ones_like(data,dtype=int),
                  universe=np.ones_like(data,bool),active=np.ones_like(data[:-2],bool))
        early,_,_=path_target(base,"early")
        flat,_,_=path_target(base,"flat")
        late,_,_=path_target(base,"late")
        self.assertGreater(early[0,0],early[0,1])
        self.assertEqual(flat[0,0],flat[0,1])
        self.assertLess(late[0,0],late[0,1])
        x=pd.Series(data[2:7,1])
        self.assertAlmostEqual(2*x.mean()-x.dot(np.arange(1,6))/15,x.dot(np.arange(5,0,-1))/15)

    def test_rolling_stock_gradient(self):
        rng=np.random.default_rng(135)
        r=rng.normal(0,.012,(105,230))
        x=rng.uniform(-.5,.5,r[:-2].shape)
        base=dict(returns=r.copy(),groups=np.ones_like(r,dtype=int),X=dict(foo=x),
                  universe=np.ones_like(r,dtype=bool),active=np.ones_like(x,dtype=bool))
        day,w=89,60
        for kind,h in (("early",5),("flat",5),("late",5),("first",1)):
            beta=learn_path(base,kind,w)["foo"]
            weights={"early":[5,4,3,2,1],"flat":[1]*5,"late":[1,2,3,4,5],"first":[1]}[kind]
            moments=[]
            for s in range(day-h-1-w,day-h-1):
                y=pd.Series(np.average(r[s+2:s+2+h],axis=0,weights=weights)).rank(pct=True)
                moments.append(np.mean(x[s]*(y-y.mean())))
            self.assertAlmostEqual(beta[day],np.mean(moments),8)
            altered=r.copy()
            altered[day:]*=-1
            second=learn_path(dict(base,returns=altered),kind,w)["foo"]
            np.testing.assert_array_equal(beta[:day+1],second[:day+1])
            self.assertNotEqual(beta[day+1],second[day+1])

    def test_returns_do_not_change_exposures(self):
        x=np.array([[-1.,0.,1.],[-1.,0.,1.]])
        f=np.array([[.001,np.nan,.004],[np.nan,0.,.004]])
        base=dict(future=f,groups=np.ones((4,3),int),active=np.ones_like(x,bool))
        report=path_earned(base,x)
        np.testing.assert_allclose(report["bp"],[30,40])
        np.testing.assert_allclose(report["missing"],[0,.5])
        np.testing.assert_allclose(report["turn"],0)

    def test_training_choices_and_report(self):
        class Generated:
            def __init__(self):
                self.evidence={}
                self.dates=pd.bdate_range("2014-01-01","2022-12-31")
                self.rand=np.random.default_rng(1351)

            def members(self):
                return pd.DataFrame(1,index=self.dates,columns=range(251))

            def get_data_frame(self,name):
                if name=="industry":
                    raise ValueError("Missing field industry")
                if name=="sector":
                    return self.members().mul(0)+np.arange(251)%12
                values=self.rand.normal(0,.02,(len(self.dates),251))
                if name!="returns":
                    values+=2
                return pd.DataFrame(values,index=self.dates)
        result=study_path(Generated())
        json.dumps(result,allow_nan=False)
        self.assertEqual("sector",result["grouping"])
        self.assertEqual(result["monthCount"],48)
        self.assertEqual(set(result["candidates"]),set(path_features()))
        self.assertLess(result["selectionThrough"],"2019")
        self.assertGreaterEqual(result["evaluateFrom"],"2019")
        self.assertLess(result["evaluateThrough"],"2023")
        chosen=result["candidates"][result["chosen"]]["worst"]
        for rule in result["candidates"].values():
            self.assertLessEqual(rule["worst"],chosen)
        s=result["stats"]
        self.assertAlmostEqual(s["above_late"]["mean"],s["early"]["mean"]-s["late"]["mean"])
        self.assertEqual(result["observed"]["early"]["live"],result["evaluationDates"])


if __name__=="__main__":
    unittest.main()
