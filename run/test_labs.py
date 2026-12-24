"""Synthetic-only trials for as-of features, selective missingness and fitted leaves."""
import unittest
import numpy as np
import pandas as pd
from ml_labs import evaluate_panel, lagged_panel, tail_weights, train_tree, predict_tree


class Fields:
    def __init__(self):
        self.date = pd.bdate_range("2016-01-01", "2023-01-31")
        self.arrays = {}
        rnd = np.random.default_rng(402)
        shape = (len(self.date),320)
        p = rnd.uniform(-1,1,shape).astype("f")
        self.arrays["returns"] = rnd.normal(0, .01, shape).astype("f")
        self.arrays["returns"][2:] += np.where(p[:-2]>.5, .036, -.007)
        self.arrays.update(close=np.full(shape,100.,dtype="f"), vwap=100+p,
                           low=np.full(shape,99.,dtype="f"),high=np.full(shape,101.,dtype="f"),
                           volume=rnd.uniform(1.,100.,size=shape).astype("f"))
    def get_data_frame(self, name):
        return pd.DataFrame(self.arrays[name], index=self.date)


class LabsTests(unittest.TestCase):
    def test_informative_leaf_and_ties(self):
        x=np.linspace(-.5,.5,1000)[:,None]
        y=np.where(x[:,0]>.2,.4,-.1)
        model=train_tree(x,y,np.ones(len(x))/len(x),["pressure"])
        _,pred=predict_tree(model,x)
        np.testing.assert_allclose(pred,y,atol=1e-5)
        w=tail_weights(np.array([0.,1.,1.,1.]),1)
        np.testing.assert_allclose(w,[0,1/3,1/3,1/3])

    def test_date_purge_and_prediction(self):
        f=Fields()
        values=lagged_panel(f)
        report=evaluate_panel(*values)
        self.assertLess(report["lastTrainLabel"],report["firstValidation"])
        self.assertLess(report["lastValidationLabel"],"2023")
        self.assertEqual(report["treeHigh"]["path"][0][0],"pricePressure")
        self.assertGreater(report["dateMean"]["treeSpread"],100)
        self.assertGreater(report["dateMean"]["treeLiquidBp"],100)
        self.assertIn("treeVsFixed",report["meanSE4Bp"])
        self.assertAlmostEqual(report["dateMean"]["treeVsFixed"],report["dateMean"]["treeSpread"]-report["dateMean"]["fixedSpread"],places=3)
        self.assertTrue(0 <= report["dateMean"]["treeChange"] <= 1)
        f.arrays["returns"][f.date.year==2023,:]=10
        self.assertEqual(evaluate_panel(*lagged_panel(f)),report)

    def test_aggregate_reconciliation(self):
        f=Fields()
        result=evaluate_panel(*lagged_panel(f))
        frame=pd.DataFrame(**result["byDate"])
        self.assertTrue((frame["through"]<"2023").all())
        self.assertEqual(len(frame),result["validationDates"])
        self.assertEqual(sum(n["count"] for n in result["treeLeaves"]),result["trainPairs"])
        for method in ("fixed","tree","ridge","trainLeaves"):
            diff=frame[method+"LongBp"]-frame[method+"ShortBp"]
            np.testing.assert_allclose(diff,frame[method+"Spread"],atol=2e-6)
            self.assertAlmostEqual(diff.mean(),result["dateMean"][method+"Spread"],places=3)
        hi=result["treeHigh"]["id"]
        self.assertAlmostEqual(result["treeLeaves"][hi]["excessBp"],
                               result["dateMean"]["trainLeavesLongBp"],places=3)

    def test_only_confirmed_inputs_available(self):
        f=Fields()
        f.arrays={k:v for k,v in f.arrays.items() if k in ("volume","returns")}
        report=evaluate_panel(*lagged_panel(f))
        self.assertEqual(report["info"]["liquidity"],"tradingVolume")
        self.assertEqual(report["info"]["reference"],["loss3"])
        self.assertIn("fixedSpread",report["dateMean"])

    def test_training_choices_frozen_before_validation(self):
        f=Fields()
        with self.assertRaises(ValueError):
            lagged_panel(f,stride=2)
        first=evaluate_panel(*lagged_panel(f))
        f.arrays["returns"][f.date.year>=2019,:] *= -1
        alt=evaluate_panel(*lagged_panel(f))
        for key in ("treeHigh","treeLow","ridge","trainPairs"):
            self.assertEqual(first[key],alt[key])
        self.assertNotEqual(first["dateMean"]["treeSpread"],alt["dateMean"]["treeSpread"])

    def test_forecast_universe_does_not_use_future_returns(self):
        f=Fields()
        membership=pd.DataFrame(True,index=f.date,columns=range(320))
        membership.iloc[63,10]=False
        x,y,actual,u,_,_,_=lagged_panel(f,membership)
        self.assertFalse(u[0,10])
        self.assertTrue(u[0,11])
        raw=f.arrays["returns"]
        raw[64,11]+=5
        raw[65,12]=np.nan
        x1,y1,actual1,u1,_,_,_=lagged_panel(f,membership)
        np.testing.assert_array_equal(u[0],u1[0])
        for k in x:np.testing.assert_array_equal(x[k][0],x1[k][0])
        self.assertEqual(actual[0,11],actual1[0,11])
        self.assertTrue(np.isnan(actual1[0,12]))
        self.assertTrue(u1[0,12])


if __name__ == "__main__":
    unittest.main()
