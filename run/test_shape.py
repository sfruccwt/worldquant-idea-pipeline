"""Check historical row alignment, interpolation and the independent comparison on synthetic stocks."""
import unittest
import numpy as np
import pandas as pd

from ml_shape import inputs, curve, arms, contrasts, direction_arms, direction_contrasts
from ml_panel import inspect_request, SETTINGS
from ml_study import compare


def rank(x):
    return (x.rank(axis=1)-1).div(x.count(axis=1)-1,axis=0)


def simulate(expr, stock, vwap):
    def clip_sd(x,std):
        mu,sig=x.mean(axis=1),x.std(axis=1,ddof=0)
        return x.clip(lower=mu-std*sig,upper=mu+std*sig,axis=0)
    env = dict(feature=stock, vwap=vwap, industry=0, rank=rank, abs=abs,
               winsorize=clip_sd,group_neutralize=lambda x,_:x.sub(x.mean(axis=1),axis=0),
               ts_mean=lambda x,n:x.rolling(n,min_periods=1).mean(),
               normalize=lambda x:x.sub(x.mean(axis=1),axis=0), group_rank=lambda x,_:rank(x),sign=np.sign,
               ts_delay=lambda x,n:x.shift(n))
    statements=expr.split(";\n")
    for row in statements[:-1]:
        name,rhs=row.split(" = ")
        env[name]=eval(rhs,{"__builtins__":{}},env)
    return eval(statements[-1],{"__builtins__":{}},env)


class ShapeTests(unittest.TestCase):
    def test_same_as_three_conditional_means(self):
        rng=np.random.default_rng(1728)
        x=pd.DataFrame(rng.standard_normal((67,36)))
        prices=pd.DataFrame(rng.uniform(80.,110.,size=x.shape))
        z=rank(x).to_numpy()-.5
        weights=np.stack([np.abs(z)-z, 1-2*np.abs(z), np.abs(z)+z],axis=2)
        y=(rank(prices/prices.shift(5))-.5).to_numpy()
        past=weights[40:60]
        fit=(past*y[46:66,:,None]).mean(axis=(0,1))/(past.mean(axis=(0,1))+.02)
        ratios=prices.to_numpy()[46:66]/prices.to_numpy()[41:61]-1
        mu=ratios.mean(axis=1,keepdims=True)
        sd=ratios.std(axis=1,keepdims=True)
        clipped=np.clip(ratios,mu-3*sd,mu+3*sd)
        rel=clipped-clipped.mean(axis=1,keepdims=True)
        gains=(past*rel[:,:,None]).mean(axis=(0,1))/(past.mean(axis=(0,1))+.02)
        baseline=(.5-z[-1])*fit[0]+(.5+z[-1])*fit[2]
        for form,expect in [("learned",weights[-1]@fit),("line",baseline),("fixed",z[-1]),
                            ("relative",weights[-1]@gains)]:
            code=curve("feature",5,20,form)
            got=simulate(code,x,prices)
            np.testing.assert_allclose(got.iloc[-1],expect,atol=1e-12)
            altered=x.copy()
            altered.iloc[60:66]*=-1
            price2=prices.copy()
            price2.iloc[-1]=np.arange(x.shape[1])+10.
            np.testing.assert_allclose(simulate(code,altered,price2).iloc[-1],expect,atol=1e-12)

    def test_can_find_middle_winners(self):
        rng=np.random.default_rng(12)
        x=pd.DataFrame(rng.normal(size=(100,51)))
        win=.4-(rank(x)-.5).abs()
        vwap=(1+.05*win.shift(2).fillna(0)).cumprod(axis=0)
        shape=simulate(curve("feature",1,60,"learned"),x,vwap)
        fixed=simulate(curve("feature",1,60,"fixed"),x,vwap)
        self.assertGreater(shape.iloc[-1].corr(win.iloc[-1]),.999)
        self.assertLess(abs(fixed.iloc[-1].corr(win.iloc[-1])),1e-8)

    def test_direction_arms(self):
        batch = direction_arms()
        self.assertEqual(len(batch),12)
        codes = {item["arm"]:item["request"]["regular"] for item in batch}
        self.assertEqual(len(set(codes.values())),12)
        self.assertEqual(len(list(direction_contrasts(codes))),12)
        x = pd.DataFrame(np.random.default_rng(234).normal(size=(100,41)))
        price = (1-.03*rank(x).shift(6).fillna(0)).cumprod(axis=0)
        raw = "ts_mean(avg_vwap_to_last_price_ratio, 5)"
        got = {k:simulate(code.replace(raw,"feature"),x,price).iloc[-1]
               for k,code in codes.items() if k.startswith("interval_")}
        np.testing.assert_allclose(got["interval_fixed"],-got["interval_reverse"])
        np.testing.assert_allclose(got["interval_sign"],got["interval_reverse"])
        self.assertLess(got["interval_line"].corr(got["interval_fixed"]),-.999)

    def test_all_arms_and_pairing(self):
        for entries in inputs().values():
            for expression,_ in entries:
                for form in ("learned","line","relative","fixed"):
                    body=dict(type="REGULAR",settings=SETTINGS,regular=curve(expression,5,378,form))
                    self.assertFalse(inspect_request(body)["errors"])
        plan=arms(dict(ticket="test"))
        self.assertEqual(plan,arms(dict(ticket="test")))
        self.assertEqual(len(plan),4*len(inputs()))
        dates=pd.bdate_range("2017-01-01","2022-12-30")
        rng=np.random.default_rng(12)
        curves={row["arm"]:pd.Series(rng.normal(size=len(dates)),index=dates) for row in plan}
        for values in curves.values():
            values.drop(values.loc["2020-03"].index,inplace=True)
            values.loc["2020-05"]=0
        report=compare(curves)
        self.assertEqual(len(list(contrasts(curves))),4*len(inputs()))
        self.assertEqual(len(report["validation"]["paired"]),4*len(inputs()))
        self.assertLess(report["validation"]["through"],"2023")
        first=next(iter(report["validation"]["paired"].values()))
        self.assertEqual(first["days"],first["lagAdjusted"]["days"])
        self.assertLess(first["nonzeroDays"],first["days"])
        self.assertEqual(first["weeks"],len(set(values.loc["2020":].index.to_period("W-FRI"))))


if __name__ == "__main__":
    unittest.main()
