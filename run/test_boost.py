"""Synthetic stock responses, timing checks and independent moment calculations."""
import unittest
import json
import numpy as np
import pandas as pd

from ml_boost import (boost_fit, boost_study, stock_panel, training_moments,
                      stock_terms, column, held_column, frozen_models, stock_score)


class ExampleStocks:
    def __init__(self):
        dates=pd.bdate_range("2014-01-01","2022-12-31")
        shape=(len(dates),210)
        rng=np.random.default_rng(4103)
        def f(x):
            return pd.DataFrame(x,index=dates)
        def z():
            return rng.normal(size=shape)
        price=100*np.exp(.2*z())
        option=z()
        spike=z()
        r=.02*z()
        r[2:]+=.009*(option*spike)[:-2]
        self.frames=dict(TOP3000=f(np.ones(shape)),returns=f(r),close=f(price),
            volume=f(np.exp(spike)),vwap=f(price*np.exp(.01*z())),
            industry=f(rng.integers(0,5,size=shape)),sector=f(rng.integers(0,2,size=shape)),
            cap=f(np.exp(z())),cashflow_op=f(z()),implied_volatility_call_20=f(.3+.02*option),
            implied_volatility_put_20=f(np.full(shape,.3)),
            forward_price_20=f(price*(1+.005*z())),forward_price_90=f(price*(1+.01*z())))
        self.frames["TOP3000"].iloc[112]=0
        self.frames["returns"].iloc[22:26,:7]=np.nan

    def get_data_frame(self,name):
        return self.frames[name]

    def members(self):
        return self.frames["TOP3000"]


class BoostTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reader=ExampleStocks()
        cls.panel=stock_panel(cls.reader)
        cls.training=training_moments(cls.panel)

    def test_held_exposure_and_sample_end(self):
        x=self.panel["X"]
        key="skew_volume"
        expected=sum((9-k)*3*x["skew"][220-k]*x["volume"][220-k] for k in range(9))/45
        np.testing.assert_allclose(expected,held_column(x,key,220,221)[0],atol=2.e-7)
        self.assertEqual(self.panel["removed"],1)
        self.assertEqual(self.training["keys"],stock_terms(x))
        d=self.panel["dates"]
        self.assertEqual(self.training["days"][0],sum((d[2:].year==2014)&(np.arange(len(d)-2)>=29)))

    def test_one_training_coefficient(self):
        panel=self.panel
        stats=self.training
        days=np.flatnonzero(((panel["dates"][2:].year==2014)&(np.arange(len(panel["dates"])-2)>=29)))
        direct=[]
        for i in days:
            v=panel["X"]["skew"][i-8:i+1]
            u=panel["X"]["volume"][i-8:i+1]
            x=pd.Series(np.arange(1,10)@(v*u)*3/45)
            y=pd.Series(panel["r"][i+2])
            inside=panel["inside"][i]&panel["active"][i+2]&y.notna().to_numpy()
            sector=pd.Series(panel["codes"][i][inside])
            a=x[inside].reset_index(drop=True)
            b=y[inside].rank(pct=True).reset_index(drop=True)
            a-=a.groupby(sector).transform("mean")
            b-=b.groupby(sector).transform("mean")
            direct.append(((a*b).mean(),(a*a).mean()))
        j=stats["keys"].index("skew_volume")
        calc=np.mean(direct,axis=0)
        np.testing.assert_allclose(calc,[stats["xy"][0,j],stats["gram"][0,j,j]],atol=1.e-8)
        rule=boost_fit(stats,"joint")
        self.assertEqual(rule["steps"][0]["term"],"skew_volume")
        self.assertGreater(rule["terms"]["skew_volume"],0)
        self.assertFalse(any("_" in k for k in boost_fit(stats,"simple")["terms"]))

    def test_weight_on_unfavorable_year(self):
        gram=np.broadcast_to(np.eye(2),(6,2,2))
        xy=np.array([[2.,1.]]*5+[[-1.,1.]])
        stats=dict(keys=["price","quote"],gram=gram,xy=xy)
        self.assertEqual(boost_fit(stats,"mean",1)["steps"][0]["term"],"price")
        self.assertEqual(boost_fit(stats,"joint",1)["steps"][0]["term"],"quote")

    def test_future_does_not_change_fit_or_first_decision(self):
        stats=self.training
        base=self.panel
        earlier=base["dates"]<"2017-01-01"
        changed=dict(base,r=base["r"].copy(),X={k:v.copy() for k,v in base["X"].items()})
        changed["r"][~earlier]=10.
        for v in changed["X"].values():
            v[earlier.sum()+1:]*=-1
        alt=training_moments(changed)
        for k in ("xy","gram","days","samples"):
            np.testing.assert_array_equal(stats[k],alt[k])
        terms=frozen_models(stats)[1]["joint"]
        x=stock_score(base,terms)
        y=stock_score(changed,terms)
        self.assertTrue((x[earlier]==0).all())
        np.testing.assert_array_equal(x[earlier.sum()],y[earlier.sum()])

    def test_portfolio_and_fallback(self):
        reader=ExampleStocks()
        del reader.frames["forward_price_20"]
        summary=boost_study(reader)
        json.dumps(summary,allow_nan=False)
        self.assertNotIn("spot",summary["training"]["keys"])
        self.assertEqual(len(summary["byMonth"]["index"]),48)
        self.assertEqual(len(summary["byMonth"]["columns"]),36)
        from ml_boost_verify import check_boost
        audit=check_boost(summary,summary["byMonth"])
        self.assertEqual(audit["promoteSeparate"],summary["promoteSeparate"])
        self.assertEqual(audit["promote"],summary["promote"])
        for name in ("joint","mean","simple","separate"):
            steps=summary["fit"][name]["steps"]
            self.assertEqual(len(audit["gains"][name]),6)
            self.assertEqual(len(audit["cohortExposure"][name]),6)
            np.testing.assert_allclose(audit["gains"][name],
                [sum(row["gain"][q] for row in steps) for q in range(6)],atol=1.e-12)
        summary["byMonth"]["data"][0][0]+=1.
        with self.assertRaises(AssertionError):
            check_boost(summary,summary["byMonth"])
        for values in summary["positions"].values():
            self.assertAlmostEqual(values["longBp"]+values["shortBp"],values["validationBp"],places=5)
        self.assertEqual(summary["peer"],"industry")

    def test_projected_columns(self):
        a=self.training
        names=a["keys"]
        fit,arms=frozen_models(a)
        self.assertTrue(arms["separate"])
        self.assertEqual(len(arms["before"]),len(fit["separate"]["steps"]))
        self.assertLessEqual(len(arms["separate"]),7)
        index=np.array([arms["common"].get(k,0.) for k in names])
        moment=a["gram"].mean(axis=0)@index
        for arm in ("separate","single"):
            beta=np.array([arms[arm].get(k,0.) for k in names])
            self.assertAlmostEqual(moment@beta,0.,places=13)
        prior=np.array([arms["before"].get(k,0.) for k in names])
        expected=prior-index*(prior@moment)/(index@moment)
        np.testing.assert_allclose(expected,[arms["separate"].get(k,0.) for k in names],atol=1.e-14)
        from ml_boost_expression import boost_request
        boost_request(arms["separate"])
        with self.assertRaises(ValueError):
            frozen_models(dict(a,gram=0*a["gram"]))

    def test_single_formula(self):
        from ml_boost_expression import boost_request
        from brain_formula_preflight import operator_count
        params={"spot_liquid":.01,"slope_volume":-.02,"close_risk":.04,"move_liquid":-.11}
        req=boost_request(params)
        self.assertEqual(req["settings"]["decay"],9)
        self.assertEqual(req["settings"]["testPeriod"],"P1Y")
        self.assertLessEqual(operator_count(req["regular"]),64)
        self.assertEqual(req["regular"].count("exposureliquid = "),1)
        boost_request(dict(params,skew=.012,close=-.01,cash=-.01))
        with self.assertRaises(ValueError):
            boost_request(dict(params,skew_volume=.012))
        self.assertIn("0.272727273 * exposurespot * exposureliquid",req["regular"])
        self.assertIn(" - 3.000000000 * exposuremove * exposureliquid",req["regular"])
        self.assertNotIn("ts_delay(forward_price",req["regular"])
        with self.assertRaises(ValueError):
            boost_request({})

    def test_seven_terms_share_volume_and_common_exposure(self):
        from ml_boost_expression import boost_request
        from brain_formula_preflight import operator_count
        from test_slopes import rank
        rng=np.random.default_rng(437)
        def draw():
            return pd.DataFrame(rng.lognormal(0,.05,(54,36)))
        inputs={k:draw() for k in ("close","volume","vwap","cashflow_op","cap",
                 "implied_volatility_call_20","implied_volatility_put_20","forward_price_20","forward_price_90")}
        inputs["returns"]=draw()-1.
        inputs["volume"].iloc[8:,0]=np.nan
        inputs["forward_price_20"].iloc[::2,4:8]=np.nan
        inputs["cashflow_op"].iloc[4::5,3:11]=np.nan
        inputs["implied_volatility_call_20"].iloc[::7]=np.nan
        coeff={"close":-.25,"cash":-.25,"skew":-.25,"move_liquid":.1,
               "forward_liquid":-.6,"spot_risk":.25,"slope_volume":.71}
        code=boost_request(coeff)["regular"]
        self.assertLessEqual(operator_count(code),64)
        self.assertEqual(code.count("ts_delay(ts_mean(volume, 20), 1)"),1)
        env=dict(inputs,rank=rank,ts_delay=lambda a,d:a.shift(d),
                 ts_mean=lambda a,d:a.rolling(d).mean(),true=True,add=lambda a,b,filter:a.fillna(0)+b)
        lines=code.split(";\n")
        for line in lines[:-1]:
            name,rhs=line.split(" = ")
            env[name]=eval(rhs,{"__builtins__":{}},env)
        value=eval(lines[-1],{"__builtins__":{}},env)
        def R(a):
            return (rank(a)-.5).fillna(0)
        close=inputs["close"]
        vol=inputs["volume"]
        prev=vol.shift(1).rolling(20).mean()
        r=inputs["returns"]
        a,b=inputs["forward_price_20"],inputs["forward_price_90"]
        common=R((inputs["vwap"]/close).rolling(3).mean())+R(inputs["cashflow_op"]/inputs["cap"])
        common+=R(inputs["implied_volatility_call_20"]-inputs["implied_volatility_put_20"])
        expected=-.25*common+3*(.1*R(-r.rolling(3).mean())-.6*R(a/close))*R(close*prev)
        expected+=3*.25*R((90*a-20*b)/close)*R((r*r).rolling(20).mean())
        expected+=3*.71*R((b-a)/close)*R(vol/prev)
        np.testing.assert_allclose(value,expected/.71,atol=2.e-9)
