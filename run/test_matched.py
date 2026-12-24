"""Synthetic examples for within-group learning and forecast timing."""
import json
import unittest
import numpy as np
import pandas as pd
from ml_labs import lagged_panel, DevelopmentPanel
from ml_matched import choose, strata, portfolios, partial_score, evaluate_matched
from test_labs import Fields


class MatchedTests(unittest.TestCase):
    def test_conditional_discovery(self):
        rng=np.random.default_rng(106)
        dates=pd.date_range("2014-01-01","2022-12-20",freq="13D")
        ends=dates+pd.Timedelta(days=8)
        shape=(len(dates),410)
        features={k:rng.uniform(-.5,.5,size=shape) for k in
                  ["optionSpread","cashYield","activity","pressure3","size","dollarVolume","loss3"]}
        future=-features["size"]*features["loss3"]+rng.normal(0,.03,size=shape)
        y=(pd.DataFrame(future).rank(axis=1,pct=True)-.5).to_numpy(copy=True)
        u=np.ones(shape,dtype=bool)
        future[1::3,::30]=np.nan
        y[~np.isfinite(future)]=np.nan
        out=evaluate_matched(features,y,future,u,dates,ends,dict(universeMask=True))
        top=out["selected"]["trading"]["interaction"]
        self.assertEqual((top["feature"],top["state"],top["sign"]),("loss3","size",-1))
        self.assertGreater(out["matched"]["trading"]["vsSingle"]["mean"],100)
        self.assertLess(out["lastTrainingLabel"],out["firstDate"])
        self.assertLess(out["lastLabel"],"2023")
        json.dumps(out,allow_nan=False)
        altered=np.where((dates.year>=2019)[:,None],-y,y)
        reselected=choose(features,altered,strata(features,u),dates,ends)
        self.assertEqual(reselected["selected"],out["selected"])

    def test_residualization(self):
        bins=np.repeat(np.arange(10),4)[None,:]
        z=np.arange(40)[None,:].astype(float)
        y=z+17*bins
        valid=np.ones_like(y,dtype=bool)
        valid[0,0]=False
        a=partial_score(z,np.nonzero(valid),bins,y,valid.sum(axis=1))
        self.assertAlmostEqual(a[0],np.sqrt((2+9*5)/39))
        flat=partial_score(z,np.nonzero(valid),bins,bins,valid.sum(axis=1))
        self.assertEqual(flat[0],0)

    def test_missing_label_and_ties(self):
        group=np.repeat(np.arange(10),10)
        score=np.tile([0.,0.,0.,1.,2.,3.,3.,4.,5.,5.],10)
        ret=score/100+group/5
        ret[0]=np.nan
        result=portfolios(group,score,group>=0,ret)
        self.assertEqual(result[5],20)
        self.assertEqual(result[6],30)
        self.assertAlmostEqual(result[4],1/30)
        self.assertAlmostEqual(result[2],result[0]-result[1])
        gap=portfolios(group,score,group>=0,score/100+group/5)[2]
        self.assertAlmostEqual(gap,500)

    def test_new_features_are_as_of(self):
        b=Fields()
        for col in ["cap","cashflow_op","implied_volatility_call_20","implied_volatility_put_20"]:
            b.arrays[col]=b.arrays["volume"].copy()
        x=lagged_panel(b,expanded=True)[0]
        self.assertTrue({"pressure3","distance21","optionLevel","levelChange","drift","downside"}<=set(x))
        for v in b.arrays.values():
            v[64:,::3]+=39
        after=lagged_panel(b,expanded=True)[0]
        for name,rows in x.items():
            np.testing.assert_array_equal(rows[0],after[name][0])

    def test_field_boundaries(self):
        class Workspace(Fields):
            def get_data_field(self,name):
                return (name,)
            def get_data_frame(self,name,**kwargs):
                self.kwargs=kwargs
                return super().get_data_frame(name)
        api=Workspace()
        api.arrays[("TOP3000",)]=np.ones_like(api.arrays["returns"])
        panel=DevelopmentPanel(api)
        self.assertTrue((panel.members().index.year<2023).all())
        self.assertEqual(panel.evidence["TOP3000"]["minMembers"],320)
        self.assertEqual(api.kwargs["dates"][-1],("<","2023-01-01"))
        api.arrays[("TOP3000",)][0,0]=2
        with self.assertRaisesRegex(ValueError,"indicators"):
            panel.members()


if __name__=="__main__":
    unittest.main()
