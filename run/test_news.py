"""Synthetic panels only. Check group formation, estimation and information dates."""
import json
import unittest
import numpy as np
import pandas as pd
from ml_news import evaluate_news, fit_news, news_panel, ridge_logit, sides, sources, target
from ml_labs import DevelopmentPanel


class NewsTests(unittest.TestCase):
    def test_logit_equation(self):
        x=np.array([1.,3.,-1.,-2.])[:,None]
        y=np.array([1.,0.,0.,0.])
        w=np.ones(4)/4
        beta=ridge_logit(x,y,w)
        p=1/(1+np.exp(-x@beta))
        self.assertLess(abs(x.T@(w*(p-y))+.01*beta)[0],1e-8)

    def test_group_tail(self):
        g=np.repeat(np.arange(5),100)
        score=np.tile(np.arange(100),5)
        f=(score+g*137)/1000
        y=target(f[None],g[None])[0]
        self.assertEqual(np.isfinite(y).sum(),200)
        self.assertEqual((y==1).sum(),100)
        self.assertTrue(np.array_equal(y==1,score>=80))
        r=sides(score,g,f,y==1)
        self.assertAlmostEqual(r[2],800)
        self.assertAlmostEqual(r[3],100)
        f[0]=np.nan
        w=sides(score*0,g,f,y==1)
        self.assertAlmostEqual(w[4],1/500)
        self.assertAlmostEqual(w[2],0)

    def test_learns_and_locks(self):
        dates=pd.date_range("2014-01-01","2022-12-16",freq="15D")
        ends=dates+pd.Timedelta(days=12)
        shape=(len(dates),300)
        rnd=np.random.default_rng(910)
        x={k:rnd.uniform(-.5,.5,size=shape) for k in
           ("eps_change","answer1","answer2","cuts0","recent0","insiders0")}
        x["answer1"][:]=np.nan
        groups=np.repeat(np.arange(5)[None,:],60,axis=1).repeat(len(dates),axis=0)
        z=-x["cuts0"]+.5*x["insiders0"]+rnd.normal(0,.16,size=shape)
        f=z*.015
        f[::6,0]=np.nan
        out=evaluate_news(x,groups,f,x["eps_change"]>1/6,dates,ends,{})
        self.assertLess(out["models"]["compact"]["cuts0"],0)
        self.assertGreater(out["models"]["compact"]["insiders0"],0)
        self.assertNotIn("answer1",out["models"]["full"])
        self.assertEqual(out["models"]["equal"]["cuts0"],-1)
        self.assertEqual(set(out["models"]["equal"]),set(out["models"]["full"]))
        self.assertGreater(out["results"]["full"]["hit"]["mean"],50.)
        self.assertGreater(out["results"]["compact"]["vs_revision"]["mean"],50.)
        json.dumps(out,allow_nan=False)
        self.assertLess(out["lastTrainingLabel"],out["firstValidation"])
        for v in x.values():
            v[dates.year>=2019]*=-1
        f[dates.year>=2019]=0
        locked=fit_news(x,groups,f,dates,ends)[0]
        self.assertEqual(out["models"],locked["models"])

    def test_field_timing(self):
        class Source:
            def __init__(self):
                self.dates=pd.bdate_range("2018-01-01","2023-01-31")
                self.data={}
                rnd=np.random.default_rng(184)
                for k in ["TOP3000","close","cap","volume","returns","anl4_afv4_eps_mean",*sources()["cuts"]]:
                    self.data[k]=rnd.uniform(1.,2.,(len(self.dates),270)).astype("f")
                self.data["TOP3000"][:]=1
                self.data["returns"][:]=.001
                self.data["returns"][64]=.48
            def get_data_field(self,name):
                return name
            def get_data_frame(self,name,**kwargs):
                return pd.DataFrame(self.data[name],index=self.dates)
        src=Source()
        panel=DevelopmentPanel(src)
        a=news_panel(panel)
        self.assertLess(a[5].max(),pd.Timestamp("2023-01-01"))
        self.assertAlmostEqual(a[2][0,0],1.001**10-1,6)
        for k,v in src.data.items():
            if k!="TOP3000":
                v[64:,0]=.02
        b=news_panel(panel)
        self.assertNotEqual(a[2][0,0],b[2][0,0])
        for name,v in a[0].items():
            np.testing.assert_array_equal(v[0],b[0][name][0])


if __name__=="__main__":
    unittest.main()
