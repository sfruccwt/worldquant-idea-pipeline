"""Check repeated training, time order and holdings on generated histories."""
import json
import unittest

import numpy as np
import pandas as pd

from ml_bridge import (bridge_fields, daily_bridge, dense_gap, early_gradients, fixed_fit, gradients,
                       holding_returns,
                       quintile_weight, slopes, study_bridge, trade_path)
from ml_news import features, news_panel, sides, target, ridge_logit


class TinyPanel:
    def __init__(self):
        self.evidence={}
        self.dates=pd.bdate_range("2014-01-01","2022-12-31")
        self.index={field:i for i,field in enumerate(bridge_fields())}

    def members(self):
        z=np.ones((len(self.dates),235))
        z[::2,6::17]=0
        return pd.DataFrame(z,index=self.dates)

    def get_data_frame(self,k):
        base=self.members()
        if k=="industry":
            return base*0+np.arange(base.shape[1])%8
        if k not in self.index or k=="sector":
            raise KeyError(k)
        rng=np.random.default_rng(1321+self.index[k])
        z=rng.normal(0,.025,base.shape)
        if k=="returns":
            z[::27,::13]=np.nan
        else:
            z+=2
        if k=="buy_to_total_amount_ratio_1yr":
            z[::3,::5]=np.nan
        return pd.DataFrame(z,index=self.dates)


class TransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel=daily_bridge(TinyPanel())

    def test_match_first_stage(self):
        x,g,f,liq,d,ends,missing=news_panel(TinyPanel())
        s=np.arange(63,len(self.panel["dates"])-11,10)
        sel=ends<pd.Timestamp("2019-01-01")
        old,_=features(x,g,sel)
        self.assertTrue(set(self.panel["X"])<=set(old))
        self.assertEqual(len(self.panel["X"]),4)
        np.testing.assert_array_equal(self.panel["size"][s]-1,g)
        for k in self.panel["X"]:
            v=old[k]
            np.testing.assert_allclose(self.panel["X"][k][s],v,atol=2.e-7)
        q=holding_returns(self.panel["r"],s)
        np.testing.assert_allclose(f[g>=0],q[g>=0])
        beta,gradient,fit=fixed_fit(self.panel,s)
        self.assertEqual(fit["trainDates"],int(sel.sum()))
        self.assertTrue(np.isfinite(beta).all())
        self.assertGreater(beta@gradient,0)
        tail=target(f,g)
        rows,cols=np.nonzero(sel[:,None]&np.isfinite(tail))
        c=tail[rows,cols].astype(float)
        exposure=np.column_stack([old[k][rows,cols] for k in self.panel["X"]]).astype(float)
        weights=1/pd.Series(np.ones(len(c))).groupby([rows,c]).transform("sum").to_numpy()
        weights/=weights.sum()
        np.testing.assert_allclose(beta,ridge_logit(exposure,c,weights),atol=1.e-7)

    def test_boundary_ties(self):
        score=np.tile(np.array([0,0,1,2,2,3,4,5,5,5],dtype=float),5)
        group=np.repeat(np.arange(1,6),10)
        y=score*.01
        w=quintile_weight(score,group)
        a=sides(score,group-1,y,y>.03)
        self.assertAlmostEqual(w@y*1.e4,a[2])
        self.assertAlmostEqual(w.sum(),0)
        self.assertAlmostEqual(abs(w).sum(),2)
        self.assertAlmostEqual(w[7],w[9])

    def test_matured_labels(self):
        small={k:self.panel[k][:105].copy() for k in ("r","size","member")}
        small["X"]={k:v[:105] for k,v in self.panel["X"].items()}
        beta=slopes(small,True,45)
        r=small["r"].copy()
        r[75:]*=-2.
        new=slopes(dict(small,r=r),True,45)
        np.testing.assert_array_equal(beta[:76],new[:76])
        self.assertGreater(abs(beta[76]-new[76]).sum(),1.e-7)
        x=small["X"]["eps_change"]
        values=[]
        for i in range(75-11-45,75-11):
            y=np.prod(1+small["r"][i+2:i+12].astype(float),axis=0)-1
            g=small["size"][i]
            ok=(g>0)&np.isfinite(y)&small["member"][i+11]
            rank=pd.Series(y[ok]).groupby(g[ok]).rank(pct=True)
            signed=(rank>.8).astype(int)-(rank<=.2).astype(int)
            values.append((signed*x[i,ok]).mean())
        self.assertAlmostEqual(beta[75,0],np.mean(values),6)

    def test_first_training_cut(self):
        x=self.panel
        origin=np.arange(63,len(x["r"])-11,10)
        g=gradients(x,False)
        early,stats=early_gradients(g,x["dates"],origin)
        in_train=origin[x["dates"][origin+11]<pd.Timestamp("2019-01-01")]
        last=in_train[-1]
        np.testing.assert_allclose(early["rebalanced"],np.nanmean(g[in_train],axis=0))
        np.testing.assert_allclose(early["frequent"],np.nanmean(g[in_train[0]:last+1],axis=0))
        np.testing.assert_allclose(early["short"],np.nanmean(g[last-377:last+1],axis=0))
        self.assertEqual(stats["frequent"]["last"],str(x["dates"][last+11].date()))
        g[last+1:]=100.
        changed,_=early_gradients(g,x["dates"],origin)
        for k in early:
            np.testing.assert_array_equal(changed[k],early[k])

    def test_daily_formation(self):
        x=self.panel["X"]["insiders1"]
        sample=np.array([80,100])
        pnl=trade_path(self.panel,x,sample)
        for s,v in zip(sample,pnl):
            total=0.
            for day in range(s,s+10):
                z=np.average(x[day-5:day+1],axis=0,weights=np.arange(1,7))
                active=self.panel["active"][day]
                sector=self.panel["peers"][day]
                p=pd.Series(z[active])
                w=p-p.groupby(sector[active]).transform("mean")
                total+=2.e4*np.nansum(w*self.panel["r"][day+2,active])/abs(w).sum()
            self.assertAlmostEqual(total,v,3)

    def test_accounting(self):
        result=study_bridge(TinyPanel())
        json.dumps(result,allow_nan=False)
        self.assertEqual(result["grouping"],"industry")
        self.assertLess(result["training"]["lastLabel"],"2019")
        self.assertGreater(result["validation"],80)
        for key,v in result["coefficients"].items():
            self.assertAlmostEqual(sum(w["absolute"] for w in v.values()),1.)
            self.assertTrue(all(0.<=w["negative"]<=1. for w in v.values()))
        rows=result["byDate"]
        names=rows["columns"]
        self.assertEqual(len(result["stats"]),29)
        for row in rows["data"]:
            self.assertTrue("2019"<=row[0]<row[1]<"2023")
        chain=names[names.index("original"):names.index("daily")+1]
        avg=lambda k:result["stats"][k]["mean"]
        self.assertAlmostEqual(sum(avg(k+"_minus_"+j) for k,j in zip(chain[1:],chain[:-1])),
                               avg("daily")-avg("original"))


if __name__=="__main__":
    unittest.main()
