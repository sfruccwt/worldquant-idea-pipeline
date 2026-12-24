"""Check tail regression against a direct, day-by-day calculation on generated panels."""
import unittest
import numpy as np
import pandas as pd
from brain_formula_preflight import operator_count
from discovery_search import detail_key
from ml_tail import proposals, score, selected_columns, wide_score
from test_slopes import rank


def run_formula(code,panel):
    def binning(x,buckets):
        edge=[float(a) for a in buckets.split(",")]
        return x.apply(lambda col:pd.cut(col,[-1,*edge,2],labels=False))
    def grouped(x,g,method):
        out=x.copy()*np.nan
        for i in range(len(x)):
            s=x.iloc[i].groupby(g.iloc[i])
            out.iloc[i]=s.rank(pct=True) if method=="order" else x.iloc[i]-s.transform("mean")
        return out
    env=dict(panel,rank=rank,bucket=binning,market=0,is_nan=lambda x:x.isna(),
             if_else=lambda c,a,b:pd.DataFrame(np.where(c,a,b),index=c.index,columns=c.columns),
             group_neutralize=lambda x,g:grouped(x,g,"demean"),group_rank=lambda x,g:grouped(x,g,"order"),
             group_mean=lambda x,w,g:x.fillna(0).mul(0).add(x.mean(axis=1),axis=0),
             ts_mean=lambda x,h:x.rolling(h,min_periods=1).mean(),
             ts_product=lambda x,h:x.rolling(h).apply(np.prod,raw=True),
             ts_delay=lambda x,h:x.shift(h), ts_delta=lambda x,h:x-x.shift(h))
    lines=code.split(";\n")
    for line in lines[:-1]:
        k,val=line.split(" = ")
        env[k]=eval(val,{"__builtins__":{}},env)
    return eval(lines[-1],{"__builtins__":{}},env),env


class TailTests(unittest.TestCase):
    def test_moments(self):
        shape=(96,110)
        rng=np.random.default_rng(125)
        data={k:pd.DataFrame(rng.uniform(.2,3,shape)) for k in
              ["cap","analyst_count_decreasing_annual_eps_30d_long","buy_to_total_amount_ratio_1yr"]}
        data["returns"]=pd.DataFrame(rng.normal(0,.02,shape))
        data["buy_to_total_amount_ratio_1yr"].iloc[::3,::9]=np.nan
        t,h,w=88,10,42
        for mode in ("tails","continuous"):
            code=score("cuts0","insiders1",h,w,mode)
            actual,env=run_formula(code,data)
            gram=np.zeros((2,2))
            rhs=np.zeros(2)
            for i in range(t-w+1,t+1):
                origin=i-h-2
                g=env["capitalbin"].iloc[origin]
                by_stock=(1+data["returns"].iloc[origin+2:i]).prod()
                labels=by_stock.groupby(g).rank(pct=True)
                x=np.column_stack([env[c+"val"].iloc[origin] for c in ("first","second")])
                if mode=="tails":
                    y=(labels>.8).to_numpy(float)-(labels<=.2).to_numpy(float)
                    gram+=(x.T*(y*y))@x
                else:
                    y=2*labels.to_numpy()-1
                    gram+=x.T@x
                rhs+=x.T@y
            scale=w*shape[1]*(.016 if mode=="tails" else .04)
            beta=np.linalg.solve(gram+scale*np.eye(2),rhs)
            values=np.column_stack([env[c+"val"].iloc[t] for c in ("first","second")])
            np.testing.assert_allclose(actual.iloc[t],values@beta,atol=1e-9)
            altered=dict(data,returns=data["returns"].copy())
            altered["returns"].iloc[t:,::2]=-.5
            second,_=run_formula(code,altered)
            np.testing.assert_allclose(actual.iloc[t],second.iloc[t])

    def test_joint_gradient(self):
        shape=(143,127)
        rng=np.random.default_rng(1101)
        names=["cap","close","anl4_afv4_eps_mean","actual_vs_predicted_surprise_pct_quarterly_revenue_long",
               "buy_to_total_amount_ratio_1yr","analyst_count_decreasing_next_quarter_eps_30d_long",
               "analyst_count_decreasing_next_quarter_eps_7d_long"]
        cols=["eps_change","insiders1","recent1","surprise1"]
        panel={name:pd.DataFrame(rng.uniform(.2,5,shape)) for name in names}
        panel["returns"]=pd.DataFrame(rng.normal(0,.02,shape))
        panel["returns"].iloc[::4,::7]=np.nan
        panel["anl4_afv4_eps_mean"].iloc[::2,::3]=np.nan
        day,h,w=135,10,42
        levels=rank(panel["cap"])
        size=levels.apply(lambda x:np.searchsorted([.2,.4,.6,.8],x,side="left"))
        sources=[panel[names[2]].diff(63)/panel["close"],panel[names[4]],
                 panel[names[6]]-panel[names[5]]*.2333333333,panel[names[3]]]
        values=[]
        for j,raw in enumerate(sources):
            x=rank(raw).fillna(.5)
            values.append(1-x if j==2 else x)

        def design_matrix(t):
            columns=[v.iloc[t]-v.iloc[t].groupby(size.iloc[t]).transform("mean") for v in values]
            return np.column_stack(columns)

        today=design_matrix(day)
        fixed,_=run_formula(wide_score(cols,h,w,"fixed"),panel)
        np.testing.assert_allclose(fixed.iloc[day],today.sum(axis=1))
        for tag in ("tails","continuous"):
            code=wide_score(cols,h,w,tag)
            actual,_=run_formula(code,panel)
            gradient=[]
            for s in range(day-h-1-w,day-h-1):
                y=(1+panel["returns"].iloc[s+2:s+2+h]).prod(min_count=h)
                p=y.groupby(size.iloc[s]).rank(pct=True)
                response=(p>.8).astype(int)-(p<=.2).astype(int) if tag=="tails" else 2*p-1
                eligible=p.notna()
                gradient.append(design_matrix(s)[eligible].T@response[eligible].to_numpy()/eligible.sum())
            expected=today@np.mean(gradient,axis=0)
            np.testing.assert_allclose(actual.iloc[day],expected,atol=1.e-12)
            altered=panel["returns"].copy()
            altered.iloc[day:]*=-1
            after,_=run_formula(code,dict(panel,returns=altered))
            np.testing.assert_allclose(after.iloc[day],expected,atol=1.e-12)

    def test_matched_control(self):
        plan=proposals({"ticket":"offline"},{})
        self.assertGreaterEqual(len(plan),10)
        self.assertCountEqual(plan[0]["ml"]["columns"],selected_columns())
        self.assertEqual(len({detail_key(v["request"]) for v in plan}),len(plan))
        self.assertTrue(all(operator_count(i["request"]["regular"])<=64 for i in plan))
        count=sum(i["ml"]["pairedStart"] for i in plan)
        self.assertEqual(count,2*(2**len(selected_columns())-1-len(selected_columns())))
        for a,b in zip(plan[:count:2],plan[1:count:2]):
            self.assertEqual(a["controlCode"],b["controlCode"])
            self.assertEqual(a["ml"]["family"],b["ml"]["family"])
            self.assertEqual(a["ml"]["mode"],"tails")
            self.assertEqual(b["ml"]["mode"],"continuous")
            self.assertEqual(a["ml"]["horizon"],10)
            self.assertEqual(a["ml"]["window"],378)
        x=plan[0]
        u=detail_key(dict(x["request"],regular=x["controlCode"]))
        prior=proposals({"ticket":"offline"},{u:"test"})
        self.assertEqual(prior[0]["priorControl"],"test")


if __name__=="__main__":
    unittest.main()
