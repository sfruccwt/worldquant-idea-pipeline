"""Rebuild each restricted regression and its monthly evaluation from aggregate data."""
import itertools
import math

import numpy as np

from ml_margin import families


def verified_candidates(archive):
    keys=archive["keys"]
    n=len(keys)
    assert list(dict.fromkeys(keys))==keys and 9<=n<=21 and archive["decay"]==12
    group_list=[[k for k in group if k in keys] for group in families()]
    assert all(group_list) and sum(group_list,[])==keys
    assert len(archive["blocks"])==4
    moments=[]
    for raw,(period,subset) in zip(archive["blocks"],itertools.product(("fit","check"),("all","liquid"))):
        assert (period,subset)==(raw["period"],raw["pool"])
        assert (620 if period=="fit" else 415)<=raw["days"]<=(790 if period=="fit" else 530)
        assert raw["days"]*30<=raw["samples"]
        def symmetric(v):
            assert len(v)==n*(n+1)//2 and all(map(math.isfinite,v))
            a=np.zeros((n,n))
            start=0
            for j in range(n):
                a[j,j:]=v[start:start+n-j]
                a[j:,j]=a[j,j:]
                start+=n-j
            assert np.linalg.eigvalsh(a)[0]>=-1.e-10
            return a
        row=dict(risk=symmetric(raw["risk"]),xy=np.array(raw["xy"],float))
        assert row["xy"].shape==(n,) and np.isfinite(row["xy"]).all()
        if period=="fit":
            row.update(gram=symmetric(raw["gram"]),shift=symmetric(raw["shift"]))
        else:
            assert not {"shift","gram"}&set(raw)
        targets=raw["targets"]
        assert set(targets)=={"gross","clipped","rank"}
        assert all(len(t)==n and all(map(math.isfinite,t)) for t in targets.values())
        primary="clipped" if period=="fit" else "gross"
        assert np.allclose(row["xy"],targets[primary],rtol=1.e-9,atol=1.e-12)
        moments.append(row)
    for i in (0,2):
        assert archive["blocks"][i]["samples"]>=archive["blocks"][i+1]["samples"]
    pooled={k:np.mean([b[k] for b in moments[:2]],axis=0) for k in moments[0]}
    G=pooled["gram"]
    def solve(cols,guard):
        selector=np.eye(n)[:,cols]
        gram=selector.T@G@selector
        if np.any(gram.diagonal()<1.e-8):
            return None
        matrix=gram.copy()
        matrix[np.diag_indices(len(cols))]*=1.15
        if guard:
            for tag,scale in (("shift",.5),("risk",1.)):
                restriction=selector.T@pooled[tag]@selector
                if restriction.trace()<=1.e-12:
                    return None
                matrix+=restriction*(scale*sum(gram.diagonal())/sum(restriction.diagonal()))
        w,res,rank,sv=np.linalg.lstsq(matrix,pooled["xy"][cols],rcond=None)
        assert rank==len(cols)
        if np.any(abs(w)<=1.e-11):
            return None
        return selector@w
    def statistics(b):
        metrics=[]
        for m in moments:
            mean=np.dot(b,m["xy"])
            var=np.einsum("i,ij,j",b,m["risk"],b)
            ratio=mean*math.sqrt(252)/math.sqrt(var) if var>1.e-18 else 0.
            item=dict(annualRatio=float(ratio),unitReturn=float(mean))
            if "gram" in m:
                exposure=float(b@m["gram"]@b)
                item.update(improvement=float(2*mean-exposure),change=float(b@m["shift"]@b),exposure=exposure)
            metrics.append(item)
        return metrics
    every=[]
    for combo in itertools.product(*group_list):
        if len({v.partition("_")[0] for v in combo})<4:
            continue
        ix=[keys.index(z) for z in combo]
        b=solve(ix,True)
        if b is None:
            continue
        result=statistics(b)
        if any(s["improvement"]<=0 for s in result[:2]):
            continue
        plain=solve(ix,False)
        short=solve(ix[:-1],True)
        if plain is None or short is None:
            continue
        a,c=sorted(v["annualRatio"] for v in result[2:])
        model=dict(guarded=result,plain=statistics(plain),shorter=statistics(short))
        fitted=dict(guarded=b,plain=plain,shorter=short)
        every.append((.75*a+.25*c,combo,fitted,model))
    assert every
    keep=[]
    vecs=[]
    queue=sorted(every,key=lambda z:-z[0])
    while queue and len(keep)<3:
        layer=[]
        later=[]
        for item in queue:
            b=item[2]["guarded"]
            var=b@G@b
            if any(abs(b@G@q)>.72*math.sqrt(var*(q@G@q)) for q in layer):
                later.append(item)
                continue
            keep.append(item)
            layer.append(b)
            vecs.append(b)
            if len(keep)==3:
                break
        queue=later
    similarities=[[float(v@G@w/math.sqrt((v@G@v)*(w@G@w))) for w in vecs] for v in vecs]
    return len(every),keep,similarities


def month_profile(x):
    avg=float(x.mean())
    u=x-avg
    nw=u@u+sum((2-k/2)*(u[:-k]@u[k:]) for k in range(1,4))
    se=math.sqrt(max(0,nw))/len(x)
    annual=x.reshape(4,12).sum(axis=1)
    return dict(mean=avg,total=float(x.sum()),se3=se,t3=avg/se if se else None,
                positive=int((x>0).sum()),annual=annual.tolist(),withoutBest=float(x.sum()-annual.max()))


def label_rotation(archive,selected):
    """Hold exposure penalties and supports fixed while changing the response vector."""
    from ml_margin import unpack_margin, fit_margin, exposure_stats
    keys,rows=unpack_margin(archive)
    train=(rows[0]["gram"]+rows[1]["gram"])/2
    output=[]
    for group in selected:
        terms=group["terms"]["guarded"]
        cols=[keys.index(k) for k in terms]
        assert len(cols)==4
        weights={};out={}
        for name in ("clipped","rank","gross"):
            data=[dict(r,xy=np.asarray(b["targets"][name])) for r,b in zip(rows[:2],archive["blocks"][:2])]
            solution=fit_margin(data,cols,True)
            if name=="clipped":
                np.testing.assert_allclose(solution,list(terms.values()),rtol=1.e-7,atol=1.e-11)
            b=np.zeros(len(keys))
            b[cols]=solution
            spread=float(b@train@b)
            if spread<1.e-24:
                assert name!="clipped"
                out[name]=None
                continue
            b/=np.sqrt(spread)
            weights[name]=b
            assert abs(b@train@b-1)<1.e-8
            metrics=exposure_stats(rows[2:],b)
            ratios=[p["annualRatio"] for p in metrics]
            cross=[p["unitReturn"]*.02*1.e4 for p in metrics]
            out[name]=dict(scoreSimilarity=float(b@train@weights["clipped"]),
                           signsChanged=int(np.sum(b*weights["clipped"]<0)),
                           refit=dict(zip(terms,solution.tolist())),annualRatio=ratios,crossBps=cross)
        output.append(out)
    return output


def check_margin(s,m):
    def same(a,b,atol=1.e-6):
        assert math.isclose(a,b,abs_tol=atol,rel_tol=1.e-7),(a,b)
    assert s["peer"]=="industry" and s["coverage"]["industry"]>=.85
    assert 1600<=s["days"]<=2360 and s["removed"]>=0
    if "fieldReads" in s:
        reads=s["fieldReads"]
        assert {"TOP3000","returns","close","volume","vwap","industry","cap","cashflow_op",
                "implied_volatility_call_20","implied_volatility_put_20"}<=set(reads)
        for key in ("sector","forward_price_20","forward_price_90","assets","operating_income",
                    "anl4_afv4_eps_mean","news_ton_last","news_eod_vwap","news_eod_close",
                    "news_post_vwap","news_short_interest"):
            assert key in reads or s["coverage"].get(key)=="unavailable",key
        for f in reads.values():
            if "first" in f:
                assert "2014"<=f["first"]<=f["last"]<"2023"
    features={k for k,v in s["coverage"].items() if isinstance(v,(float,int)) and v>=.25}
    keys=s["training"]["keys"]
    assert {"move","close","skew","cash","liquid","volume","risk"}<=features
    assert keys==[k for group in families() for k in group if set(k.split("_"))<=features]
    count,ranked,similarities=verified_candidates(s["training"])
    assert s["predictions"]==count and len(ranked)==len(s["selected"])
    months=[f"{y}-{v:02d}" for y in range(2019,2023) for v in range(1,13)]
    assert m["index"]==months
    modes=["guarded","plain","shorter","fixed"]
    labels=[f"m{i}_{mode}_{p}" for i in range(len(ranked)) for mode in modes for p in ("all","liquid")]
    assert list(m["columns"])==[tag+tail for tag in labels for tail in ("","_long")]
    values=np.asarray(m["data"],float)
    assert values.shape==(48,2*len(labels)) and np.isfinite(values).all()
    monthly=dict(zip(m["columns"],values.T))
    assert set(s["positions"])==set(labels)
    days=s["positions"][labels[0]]["days"]
    assert 850<=days<=1050
    pos={}
    for tag in labels:
        r=s["positions"][tag]
        assert 0<=r["live"]<=r["days"]==days and 0<=r["missing"]<=1.00001
        assert 0<=r["volume"]<=4.00001*days
        ret=monthly[tag]
        buy=monthly[tag+"_long"]
        sell=ret-buy
        same(r["bp"],float(ret.sum()),1.e-4)
        same(r["longBp"],float(buy.sum()),1.e-4)
        same(r["shortBp"],float(sell.sum()),1.e-4)
        assert r["sumSquares"]>=r["bp"]**2/days-1.e-6
        var=max(0,(r["sumSquares"]-r["bp"]**2/days)/(days-1))
        ratio=r["bp"]*math.sqrt(252/var)/days if var>1.e-20 else 0.
        same(ratio,r["ratio"])
        pos[tag]=dict(month_profile(ret),ratio=ratio,volume=r["volume"]/days,
                      costLimit=r["bp"]/r["volume"] if r["volume"] else None,
                      buy=float(buy.sum()),sell=float(sell.sum()),missing=r["missing"])
    lift={}
    promote=[]
    results=[]
    for idx,(criterion,combo,coefs,fit) in enumerate(ranked):
        given=s["selected"][idx]
        assert list(combo)==given["support"] and set(given["terms"])==set(modes)
        same(criterion,given["criterion"],1.e-9)
        assert given["terms"]["fixed"]==dict.fromkeys(combo,1.)
        for mode,w in coefs.items():
            recorded=given["terms"][mode]
            assert set(recorded)==set(combo[:-1] if mode=="shorter" else combo)
            for k,v in recorded.items():
                same(w[keys.index(k)],v,1.e-10)
        good=criterion>0
        for p in ("all","liquid"):
            a=f"m{idx}_guarded_{p}"
            good=good and pos[a]["ratio"]>0
            for mode in modes[1:]:
                b=f"m{idx}_{mode}_{p}"
                diff=monthly[a]-monthly[b]
                long=monthly[a+"_long"]-monthly[b+"_long"]
                lift[b]=dict(month_profile(diff),buy=float(long.sum()),sell=float((diff-long).sum()),
                             ratioDelta=pos[a]["ratio"]-pos[b]["ratio"],
                             volumeDelta=pos[a]["volume"]-pos[b]["volume"])
                if mode=="fixed":
                    good=good and pos[a]["total"]>pos[b]["total"]
                if mode=="plain":
                    good=good and pos[a]["ratio"]>pos[b]["ratio"]
        results.append(dict(support=list(combo),criterion=criterion,blocks=fit))
        if good:
            promote.append(idx)
    assert s["promote"]==promote
    profiles={}
    for k in keys+labels[::2]:
        coeff={k:1.} if k in keys else s["selected"][int(k.split("_")[0][1:])]["terms"][k.split("_")[1]]
        wt=[coeff.get(item,0.) for item in keys]
        profiles[k]=[]
        for raw in s["training"]["blocks"]:
            z={a:float(np.dot(wt,value)) for a,value in raw["targets"].items()}
            z.update(excess=z["gross"]-z["clipped"],reversal=z["gross"]*z["rank"]<0)
            profiles[k].append(z)
    return dict(predictions=count,selection=results,trainingSimilarity=similarities,days=days,targets=profiles,
                fitDays=[b["days"] for b in s["training"]["blocks"]],
                samples=[b["samples"] for b in s["training"]["blocks"]],positions=pos,
                deltas=lift,promote=promote,refits=label_rotation(s['training'],s['selected']))
