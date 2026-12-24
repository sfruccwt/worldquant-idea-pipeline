"""Recompute the frozen stock selection and monthly comparisons from the six aggregate training tables."""
import math
import statistics


def check_boost(s,m):
    def same(a,b,tol=1.e-6):
        assert math.isclose(a,b,abs_tol=tol,rel_tol=1.e-7),(a,b)
    dates=[f"{yr}-{mo:02d}" for yr in range(2019,2023) for mo in range(1,13)]
    assert m["index"]==dates and len(m["columns"])==len(set(m["columns"]))==36
    assert len(m["data"])==48 and all(len(row)==36 and all(math.isfinite(x) for x in row) for row in m["data"])
    assert s["peer"] in ("industry","sector") and s["coverage"][s["peer"]]>=.85
    t=s["training"]
    keys=t["keys"]
    n=len(keys)
    assert len(set(keys))==n and 16<=n<=28
    states=["liquid","risk","volume"]
    raw=[k for k in ["move","close","skew","cash","forward","spot","slope"] if s["coverage"].get(k,0)>=.25]
    assert raw[:4]==["move","close","skew","cash"]
    assert keys==raw+[x+"_"+z for x in raw for z in states]
    if "fieldReads" in s:
        r=s["fieldReads"]
        assert {"TOP3000","returns","close","volume","vwap",s["peer"],"implied_volatility_call_20",
                "implied_volatility_put_20","cap","cashflow_op"}<=set(r)
        for k in ("forward_price_20","forward_price_90"):
            assert k in r or s["coverage"].get(k)=="unavailable"
        for f in r.values():
            if "first" in f:
                assert "2014"<=f["first"]<=f["last"]<"2023"
    assert [tuple(v) for v in t["cells"]]==[(year,tag) for year in range(2014,2017) for tag in ("inside","small")]
    assert len(t["days"])==len(t["samples"])==len(t["upper"])==len(t["xy"])==6
    assert all(d>=160 and v>=30*d for d,v in zip(t["days"],t["samples"]))
    tables=[]
    for triangle,xy in zip(t["upper"],t["xy"]):
        assert len(xy)==n and len(triangle)==n*(n+1)//2
        a=[[0.]*n for _ in range(n)]
        pos=0
        for j in range(n):
            for k in range(j,n):
                a[j][k]=a[k][j]=triangle[pos]
                pos+=1
        assert all(a[j][j]>=0 for j in range(n))
        tables.append(a)
    def step(selected,method,matrices=tables,vector=t["xy"]):
        opt=[]
        for k,label in enumerate(keys):
            if label in selected or (method=="simple" and "_" in label):
                continue
            diag=[a[k][k] for a in matrices]
            if sum(diag)<6.e-8:
                continue
            grad=[row[k]-sum(b*a[k][keys.index(name)] for name,b in selected.items()) for row,a in zip(vector,matrices)]
            w=.65*sum(grad)/sum(diag)
            d=[w*(2*q-w*z) for q,z in zip(grad,diag)]
            score=statistics.mean(d)
            if method!="mean":
                score=(score+min(d))/2
            opt.append((score,label,w,d))
        return max(opt,key=lambda x:x[0]) if opt else (0.,None,None,None)
    for method in ("joint","mean","simple"):
        given=s["fit"][method]
        selected={}
        for j in range(4):
            gain,feature,beta,values=step(selected,method)
            if gain<=0:break
            match=given["steps"][j]
            assert feature==match["term"]
            same(gain,match["objective"],1.e-12)
            same(beta,match["beta"],1.e-10)
            for v,q in zip(values,match["gain"],strict=True):same(v,q,1.e-12)
            selected[feature]=beta
        assert len(selected)==len(given["steps"]) and given["terms"]==s["terms"][method]
        assert set(selected)==set(given["terms"])
        for k,b in selected.items():same(given["terms"][k],b,1.e-10)
    ids=[keys.index(x) for x in ("close","cash","skew")]
    def exposure(A):
        return [sum(A[k][j] for j in ids) for k in range(n)]
    def variance(v):
        return sum(v[j] for j in ids)
    summed=[sum(v) for v in zip(*(exposure(A) for A in tables))]
    assert variance(summed)>6.e-8
    loading=[v/variance(summed) for v in summed]
    projected=[];labels=[]
    for row,A in zip(t["xy"],tables):
        v=exposure(A);risk=variance(v)
        projected.append([[A[j][k]-v[j]*loading[k]-v[k]*loading[j]+risk*loading[j]*loading[k]
                           for k in range(n)] for j in range(n)])
        labels.append([row[j]-loading[j]*variance(row) for j in range(n)])
    given=s["fit"]["separate"]
    full={}
    for j in range(4):
        gain,chosen,weight,six=step(full,"joint",projected,labels)
        if gain<=0:break
        saved=given["steps"][j]
        assert saved["term"]==chosen
        same(weight,saved["beta"],1.e-10)
        same(gain,saved["objective"],1.e-12)
        for v,h in zip(six,saved["gain"],strict=True):same(v,h,1.e-12)
        full[chosen]=weight
    assert len(given["steps"])==len(full) and set(full)==set(given["terms"])
    assert given["terms"]==s["terms"]["before"]
    assert s["terms"]["common"]=={"close":1.,"skew":1.,"cash":1.}
    for name,length in (("single",1),("separate",4)):
        part=dict(list(full.items())[:length])
        offset=sum(loading[keys.index(k)]*v for k,v in part.items())
        observed=s["terms"][name]
        assert set(observed)<=set(part)|set(s["terms"]["common"])
        for i,k in enumerate(keys):
            same(part.get(k,0.)-offset*(i in ids),observed.get(k,0.),1.e-10)
        same(sum(observed.get(k,0.)*u for k,u in zip(keys,summed)),0.,1.e-11)
    for k,v in full.items():same(s["terms"]["before"][k],v,1.e-10)
    terms=s["terms"]["joint"]
    assert s["terms"]["first"]==({s["fit"]["joint"]["steps"][0]["term"]:s["fit"]["joint"]["steps"][0]["beta"]} if terms else {})
    assert set(s["terms"]["signed"])==set(terms)
    for name,b in terms.items():
        k=keys.index(name)
        same(s["terms"]["signed"][name],math.copysign(1.,b)/math.sqrt(statistics.mean(a[k][k] for a in tables)))
    # Recover the actual decrease in squared error in each cohort from original columns.
    gains={}
    loadings={}
    for name in ("joint","mean","simple","first","separate","single","before"):
        b=[s["terms"][name].get(k,0.) for k in keys]
        cohorts=[]
        correlations=[]
        for cell,(A,c) in enumerate(zip(tables,t["xy"],strict=True)):
            variance_b=sum(b[j]*A[j][k]*b[k] for k in range(n) for j in range(n))
            improvement=2*sum(v*q for v,q in zip(c,b))-variance_b
            cohorts.append(improvement)
            u=exposure(A)
            denom=variance_b*variance(u)
            correlations.append(sum(v*q for v,q in zip(b,u))/math.sqrt(denom) if denom>1.e-20 else None)
            if name in ("joint","mean","simple","separate"):
                same(improvement,sum(step["gain"][cell] for step in s["fit"][name]["steps"]),1.e-11)
        gains[name]=cohorts
        loadings[name]=correlations
    def values(name):
        idx=m["columns"].index(name)
        return [row[idx] for row in m["data"]]
    def verify(xs,given):
        mean=statistics.mean(xs)
        z=[u-mean for u in xs]
        se=math.sqrt(max(0,sum(a*a for a in z)+2*sum((1-h/4)*sum(a*b for a,b in zip(z,z[h:])) for h in (1,2,3))))/48
        same(mean,given["mean"],1.e-5)
        same(se,given["se3"],1.e-5)
        years=[sum(xs[k:k+12]) for k in range(0,48,12)]
        for i,v in enumerate(years):same(v,given["annual"][str(2019+i)],1.e-4)
        return dict(mean=mean,se3=se,total=sum(xs),withoutBest=sum(xs)-max(years),annual=years)
    qualified=any("_" in k for k in terms)
    pos={};effect={}
    for suffix in ("","_liquid"):
        anchor=values("joint"+suffix)
        for model in ("joint","mean","simple","first","signed"):
            k=model+suffix
            a=values(k)
            p=s["positions"][k]
            assert 0<=p["live"]<=p["days"] and 0<=p["missing"]<=1.00001
            same(p["validationBp"],sum(a),1.e-4)
            same(p["longBp"],sum(values(k+"_long")),1.e-4)
            same(p["shortBp"],sum(a)-p["longBp"],1.e-4)
            pos[k]=verify(a,p["monthly"])
            if model=="joint":
                qualified=qualified and p["checkRatio"]>0 and p["validationRatio"]>0
            else:
                diff=[q-v for q,v in zip(anchor,a)]
                effect[k]=verify(diff,s["difference"][k])
                if model in ("simple","first"):qualified=qualified and sum(diff)>0
    assert bool(qualified)==s["promote"]
    orth=len(full)>=2
    assoc={}
    periods={}
    for suffix in ("","_liquid"):
        separate=values("separate"+suffix)
        baseline=values("common"+suffix)
        for name in ("joint","separate","before","single","common"):
            label=name+suffix
            y=values(label);p=s["positions"][label]
            assert 0<=p["live"]<=p["days"] and 0<=p["missing"]<=1.00001
            same(p["validationBp"],sum(y),1.e-4)
            same(p["longBp"],sum(values(label+"_long")),1.e-4)
            same(p["shortBp"],sum(y)-p["longBp"],1.e-4)
            pos[label]=verify(y,p["monthly"])
            periods[label]=[p["checkRatio"],p["validationRatio"]]
            if name!="separate":
                ref="separate_"+label
                effect[ref]=verify([a-b for a,b in zip(separate,y)],s["difference"][ref])
            if name in ("joint","separate","before"):
                if min(statistics.stdev(y),statistics.stdev(baseline))>0:
                    assoc[label]=statistics.correlation(y,baseline)
                    same(assoc[label],s["association"][label],1.e-6)
                else:
                    assert s["association"][label] is None
                    assoc[label]=None
        chk,late=periods["separate"+suffix]
        rho=assoc["separate"+suffix]
        orth=(orth and chk>0 and late>=.8 and effect["separate_single"+suffix]["mean"]>0
              and rho is not None and abs(rho)<=.5)
    assert bool(orth)==s["promoteSeparate"]
    return dict(gains=gains,cohortExposure=loadings,association=assoc,ratios=periods,promoteSeparate=orth,terms=s["terms"],cells=t["cells"],days=t["days"],observations=t["samples"],
                positions=pos,effects=effect,promote=qualified)
