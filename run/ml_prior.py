"""Match previously measured reference curves by account, simulation receipt and full stock request."""
from discovery_book import key, read, save
from discovery_search import detail_key
from ml_attribution import spread_stats
from ml_study import development


def prior_receipt(root,ref,request,history):
    a=ref["id"]
    if key(ref)!=detail_key(request) or request["regular"]!=ref["regular"]["code"]:
        return None
    for t in reversed(history):
        if t.get("interrupted") or not t.get("closed"):
            continue
        d=root/t["folder"]
        path=d/"daily-pnl"/(a+".json")
        if not path.is_file():
            continue
        binding={k:t[k] for k in ("cycle","version","executor")}
        if read(d/"binding.json")!=binding:
            continue
        rows=[j for j in read(d/"results-state.json",[]) if j.get("alpha")==a]
        if len(rows)!=1:
            continue
        j=rows[0]
        if (j.get("binding")!=binding or j.get("state")!="complete" or
                (j.get("dispatch") or {}).get("status")!=201 or
                ((j.get("progress") or {}).get("body") or {}).get("alpha")!=a):
            continue
        old=j.get("detail") or {}
        if (old.get("id")!=a or old.get("author")!=ref["author"] or
                key(old)!=key(ref) or detail_key(j["request"])!=key(ref) or
                old["regular"]["code"]!=ref["regular"]["code"] or
                j["request"]["regular"]!=ref["regular"]["code"]):
            continue
        reply=read(path)
        if (reply.get("path")=="/alphas/"+a+"/recordsets/daily-pnl" and reply.get("status")==200
                and (reply.get("body") or {}).get("schema",{}).get("name")=="daily-pnl"
                and reply["body"].get("records")):
            return t["cycle"],reply
    return None


def restore_known(folder,items,parents,history,allowed):
    saved=read(folder/"curve-sources.json",{})
    for a,request in items.items():
        if not allowed("study"):
            return
        path=folder/"daily-pnl"/(a+".json")
        if path.exists():
            continue
        source=prior_receipt(folder.parent,parents[a],request,history)
        if source:
            cycle,reply=source
            if not allowed("study"):
                return
            path.parent.mkdir(exist_ok=True)
            save(path,reply)
            saved[a]=cycle
            save(folder/"curve-sources.json",saved)


def contribution(folder,alpha,reference):
    def daily(k):
        reply=read(folder/"daily-pnl"/(k+".json"))
        if not reply or reply.get("path")!="/alphas/"+k+"/recordsets/daily-pnl":
            raise ValueError("Wrong attribution curve")
        return development(reply)
    actual,base=daily(alpha).align(daily(reference),join="inner")
    if len(base)<500 or min(base.std(),actual.std())<=0:
        return None
    diff=actual-base
    return dict(alpha=reference,days=len(diff),start=str(diff.index[0].date()),end=str(diff.index[-1].date()),
                differenceDays=int(diff.ne(0).sum()),correlation=float(actual.corr(base)),
                actual=float(actual.sum()),before=float(base.sum()),total=spread_stats(diff),
                validation=spread_stats(diff.loc["2019-01-01":]))
