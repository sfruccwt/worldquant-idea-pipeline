"""Stock news predictors for future return tails within the same starting-size group."""
from itertools import combinations,product
from random import Random

from discovery_search import detail_key
from ml_news import sources
from ml_panel import SETTINGS, inspect_request


def definitions():
    s=sources()
    names={"eps_change":("ts_delta(anl4_afv4_eps_mean, 63) / close",1,"每股盈利预期季度变化相对股价")}
    for i,timing in enumerate(("本财年","下一季")):
        cuts=s["cuts"]
        names["cuts"+str(i)]=(cuts[i],-1,timing+"近三十日预期下调数")
        names["recent"+str(i)]=(cuts[i+2]+" - "+cuts[i]+" * 0.2333333333",-1,timing+"七日下调相对三十日进度")
    for i,kind in enumerate(("盈利能力","现金流","杠杆")):
        fields=s["answers"]
        names["answer"+str(i)]=(fields[i]+" / "+fields[-1],-1,"电话会"+kind+"负面回答占比")
    for i,kind in enumerate(("上财年盈利","上季营收")):
        names["surprise"+str(i)]=(s["surprise"][i],1,kind+"超预期幅度")
    for i,timing in enumerate(("一月","一年")):
        names["insiders"+str(i)]=(s["insiders"][i],1,timing+"内部人买入金额占比")
    return names


def score(left,right,h,w,mode):
    if mode not in ("tails","continuous","fixed"):
        raise ValueError(mode)
    fields=definitions()
    code=['capitalpos = rank(cap)',
          'capitalbin = bucket(capitalpos, buckets="0.2,0.4,0.6,0.8")']
    for k,name in zip(("first","second"),(left,right)):
        expr,sign,_=fields[name]
        part=f"rank({expr})"
        if sign==-1:
            part="1 - "+part
        code.extend([f"{k}raw = {part}",
                     f"{k}val = group_neutralize(if_else(is_nan({k}raw), 0.5, {k}raw), capitalbin)"])
    if mode=="fixed":
        return ";\n".join([*code,"firstval + secondval"])
    code += [f'originbin = bucket(ts_delay(capitalpos, {h+1}), buckets="0.2,0.4,0.6,0.8")',
             f"orderlabel = ts_delay(group_rank(ts_product(1 + returns, {h}), originbin), 1)",
             f"firstpast = ts_delay(firstval, {h+2})",f"secondpast = ts_delay(secondval, {h+2})"]
    if mode=="tails":
        code += ["responseval = if_else(orderlabel > 0.8, 1, if_else(orderlabel <= 0.2, -1, 0)) + 0 * orderlabel",
                 "firstxy = firstpast * responseval", "secondxy = secondpast * responseval",
                 "firstx = firstxy","secondx = secondxy"]
        penalty=.016
    else:
        code += ["responseval = orderlabel * 2 - 1", "firstxy = firstpast * responseval",
                 "secondxy = secondpast * responseval","firstx = firstpast + 0 * orderlabel",
                 "secondx = secondpast + 0 * orderlabel"]
        penalty=.04
    for name,v in (("nxx","firstx * firstx"),("nxz","firstx * secondx"),("nzz","secondx * secondx"),
                   ("nxy","firstxy"),("nzy","secondxy")):
        diag=f" + {penalty:g}" if name in ("nxx","nzz") else ""
        code.append(f"{name} = ts_mean(group_mean({v}, 1, market), {w}){diag}")
    code.append("(firstval * (nxy * nzz - nzy * nxz) + secondval * (nzy * nxx - nxy * nxz)) / (nxx * nzz - nxz * nxz)")
    return ";\n".join(code)


def design(left,right,h,w,mode):
    def make(arm):
        code=score(left,right,h,w,arm)
        req=dict(type="REGULAR",settings=dict(SETTINGS,decay=6),regular=code)
        defects=inspect_request(req)["errors"]
        if defects:
            raise ValueError(defects)
        return req
    info=definitions()
    labels=[("正向" if info[k][1]==1 else "反向")+info[k][2] for k in (left,right)]
    meta=dict(family=left+"__"+right,algorithm="size_tail",mode=mode,window=w,horizon=h,
              features="、".join(labels),first=left,second=right,penalty=.016 if mode=="tails" else .04)
    return make(mode),make("fixed"),meta


def wide_score(keys,h,w,mode):
    """A single joint gradient step from zero, rebuilt daily from matured stock returns."""
    if mode not in ("tails","continuous","fixed") or len(keys)<3:
        raise ValueError("Expected at least three features")
    fields=definitions()
    code=["capitalpos = rank(cap)",'capitalbin = bucket(capitalpos, buckets="0.2,0.4,0.6,0.8")']
    factors=[]
    for i,key in enumerate(keys):
        expr,sign,_=fields[key]
        part=f"rank({expr})"
        if sign<0:
            part="1 - "+part
        code += [f"level{i} = {part}",
                 f"stock{i} = group_neutralize(if_else(is_nan(level{i}), 0.5, level{i}), capitalbin)"]
        factors.append(f"stock{i}")
    if mode=="fixed":
        return ";\n".join([*code," + ".join(factors)])
    code += [f'originbin = bucket(ts_delay(capitalpos, {h+1}), buckets="0.2,0.4,0.6,0.8")',
             f"orderlabel = ts_delay(group_rank(ts_product(1 + returns, {h}), originbin), 1)"]
    if mode=="tails":
        code.append("responseval = if_else(orderlabel > 0.8, 1, if_else(orderlabel <= 0.2, -1, 0)) + 0 * orderlabel")
    else:
        code.append("responseval = orderlabel * 2 - 1")
    terms=[]
    for i,col in enumerate(factors):
        code.append(f"response{i} = ts_mean(group_mean(ts_delay({col}, {h+2}) * responseval, 1, market), {w})")
        terms.append(f"{col} * response{i}")
    return ";\n".join([*code," + ".join(terms)])


def training_set(cols,h,w,mode):
    if len(cols)==2:
        return design(*cols,h,w,mode)
    def body(tag):
        request=dict(type="REGULAR",settings=dict(SETTINGS,decay=6),
                     regular=wide_score(cols,h,w,tag))
        errors=inspect_request(request)["errors"]
        if errors:
            raise ValueError(errors)
        return request
    lookup=definitions()
    title="、".join(("正向" if lookup[c][1]==1 else "反向")+lookup[c][2] for c in cols)
    info=dict(algorithm="size_tail",family="__".join(cols),mode=mode,horizon=h,window=w,
              features=title,columns=list(cols),fit="gradient")
    return body(mode),body("fixed"),info


def subsets(rng):
    names=selected_columns()
    order=[]
    for size in range(len(names),1,-1):
        items=list(combinations(names,size))
        rng.shuffle(items)
        order.extend(items)
    return order



def proposals(trial,prior,limit=150):
    rng=Random(trial["ticket"])
    pairs=subsets(rng)
    known=set(prior)
    queues={}
    for pair in pairs:
        choices=list(product((5,10,20),(252,378,504)))
        primary=(10,378)
        choices.remove(primary)
        rng.shuffle(choices)
        queues[pair]=choices+[primary]
    matched=set()
    out=[]
    while len(out)<limit and any(queues.values()):
        for pair,queue in queues.items():
            while queue and len(out)<limit:
                h,w=queue.pop()
                first=pair not in matched
                modes=("tails","continuous") if first else ("tails",)
                batch=[training_set(pair,h,w,mode) for mode in modes]
                if any(detail_key(r) in known for r,ctrl,meta in batch):
                    continue
                if len(out)+len(batch)>limit:
                    return out
                for req,ctrl,meta in batch:
                    known.add(detail_key(req))
                    meta["pairedStart"]=first
                    out.append(dict(request=req,ml=meta,controlCode=ctrl["regular"],
                                    priorControl=prior.get(detail_key(ctrl))))
                matched.add(pair)
                break
    return out


def selected_columns():
    return ["eps_change","insiders1","recent1","surprise1"]
