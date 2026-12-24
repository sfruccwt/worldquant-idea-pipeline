"""Trade the separation learned from forecast changes with an unpartitioned benchmark."""
from itertools import product
from random import Random
import math

from discovery_book import read
from discovery_search import detail_key
from ml_event_signal import event_code
from ml_panel import SETTINGS,inspect_request


def selected_rule(summary):
    """A single early split must satisfy the advance criteria in both later panels."""
    cash=summary["results"]["cash"]
    fit=cash["training"]
    rule=fit["rule"]
    if max(fit["choices"],key=lambda x:x["gain"])!=rule or rule["feature"]!="amount":
        raise ValueError("Unverified estimate-change rule")
    groups=cash["groups"]
    if not (summary["peer"] in ("industry","sector") and
            groups["selection"]["through"]<"2017"<=groups["confirmation"]["first"] and
            groups["confirmation"]["through"]<"2019"<=groups["validation"]["first"] and
            groups["validation"]["through"]<"2023" and groups["confirmation"]["frozenGain"]>0
            and groups["validation"]["rollingGain"]>0 and cash["qualified"] and
            all(cash["positions"]["split"+tag]["earlyRatio"]>0 and cash["positions"]["split"+tag]["lateRatio"]>0
                and cash["effects"]["pooled"+tag]["mean"]>0 and cash["effects"]["direction"+tag]["mean"]>0
                for tag in ("","_liquid"))):
        raise ValueError("Rule did not pass the registered development comparison")
    total=sum(rule["n"])
    if total!=groups["selection"]["n"] or min(rule["n"])<max(200,.1*total):
        raise ValueError("Training event counts")
    size=math.sqrt(sum(n*b*b for n,b in zip(rule["n"],rule["value"],strict=True))/total)
    if not math.isfinite(size) or size<=0:
        raise ValueError("Training leaf scale")
    return dict(field="cash",feature=rule["feature"],cut=rule["cut"],peer=summary["peer"],
                scale=round(1/size,7),events=total)


def load_rule(root,history):
    runs=[r for r in history if r["kind"]=="study" and not r["interrupted"] and r["slots"]==0
          and r.get("closed") and r["task"].split()[0]=="ML33"]
    if len(runs)!=1:
        raise ValueError("Expected the original forecast study")
    source=runs[0]
    p=root/source["folder"]
    expected={k:source[k] for k in ("cycle","version","executor")}
    checkpoint=read(p/"checkpoint.json")
    verify=read(p/"aggregate-verification.json")
    execution=read(p/"execution.json")
    if not (read(p/"binding.json")==expected==checkpoint["binding"]==execution["binding"]==verify["binding"]
            and checkpoint["verified"] and checkpoint["officialExampleConfirmed"]
            and execution["accountMatched"] and execution["status"]=="complete"
            and (execution["region"],execution["delay"],execution["universe"])==("USA",1,"TOP3000")
            and execution["through"]<"2023" and verify["status"]=="verified"):
        raise ValueError("Unconfirmed forecast study")
    return dict(source=expected,fit=selected_rule(read(p/"summary.json")))


def companions(term):
    skew=f"(rank(implied_volatility_call_{term} - implied_volatility_put_{term}) - 0.5)"
    forward=f"(rank(forward_price_{term} / close) - 0.5)"
    pressure="(rank(ts_mean(vwap / close, 3)) - 0.5)"
    near="(rank(vwap_30m_pre_close_2 / close) - 0.5)"
    shock="(rank(volume / adv20) - 0.5)"
    slow="(rank(cashflow_op / cap) - 0.5)"
    return dict(
        plain=("", "仅看预期修正"),
        relative=(f"{skew} + {pressure}", "看涨看跌隐含波动率差及三日收盘偏离"),
        skew=(skew,"看涨看跌隐含波动率差"),
        impulse=(f"{skew} + 3 * (rank(vwap / close) - 0.5) * {shock}", "期权差及异常成交与当日收盘偏离的交互"),
        near=(f"{skew} + {near}","期权差及末三十分钟收盘偏离"),
        forward=(f"{forward} + {pressure}","合成远期相对收盘价及三日收盘偏离"),
        slow=(f"{skew} + {slow}","期权差及经营现金流收益率"),
        active=(f"{skew} + {pressure} * rank(adv20 * close)","期权差及按成交金额加权的三日收盘偏离"),
        surprise=(f"{skew} + (rank(ts_delta(anl4_afv4_eps_mean, 63) / close) - 0.5)","期权差及季度盈利预期变动"),
        cashprice=(f"{forward} + {slow}","合成远期相对收盘价及经营现金流收益率"))


def scored(rule,mode,role="plain",term=0,span=504):
    c=event_code(rule["field"],rule["feature"],rule["cut"],mode,span,500,rule["peer"])
    context=companions(term)[role][0]
    if context:
        if mode=="direction" or term<=0:
            raise ValueError("Direct following only has the issuer event")
        rows=c.split(";\n")
        rows[-1]="updateval = "+rows[-1]
        rows.append(f"add({context}, {rule['scale']:.7f} * updateval, filter=true)")
        c=";\n".join(rows)
    body=dict(type="REGULAR",regular=c,settings=dict(SETTINGS,decay=9))
    issues=inspect_request(body)["errors"]
    if issues:
        raise ValueError(issues)
    return body


def without_events(spec):
    """For a pure event signal, direct following is the extra direction-only comparison."""
    rule=spec["tree"]["fit"]
    if spec["basis"]=="plain":
        return scored(rule,"direction")
    column=companions(spec["term"])[spec["basis"]][0]
    body=dict(type="REGULAR",regular=f"add({column}, 0, filter=true)",settings=dict(SETTINGS,decay=9))
    issues=inspect_request(body)["errors"]
    if issues:
        raise ValueError(issues)
    return body


def packages(rng):
    opening=[("plain",0),("impulse",60),("relative",20),("active",30),("forward",20),
             ("slow",90),("surprise",60),("near",30)]
    extra=[x for x in product([k for k in companions(20) if k!="plain"],(10,20,30,60,90,120,180,270,360))
           if x not in opening and (x[0] not in ("cashprice","forward") or x[1] in (20,60,90,120))]
    head=opening.pop(0)
    rng.shuffle(opening)
    rng.shuffle(extra)
    return [head,*opening,*extra]


def proposals(trial,prior,entry,limit=150):
    rule=entry["fit"]
    rng=Random(trial["ticket"])
    seen=set(prior)
    out=[]
    for span in (504,252,378,756):
        for role,term in packages(rng):
            learners={k:scored(rule,k,role,term,span) for k in ("split","centered")}
            if any(detail_key(x) in seen for x in learners.values()):
                continue
            if len(out)+len(learners)>limit:
                return out
            fixed=scored(rule,"pooled",role,term,span)
            first=len(out)<16
            for method,req in learners.items():
                seen.add(detail_key(req))
                label=companions(term)[role][1]
                meta=dict(algorithm="cash_events",mode=method,family=f"{role}_{term}_{span}",
                          features=(f"{term} 日"+label if term else label),basis=role,term=term,tree=entry,
                          horizon=5,window=span,pairedStart=first)
                meta["priorExtra"]=prior.get(detail_key(without_events(meta)))
                out.append(dict(request=req,ml=meta,controlCode=fixed["regular"],
                                priorControl=prior.get(detail_key(fixed))))
    return out
