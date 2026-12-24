"""Fit position-aware stock regressions from a verified aggregate panel."""
from datetime import datetime
from itertools import islice
from random import Random

import numpy as np

from discovery_book import read
from discovery_search import detail_key
from ml_margin_verify import check_margin
from ml_margin_expression import margin_request
from ml_margin import margin_choices, margin_sequence

LABELS = dict(move="三日回撤", close="三日收盘偏离", skew="认购认沽波动率差",
              cash="经营现金流收益率", forward="近月合成远期", spot="外推合成即期价",
              slope="合成远期斜率", liquid="成交金额", risk="近期波动", volume="异常成交")
LABELS.update(income="营业利润收益率",operations="营业利润除以资产",eps="预期每股收益除以股价",
              revision="预期每股收益的季度变化除以股价",short="空头持仓反向",
              reaction="消息价格相对其后成交均价",post="盘后均价相对收盘价")


def allowed_starts(gates,binding):
    """A denied inspection cannot count as a successful gate."""
    usable=[]
    blocked=[]
    for ix,row in enumerate(gates):
        if "denied" not in row:
            if row["binding"]!=binding:
                raise ValueError("Wrong inspection or study identity")
            usable.append(row)
            continue
        following=gates[ix+1] if ix+1<len(gates) else {}
        if (row["binding"] is not None or row["action"]!="study" or row.get("stage")!="labs_inspect"
                or not row["denied"] or following.get("binding")!=binding or "denied" in following
                or following.get("action")!=row["action"] or following.get("stage")!=row["stage"]
                or datetime.fromisoformat(following["at"])<=datetime.fromisoformat(row["at"]) or any(q.get("stage","").startswith("console_") for q in usable)):
            raise ValueError("Unresolved research authorization")
        blocked.append(dict(stage=row["stage"],at=row["at"],denied=row["denied"],allowedAt=following["at"]))
    return usable,blocked


def training_sample(root, runs):
    """A checked original study is the only source of stock observations."""
    r, = [x for x in runs if x["task"].split()[0] == "ML40" and x.get("closed")
          and x["kind"] == "study" and not x["interrupted"] and x["slots"] == 0]
    folder = root / r["folder"]
    origin = {k:r[k] for k in ("cycle", "version", "executor")}
    execution = read(folder / "execution.json")
    verification = read(folder / "aggregate-verification.json")
    checkpoint = read(folder / "checkpoint.json")
    cleanup = read(folder / "browser-cleanup.json")
    if not (read(folder / "binding.json") == origin == execution["binding"] ==
            verification["binding"] == checkpoint["binding"]
            and cleanup["closed"] and cleanup["remaining"] == 0
            and execution["status"] == "complete" and execution["accountMatched"]
            and verification["status"] == "verified" and checkpoint["verified"]
            and (execution["region"], execution["delay"], execution["universe"]) == ("USA", 1, "TOP3000")
            and execution["through"] < "2023" and __debug__):
        raise ValueError("Unverified stock research input")
    gates = read(folder / "research-gate.json")
    start, end = (datetime.fromisoformat(r[k]) for k in ("claimed","drain"))
    gates,denials = allowed_starts(gates, origin)
    for blocked in denials:
        if not start<=datetime.fromisoformat(blocked["at"])<end:
            raise ValueError("Inspection outside the research window")
    if not gates or not any(q["action"]=="study" for q in gates) or any(
            q["binding"]!=origin or datetime.fromisoformat(q["at"])<start
            or (q["action"]!="settle" and datetime.fromisoformat(q["at"])>=end) for q in gates):
        raise ValueError("Unverified training window")
    report = read(folder / "summary.json")
    evidence=check_margin(report,read(folder/"by-month.json"))
    if not (report.get("fieldReads") and evidence["promote"]):
        raise ValueError("No approved transfer to the simulator")
    kept={}
    for i,entry in enumerate(report["selected"]):
        if i in evidence["promote"]:
            for mode,terms in entry["terms"].items():
                expected=margin_request(terms)
                if read(folder/f"expression-m{i}-{mode}.json")!=expected:
                    raise ValueError("Different model from the verified panel")
            kept[str(i)]=entry
    table=report["training"]
    return dict(source=origin,keys=table["keys"],days=evidence["fitDays"],samples=evidence["samples"],
                selected=report["selected"],kept=kept),table


def explain(support):
    return "、".join(" × ".join(LABELS[q] for q in key.split("_")) for key in support)


def rank_order(table,origin,ticket):
    """Carry eligible frozen signals first. Then fit previously untested column sets."""
    choices=margin_choices(table)
    order=margin_sequence(table,choices)
    selected=origin["selected"]
    first=list(islice(order,len(selected)))
    if len(first)!=len(selected):
        raise ValueError("Missing original selections")
    for j,(fit,record) in enumerate(zip(first,selected)):
        assert fit["support"]==record["support"] and np.isclose(fit["criterion"],record["criterion"],atol=1.e-9)
        for key,model in fit["models"].items():
            assert model["terms"].keys()==record["terms"][key].keys()
            for k,v in model["terms"].items():
                assert np.isclose(v,record["terms"][key][k],rtol=1.e-8,atol=1.e-11)
            if str(j) in origin["kept"] and margin_request(model["terms"])!=margin_request(record["terms"][key]):
                raise ValueError("Reconstructed coefficients changed a frozen expression")
        if str(j) in origin["kept"]:
            yield j,fit
    rng=Random(ticket)
    while True:
        block=list(islice(order,5))
        if not block:
            return
        rng.shuffle(block)
        for refit in block:
            if refit["criterion"]>0:
                yield None,refit


def reduced_score(meta):
    return margin_request(meta["reduced"])


def proposals(trial,prior,origin,table,limit=150):
    if not origin["kept"]:
        raise ValueError("No eligible stock model")
    used=set()
    previous=set(prior)
    reserved=set()
    out=[]
    for link,entry in rank_order(table,origin,trial["ticket"]):
        if len(out)+2>limit:
            break
        models=entry["models"]
        support=entry["support"]
        fixed={k:1. for k in support}
        reduced=models["shorter"]["terms"]
        fixed_req=margin_request(fixed)
        extra_req=margin_request(reduced)
        requests={m:margin_request(models[m]["terms"]) for m in ("guarded","plain")}
        ids={detail_key(r) for r in requests.values()}
        ctrls={detail_key(r) for r in (fixed_req,extra_req)}
        if len(ids)!=2 or not ids.isdisjoint(used|reserved|previous):
            continue
        if len(ctrls)!=2 or not ctrls.isdisjoint(used|ids):
            continue
        reserved.update(ctrls)
        used.update(ids)
        first=len(out)<16
        for mode,request in requests.items():
            name="m"+str(link)+"_"+mode+"_all" if link is not None else None
            meta=dict(algorithm="holding_limits",family="terms_"+"_".join(support),mode=mode,
                      support=support,features=explain(support),bridge=name,origin=origin["source"],
                      fit=models[mode],criterion=entry["criterion"],reduced=reduced,fixed=fixed,
                      window=origin["days"][0],horizon=1,pairedStart=first,fitSingle=first,
                      priorExtra=prior.get(detail_key(extra_req)),controlName="四项等权",
                      secondName="前三项受约束回归")
            out.append(dict(request=request,ml=meta,controlCode=fixed_req["regular"],
                            priorControl=prior.get(detail_key(fixed_req))))
    return out
