"""Fit a stock's new feature slope on its own sequence of historical peer groups."""
from itertools import product
from random import Random

from discovery_search import detail_key
from ml_panel import SETTINGS, inspect_request
from ml_separate import score_code


def profiles():
    return {
        "operating":("cashflow_op / cap","经营现金流收益率","size"),
        "revision":("ts_delta(anl4_afv4_eps_mean, 63) / close","近季预期每股盈利变化相对股价","size"),
        "spread":("implied_volatility_call_60 - implied_volatility_put_60","六十日期权波动率差","risk"),
        "surprise":("actual_vs_predicted_surprise_pct_quarterly_revenue_long","上季销售意外","size"),
        "borrow":("ts_mean(vec_avg(mean_loan_rate), 10)","十日借券费率","risk"),
        "accrual":("(cashflow_op - income) / assets","经营现金流减净利润相对总资产","size"),
        "insider":("buy_to_total_amount_ratio_1yr","近一年内部人买入金额占比","trade"),
        "utilization":("ts_mean(vec_avg(loan_utilization_ratio_d1), 15)","十五日可贷股票使用率","risk"),
    }


def profile_score(feature,mode,h=5,w=378,prior=.02,penalty=.12):
    lines=score_code("two",5,378,"fixed").split(";\n")
    if mode=="base":
        return ";\n".join(lines)
    expr,_,partition=profiles()[feature]
    initial=lines.pop()
    lines.append(f"priorval = {prior:g} * ({initial})")
    col="inputval2" if feature=="operating" else f"add(rank({expr}) - 0.5, 0, filter=true)"
    lines.append(f"sourceval = {col}")
    if mode=="constant":
        sign="-" if feature in ("borrow","utilization") else "+"
        return ";\n".join(lines+[f"priorval {sign} 0.004 * sourceval"])
    if mode=="peer":
        location={"size":"rank(cap)","risk":"inputval4 + 0.5","trade":"inputval3 + 0.5"}[partition]
        lines.append(f'peerbin = bucket(ts_delay({location}, {h+2}), buckets="0.25,0.5,0.75")')
        group="peerbin"
    elif mode=="shared":
        group="market"
    else:
        raise ValueError(mode)
    lines.extend([f"responseval = ts_delay(group_rank(vwap / ts_delay(vwap, {h}), industry) - 0.5, 1)",
                  f"errorval = responseval - ts_delay(priorval, {h+2})",
                  f"oldsource = ts_delay(sourceval, {h+2}) + 0 * errorval",
                  f"curveval = ts_mean(group_mean(oldsource * errorval, 1, {group}), {w})",
                  f"squareval = ts_mean(group_mean(oldsource * oldsource, 1, {group}), {w})",
                  f"priorval + add(sourceval * curveval / (squareval + {penalty:g}), 0, filter=true)"])
    return ";\n".join(lines)


def profile_request(key,mode,**kwargs):
    code=profile_score(key,mode,**kwargs)
    req=dict(type="REGULAR",settings=dict(SETTINGS,decay=9),regular=code)
    checks=inspect_request(req)
    if checks["errors"]:
        raise ValueError(checks["errors"])
    return req


def profile_candidates(feature,h,w,mode):
    desc,group=profiles()[feature][1:]
    plan=profile_request(feature,mode,h=h,w=w)
    fixed=profile_request(feature,"constant")
    group_name={"size":"市值","risk":"二十日收益均方","trade":"相对成交量"}[group]
    meta=dict(algorithm="peer_path",family=feature,mode=mode,features=desc,
              historyGroup=group_name,horizon=h,window=w,penalty=.12,
              controlSlope=-.004 if feature in ("borrow","utilization") else .004)
    return plan,fixed,meta


def proposals(trial,prior,limit=150):
    rng=Random(trial["ticket"])
    variants=list(product((3,5,10,15,21),(252,378,504)))
    variants.remove((5,378))
    rng.shuffle(variants)
    initial=set()
    seen=set(prior)
    out=[]
    for h,w in [(5,378),*variants]:
        pool=list(profiles())
        rng.shuffle(pool)
        for k in pool:
            match=[profile_candidates(k,h,w,mode) for mode in ("peer","shared")]
            if any(detail_key(req) in seen for req,_,_ in match):
                continue
            if len(out)+len(match)>limit:
                return out
            for req,ref,meta in match:
                seen.add(detail_key(req))
                meta["pairedStart"]=k not in initial
                out.append(dict(request=req,ml=meta,controlCode=ref["regular"],
                                priorControl=prior.get(detail_key(ref))))
            initial.add(k)
    return out
