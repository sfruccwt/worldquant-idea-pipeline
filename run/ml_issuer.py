"""Predict errors from contemporaneous option quotes on a different set of issuers."""
from ml_panel import SETTINGS, inspect_request


def borrowing_inputs():
    return {
        "rate":("mean_loan_rate","成交加权借券费率"),
        "collateral":("shrt7_combo_loanrate1","现金抵押的标准化费率"),
        "use":("loan_utilization_ratio_d1","可贷股票使用率"),
        "demand":("borrow_activity_score","借券需求评分"),
    }


def cross_issuer_code(field,mode,h=5,w=378,tenor=30,length=10):
    if mode not in ("other","fixed","direct","own","start"):
        raise ValueError(mode)
    rows=[f"locationval = rank(ts_mean(vec_avg({field}), {length}))",
          'bucketval = bucket(locationval, buckets="0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9")',
          "sideval = group_rank(cap, bucketval) > 0.5",
          f"ownquote = rank(ts_backfill(implied_volatility_call_{tenor} - implied_volatility_put_{tenor}, 5)) - 0.5",
          "upperval = group_mean(if_else(sideval, ownquote, NaN), 1, bucketval)",
          "lowerval = group_mean(if_else(sideval, NaN, ownquote), 1, bucketval)",
          "oppositeval = if_else(sideval, lowerval, upperval)",
          "pressval = rank(ts_mean(vwap / close, 3)) - 0.5",
          "revisedval = add(rank(ts_delta(anl4_afv4_eps_mean, 63) / close) - 0.5, 0, filter=true)",
          "supplymask = 0 * add(locationval, ownquote, oppositeval, pressval, rank(cap))",
          "startval = 0.008 * (pressval + 0.5 * revisedval) + supplymask"]
    if mode=="start":
        return ";\n".join(rows+["startval"])
    if mode=="direct":
        term="0.5 - locationval"
    elif mode=="own":
        term="ownquote"
    else:
        term="rank(oppositeval) - 0.5"
    rows.append(f"sourceval = {term} + supplymask")
    if mode=="fixed":
        return ";\n".join(rows+["startval + 0.008 * sourceval"])
    rows.extend([f"targetval = group_rank(vwap / ts_delay(vwap, {h}), industry) - 0.5",
                 f"errorval = ts_delay(targetval, 1) - ts_delay(startval, {h+2})",
                 f"historyval = ts_delay(sourceval, {h+2}) + 0 * errorval",
                 f"crossval = ts_mean(group_mean(historyval * errorval, 1, market), {w})",
                 f"squareval = ts_mean(group_mean(historyval * historyval, 1, market), {w})",
                 "startval + sourceval * crossval / (squareval + 0.02)"])
    return ";\n".join(rows)


def cross_request(field,mode,**params):
    code=cross_issuer_code(field,mode,**params)
    req=dict(type="REGULAR",settings=dict(SETTINGS,decay=9),regular=code)
    issues=inspect_request(req)["errors"]
    if issues:
        raise ValueError(issues)
    return req


def issuer_arms():
    return [dict(arm=k+"_"+mode,characteristic=name,request=cross_request(field,mode))
            for k,(field,name) in borrowing_inputs().items()
            for mode in ("other","fixed","direct","own","start")]


def issuer_contrasts(columns):
    for k in borrowing_inputs():
        for suffix in ("fixed","direct","own","start"):
            a,b=k+"_other",k+"_"+suffix
            if a in columns and b in columns:
                yield a,b
