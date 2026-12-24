"""Learn when trading pressure or company information better predicts stock returns."""
from ml_panel import SETTINGS, inspect_request


def company():
    return {"cash":("cashflow_op / cap","经营现金流与市值之比"),
            "operations":("operating_income / assets","经营利润与资产之比"),
            "earnings":("anl4_afv4_eps_mean / close","分析师每股收益预期与股价之比"),
            "ratio":("cashflow / enterprise_value","现金流与企业价值之比")}


def activity():
    return {
        "all":("ts_mean(reported_short_sale_share_quantity / reported_total_trade_share_quantity, 5)", "综合口径五日卖空占比均值"),
        "regular":("ts_delta(ts_mean(executed_short_trade_share_count / aggregate_executed_trade_share_count, 5), 21)", "常规时段五日卖空占比均值的二十一日差"),
        "arca":("ts_delta(ts_mean(shrt36_svol / shrt36_totalvolume, 5), 21)", "NYSE Arca五日卖空占比均值的二十一日差"),
        "nasdaq":("ts_mean(inst20_sq_sv / inst20_sq_tv, 5)", "Nasdaq Carteret 报告五日卖空占比均值"),
        "nyse":("ts_delta(ts_mean(inst20_yx_sv / inst20_yx_tv, 5), 21)", "NYSE 场外报告五日卖空占比均值的二十一日差"),
        "bzx":("ts_mean(shrt43_batsshvol_svol / shrt43_batsshvol_totalvolume, 5)", "BZX五日卖空占比均值"),
        "byx":("ts_delta(ts_mean(shrt43_byxxshvol_svol / shrt43_byxxshvol_totalvolume, 5), 21)", "BYX五日卖空占比均值的二十一日差"),
        "edgx":("ts_mean(shrt43_edgxshvol_svol / shrt43_edgxshvol_totalvolume, 5)", "EDGX五日卖空占比均值")
    }


def mixing_code(source,metric,term,mode,h=5,window=378,pooled=False):
    state=activity()[source][0]
    fund=company()[metric][0]
    rows=["pressure = add(rank(ts_mean(vwap / close, 3)) - 0.5, 0, filter=true)",
          "rush = add(rank(volume / ts_delay(ts_mean(volume, 20), 1)) - 0.5, 0, filter=true)",
          "pricecase = pressure * (1 + 3 * rush)",
          f"quotecase = rank(implied_volatility_call_{term} - implied_volatility_put_{term}) - 0.5",
          f"firmcase = add(quotecase, add(rank({fund}) - 0.5, 0, filter=true), filter=true)",
          "priorview = 0.004 * (pricecase + firmcase)"]
    if mode=="frozen":
        if pooled:
            raise ValueError("Direct scores have no learned slope")
        return ";\n".join(rows+["priorview"])
    if mode not in ("cash","ranked"):
        raise ValueError("Unknown stock outcome")
    if pooled:
        rows+=["tilt = pricecase - firmcase"]
    else:
        rows+=[f"intensity = add(2 * rank({state}) - 1, 0, filter=true)",
               "tilt = intensity * (pricecase - firmcase)"]
    rows+=[f"forwardmove = vwap / ts_delay(vwap, {h}) - 1"]
    if mode=="ranked":
        rows+=["paylabel = group_rank(forwardmove, industry) - 0.5"]
    else:
        rows+=["excessmove = group_neutralize(forwardmove, industry)",
               "paylabel = max(-0.5, min(0.5, excessmove / 0.16)) + 0 * excessmove"]
    rows+=["settledpay = ts_delay(paylabel, 1)",
           f"oldtilt = ts_delay(tilt, {h+2}) + 0 * settledpay",
           f"errorval = settledpay - ts_delay(priorview, {h+2})",
           f"crosspay = ts_mean(group_mean(oldtilt * errorval, 1, market), {window})",
           f"spreadpower = ts_mean(group_mean(oldtilt * oldtilt, 1, market), {window})",
           "slopeval = min(0.004, max(-0.004, crosspay / (spreadpower + 0.025)))",
           "priorview + slopeval * tilt + 0 * crosspay"]
    return ";\n".join(rows)


def mixing_request(source,metric,term,mode,h=5,w=378,pooled=False):
    code=mixing_code(source,metric,term,mode,h,w,pooled)
    body=dict(type="REGULAR",settings=dict(SETTINGS,decay=12),regular=code)
    errors=inspect_request(body)["errors"]
    if errors:
        raise ValueError(errors)
    return body


def sale_arms():
    arms=[]
    for label,mode,pooled in (("cashState","cash",False),("cashCommon","cash",True),
                              ("fixedMix","frozen",False),("rankState","ranked",False),("rankCommon","ranked",True)):
        req=mixing_request("all","cash",60,mode,h=5,w=315,pooled=pooled)
        arms.append(dict(arm=label,request=req))
    return arms


def sale_contrasts(names):
    return [(l,r) for l,r in [("cashState","cashCommon"),("rankState","rankCommon"),
                              ("cashState","fixedMix"),("rankState","fixedMix"),("cashState","rankState")]
            if l in names and r in names]
