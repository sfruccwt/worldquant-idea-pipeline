"""Online local-mean regression for the forward-return shape of a stock characteristic."""
from random import Random

from ml_panel import SETTINGS, inspect_request


def inputs():
    return {
        "loans":[("-ts_mean(vec_avg(borrow_activity_score), 15)", "近十五日借券需求评分低"),
                 ("-ts_mean(vec_avg(loan_utilization_ratio_d1), 15)", "近十五日可贷筹码使用率低"),
                 ("-ts_delta(vec_avg(loan_utilization_ratio_d1), 21)", "近月可贷筹码使用率下降"),
                 ("-ts_mean(vec_avg(mean_loan_rate), 10)", "近十日借券费率低")],
        "flow":[("ts_mean(customer_vol_imbalance, 10)", "客户看多相对看空成交量高"),
                ("ts_mean(pro_customer_trade_imbalance, 10)", "专业客户看多相对看空笔数高"),
                ("ts_mean(firm_trade_imbalance, 10)", "机构看多相对看空笔数高"),
                ("ts_mean(customer_trade_imbalance - market_maker_trade_imbalance, 10)", "客户相对做市商看多交易偏多")],
        "auction":[("-ts_mean(vec_avg(closing_auction_dislocation_5min), 5)", "近五日收盘集合竞价相对五分钟前中点价格变化小"),
                   ("-ts_mean(vec_avg(closing_auction_dislocation_last), 5)", "近五日收盘集合竞价相对最后中点价格变化小"),
                   ("-ts_mean(mean_bid_price_return_30m_pre_close_2, 5)", "收市前三十分钟买价收益低"),
                   ("ts_mean(avg_vwap_to_last_price_ratio, 5)", "分时成交均价相对分时最后成交价高")],
        "book":[("ts_mean(vec_avg(bid_trade_imbalance_all_levels) - vec_avg(ask_trade_imbalance_all_levels), 10)", "各档买卖方向成交份额之差高"),
                ("ts_mean(vec_avg(twa_notional_bid_10bps) / vec_avg(twa_notional_ask_10bps), 10)", "买一和卖一附近的买方金额相对多"),
                ("-ts_mean(vec_avg(trade_market_impact_coefficient), 10)", "近十日成交的即时价格冲击小")],
        "holders":[("ts_delta(vec_avg(holder_account_total), 42)", "两月持有该股的基金账户数增加"),
                   ("ts_delta(vec_avg(mean_security_weight_active), 21)", "主动账户平均持股比重上升"),
                   ("-ts_mean(vec_avg(herfindahl_index_holdings), 21)", "近期账户持仓分散")],
    }


def curve(feature, horizon, window, form):
    """Interpolate the three fitted means, or constrain the middle to the endpoints' average."""
    lines = [f"subject = rank({feature}) - 0.5"]
    if form == "fixed":
        return ";\n".join(lines + ["subject"])
    if form not in ("learned", "line", "relative"):
        raise ValueError(form)
    ratio = f"vwap / ts_delay(vwap, {horizon})"
    target = (f"group_neutralize(winsorize({ratio} - 1, std=3), industry)" if form == "relative"
              else f"group_rank({ratio}, industry) - 0.5")
    lines.extend([f"forwardval = ts_delay({target}, 1)",
                  "noiseguard = 0 * forwardval",
                  "radius = abs(subject)",
                  "leftpart = radius - subject", "rightpart = radius + subject"])
    knots = ["left","right"]
    if form != "line":
        lines.append("midpart = 1 - 2 * radius")
        knots.append("mid")
    for k in knots:
        lines += [f"{k}mass = ts_delay({k}part, {horizon+2}) + noiseguard",
                  f"{k}pay = {k}mass * forwardval",
                  f"{k}fit = ts_mean({k}pay - normalize({k}pay), {window}) / (ts_mean({k}mass - normalize({k}mass), {window}) + 0.02)"]
    if form != "line":
        lines.append("leftpart * leftfit + midpart * midfit + rightpart * rightfit")
    else:
        lines.append("(0.5 - subject) * leftfit + (0.5 + subject) * rightfit")
    return ";\n".join(lines)


def arms(trial):
    rng = Random(trial["ticket"])
    batch = []
    for family, choices in inputs().items():
        expr, meaning = rng.choice(choices)
        for form in ("learned","line","relative","fixed"):
            req = dict(type="REGULAR", settings=dict(SETTINGS,decay=10),
                       regular=curve(expr,5,378,form))
            issues = inspect_request(req)["errors"]
            if issues:
                raise ValueError(issues)
            batch.append(dict(arm=family+"_"+form, request=req, characteristic=meaning))
    return batch


def contrasts(columns):
    for family in inputs():
        for a,b in (("learned","line"),("learned","fixed"),("line","fixed"),("relative","learned")):
            x,z=family+"_"+a,family+"_"+b
            if x in columns and z in columns:
                yield x,z


def direction_arms():
    batch = []
    for family, feature, meaning in [
        ("interval","avg_vwap_to_last_price_ratio","分时成交均价相对分时最后成交价"),
        ("half","avg_vwap_last_half / close","后半成交量时段的平均成交均价相对收盘价"),
        ("close30","vwap_30m_pre_close_2 / close","最后三十分钟成交均价相对收盘价"),
    ]:
        raw = f"ts_mean({feature}, 5)"
        line = curve(raw,5,378,"line")
        fixed = curve(raw,5,378,"fixed")
        direction = line.rsplit(";\n",1)[0] + ";\nsign(rightfit - leftfit) * subject"
        for form, formula in (("reverse",fixed.rsplit(";\n",1)[0]+";\n-subject"),
                              ("sign",direction), ("line",line), ("fixed",fixed)):
            req = dict(type="REGULAR",settings=dict(SETTINGS,decay=10),regular=formula)
            issues = inspect_request(req)["errors"]
            if issues:
                raise ValueError(issues)
            batch.append(dict(arm=family+"_"+form,request=req,characteristic=meaning))
    return batch


def direction_contrasts(columns):
    for family in ("interval","half","close30"):
        for a,b in (("line","reverse"),("line","fixed"),("sign","reverse"),("line","sign")):
            x,z = family+"_"+a,family+"_"+b
            if x in columns and z in columns:
                yield x,z
