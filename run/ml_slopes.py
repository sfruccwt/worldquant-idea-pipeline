"""Estimate how a pricing pressure forecasts subsequent returns across observable liquidity states."""
from itertools import product
from random import Random

from ml_panel import SETTINGS, inspect_request
from discovery_search import detail_key


def designs():
    # Each set uses prices from the same source for both the predictors and the forward label.
    imbalance = [
        ("mean_bid_ask_size_ratio_30m_pre_close_2","收盘前半小时买卖报价量比"),
        ("mean_bid_ask_size_ratio_daily","全天买卖报价量比"),
        ("ts_mean(avg_bid_to_ask_price_ratio, 5)","近五日平均买价相对卖价")]
    activity = [
        ("trade_volume_last_interval / ts_mean(trade_volume_last_interval, 20)", "末段成交量相对近月均量"),
        ("avg_trade_volume_last_half / ts_mean(avg_trade_volume_last_half, 20)", "后半段成交量相对近月均量"),
        ("ts_mean(std_slippage_interval, 5)","近五日分时滑点波动")]
    clock = [
        ("avg_vwap_last_half / vwap_30m_pre_close_2","成交量后半段均价相对末半小时均价"),
        ("avg_last_trade_price_last_half / vwap_30m_pre_close_2","后半段分时末价均值相对末半小时均价"),
        ("vwap_60m_pre_close_2 / vwap_30m_pre_close_2","末小时成交均价相对末半小时均价")]
    prints = [
        ("-avg_vwap_to_last_price_ratio","分时末价相对分时均价偏高程度"),
        ("avg_last_trade_price_last_half / avg_vwap_last_half","成交量后半段的分时末价均值相对均价"),
        ("-mean_bid_price_return_30m_pre_close_2","末半小时买价平均回报偏低程度")]
    session = [
        ("vwap / close","日成交均价相对收盘价"),
        ("(high - close) / (high - low)","收盘在日内区间偏低程度"),
        ("vwap / low","成交均价高于最低价的程度")]
    state = [
        ("volume / adv20","成交量相对日均量"),
        ("(high - low) / vwap","日内相对振幅"),
        ("ts_std_dev(close / ts_delay(close, 1), 21)","近期日涨跌波动")]
    cycle = [
        ("open / close","开盘相对收盘价"),
        ("ts_delay(close, 1) / open","昨收相对开盘价"),
        ("ts_delay(vwap, 1) / vwap","昨日相对今日成交均价")]
    late = [
        ("avg_vwap_last_half / close","成交量后半段均价相对收盘价"),
        ("vwap_30m_pre_close_2 / close","末半小时成交均价相对收盘价"),
        ("vwap_60m_pre_close_2 / close","末小时成交均价相对收盘价")]
    loan = [("vec_avg(loan_utilization_ratio_d1)","可贷筹码使用率"),
            ("vec_avg(borrow_activity_score)","借券需求评分"),
            ("vec_avg(mean_loan_rate)","借券费率")]
    credit = [("-vec_avg(loan_utilization_ratio_d1)","低借券使用率"),
              ("-vec_avg(borrow_activity_score)","低借券需求"),
              ("-vec_avg(mean_loan_rate)","低借券费率")]
    pressure = [*session[:2],("-avg_vwap_to_last_price_ratio","分时末价相对分时均价偏高程度")]
    return [("timing_book",late,pressure,imbalance,"vwap"),
            ("clock_book",clock,prints,imbalance,"vwap_30m_pre_close_2"),
            ("timing_loan",late,pressure,loan,"vwap"),
            ("clock_flow",clock,prints,activity,"vwap_30m_pre_close_2"),
            ("timing_activity",late,pressure,activity,"vwap"),
            ("session_flow",session,cycle,state,"vwap"),
            ("timing_risk",late,pressure,state,"vwap"),
            ("gap_flow",cycle,session,state,"close"),
            ("timing_credit",late,credit,imbalance,"vwap"),
            ("timing_squeeze",pressure,credit,state,"vwap")]


def slopes(first, second, state, price, short, long, h, w, split, term=None):
    lines = []
    adjust = prefix = ""
    if term is not None:
        lines.append(f"quoteprior = 0.008 * (rank(ts_backfill(implied_volatility_call_{term} - implied_volatility_put_{term}, 5)) - 0.5)")
        adjust = f" - ts_delay(quoteprior, {h+2})"
        prefix = "quoteprior + "
    lines += [f"fastval = rank(ts_mean({first}, {short})) - 0.5",
             f"slowval = rank(ts_mean({second}, {long})) - 0.5",
             f"regimeval = rank({state})", "signalval = fastval + slowval + 0 * regimeval",
             f"labelval = ts_delay(group_rank({price} / ts_delay({price}, {h}), industry) - 0.5, 1){adjust}",
             f"trainingval = ts_delay(signalval, {h+2}) + 0 * labelval",
             "rewardval = trainingval * labelval", "energyval = trainingval * trainingval",
             f"averagepay = ts_mean(group_mean(rewardval, 1, market), {w})",
             f"averagesq = ts_mean(group_mean(energyval, 1, market), {w})",
             "commonfit = averagepay / (averagesq + 0.02)"]
    if not split:
        return ";\n".join(lines+[prefix+"signalval * commonfit"])
    lines.extend(["topflag = if_else(regimeval >= 0.5, 1, 0)",
                  f"oldflag = ts_delay(topflag, {h+2})",
                  f"highpay = ts_mean(group_mean(rewardval * oldflag, 1, market), {w})",
                  f"highsq = ts_mean(group_mean(energyval * oldflag, 1, market), {w})",
                  "priorval = 0.035 * commonfit",
                  "highfit = (highpay + priorval) / (highsq + 0.035)",
                  "lowfit = (averagepay - highpay + priorval) / (averagesq - highsq + 0.035)",
                  prefix+"signalval * if_else(topflag > 0, highfit, lowfit)"])
    return ";\n".join(lines)


def pair(name, first, second, state, price, short, long, h, w, term=None):
    requests = []
    for split in (True,False):
        code=slopes(first[0],second[0],state[0],price,short,long,h,w,split,term)
        body=dict(type="REGULAR",settings=dict(SETTINGS,decay=10),regular=code)
        result=inspect_request(body)
        if result["errors"]:
            raise ValueError(result)
        requests.append(body)
    return (*requests, dict(algorithm="state_slopes",family=name,features=first[1]+"、"+second[1],
                           short=short,long=long,horizon=h,window=w,splitBy=state[1],labelPrice=price,
                           commonPenalty=.02,localPenalty=.035,optionDays=term))


def proposals(trial, prior, limit=128):
    rng=Random(trial["ticket"])
    pools={}
    for name,first,second,state,price in designs():
        opts=list(product(first,second,state))
        rng.shuffle(opts)
        pools[name]=(price,opts)
    queue,seen,marked=[],set(prior),set()
    while any(opts for _,opts in pools.values()) and len(queue)<limit:
        for name,(price,opts) in pools.items():
            if not opts or len(queue)>=limit:
                continue
            term=rng.choice((20,30,60,90)) if name.startswith("timing_") else None
            longer = (8,15,21) if term is None or name in ("timing_credit","timing_squeeze") else (3,5,8)
            model,common,meta=pair(name,*opts.pop(),price,rng.choice((2,3,5)),rng.choice(longer),
                                   rng.choice((3,5)),rng.choice((378,504)),term)
            token=detail_key(model)
            if token in seen:
                continue
            seen.add(token)
            meta["pairedStart"]=name not in marked
            marked.add(name)
            queue.append(dict(request=model,ml=meta,controlCode=common["regular"],
                              priorControl=prior.get(detail_key(common))))
    return queue
