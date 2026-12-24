"""One-component supervised stock ranking from signed, realized forward-return moments."""
from itertools import product
from random import Random

from ml_panel import SETTINGS, inspect_request
from discovery_search import detail_key


def blocks():
    quotes = [(f"ts_backfill(implied_volatility_call_{d} - implied_volatility_put_{d}, 5)",
               f"{d} 日期权看涨与看跌隐含波动率差") for d in (20,30,60,90,120)]
    forward = [(f"forward_price_{d} / close",f"{d} 日合成远期相对收盘价") for d in (20,60,120)]
    flow = [("ts_mean(vwap / close, 3)","近三日收盘低于成交均价的程度"),
            ("(high - close) / (high - low)","收盘在日内区间偏低程度"),
            ("vwap / close","当日收盘低于成交均价的程度")]
    late = [("news_post_vwap / news_main_vwap","盘后成交均价相对常规时段"),
            ("news_eod_vwap / news_main_vwap","新闻到收盘的成交均价相对常规时段"),
            ("news_main_vwap / close","常规时段成交均价相对收盘价")]
    analyst = [("anl4_afv4_eps_mean / close","年度盈利预期相对股价"),
               ("ts_delta(anl4_afv4_eps_mean, 42) / close","两月盈利预期变化相对股价"),
               ("ts_delta(anl4_afv4_eps_low, 42) / close","两月盈利预期下界变化相对股价"),
               ("ts_delta(ts_backfill(vec_avg(anl4_buy), 63), 42)","两月买入建议数变化")]
    certainty = [("earnings_certainty_rank_derivative","盈利持续性指标"),
                 ("cashflow_efficiency_rank_derivative","现金流效率指标"),
                 ("analyst_revision_rank_derivative","价格及分析师修正指标"),
                 ("growth_potential_rank_derivative","增长潜力指标")]
    slow = [("cashflow_op / cap","经营现金流相对市值"),
            ("(cashflow_op - income) / assets","现金流超过利润的幅度相对资产"),
            ("operating_income / assets","营业利润相对资产")]
    surprise = [("ts_mean(mean_event_sentiment_score, 21)","近期新闻事件情绪"),
                ("ts_mean(mean_news_impact_projection, 21)","近期新闻影响预估"),
                ("ts_mean(scl12_sentiment, 21)","近期社交情绪")]
    risk = [("-unsystematic_risk_last_60_days","较低的近期非系统性风险占比"),
            ("-ts_std_dev(returns, 42)","较低的两月收益波动"),
            ("-historical_volatility_30","较低的近期历史波动")]
    disclosure = [("ts_backfill(buy_to_total_amount_ratio_1mo, 21)","近月内部人买入金额占比"),
                  ("ts_backfill(buy_to_total_amount_ratio_qtr, 21)","近季内部人买入金额占比"),
                  ("ts_backfill(vec_avg(cashflow_sentiment_polarity), 63)","最近业绩会现金流平均情绪"),
                  ("ts_backfill(vec_avg(assetutilization_sentiment_polarity), 63)","最近业绩会资产使用平均情绪")]
    revisions = [("-analyst_count_decreasing_next_quarter_eps_30d_short","较少分析师下调下季盈利预期的短期分量"),
                 ("-analyst_count_decreasing_annual_eps_14d_short","较少分析师下调当年盈利预期的短期分量"),
                 ("actual_vs_predicted_surprise_pct_quarterly_revenue_long","上季营收意外长期分量")]
    return [("disclosure",quotes,flow,disclosure,revisions),
            ("expectation",quotes,flow,analyst,certainty),
            ("late",quotes,late,flow,analyst),
            ("positioning",forward,flow,certainty,slow),
            ("events",forward,late,analyst,disclosure),
            ("revision",quotes,flow,analyst,surprise),
            ("defensive",quotes,flow,certainty,risk)]


def design(inputs, horizon, window, target, label, fit):
    lines = []
    names = ("ax","bx","cx","dx")
    for k, (expr,_) in zip(names,inputs):
        lines += [f"raw{k} = rank({expr}) - 0.5", f"{k} = if_else(is_nan(raw{k}), 0, raw{k})"]
    if not fit:
        return ";\n".join(lines+[" + ".join(names)])
    path = (f"ts_product(1 + returns, {horizon})" if target=="close" else
            f"vwap / ts_delay(vwap, {horizon})")
    lines.append(f"ahead = ts_delay(group_rank({path}, industry) - 0.5, 1)")
    if label == "class":
        lines.append("outcome = sign(ahead)")
    else:
        lines.append("outcome = ahead")
    for k in names:
        lines += [f"pay{k} = ts_delay({k}, {horizon+2}) * outcome",
                  f"dir{k} = ts_mean(pay{k} - normalize(pay{k}), {window})"]
    lines.append(" + ".join([f"dir{k} * {k}" for k in names]))
    return ";\n".join(lines)


def pair(family, inputs, h, w, target, label):
    reqs = []
    for fit in (True,False):
        code = design(inputs,h,w,target,label,fit)
        body = dict(type="REGULAR",settings=dict(SETTINGS,decay=12),regular=code)
        check = inspect_request(body)
        if check["errors"]:
            raise ValueError(check)
        reqs.append(body)
    return (*reqs, dict(features="、".join(v for _,v in inputs),family=family, horizon=h,window=w,
                        algorithm="supervised_component",label=label,target=target))


def proposals(trial, prior, limit=140):
    chooser = Random(trial["ticket"])
    pools = {}
    for family, *axes in blocks():
        pool = list(product(*axes))
        chooser.shuffle(pool)
        pools[family] = pool
    queue, seen, paired = [], set(prior), set()
    while any(pools.values()) and len(queue)<limit:
        for name,pool in pools.items():
            if not pool or len(queue)>=limit:
                continue
            inputs = pool.pop()
            model,fixed,meta = pair(name,inputs,chooser.choice((3,5,10)),chooser.choice((378,504)),
                                    chooser.choice(("close","vwap")),chooser.choice(("class","rank")))
            token = detail_key(model)
            if token not in seen:
                seen.add(token)
                meta["pairedStart"] = name not in paired
                paired.add(name)
                queue.append(dict(request=model,ml=meta,controlCode=fixed["regular"],
                                  priorControl=prior.get(detail_key(fixed))))
    return queue
