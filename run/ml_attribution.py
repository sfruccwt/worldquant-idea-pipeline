"""Matched counterfactual and daily PnL attribution for a learned stock score."""
import numpy as np


def spread_stats(x, lags=20):
    daily = x.to_numpy(dtype=float)
    size = len(daily)
    center = daily - daily.mean()
    long_run = center @ center
    for lag in range(1, min(lags+1, size)):
        long_run += 2*(1-lag/(lags+1)) * (center[:-lag] @ center[lag:])
    se = np.sqrt(max(0., long_run)) / size
    byyear = x.groupby(x.index.year).sum()
    return dict(days=size, total=float(daily.sum()), dailyMean=float(daily.mean()),
                positiveYears=int((byyear > 0).sum()), years=len(byyear),
                dailyMeanSE=float(se), hacLags=lags,
                t=float(daily.mean()/se) if se > 0 else None,
                yearly={str(k):float(v) for k,v in byyear.items()})


def learned_note(note, frame, meta):
    actual, fixed = frame.iloc[:,0], frame.iloc[:,1]
    delta = actual - fixed
    dev = spread_stats(delta.loc[:"2019-12-31"])
    val = spread_stats(delta.loc["2020-01-01":])
    fit = spread_stats(delta)
    p = note["paired"]
    note.update(model=meta, fixedComparison=dict(development=dev, validation=val, total=fit))
    name = note["sources"][0]["alpha"]
    target = "成交均价涨幅的行业内排名"
    selected_period = ""
    if meta.get("algorithm") == "coupled_pool":
        target = "个股收益"
        grouping = ("成交金额排名超过三分之二即采用活跃池权重，其他使用全池权重"
                    if meta["mode"]=="gate" else "以成交金额百分位的平方作为活跃池分数的占比，其余取全池分数")
        model=meta["fit"]
        coeff="，".join(f"{s} {model['full'][s]:+.6g} / {model['liquid'][s]:+.6g}" for s in model["support"])
        logic = (f"用 2014 至 2016 年的真实股票数据学习{meta['features']}与行业调整后个股收益的关系。"
                 "以持有期内居中排名拟合，双列交互乘三。联合估计两池系数，约束收益波动、换仓和两套估计的距离。"
                 f"系数依次为全池和活跃池，{coeff}。2017 至 2018 年用于选择三个输入。"
                 f"今天用收盘价乘此前二十日平均成交股数比较交易活跃程度，{grouping}，")
        fixed_rule = "三项正向等权"
        note["comparisonType"] = "coupled_pool_"+meta["mode"]
        note["stockStudySplit"] = dict(training=spread_stats(delta.loc[:"2016-12-31"]),
                                       confirmation=spread_stats(delta.loc["2017-01-01":"2018-12-31"]),
                                       validation=spread_stats(delta.loc["2019-01-01":]))
        confirm=note["stockStudySplit"]["confirmation"]["total"]/10000
        later=note["stockStudySplit"]["validation"]["total"]/10000
        selected_period = (f"2014 至 2016 年只作样本内说明。2017 至 2018 年差 {confirm:+.2f} 万美元，"
                           f"2019 至 2022 年差 {later:+.2f} 万美元。")
    elif meta.get("algorithm") == "holding_limits":
        target = "个股收益"
        restrictions = ("另约束逐日共同盈亏的方差和相邻两日的持仓变动"
                        if meta["mode"]=="guarded" else "只施加对角岭约束")
        coeff = "，".join(f"{k} {v:+.7g}" for k,v in meta["fit"]["terms"].items())
        logic = (f"用 2014 至 2016 年的个股数据拟合{meta['features']}。"
                 "对各项居中排名，交互项另乘三。用十二天线性衰减后的行业内偏离回归两天后个股收益，"
                 f"全池与活跃池在拟合中各占一半，{restrictions}。学到的列系数为 {coeff}。"
                 "以 2017 至 2018 年的两池表现确定列组，此后按固定系数排序，")
        fixed_rule = meta["controlName"]
        note["comparisonType"] = "holding_limits_"+meta["mode"]
        note["stockStudySplit"] = dict(training=spread_stats(delta.loc[:"2016-12-31"]),
                                       confirmation=spread_stats(delta.loc["2017-01-01":"2018-12-31"]),
                                       validation=spread_stats(delta.loc["2019-01-01":]))
        confirm=note["stockStudySplit"]["confirmation"]["total"]/10000
        later=note["stockStudySplit"]["validation"]["total"]/10000
        selected_period = (f"2014 至 2016 年只作样本内说明。2017 至 2018 年差 {confirm:+.2f} 万美元，"
                           f"2019 至 2022 年差 {later:+.2f} 万美元。")
    elif meta.get("algorithm") == "cohort_ridge":
        target = "收益排名在原行业中的偏离"
        mode = ("按六组平均和最弱组的效果选择样本权重" if meta["mode"]=="stress"
                else ("沿用已通过逐股验证的学习项和系数" if meta["bridge"] else "对六组等权估计"))
        adjustment = "每项先去掉三列共同方向的线性部分。" if meta["adjusted"] else ""
        coeff = "，".join(f"{k} {v:+.7g}" for k,v in meta["fit"]["terms"].items())
        logic = (f"用 2014 至 2016 年逐股数据拟合{meta['features']}。{adjustment}"
                 f"以九日线性衰减后的行业内持有期特征为输入，{mode}。"
                 f"按逐项居中排名计算，交互项另乘三。展开权重为 {coeff}。"
                 "早期样本拟合后保持系数不变，")
        fixed_rule = meta["controlName"]
        note["comparisonType"] = "cohort_ridge_"+meta["mode"]
        note["stockStudySplit"] = dict(training=spread_stats(delta.loc[:"2016-12-31"]),
                                       confirmation=spread_stats(delta.loc["2017-01-01":"2018-12-31"]),
                                       validation=spread_stats(delta.loc["2019-01-01":]))
        confirm=note["stockStudySplit"]["confirmation"]["total"]/10000
        later=note["stockStudySplit"]["validation"]["total"]/10000
        selected_period = (f"2014 至 2016 年只作样本内说明。2017 至 2018 年差 {confirm:+.2f} 万美元，"
                           f"2019 至 2022 年差 {later:+.2f} 万美元。")
    elif meta.get("algorithm") == "event_residual":
        rule = meta["tree"]["fit"]
        leaf = rule["leaves"]
        name_group = "行业" if rule["peer"]=="industry" else "板块"
        target = "复合收益减"+name_group+"均值后的截面排名"
        label = (f"大幅修正用 {leaf[1]:.5f}，其余有效修正用 {leaf[0]:.5f}，乘修正方向"
                 if meta["mode"]=="shape" else "仅在超过分界时取修正方向，其他记零")
        logic = (f"按 2014 至 2016 年 {rule['events']} 次现金流预期变动的未来方向收益拟合分界 {100*rule['cut']:.3f}%。"
                 f"{label}，再合计近 {meta['memory']} 个截面。"
                 f"先按{meta['features']}拟合价格预测，再用预期变动信号拟合价格预测误差。"
                 f"两次拟合都在已兑现的 {meta['window']} 个截面上，同日股票等权，每日等权，"
                 f"各自用乘积均值除以列平方均值加 {meta['penalty']:g}。"
                 "预期变动的斜率允许转为负数，买入两步预测之和高的股票、卖出低的股票，")
        fixed_rule = "同一价格模型，用全部有效修正的方向合计预测价格残差"
        note["comparisonType"] = "event_residual_"+meta["mode"]
        note["stockStudySplit"] = dict(training=spread_stats(delta.loc[:"2016-12-31"]),
                                       confirmation=spread_stats(delta.loc["2017-01-01":"2018-12-31"]),
                                       validation=spread_stats(delta.loc["2019-01-01":]))
        confirm=note["stockStudySplit"]["confirmation"]["total"]/10000
        later=note["stockStudySplit"]["validation"]["total"]/10000
        selected_period = (f"2014 至 2016 年用于拟合。2017 至 2018 年差 {confirm:+.2f} 万美元，"
                           f"2019 至 2022 年差 {later:+.2f} 万美元。")
    elif meta.get("algorithm") == "cash_events":
        estimated = meta["tree"]["fit"]
        threshold = f"{100*estimated['cut']:.4g}%"
        group = "行业" if estimated["peer"]=="industry" else "板块"
        target = f"复合收益减{group}均值后的截面排名"
        effect = "所在组的收缩均值" if meta["mode"]=="split" else "所在组收缩均值减共同均值的差"
        feature = ("只交易现金流预期变动。" if meta["basis"]=="plain" else
                   f"另加入{meta['features']}的当日分数，事件项按早期两组预测值的均方根倒数缩放。")
        logic = (f"在 2014 至 2016 年的 {estimated['events']} 次修正中，按平方误差选出现金流预期变化占收盘价 {threshold} 的分界。"
                 "上调用正号、下调用负号。组别按变动绝对值是否超过分界决定。"
                 f"以过去 {meta['window']} 个历史截面上的已兑现方向收益排名学习两组，按{effect}乘上修正方向交易。"
                 "系数为正时跟随修正，为负时反向。"+feature+"每次只用当时已经结束的标签，")
        fixed_rule = "将两组并为同一学习系数"
        note["comparisonType"] = "cash_events_"+meta["mode"]
        sections = {"training":delta.loc[:"2016-12-31"],"confirmation":delta.loc["2017-01-01":"2018-12-31"],
                    "validation":delta.loc["2019-01-01":]}
        note["stockStudySplit"] = {k:spread_stats(v) for k,v in sections.items()}
        check, later = (note["stockStudySplit"][k] for k in ("confirmation","validation"))
        selected_period = (f"早期为拟合期。2017 至 2018 年差 {check['total']/10000:+.2f} 万美元，"
                           f"2019 至 2022 年差 {later['total']/10000:+.2f} 万美元。")
    elif meta.get("algorithm") == "option_flow":
        method = "按当日成交金额估计值的排名加 0.1 加权" if meta["mode"]=="liquid" else "对同日股票等权"
        logic = (f"第一列为成交均价除以收盘价的三日均值排名，加 {meta['term']} 日期权看涨减看跌隐含波动率差排名的 0.75 倍。"
                 f"第二列是{meta['features']}的看涨与看跌不平衡度{meta['clock']}的排名。各项排名都减去一半。"
                 f"用最近 {meta['window']} 个已兑现截面，{method}，再对历史截面等权拟合两列岭回归。"
                 "先验系数依次是 0.01 和 0，逐日偏向估计系数与当日特征乘积之和偏高的股票，")
        fixed_rule = "固定同一输入的两列系数为一"
        note["comparisonType"] = "option_flow_"+meta["mode"]
        earlier = spread_stats(delta.loc[:"2018-12-31"])
        later = spread_stats(delta.loc["2019-01-01":])
        note["stockStudySplit"] = dict(selection=earlier,validation=later)
        selected_period = f"按逐股研究的验证期，2019 至 2022 年差 {later['total']/10000:+.2f} 万美元。"
    elif meta.get("algorithm") == "liquid_condition":
        group = meta["historyGroup"]
        logic = ("起始分数反映同档内异常成交与收盘偏离、期权差与近期波动的交互。"
                 f"新列为{meta['features']}，两项均用居中排名。"
                 f"每只股票按各历史日的{group}四分位找到同类公司，"
                 f"对当天同组股票等权，再对过去 {meta['window']} 个截面等权。"
                 f"用新列和预测误差的乘积均值除以新列平方均值加 {meta['penalty']:g}，得到斜率。"
                 "当日斜率为正时，偏向看涨相对偏贵、收盘较弱的股票，斜率为负时方向反过来。"
                 "将斜率乘新列加到起始分数上，")
        fixed_rule = f"把新列斜率固定为 {meta['controlSlope']:+g}"
        note["comparisonType"] = "liquid_condition_"+meta["mode"]
        earlier = spread_stats(delta.loc[:"2018-12-31"])
        later = spread_stats(delta.loc["2019-01-01":])
        note["stockStudySplit"] = dict(selection=earlier,validation=later)
        selected_period = f"按逐股研究的验证期，2019 至 2022 年差 {later['total']/10000:+.2f} 万美元。"
    elif meta.get("algorithm") == "peer_path":
        group = meta["historyGroup"]
        cohort = (f"只用该股在各历史日所属的{group}四分位组" if meta["mode"]=="peer" else "用每天的全池股票")
        logic = ("在价格偏离、期权差和现金流收益率排名之和相近的股票内，"
                 "给异常放量伴随弱收盘、或高波动伴随看涨相对偏贵的组合较高起始分数。"
                 "量和波动低于各自中位数时，对应方向反过来。"
                 f"再以{meta['features']}的居中排名为新列。{cohort}，"
                 f"先对当日股票等权，再对过去 {meta['window']} 个截面等权。"
                 f"新列与已兑现预测误差的乘积均值除以新列平方均值加 {meta['penalty']:g}，得到斜率。"
                 "斜率为正时增持新列排名较高的股票，为负时反向调整。合计分数用于")
        fixed_rule = f"把同一新列斜率固定为 {meta['controlSlope']:+g}"
        note["comparisonType"] = "peer_path_"+meta["mode"]
        earlier = spread_stats(delta.loc[:"2018-12-31"])
        later = spread_stats(delta.loc["2019-01-01":])
        note["stockStudySplit"] = dict(selection=earlier,validation=later)
        selected_period = f"按逐股研究的验证期，2019 至 2022 年差 {later['total']/10000:+.2f} 万美元。"
    elif meta.get("algorithm") == "matched_stocks":
        target = "期末与期初收盘价比值的百分位" if meta["target"]=="percentile" else "成交均价涨幅的行业内排名"
        signal = (meta["features"]+"与"+meta["state"]+"的居中排名乘积" if meta["mode"]=="interaction"
                  else meta["linear"]+"的居中排名")
        logic = ("先按三日收盘偏离、期权隐含波动率差和经营现金流收益率的居中排名之和分十档。"
                 f"用{signal}相对档内均值的差，按最近 {meta['window']} 行的历史个股预测误差估计斜率，修正起始分数，")
        fixed_rule = "三项排名等权直接相加"
        note["comparisonType"] = "matched_stocks"
    elif meta.get("algorithm") == "size_tail":
        is_tail = meta["mode"]=="tails"
        target = "复合收益进入市值档前后各两成的方向" if is_tail else "复合收益在市值档内的排名"
        if meta.get("fit")=="gradient":
            update = "从零权重按逐股分类损失的梯度学习各列权重" if is_tail else "从零权重按逐股平方损失的梯度学习各列权重"
        else:
            update = "用两端样本的二阶矩学习两列权重" if is_tail else "用全部样本做两列岭回归"
        logic = (f"以{meta['features']}的排名减去各自的市值档均值，"
                 f"用过去 {meta['window']} 行内兑现的逐股标签，每日{update}，")
        fixed_rule = "相同输入的档内偏离按原方向相加"
        note["comparisonType"] = "tail_direction" if is_tail else "continuous_order"
    elif meta.get("algorithm") == "conditional_contrast":
        conditional = meta["mode"]=="adaptive"
        adjustment = f"再按{meta['exposure']}排名连续调整" if conditional else "对所有股票使用同一调整"
        logic = (f"以成交均价相对收盘价的 {meta['priceDays']} 日均值排名和{meta['features']}排名等权作起点，"
                 f"用过去 {meta['window']} 行的历史个股预测误差学习两项分歧应偏向哪一边，{adjustment}，")
        fixed_rule = "价格与另一项排名直接等权相加"
        note["comparisonType"] = "learned_contrast" if conditional else "pooled_contrast"
    elif meta.get("algorithm") == "loan_groups":
        components = "组内偏离与组间均值两项" if meta["mode"]=="split" else "组间均值一项"
        logic = (f"以{meta['pressure']}作初始预测，按{meta['splitBy']}分十档。"
                 f"将{meta['features']}的排名拆成档内偏离和档内均值。"
                 f"用过去 {meta['window']} 行的逐股已兑现预测误差拟合两项系数，保留{components}，")
        fixed_rule = "固定等权相加报价差和收盘偏离"
        note["comparisonType"] = "fixed_quote"
    elif meta.get("algorithm") == "state_slopes":
        base = {"vwap":"日成交均价","close":"收盘价","vwap_30m_pre_close_2":"末半小时成交均价",
                "vwap_60m_pre_close_2":"末小时成交均价"}[meta["labelPrice"]]
        target = base + "涨幅的行业内排名"
        logic = (f"分别取{meta['features']}的 {meta['short']} 日与 {meta['long']} 日均值排名并相加。"
                 f"按{meta['splitBy']}的中位数分组，历史 {meta['window']} 日的逐股收益标签决定两组的买卖方向和斜率，")
        if meta.get("optionDays"):
            logic = (f"先以 {meta['optionDays']} 日看涨减看跌隐含波动率差排名作初始预测。"
                     + logic.replace("逐股收益标签","逐股预测误差"))
        fixed_rule = "只用共同斜率、不分组"
        note["comparisonType"] = "pooled_slope"
    elif meta.get("algorithm") == "residual_curve":
        adjustment = ("低、高两端的历史误差直线插值" if meta["form"] == "line" else "低、中、高三组历史误差折线插值")
        logic = (f"先按{meta['optionDays']} 日看涨减看跌隐含波动率差和{meta['pressure']}的排名相加，"
                 f"再按{meta['features']}的排名，用过去 {meta['window']} 日的{adjustment}修正，")
        fixed_rule = "在第三项可用的股票上只用前两项"
    elif meta.get("algorithm") == "supervised_component":
        base = "复合收益" if meta["target"] == "close" else "成交均价涨幅"
        target = base + ("能否超过同行中位数" if meta["label"] == "class" else "的行业内排名")
        logic = (f"输入为{meta['features']}的当日排名。按过去 {meta['window']} 日的已兑现标签，"
                 "用特征相似度给历史股票的后续表现加权，")
        fixed_rule = "四项排名直接等权相加"
    elif "strata" in meta:
        term = "前两项之和与第三项的交互" if meta["style"] == "cross" else "前两项之和与第三项的差"
        logic = (f"使用{meta['features']}。按历史{meta['strata']}分两组，"
                 f"用过去 {meta['window']} 日的已兑现标签拟合三项总分和{term}的系数，")
        fixed_rule = "三项相加"
    else:
        logic = (f"按{meta['features']}，以两列等权同向为先验，"
                 f"用此前 {meta['window']} 日已兑现标签逐日拟合两列系数，")
        fixed_rule = "两列相加"
    tracking = dict(correlation=float(actual.corr(fixed)), dailyDifferenceVol=float(delta.std()),
                    oppositeDays=int((actual*fixed < 0).sum()),
                    volRatio=float(delta.std()/actual.std()))
    note["tracking"] = tracking
    summary = (
        logic +
        f"预测隔一日起 {meta['horizon']} 天{target}。行业内偏多高预测、偏空低预测。"
        f"相同设置下，{fixed_rule}的对照 {name} 累计 {p['original']/10000:.2f} 万美元，"
        f"学习版 {note['total']/10000:.2f} 万美元，差 {fit['total']/10000:+.2f} 万美元。"
        f"{selected_period}其中 2020 至 2022 年差 {val['total']/10000:+.2f} 万美元。"
        f"两者日盈亏相关 {tracking['correlation']:.3f}，差额波动占学习版波动的 {tracking['volRatio']:.1%}。"
        f"按日盈亏回归，对照的 {note['beta'][0]:.3f} 倍可复现 {note['amounts'][0]/10000:.2f} 万美元，"
        f"余下 {note['unexplained']/10000:+.2f} 万美元未由该对照解释。"
    )
    return summary
