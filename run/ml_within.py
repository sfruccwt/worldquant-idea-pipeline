"""Map the trained within-bin feature pairs to point-in-time REGULAR scores."""
from itertools import product
from random import Random

from discovery_search import detail_key
from ml_panel import SETTINGS, inspect_request


def columns():
    return {
        "activity":("volume / ts_delay(ts_mean(volume, 20), 1)", "成交量相对之前二十日均量"),
        "loss3":("-ts_sum(returns, 3)", "三日跌幅"),
        "yesterday":("returns", "当日收益"),
        "drift":("ts_delay(ts_sum(returns, 20), 5)", "跳过最近五日的二十日收益和"),
        "closeInRange":("(high - close) / (high - low)", "收盘价在日内区间的反向位置"),
        "distance21":("close / ts_delay(close, 21)", "近二十一日价格比"),
        "downside":("ts_sum(min(returns, 0) * min(returns, 0), 20) / ts_sum(returns * returns, 20)",
                    "二十日收益平方中的下跌份额"),
        "optionSpread":("implied_volatility_call_20 - implied_volatility_put_20","二十日期权隐含波动率差"),
        "optionLevel":("implied_volatility_call_20 + implied_volatility_put_20","二十日期权隐含波动率之和"),
        "spreadChange":("ts_delta(implied_volatility_call_20 - implied_volatility_put_20, 10)","看涨减看跌隐含波动率差的十日变化"),
        "levelChange":("ts_delta(implied_volatility_call_20 + implied_volatility_put_20, 10)","看涨与看跌隐含波动率之和的十日变化"),
        "cashYield":("cashflow_op / cap","经营现金流收益率"),
        "forecastYield":("anl4_afv4_eps_mean / close","一致预期每股收益与股价比"),
        "forecastChange":("ts_delta(anl4_afv4_eps_mean, 63) / close","过去 63 日一致预期每股收益变化除以股价"),
        "pressure3":("ts_mean(vwap / close, 3)", "三日收盘偏离"),
        "size":("cap","市值"),
        "volatility":("ts_mean(returns * returns, 20)","二十日收益均方"),
        "dollarVolume":("close * ts_delay(ts_mean(volume, 20), 1)","收盘价乘之前二十日平均股数"),
    }


def forecast(first, state, horizon, window, label="percentile", penalty=.01):
    mapping=columns()
    rows=[]
    values={}
    def add(name):
        if name not in values:
            k="inputval"+str(len(values))
            expr=mapping[name][0]
            rows.append(f"{k} = rank({expr}) - 0.5")
            values[name]=f"if_else(is_nan({k}), 0, {k})"
        return values[name]
    anchor=" + ".join(add(k) for k in ("pressure3","optionSpread","cashYield"))
    rows.append(f"anchorval = 0.008 * ({anchor})")
    if first is None:
        return ";\n".join(rows+["anchorval"])
    rows.append('scorebin = bucket(rank(anchorval), buckets="0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9")')
    term=add(first)
    if state is not None:
        term+=" * "+add(state)
    if label=="percentile":
        target=f"rank(close / ts_delay(close, {horizon})) - 0.5"
    elif label=="industry":
        target=f"group_rank(vwap / ts_delay(vwap, {horizon}), industry) - 0.5"
    else:
        raise ValueError(label)
    rows.extend([f"productval = {term}",
                 "specificval = productval - group_mean(productval, 1, scorebin)",
                 f"labelval = ts_delay({target}, 1) - ts_delay(anchorval, {horizon+2})",
                 f"pastval = ts_delay(specificval, {horizon+2}) + 0 * labelval",
                 f"crossmoment = ts_mean(group_mean(pastval * labelval, 1, market), {window})",
                 f"varmoment = ts_mean(group_mean(pastval * pastval, 1, market), {window})",
                 f"anchorval + specificval * crossmoment / (varmoment + {penalty:g})"])
    return ";\n".join(rows)



def make_pair(family, first, state, single, horizon, window, label, mode):
    if mode not in ("interaction","single"):
        raise ValueError(mode)
    selected=first if mode=="interaction" else single
    g=state if mode=="interaction" else None
    penalty=.005 if g else .02
    def build(f,interaction):
        code=forecast(f,interaction,horizon,window,label,penalty)
        req=dict(type="REGULAR",settings=dict(SETTINGS,decay=9),regular=code)
        errors=inspect_request(req)["errors"]
        if errors:
            raise ValueError(errors)
        return req
    info=dict(algorithm="matched_stocks",family=family,mode=mode,horizon=horizon,
              window=window,target=label,penalty=penalty,features=columns()[first][1],
              state=columns()[state][1],name=first,condition=state,
              single=single,linear=columns()[single][1])
    return build(selected,g),build(None,None),info


def proposals(trial,prior,limit=135):
    rng=Random(trial["ticket"])
    known=set(prior)
    cases={}
    for family,selection in learned_inputs().items():
        tests=list(product((3,5,10),(252,378,504),("percentile","industry")))
        primary=(5,378,"percentile")
        tests.remove(primary)
        rng.shuffle(tests)
        cases[family]=[(*selection,*case) for case in tests+[primary]]
    matched=set()
    answer=[]
    while any(cases.values()) and len(answer)<limit:
        for family,options in cases.items():
            while options and len(answer)<limit:
                config=options.pop()
                first=family not in matched
                modes=("single","interaction")
                group=[make_pair(family,*config,k) for k in modes]
                if any(detail_key(r) in known for r,c,m in group):
                    continue
                if len(answer)+len(group)>limit:
                    return answer
                matched.add(family)
                for req,c,meta in group:
                    known.add(detail_key(req))
                    meta["pairedStart"]=first
                    answer.append(dict(request=req,ml=meta,controlCode=c["regular"],
                                       priorControl=prior.get(detail_key(c))))
                break
    return answer


def learned_inputs():
    return {"trading":["activity","pressure3","drift"],"options":["optionSpread","volatility","optionLevel"],"fundamentals":["cashYield","dollarVolume","forecastChange"]}
