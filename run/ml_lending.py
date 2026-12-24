"""Generate point-in-time forecasts from the structure of option quotes across the lending market."""
from itertools import product
from random import Random

from discovery_search import detail_key
from ml_between import formula
from ml_panel import SETTINGS, inspect_request


def partitions():
    return {
        "rate": [("mean_loan_rate", "成交加权平均借券费率")],
        "edge": [("max_loan_rate", "最高借券费率"),("min_loan_rate", "最低借券费率")],
        "dispersion": [("loan_rate_volatility", "同组借券交易费率的标准差")],
        "collateral": [("shrt7_combo_loanrate1", "现金抵押的标准化费率"),
                       ("shrt7_combo_loanrate2", "非现金抵押的标准化费率")],
        "use": [("loan_utilization_ratio_d1", "可贷股票使用率"),
                ("shrt7_combo_utilisation_x_rate", "使用率乘借券费率的标准化值")],
        "demand": [("borrow_activity_score", "借券需求评分"),
                   ("shrt7_combo_deltarate", "借券费率变化的标准化值")],
    }


def pressures():
    return [("ts_mean(vwap / close, 3)", "三日成交均价相对收盘价"),
            ("ts_mean(avg_vwap_last_half / close, 5)", "五日后半成交量时段均价相对收盘价"),
            ("ts_mean(vwap_30m_pre_close_2 / close, 5)", "五日末半小时均价相对收盘价")]


def design(family, field, duration, pressure, tenor, horizon, w, mode):
    if mode not in ("split","between"):
        raise ValueError(mode)
    proxy = f"ts_mean(vec_avg({field[0]}), {duration})"
    def build(method):
        code = formula(proxy,method,horizon,w,tenor,pressure[0])
        body = dict(type="REGULAR",settings=dict(SETTINGS,decay=9),regular=code)
        errors = inspect_request(body)["errors"]
        if errors:
            raise ValueError(errors)
        return body
    meta = dict(algorithm="loan_groups",family=family,mode=mode,window=w,horizon=horizon,
                optionDays=tenor,pressure=pressure[1],splitBy=f"{field[1]}的 {duration} 日均值",
                features=f"{tenor} 日看涨减看跌隐含波动率差",penalty=.01)
    return build(mode),build("fixed"),meta


def proposals(trial, prior, limit=160):
    rng = Random(trial["ticket"])
    pools = {}
    for f, conditions in partitions().items():
        vals = list(product(conditions,(5,10,21),pressures(),(20,30,60)))
        rng.shuffle(vals)
        pools[f] = vals
    matched = set()
    known = set(prior)
    out = []
    while any(pools.values()) and len(out) < limit:
        for family,pool in pools.items():
            if not pool or len(out)>=limit:
                continue
            args = pool.pop()
            horizon,window = rng.choice((3,5,5,10)),rng.choice((378,504))
            first = family not in matched
            modes = ("split","between") if first else (rng.choice(("split","split","between")),)
            batch = [design(family,*args,horizon,window,mode) for mode in modes]
            if any(detail_key(req) in known for req,_,_ in batch):
                continue
            matched.add(family)
            for model,baseline,meta in batch:
                if len(out)>=limit:
                    return out
                known.add(detail_key(model))
                meta["pairedStart"] = first
                out.append(dict(request=model,ml=meta,controlCode=baseline["regular"],
                                priorControl=prior.get(detail_key(baseline))))
    return out
