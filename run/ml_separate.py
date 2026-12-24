"""Fit stock-level forecast errors within score deciles and trade only their predicted part."""
from ml_panel import SETTINGS, inspect_request
from ml_within import columns

GROUPS = {"trading":("trading",),"options":("options",),"revision":("revision",),
          "two":("trading","options")}
SOURCES = {"trading":("activity","pressure3"), "options":("optionSpread","volatility"),
           "revision":("forecastChange",)}
NAMES = {"trading":"相对成交量与三日收盘偏离的排名乘积",
         "options":"期权隐含波动率差与近期风险的排名乘积",
         "revision":"预期每股盈利变化相对股价的排名"}


def score_code(family, horizon, window, mode):
    if mode not in ("fixed","pure","relative"):
        raise ValueError(mode)
    rows = []
    variables = {}
    def raw(name):
        if name not in variables:
            v = "inputval"+str(len(variables))
            expr = columns()[name][0]
            rows.append(f"{v} = add(rank({expr}) - 0.5, 0, filter=true)")
            variables[name] = v
        return variables[name]
    anchor = ", ".join(raw(k) for k in ("pressure3","optionSpread","cashYield"))
    rows.append(f"startval = 0.008 * add({anchor})")
    rows.append('scorebin = bucket(rank(startval), buckets="0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9")')
    if mode != "fixed":
        y = f"rank(close / ts_delay(close, {horizon})) - 0.5"
        if mode == "relative":
            y = f"group_neutralize({y}, industry)"
        rows.append(f"errorval = ts_delay({y}, 1) - ts_delay(startval, {horizon+2})")
        rows.append("labelmask = 0 * errorval")
    terms = []
    for i,key in enumerate(GROUPS[family]):
        term = " * ".join(raw(name) for name in SOURCES[key])
        rows.append(f"partval{i} = group_neutralize({term}, scorebin)")
        if mode == "fixed":
            terms.append(f"partval{i} * 0.2886751346" if key=="revision" else f"partval{i}")
            continue
        penalty = .02 if key=="revision" else .005
        rows.append(f"oldval{i} = ts_delay(partval{i}, {horizon+2}) + labelmask")
        rows.append(f"numerator{i} = ts_mean(group_mean(oldval{i} * errorval, 1, market), {window})")
        rows.append(f"denominator{i} = ts_mean(group_mean(oldval{i} * oldval{i}, 1, market), {window})")
        terms.append(f"partval{i} * numerator{i} / (denominator{i} + {penalty:g})")
    return ";\n".join(rows+[" + ".join(terms)])


def separate_arms():
    from ml_within import forecast
    batch=[]
    for family,inputs in GROUPS.items():
        for mode in ("pure","fixed","add"):
            if mode!="add":
                code=score_code(family,5,378,mode)
            elif len(inputs)==1:
                pair=SOURCES[inputs[0]]
                code=forecast(pair[0],pair[1] if len(pair)==2 else None,5,378,
                              penalty=.005 if len(pair)==2 else .02)
            else:
                lines=score_code(family,5,378,"pure").split(";\n")
                lines[-1]="startval + "+lines[-1]
                code=";\n".join(lines)
            batch.append(dict(arm=family+"_"+mode,
                              characteristic="、".join(NAMES[k] for k in inputs),
                              request=_research_request(code)))
    batch.append(dict(arm="origin",characteristic="原始分数",request=_research_request(
        forecast(None,None,5,378))))
    return batch


def _research_request(code):
    req=dict(type="REGULAR",settings=dict(SETTINGS,decay=9),regular=code)
    errors=inspect_request(req)["errors"]
    if errors:
        raise ValueError(errors)
    return req


def separate_contrasts(columns):
    for k in GROUPS:
        for x,y in (("pure","fixed"),("pure","add"),("add",None),("pure",None)):
            a,b=k+"_"+x,k+"_"+y if y else "origin"
            if a in columns and b in columns:
                yield a,b
