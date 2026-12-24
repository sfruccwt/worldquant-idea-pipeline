"""Walk-forward two-column ridge, expressed as daily cross-sectional sufficient statistics."""
import sys
from discovery_runtime import ROOT

sys.path.insert(0, str(ROOT / "run"))
from brain_formula_preflight import inspect_request

SETTINGS = dict(instrumentType="EQUITY", region="USA", universe="TOP3000", delay=1,
                language="FASTEXPR", decay=6, neutralization="INDUSTRY", truncation=.01,
                pasteurization="ON", unitHandling="VERIFY", nanHandling="OFF",
                visualization=False, testPeriod="P1Y", simulationMode="FULL")


def design(x, z, horizon=3, window=252, penalty=.008, fit=True, vwap_target=False, prior=0.):
    """Both regressors use the same observation mask. The newest label ends yesterday."""
    lines = [f"rawa = {x}", f"rawb = {z}",
             "xone = rawa + 0 * rawb", "xtwo = rawb + 0 * rawa"]
    if not fit:
        return ";\n".join([*lines, "xone + xtwo"])
    response = (f"group_rank(vwap / ts_delay(vwap, {horizon}), industry)" if vwap_target
                else f"rank(ts_sum(returns, {horizon}))")
    lines.extend([f"yt = ts_delay({response} - 0.5, 1)", "masky = 0 * yt",
                  f"pone = ts_delay(xone, {horizon+2}) + masky",
                  f"ptwo = ts_delay(xtwo, {horizon+2}) + masky"])
    for label, pair in [("aa", "pone * pone"), ("bb", "ptwo * ptwo"), ("ab", "pone * ptwo"),
                        ("ay", "pone * yt"), ("by", "ptwo * yt")]:
        name = "raw" + label
        ridge = f" + {penalty:g}" if label in ("aa", "bb") else ""
        if prior and label in ("ay", "by"):
            ridge = f" + {penalty * prior:.8f}"
        lines.extend([f"{name} = {pair}", f"mom{label} = ts_mean({name} - normalize({name}), {window}){ridge}"])
    lines.extend(["wone = momay * mombb - momby * momab", "wtwo = momby * momaa - momay * momab",
                  "(wone * xone + wtwo * xtwo) / (momaa * mombb - momab * momab)"])
    return ";\n".join(lines)


def request(x, z, fit=True, **params):
    code = design(x, z, fit=fit, **params)
    body = dict(type="REGULAR", regular=code, settings=dict(SETTINGS))
    result = inspect_request(body)
    if result["errors"]:
        raise ValueError(result)
    return body


def arms():
    quote = "rank(implied_volatility_call_90 - implied_volatility_put_90) - 0.5"
    press = "rank(vwap / close) - 0.5"
    coupled = f"({press}) * (0.5 + 2 * abs(rawa))"
    return [dict(arm=a, request=request(quote, v, fit))
            for a, v, fit in [("conditional", coupled, True), ("additive", press, True),
                              ("fixedConditional", coupled, False), ("fixedAdditive", press, False)]]
