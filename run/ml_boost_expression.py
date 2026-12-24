"""Translate the learned stock terms into one expression without embedding fitted parameters."""
import math
from ml_panel import SETTINGS, inspect_request


def raw_columns():
    return dict(liquid="close * ts_delay(ts_mean(volume, 20), 1)",
                volume="volume / ts_delay(ts_mean(volume, 20), 1)",
                risk="ts_mean(returns * returns, 20)",
                move="-ts_mean(returns, 3)",
                close="ts_mean(vwap / close, 3)",
                skew="implied_volatility_call_20 - implied_volatility_put_20",
                cash="cashflow_op / cap",
                forward="forward_price_20 / close",
                spot="(90 * forward_price_20 - 20 * forward_price_90) / close",
                slope="(forward_price_90 - forward_price_20) / close")


def boost_request(terms):
    """Only frozen, nonempty models. The fitting interval belongs to development."""
    if (not 1<=len(terms)<=7 or len(set(terms)-{"close","skew","cash"})>4
            or not all(math.isfinite(v) and v!=0 for v in terms.values())):
        raise ValueError("Expected up to four terms plus the common direction")
    raw=raw_columns()
    lines=[]
    required=set()
    groups={}
    scale=max(abs(x) for x in terms.values())
    for k,b in terms.items():
        names=k.split("_")
        if (len(names)>2 or names[0] not in raw or names[0] in ("liquid","risk","volume")
                or (len(names)==2 and names[1] not in ("liquid","risk","volume"))):
            raise ValueError("Unexpected exposure")
        required.update(names)
        weight=float(f"{b/scale*(3 if len(names)==2 else 1):.9f}")
        if weight==0:
            raise ValueError("Rounded exposure is zero")
        groups.setdefault(weight,[]).append(" * ".join("exposure"+name for name in names))
    if {"liquid","volume"}<=required:
        old="ts_delay(ts_mean(volume, 20), 1)"
        lines.append("pastvolume = "+old)
        for name in ("liquid","volume"):
            raw[name]=raw[name].replace(old,"pastvolume")
    parts=[]
    for weight,columns in groups.items():
        subtotal=columns[0] if len(columns)==1 else "("+" + ".join(columns)+")"
        amount=("" if abs(weight)==1 else f"{abs(weight):.9f} * ")+subtotal
        sign=(" - " if parts else "-") if weight<0 else (" + " if parts else "")
        parts.append(sign+amount)
    for k,code in raw.items():
        if k in required:
            lines.append(f"exposure{k} = add(rank({code}) - 0.5, 0, filter=true)")
    lines.append("".join(parts))
    req=dict(type="REGULAR",regular=";\n".join(lines),settings=dict(SETTINGS,decay=9))
    errors=inspect_request(req)["errors"]
    if errors:
        raise ValueError(errors)
    return req
