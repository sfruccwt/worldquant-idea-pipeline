"""Convert four learned stock exposures or their controls into a single D1 expression."""
import math
from ml_boost_expression import raw_columns
from ml_panel import SETTINGS, inspect_request


def margin_request(terms):
    raw=dict(raw_columns(),income="operating_income / cap",operations="operating_income / assets",
             eps="anl4_afv4_eps_mean / close",revision="ts_delta(anl4_afv4_eps_mean, 63) / close",
             short="-news_short_interest",reaction="news_ton_last / news_eod_vwap",
             post="news_post_vwap / news_eod_close")
    if not 3<=len(terms)<=4 or not all(math.isfinite(z) and z for z in terms.values()):
        raise ValueError("Missing margin model")
    scale=max(abs(x) for x in terms.values())
    pieces=[]
    needed=set()
    for key,value in sorted(terms.items()):
        names=key.split("_")
        needed.update(names)
        if len(names)>2 or (len(names)==2 and names[1] not in ("risk","liquid","volume")):
            raise ValueError(key)
        amount=float(f"{abs(value)*(3 if len(names)==2 else 1)/scale:.9f}")
        if amount==0:
            raise ValueError("Vanishing coefficient")
        sign=(" - " if value<0 else " + ") if pieces else ("-" if value<0 else "")
        factor="" if amount==1 else f"{amount:.9f} * "
        pieces.append(sign+factor+" * ".join("charval"+k for k in names))
    parts=[f"charval{k} = add(rank({raw[k]}) - 0.5, 0, filter=true)" for k in sorted(needed)]
    spec=dict(type="REGULAR",settings=dict(SETTINGS,decay=12),regular=";\n".join(parts+["".join(pieces)]))
    check=inspect_request(spec)
    if check["errors"]:
        raise ValueError(check)
    return spec
