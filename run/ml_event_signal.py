"""Build a single tradable score from a frozen forecast-change split and delayed realized returns."""
from ml_panel import SETTINGS,inspect_request
from ml_revisions import event_sources


def threshold_column(feature):
    return {
        "night":"directionval * (rank((1 + returns) * open / close) - 0.5)",
        "day":"directionval * (rank(close / open) - 0.5)",
        "close":"directionval * (rank(close / vwap) - 0.5)",
        "volume":"rank(volume / ts_delay(ts_mean(volume, 20), 1)) - 0.5",
        "previous":"directionval * (rank(ts_delay(ts_product(1 + returns, 5), 1)) - 0.5)",
        "amount":"abs(revisionval)"}[feature]


def event_code(source,feature,cut,mode="split",span=504,shrink=500,peer="industry"):
    if peer not in ("industry","sector") or mode not in ("split","centered","pooled","direction"):
        raise ValueError("Event study mode")
    if cut not in ((.00025,.001,.0025) if feature=="amount" else (-.2,0.,.2)):
        raise ValueError("Split threshold")
    eps=event_sources()[source]
    parts=[f"revisionval = add(ts_delta({eps}, 1) / close, 0, filter=true)",
           "magnitude = abs(revisionval)",
           "directionval = if_else(magnitude >= 0.00005, if_else(magnitude < 0.1, sign(revisionval), 0), 0)"]
    if mode=="direction":
        return ";\n".join(parts+["directionval"])
    parts.extend([f"realizedval = ts_delay(rank(group_neutralize(ts_product(1 + returns, 5), {peer})) - 0.5, 1)",
                  "historyval = ts_delay(directionval, 7) * if_else(is_nan(realizedval), 0, 1)",
                  "gainval = historyval * add(realizedval, 0, filter=true)",
                  f"pastmass = ts_sum(group_mean(abs(historyval), 1, market), {span})",
                  f"pastgain = ts_sum(group_mean(gainval, 1, market), {span})",
                  "commonval = pastgain / max(pastmass, 0.00001)"])
    if mode=="pooled":
        return ";\n".join(parts+["directionval * commonval"])
    x="magnitude" if feature=="amount" else f"add({threshold_column(feature)}, 0, filter=true)"
    parts.extend([f"branchval = if_else({x} > {cut:g}, 1, 0)",
                  "pastbranch = ts_delay(branchval, 7)",
                  f"rightmass = ts_sum(group_mean(abs(historyval) * pastbranch, 1, market), {span})",
                  f"rightgain = ts_sum(group_mean(gainval * pastbranch, 1, market), {span})",
                  f"pseudo = {shrink/3000:.10f}",
                  "baseval = pseudo * commonval",
                  "leftval = (pastgain - rightgain + baseval) / (pastmass - rightmass + pseudo)",
                  "rightval = (rightgain + baseval) / (rightmass + pseudo)",
                  "directionval * (if_else(branchval, rightval, leftval) - commonval)" if mode=="centered" else
                  "directionval * if_else(branchval, rightval, leftval)"])
    return ";\n".join(parts)


def event_request(*args,**kwargs):
    request=dict(type="REGULAR",regular=event_code(*args,**kwargs),
                 settings=dict(SETTINGS,decay=9))
    errors=inspect_request(request)["errors"]
    if errors:
        raise ValueError(errors)
    return request
