"""A paired test of price-pressure and recent return signals learned separately within each market."""
from datetime import datetime, timedelta
from urllib.parse import quote

from discovery_book import read, save
from ml_panel import SETTINGS, inspect_request


def transferable(tag):
    # Mean-reversion is a hypothesis. The slope on either variable can change sign.
    parts = ["pressscore = rank(ts_mean(vwap / close, 3)) - 0.5",
             "lossscore = rank(-ts_sum(returns, 3)) - 0.5",
             "xscore = pressscore + 0 * lossscore",
             "losspart = lossscore + 0 * pressscore"]
    if tag in ("fixed","pressure","loss"):
        return ";\n".join(parts+[dict(fixed="xscore + losspart",pressure="xscore + 0 * losspart",loss="losspart + 0 * xscore")[tag]])
    if tag not in ("percentile","return"):
        raise ValueError(tag)
    label = "rank(grossret) - 0.5" if tag=="percentile" else "normalize(grossret)"
    parts += ["grossret = ts_product(1 + returns, 5)", f"targetval = ts_delay({label}, 1)",
              "oldx = ts_delay(xscore, 7) + 0 * targetval", "oldz = ts_delay(losspart, 7) + 0 * targetval"]
    for name,term in [("pxx","oldx * oldx"),("pzz","oldz * oldz"),("pxz","oldx * oldz"),
                      ("pxy","oldx * targetval"),("pzy","oldz * targetval")]:
        reg = " + 0.015" if name in ("pxx","pzz") else ""
        parts.append(f"{name} = ts_mean(group_mean({term}, 1, market), 378){reg}")
    parts.append("(xscore * (pxy * pzz - pzy * pxz) + losspart * (pzy * pxx - pxy * pxz)) / (pxx * pzz - pxz * pxz)")
    return ";\n".join(parts)


def markets(scope):
    plan = {"USA":"TOP3000"}
    for region, spec in scope.get("fields",{}).items():
        menu=scope["menu"][region]
        fields=spec["definitions"]
        if (1 in menu["delay"] and "INDUSTRY" in menu["neutralization"] and
                spec["universe"] in menu["universe"] and
                all(fields.get(f,{}).get("type")=="MATRIX" for f in ("returns","vwap","close"))):
            plan[region]=spec["universe"]
    return plan


def arms(regions):
    out=[]
    for region,universe in regions.items():
        for tag in ("percentile","return","fixed","pressure","loss"):
            body = dict(type="REGULAR",regular=transferable(tag),
                        settings=dict(SETTINGS,region=region,universe=universe,decay=8))
            errors=inspect_request(body)["errors"]
            if errors:
                raise ValueError(errors)
            out.append(dict(arm=region+"_"+tag,request=body,characteristic=region+" "+universe))
    return out


def contrasts(names):
    for a,b in [("percentile","fixed"),("return","fixed"),("return","percentile"),
                ("percentile","pressure"),("return","pressure"),("percentile","loss"),
                ("return","loss"),("pressure","loss")]:
        if a in names and b in names:
            yield a,b


def by_market(curves, compare):
    groups = {}
    for arm, series in curves.items():
        market, tag = arm.split("_",1)
        groups.setdefault(market,{})[tag] = series
    reports = {}
    for market,series in groups.items():
        days = set.intersection(*(set(x.index) for x in series.values()))
        if min(sum(d.year<2020 for d in days),sum(2020<=d.year<2023 for d in days))<250:
            reports[market]=dict(incomplete=True,days=len(days),arms=list(series))
        else:
            reports[market]=compare(series)
    return reports


def inventory(folder, binding, owner, get, same_day=False):
    """Read either non-US D1 or US same-day history with date overlaps."""
    name="same-day-inventory.json" if same_day else "regional-inventory.json"
    path=folder / name
    previous=sorted((f for f in folder.parent.glob("research-r2-B-*/"+name) if f!=path),
                    key=lambda f:f.stat().st_mtime,reverse=True)
    if previous:
        old=read(previous[0])
        if old["account"]!=owner or any(r["author"]!=owner for r in old["rows"]):
            raise ValueError("Wrong regional account")
        if not old.get("pages") or old["pages"][0]["first"]!=old["cutoff"]:
            raise ValueError("Cannot resume regional inventory")
        cutoff=datetime.fromisoformat(old["cutoff"])
        records={r["id"]:r for r in old["rows"]}
    else:
        cutoff=datetime.fromisoformat("2026-12-16T00:00:00+00:00")
        records={}
    cursor=""
    log=[]
    while True:
        reply=get("/users/self/alphas?limit=100&offset=0&order=-dateCreated"+cursor)
        body=reply.get("body")
        if reply.get("status")!=200 or not isinstance(body,dict) or not body.get("results"):
            raise RuntimeError("Account history unavailable")
        page=body["results"]
        stamps=[datetime.fromisoformat(d["dateCreated"]) for d in page]
        if any(d["author"]!=owner for d in page) or stamps!=sorted(stamps,reverse=True):
            raise ValueError("Unexpected account or history order")
        for d in page:
            settings=d.get("settings") or {}
            matches=(settings.get("region")=="USA" and settings.get("delay")==0 if same_day
                     else settings.get("region")!="USA" and settings.get("delay")==1)
            if d["type"]=="REGULAR" and d.get("regular") and matches:
                records[d["id"]]=d
        log.append(dict(at=reply["at"],count=len(page),first=page[0]["dateCreated"],last=page[-1]["dateCreated"]))
        if stamps[-1]<cutoff or not body.get("next"):
            break
        older="&dateCreated%3C"+quote((stamps[-1]+timedelta(seconds=1)).isoformat(),safe="")
        if older==cursor:
            raise RuntimeError("Incomplete date boundary")
        cursor=older
    record=dict(binding=binding,account=owner,cutoff=log[0]["first"],rows=list(records.values()),pages=log,
                previous=previous[0].parent.name if previous else None,
                coveredTo=cutoff.isoformat())
    save(path,record)
    return record
