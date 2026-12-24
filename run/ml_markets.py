"""Read the current account's equity simulation menu and common daily fields for replication."""
from urllib.parse import urlencode

from discovery_book import save


def menu(options):
    settings = options["actions"]["POST"]["settings"]["children"]
    def choices(key):
        return settings[key]["choices"]["instrumentType"]["EQUITY"]
    def select(items):
        return [q["value"] for q in items]

    regions = select(choices("region"))
    return {market:{k:select(choices(k)["region"].get(market,[])) for k in
                   ("universe","delay","neutralization")} for market in regions if market!="ALL"}


def field_summary(reply):
    rows = (reply.get("body") or {}).get("results",[]) if isinstance(reply.get("body"),dict) else []
    return {f["id"]:{k:f.get(k) for k in ("type","coverage","dateCoverage")} for f in rows
            if f["id"] in ("returns","close","high","low","vwap","cap","volume","adv20","open")}


def read_scope(folder, binding, allowed, api):
    path = folder / "regional-scope.json"
    if path.exists() or not allowed("study"):
        return
    response = api("/simulations","OPTIONS")
    data = dict(binding=binding,options=response,fields={})
    save(path,data)
    if response.get("status")!=200:
        return
    try:
        catalog = menu(response["body"])
    except (TypeError,KeyError,ValueError):
        return
    data["menu"] = catalog
    save(path,data)
    for market,stocks in [("EUR","TOP2500"),("CHN","TOP2000U"),("KOR","TOP600"),
                          ("ASI","MINVOL1M"),("GLB","TOP3000")]:
        known = catalog.get(market,{})
        if stocks not in known.get("universe",[]) or 1 not in known.get("delay",[]):
            continue
        if not allowed("study"):
            return
        query = urlencode(dict(instrumentType="EQUITY",region=market,delay=1,
                               universe=stocks,limit=50,offset=0,**{"dataset.id":"pv1"}))
        r = api("/data-fields?"+query)
        data["fields"][market] = dict(universe=stocks,definitions=field_summary(r),reply=r)
        save(path,data)
        if r.get("status") in (401,403,429):
            break


def accounting_fields(folder, binding, regions, allowed, api):
    """Record only observed market/universe combinations. Keep the current models unchanged."""
    path = folder / "regional-accounting.json"
    if path.exists():
        return
    record = dict(binding=binding, replies={}, markets={m:{} for m in regions})
    for field in ("cashflow_op","net_income","assets","sales","debt","anl4_afv4_eps_mean"):
        if not allowed("study"):
            return
        reply = api("/data-fields/"+field)
        record["replies"][field] = reply
        data = reply.get("body")
        if (reply["status"]==200 and isinstance(data,dict) and data.get("id")==field and
                data.get("type")=="MATRIX"):
            for row in data.get("data") or []:
                m = row.get("region")
                if m in regions and row.get("delay")==1 and regions[m]==row.get("universe"):
                    info = {k:row.get(k) for k in ("coverage","dateCoverage","universe")}
                    record["markets"][m][field] = info
        save(path,record)
        if reply["status"] not in (200,404):
            break
