"""Measure the same feature map with and without learning. Read only stored development receipts."""
import pandas as pd

from discovery_book import key, read
from discovery_search import detail_key
from ml_attribution import spread_stats
from ml_study import development


def paired_report(folder, jobs, parents, binding):
    controls = {detail_key(j["request"]):j["alpha"] for j in jobs if j.get("control") and j.get("detail")}
    out = []
    for j in jobs:
        if not j.get("ml") or not (j["ml"].get("pairedStart") or j.get("stage")=="admitted"):
            continue
        entry = dict(task=j["id"], family=j["ml"]["family"], beforeResults=j["ml"].get("pairedStart",False),
                     alpha=j.get("alpha"), stage=j.get("stage",j["state"]), available=False)
        if j['ml'].get('algorithm') == 'residual_curve':
            entry['form'] = j['ml']['form']
        if j["ml"].get("algorithm") == "loan_groups":
            entry["mode"] = j["ml"]["mode"]
        out.append(entry)
        expected = detail_key(dict(j["request"], regular=j["controlCode"]))
        other = controls.get(expected) or j.get("priorControl")
        entry["reference"] = other
        if not j.get("detail") or other not in parents:
            entry["reason"] = "missing simulation"
            continue
        if (key(j["detail"]) != detail_key(j["request"]) or key(parents[other]) != expected or
                parents[other]["regular"]["code"] != j["controlCode"]):
            entry["reason"] = "unmatched simulation"
            continue
        curves = {}
        for tag,alpha in [("model",j["alpha"]),("fixed",other)]:
            signal = read(folder/"daily-pnl"/(alpha+".json"))
            if signal and signal.get("path")=="/alphas/"+alpha+"/recordsets/daily-pnl":
                curves[tag] = development(signal)
        if len(curves) != 2:
            entry["reason"] = "missing daily PnL"
            continue
        table = pd.concat(curves, axis=1, join="inner").dropna()
        sections = {"development":table.loc[:"2019-12-31"], "validation":table.loc["2020-01-01":]}
        if min(len(part) for part in sections.values())<250:
            entry["reason"] = "short paired sample"
            continue
        for name,t in sections.items():
            delta = t["model"] - t["fixed"]
            entry[name] = dict(start=str(t.index[0].date()), end=str(t.index[-1].date()),
                               model=float(t["model"].sum()), fixed=float(t["fixed"].sum()),
                               lagAdjusted=spread_stats(delta))
        entry.update(available=True, difference=float((table["model"]-table["fixed"]).sum()))
    return dict(binding=binding, comparisons=out)
