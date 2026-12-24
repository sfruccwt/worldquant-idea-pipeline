"""Recalculate contribution tables and reconcile a B round without requesting platform data."""
from collections import Counter
from pathlib import Path
import sys

from discovery_book import read, bank
from discovery_runtime import wq_runtime
import numpy as np
import pandas as pd


def check_capacity(folder, guard, checkpoint):
    """Use the reservation recorded at publication, including rounds preceding a quota change."""
    line = wq_runtime.load()["B"]
    trial = next(t for t in [line.get("active"),*line["history"]] if t and t["folder"]==folder.name)
    assert wq_runtime.binding(trial) == guard
    assert 0 <= checkpoint["peak"] <= trial["slots"]


def audit(folder):
    jobs = read(folder/"results-state.json")
    notes = read(folder/"attribution.json")
    guard = read(folder/"binding.json")
    checkpoint = read(folder/"checkpoint.json")
    cleanup = read(folder/"browser-cleanup.json")
    assert cleanup["closed"] and not cleanup["remaining"] and not checkpoint["inflight"]
    check_capacity(folder, guard, checkpoint)
    assert all(j["binding"] == guard for j in jobs)
    good = {j["alpha"]:j for j in jobs if j.get("admission",{}).get("status") == "admitted"}
    assert set(good) == set(notes)
    print(len(jobs), "jobs",Counter(j.get("stage",j["state"]) for j in jobs))
    tools = bank.policy().tools
    for a,j in good.items():
        note = notes[a]
        attribution = read(folder/note["evidence"])
        assert [r["alpha"] for r in attribution["sources"]] == j["sources"]
        assert attribution["expression"] == j["detail"]["regular"]["code"]
        assert note["period"] == attribution["period"]
        panel = pd.read_csv(folder/attribution["daily"],index_col=0,parse_dates=True)
        panel.columns = panel.columns.astype(str)
        for alpha in [a, *j["sources"]]:
            path = folder / "daily-pnl" / (alpha + ".json")
            if path.is_file():
                tools.evidence._curves[alpha] = path
        original = pd.concat([tools.evidence.series(i).rename(i) for i in [a,*j["sources"]]],
                             axis=1, join="inner").dropna().loc["2014-01-01":"2022-12-30"]
        pd.testing.assert_frame_equal(panel,original,check_freq=False,check_names=False)
        assert len(panel) == attribution["days"] and len(panel) >= 500
        x = np.column_stack([np.ones(len(panel)),panel.iloc[:,1:].values])
        beta = np.linalg.lstsq(x,panel[a].values,rcond=None)[0]
        amounts = beta * x.sum(axis=0)
        np.testing.assert_allclose(amounts,[attribution["unexplained"],*attribution["amounts"]],atol=.01)
        np.testing.assert_allclose(panel[a].sum(),attribution["total"],atol=.01)
        np.testing.assert_allclose(sum(attribution["yearly"].values()),amounts.sum(),atol=.01)
        paired = attribution["paired"]
        np.testing.assert_allclose(panel.iloc[:,1].sum(),paired["original"],atol=.01)
        np.testing.assert_allclose((panel.iloc[:,0]-panel.iloc[:,1]).sum(),paired["difference"],atol=.01)
        np.testing.assert_allclose(paired["sourceUp"]+paired["sourceDown"],attribution["total"],atol=.01)
        if j.get("ml"):
            assert attribution["model"] == j["ml"] and len(j["sources"]) == 1
            assert attribution["sources"][0]["expression"] == j["controlCode"]
            delta = panel.iloc[:,0] - panel.iloc[:,1]
            if j["ml"].get("algorithm") == "residual_curve" or "tracking" in attribution:
                actual, fixed = panel.iloc[:,0], panel.iloc[:,1]
                tracking = attribution["tracking"]
                np.testing.assert_allclose(actual.corr(fixed),tracking["correlation"],atol=1.e-8)
                np.testing.assert_allclose(delta.std(),tracking["dailyDifferenceVol"],atol=.0001)
                np.testing.assert_allclose(delta.std()/actual.std(),tracking["volRatio"],atol=1.e-8)
                assert int((actual*fixed<0).sum()) == tracking["oppositeDays"]
            for part, data in [("total",delta), ("development",delta.loc[:"2019-12-31"]),
                               ("validation",delta.loc["2020-01-01":])]:
                report_part = attribution["fixedComparison"][part]
                np.testing.assert_allclose(data.sum(),report_part["total"],atol=.01)
                assert len(data) == report_part["days"] and data.index.max().year <= 2022
        report = read(folder/("admission-"+a+".json"))
        pairs = report["pairs"]
        assert all(p["allowed"] and p["days"] >= 500 for p in pairs)
        print(a, len(pairs), "pairs", min(p["days"] for p in pairs), "minimum days",
              note["period"],note["summary"])


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
