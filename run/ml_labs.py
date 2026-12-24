"""Cross-sectional return discovery. Run inside the official analysis workspace, return aggregates only."""
import json
import numpy as np
import pandas as pd


def lagged_panel(brain, membership=None, stride=5, expanded=False):
    ret = brain.get_data_frame("returns")
    keep = (pd.to_datetime(ret.index).tz_localize(None) >= pd.Timestamp("2014-01-01")) & (
        pd.to_datetime(ret.index).tz_localize(None) < pd.Timestamp("2023-01-01"))
    ret = ret.loc[keep].sort_index().astype("float32")
    dates = pd.to_datetime(ret.index).tz_localize(None)
    if dates.has_duplicates or ret.columns.has_duplicates:
        raise ValueError("Nonunique panel axes")
    if not dates.is_monotonic_increasing or stride < 5:
        raise ValueError("Require chronological, nonoverlapping holding periods")
    s = np.arange(63, len(ret)-6, stride)
    s = s[(dates[s+6] - dates[s]).days <= 14]
    r = ret.to_numpy()
    missing_fields = []
    def get(name, optional=False):
        try:
            table = brain.get_data_frame(name)
            if table is None or table.empty:
                raise ValueError(name+" unavailable")
            return table.reindex(index=ret.index,columns=ret.columns).to_numpy(dtype="float32")
        except (ValueError, KeyError, AttributeError) as error:
            if not optional:
                raise
            missing_fields.append([name, type(error).__name__])
            return None

    def at(name, optional=False):
        a = get(name,optional)
        return a[s] if a is not None else None

    last = get("close",True)
    close = last[s] if last is not None else None
    if not expanded:
        del last
    vol = get("volume")
    prior = sum(vol[s-i] for i in range(1,21)) / 20
    universe = np.isfinite(r[s]) & np.isfinite(vol[s]) & (vol[s] > 0)
    if close is not None:
        universe &= np.isfinite(close) & (close > 0)
    if membership is not None:
        universe &= membership.reindex(index=ret.index,columns=ret.columns).to_numpy()[s] == 1
    if universe.sum() == 0:
        raise ValueError("No stocks align with mask")
    x, coverage = {}, {}
    def add(name, values):
        valid = universe & np.isfinite(values)
        coverage[name] = round(float(valid.sum() / universe.sum()),4)
        if not valid.any() and name in ("pricePressure","activity","dollarVolume","closeInRange","loss3","volatility"):
            raise ValueError(name+" misaligned")
        frame = pd.DataFrame(np.where(valid,values,np.nan))
        x[name] = (frame.rank(axis=1,pct=True)-.5).fillna(0).to_numpy(dtype="float32")
    with np.errstate(invalid="ignore",divide="ignore"):
        add("activity", vol[s] / prior)
        if close is None:
            add("tradingVolume", prior)
        else:
            add("dollarVolume", close*prior)
            average = get("vwap",True)
            if average is not None:
                add("pricePressure", average[s] / close)
                if expanded:
                    add("pressure3",sum(average[s-i]/last[s-i] for i in range(3))/3)
            del average
            if expanded:
                add("distance21",close/last[s-21])
                del last
            high, low = at("high",True), at("low",True)
            if high is not None and low is not None:
                add("closeInRange", (high-close)/(high-low))
            del high, low
        del vol, prior
        add("loss3", -r[s]-r[s-1]-r[s-2])
        add("volatility", np.sqrt(sum(r[s-i]**2 for i in range(20))/20))
        def option_pair(name):
            values = get(name,True)
            if values is None:
                return None,None
            return values[s],values[s-10] if expanded else None
        call,old_call = option_pair("implied_volatility_call_20")
        put,old_put = option_pair("implied_volatility_put_20")
        if call is not None and put is not None:
            add("optionSpread", call-put)
            if expanded:
                add("optionLevel",call+put)
                add("spreadChange",call-put-old_call+old_put)
                add("levelChange",call+put-old_call-old_put)
        del call, put, old_call, old_put
        if expanded:
            add("yesterday",r[s])
            add("drift",sum(r[s-i] for i in range(5,25)))
            add("downside",sum(np.minimum(0,r[s-i])**2 for i in range(20))/
                sum(r[s-i]**2 for i in range(20)))
        cap = at("cap",True)
        if cap is not None:
            add("size",cap)
            cash = at("cashflow_op",True)
            if cash is not None:
                add("cashYield", cash / np.where(cap>0, cap, np.nan))
            del cash, cap
        forecast = get("anl4_afv4_eps_mean",True)
        if forecast is not None and close is not None:
            add("forecastYield", forecast[s] / close)
            add("forecastChange", (forecast[s]-forecast[s-63]) / close)
        del forecast
        future = np.ones(universe.shape,dtype="float64")
        for step in range(2,7):
            future *= 1+r[s+step]
        future -= 1
    valid = universe & np.isfinite(future)
    actual = np.where(valid, future, np.nan)
    y = (pd.DataFrame(actual).rank(axis=1,pct=True)-.5).to_numpy(dtype="float32")
    info = dict(rows=len(ret), columns=ret.shape[1], start=str(dates[0].date()), end=str(dates[-1].date()),
                samples=len(s), labelMissing=round(float(1-valid.sum()/universe.sum()),5),
                march2020Rows=int(((dates.month==3)&(dates.year==2020)).sum()),
                universeMask=membership is not None, missingFields=missing_fields, coverage=coverage)
    return x,y,actual,universe,dates[s],dates[s+6],info


def train_tree(panel, target, weights, names, depth=3):
    """Greedy weighted least squares over ten rank bins, minimum leaf mass 3% of all training weight."""
    trees = []
    mass = weights.sum()
    bins = np.clip(np.floor((panel + .5)*10),0,9).astype(np.uint8)
    def split(ix, remaining, path):
        w = weights[ix]
        wy = w*target[ix]
        best = (0, None, None)
        if remaining:
            for j in range(len(names)):
                col = bins[ix,j]
                sizes = np.cumsum(np.bincount(col,weights=w,minlength=10))
                sums = np.cumsum(np.bincount(col,weights=wy,minlength=10))
                left = sizes[:-1]
                right = sizes[-1] - left
                good = (left >= .03*mass) & (right >= .03*mass)
                if not good.any():
                    continue
                gain = ((sums[:-1]**2) / np.maximum(left,1e-12) +
                        (sums[-1]-sums[:-1])**2 / np.maximum(right,1e-12) - sums[-1]**2/sizes[-1])
                gain[~good] = -np.inf
                k = int(np.argmax(gain))
                if gain[k] > best[0]:
                    best = (gain[k], j, k)
        _,j,k = best
        if j is None:
            node = dict(id=len(trees), path=path, count=len(ix),
                        prediction=float(wy.sum()/w.sum()))
            trees.append(node)
            return node["id"]
        take = bins[ix,j] <= k
        return (j,k,split(ix[take],remaining-1,path+[[names[j],"<", (k+1)/10]]),
                split(ix[~take],remaining-1,path+[[names[j],">=",(k+1)/10]]))
    return split(np.arange(len(target)), depth, []), trees


def predict_tree(model, rows):
    root, leaves = model
    out = np.zeros(len(rows),dtype=int)
    bins = np.clip(np.floor((rows+.5)*10),0,9).astype(np.uint8)
    def visit(node, ids):
        if isinstance(node,int):
            out[ids] = node
            return
        j,k,l,r = node
        ok = bins[ids,j] <= k
        visit(l,ids[ok])
        visit(r,ids[~ok])
    visit(root,np.arange(len(rows)))
    return out, np.array([v["prediction"] for v in leaves])[out]


def tail_weights(score, sign):
    """Take the top tenth by score with tied cutoff stocks equally weighted."""
    v = sign*score
    n = max(1,int(len(v)*.1))
    cut = np.partition(v, len(v)-n)[len(v)-n]
    strict, tied = v>cut, v==cut
    return (strict.astype(float) + tied*((n-strict.sum())/tied.sum()))/n


def evaluate_panel(features, y, actual, universe, dates, ends, info):
    names = list(features)
    train = (ends < pd.Timestamp("2019-01-01")) & (np.isfinite(y).sum(axis=1) >= 200)
    validation = (dates >= pd.Timestamp("2019-01-01")) & (ends < pd.Timestamp("2023-01-01"))
    fit = train[:,None] & np.isfinite(y)
    if train.sum()<30 or validation.sum()<20 or fit.sum()<10000:
        raise ValueError("Panel too small")
    weights = (1/np.maximum(fit.sum(axis=1),1))[np.nonzero(fit)[0]]
    weights = weights / weights.sum()
    xx = np.column_stack([features[n][fit] for n in names])
    yy = y[fit]
    beta = np.linalg.solve((xx.T*weights) @ xx+.015*np.eye(len(names)), xx.T @ (weights*yy))
    model = train_tree(xx, yy, weights, names)
    del xx, yy
    high = max(model[1],key=lambda l:l["prediction"])
    low = min(model[1],key=lambda l:l["prediction"])
    rows, used, previous = [], [], {}
    groups = [[] for _ in model[1]]
    liquidity = "dollarVolume" if "dollarVolume" in names else "tradingVolume"
    reference = [k for k in ("pricePressure","optionSpread","cashYield") if k in names] or ["loss3"]
    info.update(reference=reference, liquidity=liquidity)
    for i in np.flatnonzero(validation & (universe.sum(axis=1)>=200)):
        tradable = universe[i]
        x = np.column_stack([v[i,tradable] for v in features.values()])
        f = actual[i,tradable]
        valid = np.isfinite(f)
        if valid.sum()<100:
            continue
        ids, tree = predict_tree(model,x)
        ref = sum(x[:,names.index(k)] for k in reference)
        base = f[valid].mean()
        for node in model[1]:
            take = ids == node["id"]
            seen = take & valid
            groups[node["id"]].append((int(take.sum()), int(seen.sum()),
                                       float(1e4 * (f[seen].mean()-base)) if seen.any() else np.nan))
        results = dict(year=int(dates[i].year),eligible=len(f),labeled=int(valid.sum()))
        liquid = x[:,names.index(liquidity)] > 1/6
        for name,score in [("fixed",ref),("ridge",x@beta),("tree",tree),("trainLeaves",tree)]:
            if name=="trainLeaves":
                long = (ids==high["id"]).astype(float)
                short = (ids==low["id"]).astype(float)
            else:
                long,short = tail_weights(score,1),tail_weights(score,-1)
            for side,amount in [("Long",long),("Short",short)]:
                tag = name+side
                results[tag+"N"] = float((amount>0).sum())
                if amount.sum() > 0:
                    results[tag+"Lost"] = 1 - amount[valid].sum()/amount.sum()
                if amount[valid].sum() > 0:
                    results[tag+"Bp"] = 1e4*(np.average(f[valid],weights=amount[valid]) - base)
            if name != "trainLeaves":
                current = np.zeros(len(tradable))
                current[tradable] = long-short
                if name in previous:
                    results[name+"Change"] = np.abs(current-previous[name]).sum()/4
                previous[name] = current
                if liquid.sum() >= 50:
                    subset = score[liquid]
                    select = valid[liquid]
                    w1, w2 = tail_weights(subset,1)[select], tail_weights(subset,-1)[select]
                    if w1.sum() > 0 and w2.sum() > 0:
                        realized = f[liquid][select]
                        results[name+"LiquidBp"] = 1e4*(np.average(realized,weights=w1)-np.average(realized,weights=w2))
            if name+"LongBp" in results and name+"ShortBp" in results:
                results[name+"Spread"] = results[name+"LongBp"]-results[name+"ShortBp"]
        used.append(i)
        rows.append(results)
    table = pd.DataFrame(rows)
    if not len(table):
        raise ValueError("No evaluation dates")
    spreads = [k for k in table if k.endswith("Spread")]
    for key in ("tree","ridge","trainLeaves"):
        if key+"Spread" in table:
            table[key+"VsFixed"] = table[key+"Spread"] - table["fixedSpread"]
    spreads += [k for k in table if k.endswith("VsFixed")]
    def hac4(series):
        arr = series.dropna().to_numpy()
        centered = arr - arr.mean()
        ss = centered @ centered
        for lag in range(1,min(5,len(arr))):
            ss += 2*(1-lag/5)*(centered[lag:] @ centered[:-lag])
        return round(float(np.sqrt(max(0,ss))/len(arr)),3)
    leaf_results = []
    for node,batch in zip(model[1],groups):
        raw = pd.DataFrame(batch, columns=["selected","realized","excess"])
        excess = raw["excess"].dropna()
        leaf_results.append(dict(node, validationDates=len(excess),
                                 eligibleMean=round(float(raw["selected"].mean()),2),
                                 availableMean=round(float(raw["realized"].mean()),2),
                                 excessBp=round(float(excess.mean()),4) if len(excess) else None,
                                 seBp=hac4(excess) if len(excess) else None))
    # This compact table contains no security identifiers, stock-level observations or holdings.
    columns = ["date","through","eligible","labeled"] + [name+suffix
               for name in ("fixed","ridge","tree","trainLeaves")
               for suffix in ("LongBp","ShortBp","Spread","LiquidBp") if name+suffix in table]
    table["date"] = [str(dates[i].date()) for i in used]
    table["through"] = [str(ends[i].date()) for i in used]
    evidence = json.loads(table[columns].to_json(orient="split",index=False,double_precision=7))
    means = table.drop(columns=["date","through","year"]).mean().round(4)
    means = {k:float(v) for k,v in means.items() if np.isfinite(v)}
    return dict(info=info, trainDates=int(train.sum()), trainPairs=int(fit.sum()),
                treeLeaves=leaf_results, byDate=evidence,
                lastTrainLabel=str(ends[train].max().date()), validationDates=len(rows),
                firstValidation=str(dates[used].min().date()), lastValidationLabel=str(ends[used].max().date()),
                ridge=dict(zip(names,beta.round(5).tolist())),treeHigh=high,treeLow=low,
                dateMean=means,availableDates=table[spreads].count().to_dict(),
                meanSE4Bp={key:hac4(table[key]) for key in spreads},
                annual=json.loads(table.groupby("year")[spreads].mean().round(3).to_json(orient="index")))


def study(brain, membership=None):
    return evaluate_panel(*lagged_panel(brain,membership))

class DevelopmentPanel:
    """Read today's research universe history in the official analysis workspace."""
    def __init__(self, brain):
        self.brain=brain
        self.evidence={}

    def get_data_frame(self, name):
        field=self.brain.get_data_field(name) if name=="TOP3000" else name
        table=self.brain.get_data_frame(field, region="USA", delay=1, universe="TOP3000",
                                        dates=[(">", "2013-12-31"), ("<", "2023-01-01")])
        if not isinstance(table,pd.DataFrame) or table.empty:
            raise ValueError("Missing field "+name)
        dates=pd.to_datetime(table.index).tz_localize(None)
        table=table.loc[(dates>="2014-01-01") & (dates<"2023-01-01")]
        if table.empty or table.index.has_duplicates or table.columns.has_duplicates:
            raise ValueError("Invalid development panel "+name)
        self.evidence[name]=dict(days=len(table),columns=table.shape[1],
                                 first=str(pd.Timestamp(table.index.min()).date()),
                                 last=str(pd.Timestamp(table.index.max()).date()))
        return table

    def members(self):
        mask=self.get_data_frame("TOP3000")
        values=mask.to_numpy()
        if ((~pd.isna(values)) & (values!=0) & (values!=1)).any():
            raise ValueError("Expected historical membership indicators")
        counts=(values==1).sum(axis=1)
        self.evidence["TOP3000"].update(minMembers=int(counts.min()),maxMembers=int(counts.max()),
                                        medianMembers=float(np.median(counts)))
        return mask
