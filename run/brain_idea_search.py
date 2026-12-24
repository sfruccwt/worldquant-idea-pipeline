"""Construct independent USA D1 tests from measured controls at execution time."""
from collections import Counter
from datetime import datetime, timezone
from itertools import combinations
import re

import numpy as np
import pandas as pd

from brain_consultant import scope
from brain_formula_preflight import LIMIT, TOKEN, input_names, inspect_request, operator_count
from brain_idea_opening import read, write
from brain_parallel_reserve import policy, reference, curve
from brain_v5_research import precheck
from brain_v5_runtime import current_trial, require_executor
from brain_v5_selection import register


def leg(code, index):
    """Give each assignment a distinct name while preserving field and function names."""
    body = code.strip().rstrip(";").strip()
    names = re.findall(r"(?:^|;)\s*([A-Za-z_]\w*)\s*=(?!=)", body)
    prefix = f"src{index}x"
    mapping = {name: f"{prefix}{i}" for i, name in enumerate(names)}
    body = TOKEN.sub(lambda m: mapping.get(m[0], m[0]), body)
    head, sep, term = body.rpartition(";")
    return f"{head}{sep}{prefix}out={term};", f"zscore({prefix}out)"


def combine(formulas):
    pieces = [leg(s, i) for i, s in enumerate(formulas)]
    return "".join(row[0] for row in pieces) + "add(" + ",".join(row[1] for row in pieces) + ",filter=true)"


def normalized(rows):
    rows = np.asarray(rows, dtype=float)
    centered = rows - rows.mean(axis=1, keepdims=True)
    return centered / np.maximum(1e-12, np.linalg.norm(centered, axis=1, keepdims=True))


def calendar_matrix(pnl, dates):
    panel = pd.concat(pnl, axis=1).reindex(dates)
    return panel.fillna(0.).to_numpy().T


def source_code(d, base, cutoff, limit=LIMIT - 5):
    """Use formula and development metadata without inspecting performance on Test."""
    s = d.get("settings") or {}
    if (not scope(s) or d.get("type") != "REGULAR" or s.get("universe") != base["universe"]
            or s.get("nanHandling") != base["nanHandling"] or s.get("pasteurization") != base["pasteurization"]
            or s.get("maxTrade") != "OFF" or s.get("maxPosition") != "OFF"
            or s.get("testPeriod") not in ("P1Y", "P1Y0M0D")):
        return
    # A surrounding zscore cannot fix incompatible units inside the source expression.
    if any(c.get("name") == "UNITS" and c.get("result") in ("WARNING", "FAIL")
           for c in (d.get("is") or {}).get("checks") or []):
        return
    code = d["regular"]["code"]
    train = d.get("train") or {}
    if (not code or "//" in code or "/*" in code
            or (d.get("test") or {}).get("startDate", "2022-12-31") <= cutoff
            or not 0 < (train.get("turnover") or 0) <= .72):
        return
    n = operator_count(code)
    if 1 <= n <= limit:
        return code, n


def controls(details, paths, base, cutoff):
    """Only the development window and metadata enter the forecast."""
    rows = []
    for d in details:
        alpha = d["id"]
        if alpha not in paths:
            continue
        info = source_code(d, base, cutoff)
        if not info:
            continue
        code, n = info
        s, train = d["settings"], d["train"]
        pnl = paths[alpha].loc[:cutoff]
        if len(pnl) < 1800 or not pnl.std() > 0:
            continue
        sr = float(np.sqrt(252) * pnl.mean() / pnl.std())
        if sr < .9 or not np.isfinite(sr):
            continue
        rows.append(dict(alpha=alpha, sr=sr, ops=n, code=code, fields=sorted(input_names(code)),
                         turnover=train["turnover"], settings=s, series=pnl))
    return rows


def representatives(rows, dates):
    """Keep the strongest compact implementation of each nearly identical PnL stream."""
    ordered = sorted(rows, key=lambda r: (.02*r["ops"] - r["sr"], r["alpha"]))
    matrix = normalized(calendar_matrix([r["series"] for r in ordered], dates))
    cross = matrix @ matrix.T
    chosen = []
    for i in range(len(ordered)):
        if not chosen or cross[i, chosen].max() < .91:
            chosen.append(i)
    return [ordered[i] for i in chosen]


def exposure_matrix(paths, dates, references):
    """Standardized development PnL with account-specific comparison windows."""
    cross = []
    for group, start in (("submitted", "2020-01-01"), ("reserve", "2014-01-01")):
        selected = [paths[k] for k, g in references.items() if g == group and k in paths]
        window = dates >= start
        if selected and window.sum() >= 500:
            y = normalized(calendar_matrix(selected, dates)[:, window])
            cross.append((group, window, y))
    return cross


def affordable_groups(ops, size):
    """Enumerate distinct sources that fit one zscore per leg and a final add."""
    order = sorted(range(len(ops)), key=ops.__getitem__)

    def visit(start, budget, selected):
        remaining = size - len(selected)
        for pos in range(start, len(order) - remaining + 1):
            index = order[pos]
            cost = int(ops[index])
            if cost * remaining > budget:
                break
            group = (*selected, index)
            if remaining == 1:
                yield tuple(sorted(group))
            else:
                yield from visit(pos + 1, budget - cost, group)

    yield from visit(0, LIMIT - size - 1, ())


def proposals(sources, dates, references, dimensions):
    """Forecast mix volatility, mean and overlap without constructing a simulated position."""
    x = calendar_matrix([r["series"] for r in sources], dates)
    z = normalized(x)
    cov = z @ z.T
    risk = []
    for _, w, y in references:
        sub = normalized(x[:, w])
        risk.append((sub @ y.T, sub @ sub.T))
    sr = np.array([r["sr"] for r in sources])
    ops = np.array([r["ops"] for r in sources])
    cost = np.array([r["turnover"] for r in sources])
    pool = []
    for size in dimensions:
        if len(sources) < size:
            continue
        ids = np.asarray(list(affordable_groups(ops, size)), dtype=int)
        if not len(ids):
            continue
        pairs = list(combinations(range(size), 2))
        ids = ids[np.maximum.reduce([cov[ids[:, i], ids[:, j]] for i, j in pairs]) < .68]
        for begin in range(0, len(ids), 1500):
            m = ids[begin:begin+1500]
            vol = np.sqrt(np.maximum(.01, size + 2*sum(cov[m[:, i], m[:, j]] for i, j in pairs)))
            expected = sr[m].sum(axis=1) / vol
            worst = np.zeros(len(m))
            for overlap, subcov in risk:
                norm = np.sqrt(np.maximum(.01, size + 2*sum(subcov[m[:, i], m[:, j]] for i, j in pairs)))
                worst = np.maximum(worst, overlap[m].sum(axis=1).max(axis=1) / norm)
            utility = (np.minimum(expected, 3.3) - 3.4*np.maximum(worst-.54, 0.)
                       - .7*cost[m].mean(axis=1) - .004*ops[m].sum(axis=1))
            for i in np.flatnonzero((expected >= 1.65) & (worst < .8) & (vol > 1.)):
                pool.append((float(utility[i]), tuple(map(int, m[i])), float(expected[i]), float(worst[i])))
    pool.sort(reverse=True)
    return pool, cov


def trading(legs):
    common = {}
    for field in ("neutralization", "truncation", "decay"):
        values = [r["settings"][field] for r in legs]
        common[field] = Counter(values).most_common(1)[0][0] if field == "neutralization" else sorted(values)[len(values)//2]
    return common


def maximum_overlap(groups, previous, cov):
    """Maximum signed correlation of standardized sums, batched across group sizes."""
    result = np.zeros(len(groups))
    if not previous or not groups:
        return result
    exposure = np.array([cov[:, ids].sum(axis=1) / np.sqrt(cov[np.ix_(ids, ids)].sum())
                         for ids in previous])
    for n in {len(ids) for ids in groups}:
        index = [i for i, ids in enumerate(groups) if len(ids) == n]
        for begin in range(0, len(index), 3000):
            positions = index[begin:begin + 3000]
            ids = np.asarray([groups[i] for i in positions])
            norm = np.sqrt(cov[ids[:, :, None], ids[:, None, :]].sum(axis=(1, 2)))
            result[positions] = exposure[:, ids].sum(axis=2).max(axis=0) / norm
    return result


def source_summary(item):
    return {k: v for k, v in item.items() if k != "series"}


def record_sources(folder, sources):
    """Keep the actual local curve paths, including earlier reads before a reconnect."""
    if not sources:
        return
    path = folder / "pnl-sources.json"
    records = read(path, [])
    prior = {key: source for row in records for key, source in row["sources"].items()}
    changes = {k: v for k, v in sources.items() if v != prior.get(k)}
    if changes:
        records.append(dict(at=datetime.now(timezone.utc).isoformat(), sources=changes))
        write(path, records)


class Search:
    def __init__(self, folder, research, history, plan):
        trial = current_trial(folder, "study")
        self.folder, self.api, self.plan = folder, research, plan
        self.binding = {k: trial[k] for k in ("cycle", "version", "executor")}
        self.cycle = trial["cycle"]
        self.rng = np.random.default_rng(int(trial["ticket"][:8], 16))
        sub, reserve = reference(current_idea=True)
        refs = {r["id"]: "submitted" for r in sub} | {r["alpha"]: "reserve" for r in reserve}
        path = folder / "development.json"
        opening = read(path, None)
        if opening:
            if opening["seed"] != trial["ticket"][:8]:
                raise ValueError("Opening belongs to another trial")
            refs = opening["comparisonUniverse"]
            all_ids = set(refs) | {r["alpha"] for r in opening["catalog"]} | {opening["calendar"]}
        else:
            all_ids = set(refs) | set(history)
        paths = {}
        data = policy().tools.evidence
        for k in sorted(all_ids):
            if curve(k):
                try:
                    paths[k] = data.series(k)
                except (KeyError, ValueError, TypeError):
                    continue
        record_sources(folder, policy().tools.PNL_SOURCES)
        if opening:
            if all_ids - paths.keys():
                raise ValueError("Missing original comparison or control series")
            cutoff = opening["cutoff"]
            dates = paths[opening["calendar"]].loc[:cutoff].index
            self.sources = [dict(r, series=paths[r["alpha"]].loc[:cutoff]) for r in opening["catalog"]]
        else:
            cutoff = "2022-12-30"
            rows = controls(history.values(), paths, research.BASE_SETTINGS, cutoff)
            if len(rows) < 2:
                raise ValueError("Need at least two development controls with daily PnL")
            calendar = max(rows, key=lambda r: len(r["series"]))
            dates = calendar["series"].index
            self.sources = representatives(rows, dates)
        comparisons = exposure_matrix(paths, dates, refs)
        self.pool, self.cov = proposals(self.sources, dates, comparisons, plan["dimensions"])
        self.index = {r["alpha"]: i for i, r in enumerate(self.sources)}
        self.seen = {research.actual_key(row) for row in history.values()}
        self.seen.update(research.actual_key(row) for row in sub)
        self.seen.update(research.actual_key(row["detail"]) for row in reserve)
        if not opening:
            write(path, dict(cutoff=cutoff, seed=trial["ticket"][:8], calendar=calendar["alpha"],
                  controls=len(rows), distinct=len(self.sources), forecasts=len(self.pool),
                  forecastsBySize=dict(Counter(len(ids) for _, ids, _, _ in self.pool)),
                  references=len(refs), available=sum(k in paths for k in refs),
                  comparisonUniverse={k:group for k,group in refs.items() if k in paths},
                  catalog=[source_summary(r) for r in self.sources]))
        self.scanned = set()
        self.exclusions = Counter()
        self.retry_after = 0

    def wave(self, jobs, count):
        """Adapt to return shortfalls and actual conflicts while keeping the question fixed."""
        tried, failures, cleared = [], Counter(), []
        occupied = set(self.seen)
        feedback = {}
        for j in jobs:
            if j.get("request"):
                occupied.add(self.api.request_key(j["request"]))
            legs = j.get("benchmarks") or {}
            if not legs or not all(k in self.index for k in legs):
                continue
            combo = tuple(self.index[k] for k in legs)
            tried.append(combo)
            outcome = (j.get("admission") or {}).get("status")
            if (outcome in {"rejected", "economic_rejected", "correlation_review"}
                    or j["state"] in {"failed", "rejected", "invalid_formula"}):
                failures.update(combo)
                feedback[j["id"]] = outcome or j["state"]
            elif outcome == "admitted" or (j.get("admission") or {}).get("coexistenceChecked"):
                cleared.append(combo)
        self.scanned.update(tried)
        used = Counter(i for t in tried for i in t)
        ranked = []
        for score, ids, expected, worst in self.pool:
            if ids in self.scanned:
                continue
            penalty = sum(.13*used[k] + .32*failures[k] for k in ids)/len(ids)
            ranked.append((score - penalty + self.rng.normal(scale=.11), ids, expected, worst))
        ranked.sort(reverse=True)
        groups = [item[1] for item in ranked]
        overlaps = maximum_overlap(groups, tried, self.cov)
        protected = maximum_overlap(groups, cleared, self.cov)
        output = []
        blocked = Counter()
        # Include an eligible first observation of each requested size before repeating one.
        represented = {len(t) for t in tried}
        for opening, tolerance in ((True, .64), (False, .64), (False, .72), (False, .84)):
            for at, (_, ids, expected, worst) in enumerate(ranked):
                if len(output) >= count:
                    return output
                if opening and len(ids) in represented:
                    continue
                if ids in self.scanned:
                    continue
                if overlaps[at] >= tolerance:
                    if tolerance == .84:
                        blocked["similarToTested"] += 1
                    continue
                if protected[at] >= .7:
                    if tolerance == .84:
                        blocked["similarToCleared"] += 1
                    continue
                legs = [self.sources[i] for i in ids]
                code = combine([r["code"] for r in legs])
                settings = trading(legs)
                request = dict(regular=code, settings=self.api.BASE_SETTINGS | settings, type="REGULAR")
                key = self.api.request_key(request)
                self.scanned.add(ids)
                if key in occupied:
                    self.exclusions["duplicateRequest"] += 1
                    continue
                if inspect_request(request)["errors"]:
                    self.exclusions["formulaError"] += 1
                    continue
                occupied.add(key)
                tried.append(ids)
                if len(output) + 1 < count:
                    np.maximum(overlaps, maximum_overlap(groups, [ids], self.cov), out=overlaps)
                represented.add(len(ids))
                labels = {r["alpha"]: r["alpha"] for r in legs}
                version = f"A{self.cycle:03d}T{len(jobs)+len(output)+1:04d}"
                measure = dict(minSharpe=self.plan["minSharpe"], minConstrainedReturn=self.plan["minConstrainedReturn"])
                reject = (f"全池夏普低于 {measure['minSharpe']:.2f} 或同本金可投资情景年化收益"
                          f"不高于 {measure['minConstrainedReturn']:.2%} 即否决。未回报不确认。")
                combination = "、".join(labels)
                output.append(dict(id=version, role="candidate", binding=self.binding,
                    family=f"ideas-{self.cycle}-" + "-".join(labels),
                    formula=code, settings=settings, title=self.plan["question"],
                    prediction=self.plan["prediction"], source=combination, benchmarks=labels,
                    trade=f"做多{combination}横截面标准分加总较高的股票，做空较低者",
                    test="比较合成后的普通与可投资情景表现，并按实际日盈亏检验重合度。",
                    designReview="独立历史交易按开发期盈亏筛选，检验新的等标准分排序能否保留收益。",
                    formulaReview="各来源保留原方向，局部变量分开，缺失分项按零合成，统一中性化与换手设置。",
                    forecast=dict(sharpeProxy=expected, maximumCorrelationProxy=worst,
                                  failures=dict(feedback), comparedWith=len(tried)-1),
                    thesis=dict(mode="predictive", comparison=self.plan["comparison"],
                                measurement=measure, rejectIf=reject)))
            if len(output) >= count:
                break
        if not output:
            self.shortfall = dict(pool=len(self.pool), registered=len(jobs),
                                  outsideRanking=0,
                                  **self.exclusions, **blocked)
        return output

    def refill(self, jobs, free):
        import time
        if free <= 0 or time.time() < self.retry_after:
            return
        require_executor(self.folder, "stage")
        items = self.wave(jobs, free)
        if items:
            register(items)
            precheck(items, jobs, self.api.BASE_SETTINGS)
            require_executor(self.folder, "stage")
            path = self.folder / ("batch-" + items[0]["id"] + ".json")
            if path.exists():
                raise ValueError("Register the prior batch before refilling")
            write(path, items)
            return path
        write(self.folder / "shortfall.json", dict(at=self.api.now(), **self.shortfall))
        self.retry_after = time.time() + 30
