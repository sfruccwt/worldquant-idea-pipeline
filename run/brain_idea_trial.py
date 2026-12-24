"""Predeclared measurement, post-simulation attribution and cutoff for Idea A."""
from datetime import datetime, timezone
from math import isfinite
import time

import numpy as np
import pandas as pd

from brain_idea_opening import admission_pending, write
from brain_v5_catalog import scenarios
from brain_v5_research import read


def settled_requests(folder, research):
    """Look up manually closed requests by the same identity used for simulation history."""
    blocked = {}
    for path in folder.parent.glob("alpha-idea-v5-r2-A-*/manual-settlement-*.json"):
        entry = read(path)
        if entry["replayAllowed"] is not False or entry["countsTowardAdditions"] is not False:
            raise ValueError(f"Review the manual settlement rules for {path.name}")
        request = read(path.parent / entry["requestCopy"]["file"])
        blocked[research.request_key(request)] = entry
    return blocked


def request_second(entry):
    # Account creation times have second precision. Include the original partial second.
    return datetime.fromisoformat(entry["requestStartedAt"]).replace(microsecond=0)


def refresh_history(folder, research, account, cutoff):
    """Refresh from the original request in case a record appears with an older timestamp."""
    from brain_consultant import ET
    blocked = settled_requests(folder, research)
    if not blocked:
        return research.account(full=cutoff is None, cutoff=cutoff)
    start = min(request_second(entry) for entry in blocked.values())
    if cutoff:
        prior = datetime.fromisoformat(cutoff)
        cutoff = min(start, prior).astimezone(ET).isoformat(timespec="seconds")
    recent = research.account(full=cutoff is None, cutoff=cutoff)
    if any(row["author"] != account for row in recent.values()):
        raise RuntimeError("Account mismatch in settlement review")
    dates = {k: datetime.fromisoformat(r["dateCreated"]) for k, r in recent.items()}
    visible = sorted(k for k, stamp in dates.items() if stamp >= start)
    # A visible match may still lack IS results and so be absent from simulation_history.
    matching = [recent[k] for k in visible if research.actual_key(recent[k]) in blocked]
    write(folder / "settlement-window.json", dict(at=research.now(), requestedFrom=cutoff,
          start=start.isoformat(), liveRows=len(dates), visibleIds=visible, matchedRecords=matching,
          earliest=min(dates.values()).isoformat() if dates else None,
          latest=max(dates.values()).isoformat() if dates else None))
    return recent


def check_settlements(folder, research, details):
    """Read late arrivals against the refreshed account. They stay with their original trial."""
    blocked = settled_requests(folder, research)
    if not blocked:
        return {}
    matches = {k: [] for k in blocked}
    rows = dict(details)
    window = read(folder / "settlement-window.json", {})
    rows.update({r["id"]: r for r in window.get("matchedRecords", [])})
    for item in rows.values():
        key = research.actual_key(item)
        if key in blocked and datetime.fromisoformat(item["dateCreated"]) >= request_second(blocked[key]):
            matches[key].append(item["id"])
    report = [dict(ticket=entry["ticket"], job=entry["job"], matches=sorted(matches[key]),
                   replayAllowed=False, countsTowardAdditions=False) for key, entry in blocked.items()]
    write(folder / "settlement-readback.json", dict(at=research.now(), accountRows=len(details), checks=report))
    return {key: entry["job"] for key, entry in blocked.items()}


def forecast_reviews(jobs):
    """Apply only the numeric rule registered with each prospective forecast."""
    decisions = {}
    for job in jobs:
        plan = job.get("thesis") or {}
        rule = plan.get("measurement")
        if (not rule or job.get("economicReview") or job["state"] != "complete"
                or job.get("role") != "candidate"
                or not (job.get("admission") or {}).get("coexistenceChecked")):
            continue
        metrics = job["detail"]["is"]
        alt = scenarios(metrics).get("investabilityConstrained", {})
        base = metrics.get("sharpe")
        adjusted = alt.get("returns")
        if not all(type(v) in (int, float) and isfinite(v) for v in (base, adjusted)):
            continue
        passed = base >= rule["minSharpe"] and adjusted > rule["minConstrainedReturn"]
        outcome = "支持" if passed else "不支持"
        finding = (f"全池夏普 {base:.2f}，事前下限 {rule['minSharpe']:.2f}。"
                   f"同本金可投资情景年化收益 {adjusted:.2%}，"
                   f"要求高于 {rule['minConstrainedReturn']:.2%}。实测{outcome}本题预测。")
        decisions[job["id"]] = dict(alpha=job["alpha"], retain=passed,
                                    reviewedAt=datetime.now(timezone.utc).isoformat(),
                                    rejectIf=plan["rejectIf"], finding=finding)
    return decisions


def pause_inflight(folder, view, save, now):
    """Leave time to close the browser before a STOP interrupts the executor."""
    stop = folder / "STOP"
    if not view["inflight"] or not stop.exists() or now < stop.stat().st_mtime + 90:
        return False
    save("checkpoint.json", dict(view, phase="paused", pauseReason="stop"))
    return True


def deferred(jobs, save):
    """Freeze each undecided observation at its actual state. Never roll it forward."""
    for row in jobs:
        if row["state"] in {"planned", "throttled"} and not row.get("simulation"):
            row.update(state="superseded", disposition="停止派发时尚未受理", unsentAt=time.time())
        elif admission_pending(row):
            alpha = row.get("alpha") or (row.get("returnedDetail") or {}).get("id")
            current = row.get("admission") or {}
            row["admission"] = dict(current, status="window_pending", alpha=alpha,
                                    reason=current.get("reason") or "核验窗口结束，未取得终判",
                                    expiredAt=time.time())
            if alpha and row["state"] == "complete":
                save(f"admission-{alpha}.json", row["admission"])


def attribution(target, references):
    """Fit daily PnL slopes with an intercept. Attribute only the slope times the reference PnL."""
    daily = target.dropna().sort_index().rename("actual").to_frame()
    if daily.empty or not daily.index.is_unique or not np.isfinite(daily.actual).all():
        raise ValueError("Daily PnL missing or invalid")
    contributions, coefficients = {}, {}
    daily["matched"] = False
    daily["explained"] = 0.
    fit = None
    if references:
        panel = pd.concat([daily.actual, *[x.rename(k) for k, x in references.items()]],
                          axis=1, join="inner").dropna()
        if len(panel) >= 500:
            x = panel.iloc[:, 1:].to_numpy()
            y = panel.actual.to_numpy()
            centered = x - x.mean(axis=0)
            slope, _, rank, _ = np.linalg.lstsq(centered, y - y.mean(), rcond=None)
            if rank == x.shape[1]:
                daily.loc[panel.index, "matched"] = True
                for k, b in zip(references, slope):
                    daily[k] = panel[k]
                    daily.loc[panel.index, "explained"] += b * panel[k]
                    coefficients[k] = float(b)
                    contributions[k] = float(b * panel[k].sum())
                if y.std() > 0:
                    fit = float(1 - np.var(y - x @ slope) / np.var(y))
    daily["remainder"] = daily.actual - daily.explained
    total, represented = float(daily.actual.sum()), float(daily.explained.sum())
    years = daily.groupby(daily.index.year)[["actual", "explained", "remainder"]].sum()
    return daily, dict(first=str(daily.index.min().date()), last=str(daily.index.max().date()),
                       days=len(daily), matched=int(daily.matched.sum()), total=total,
                       reproduced=represented, residual=total - represented, rSquared=fit,
                       fraction=represented / total if total else None, slopes=coefficients,
                       components=contributions, byYear=years.to_dict(orient="index"))


def test_breakdown(daily, result, test):
    """Apply pre-test slopes to the same references during the reported test period."""
    if not test or not test.get("startDate") or not result["components"]:
        return None
    cut = pd.Timestamp(test["startDate"])
    before = daily.loc[(daily.index < cut) & daily.matched]
    later = daily.loc[daily.index >= cut]
    shared = later.loc[later.matched]
    if shared.empty or len(before) < 500:
        return None
    names = list(result["components"])
    _, fit = attribution(before.actual, {k: before[k] for k in names})
    if not fit["slopes"]:
        return None
    amounts = {k: float(shared[k].sum() * fit["slopes"][k]) for k in names}
    full = {k: float(shared[k].sum() * result["slopes"][k]) for k in names}
    total = float(later.actual.sum())
    summary = dict(startDate=test["startDate"], first=str(later.index.min().date()),
                   last=str(later.index.max().date()), fitStart=fit["first"], fitEnd=fit["last"], fitDays=fit["matched"],
                   days=len(later), matched=len(shared), slopes=fit["slopes"], total=total,
                   components=amounts, residual=total-sum(amounts.values()), withFullSlopes=full)
    if test.get("pnl") is not None and isfinite(test["pnl"]):
        summary.update(platformTest=test["pnl"], dailyMinusTest=total-test["pnl"])
    return summary


def compare_platform(result, pnl):
    """Compare totals while keeping the daily benchmark estimate fixed."""
    if pnl is None or not isfinite(pnl):
        return None
    check = dict(platformIS=pnl, dailyMinusIS=result["total"] - pnl)
    if result["components"]:
        residual = pnl - result["reproduced"]
        check.update(residualAtIS=residual, signChanged=residual * result["residual"] < 0)
    return check


def account_text(trade, labels, result):
    total = result["total"]
    period = f"{result['first']} 至 {result['last']}"
    text = f"{trade.rstrip('。')}。{period}逐日模拟盈亏合计 {total:,.0f}。"
    if result["components"]:
        terms = "、".join(f"{labels[k]} {value:+,.0f}" for k, value in result["components"].items())
        pct = f"（占 {result['fraction']:.1%}）" if result["fraction"] is not None else ""
        text += (f"按同期每日盈亏的回归估计，{terms}，合计可复现 {result['reproduced']:,.0f}{pct}。"
                 f"余差 {result['residual']:+,.0f}，包含非共同交易日，具体来源未识别。")
    else:
        years = result["byYear"]
        best = max(years, key=lambda k: years[k]["actual"])
        part = years[best]["actual"]
        text += (f"按实际模拟盈亏分年，贡献最大的是 {best} 年（{part:+,.0f}），"
                 f"其余年份合计 {total-part:+,.0f}，共 {sum(v['actual'] > 0 for v in years.values())}"
                 f" 个盈利年份。分年仅定位收益集中期。")
    section = result.get("testBreakdown")
    if section:
        terms = "、".join(f"{section['components'][k]:+,.0f}" for k in result["components"])
        text += (f"用测试期前的系数分解测试期逐日盈亏 {section['total']:,.0f}，"
                 f"各参照按上文顺序贡献 {terms}，余差 {section['residual']:+,.0f}。")
    check = result.get("totals")
    if check and check["dailyMinusIS"]:
        text += f"平台 IS 汇总 {check['platformIS']:,.0f}，逐日合计与之相差 {check['dailyMinusIS']:+,.0f}。"
        if check.get("signChanged"):
            text += f"保持参照估算不变，改用 IS 汇总后余差为 {check['residualAtIS']:+,.0f}，方向随口径改变。"
    return text


def reconcile_attribution(folder, jobs):
    from brain_parallel_reserve import policy, curve
    result = {}
    path = folder / "attribution.json"
    previous = read(path, {})
    descriptions = read(folder / "trades.json", {})
    for job in jobs:
        if (job.get("admission") or {}).get("status") != "admitted":
            continue
        alpha = job["alpha"]
        labels = {k: descriptions.get(k) or v for k, v in (job.get("benchmarks") or {}).items()}
        pnl = (job["detail"].get("is") or {}).get("pnl")
        if alpha in previous:
            file = folder / previous[alpha]["evidence"]
            saved = read(file, {})
            if (saved.get("benchmarks") == labels and (folder / saved["daily"]).is_file()
                    and "totals" in saved and saved["totals"] == compare_platform(saved, pnl)):
                result[alpha] = previous[alpha]
                continue
        if not curve(alpha):
            raise ValueError("Missing admitted PnL " + alpha)
        series = policy().tools.evidence.series
        references = {k: series(k) for k in labels if k != alpha and curve(k)}
        settings = job["detail"]["settings"]
        target = series(alpha).loc[settings["startDate"]:settings["endDate"]]
        daily, detail = attribution(target, references)
        detail["totals"] = compare_platform(detail, pnl)
        detail["testBreakdown"] = test_breakdown(daily, detail, job["detail"].get("test"))
        trade = job.get("trade") or job.get("title") or job["prediction"]
        if labels:
            trade = "按" + "、".join(labels.values()) + "各自的横截面标准分加总，做多高分股、做空低分股"
        summary = account_text(trade, labels, detail)
        raw = f"pnl-{alpha}.csv"
        daily.to_csv(folder / raw, index_label="date")
        file = f"returns-{alpha}.json"
        write(folder / file, dict(alpha=alpha, simulation=job["simulation"], units="BRAIN daily-pnl",
                                  rule=job["formula"], trade=trade, benchmarks=labels, daily=raw,
                                  method="共同日带截距回归。斜率乘各参照同期总盈亏，非共同日全部归入余差。",
                                  **detail))
        result[alpha] = dict(period=f"{detail['first']} 至 {detail['last']}",
                             summary=summary, evidence=file)
    if not path.exists() or previous != result:
        write(path, result)
    return result


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    from brain_v5_runtime import require_executor
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder.resolve()
    require_executor(folder, "settle")
    jobs = read(folder / "results-state.json")
    for key, note in reconcile_attribution(folder, jobs).items():
        print(key, note["summary"])
    from brain_idea_overlap import reconcile
    result = reconcile(folder, jobs)
    if result is not None:
        print("Overlap", result)
