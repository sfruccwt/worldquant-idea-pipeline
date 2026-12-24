"""Reconcile new US regular signals with the account, reserve and realized daily PnL."""
from datetime import datetime, timezone, timedelta
from copy import deepcopy
import json
import time
from urllib.parse import quote

from discovery_runtime import ROOT, authorize
from receipts import key, check_platform, check_pairs
import brain_parallel_reserve as bank
from brain_reserve_categories import CURRENT_IDEA_FILE, category, scope
from brain_consultant_daily import matches
from brain_consultant import decision
import brain_consultant_evidence as ev
import numpy as np
import pandas as pd


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def read(path, default=None):
    for attempt in range(15):
        try:
            return json.loads(path.read_text(encoding="utf-8-sig"))
        except FileNotFoundError:
            return default
        except PermissionError:
            if attempt == 14:
                raise
            time.sleep(.1)


def save(path, obj):
    bank.policy().write(path, obj)


def history(folder, get, owner):
    """Continue a complete consultant inventory, including unsubmitted simulations and cutoff ties."""
    files = [p for glob in ("alpha-idea-v5-*/consultant-history.json", "research-r2-B-*/consultant-history.json")
             for p in folder.parent.glob(glob)]
    if not files:
        raise RuntimeError("Complete consultant history required")
    old = read(max(files, key=lambda p: p.stat().st_mtime))
    if old["account"] != owner or not old["rows"] or any(r["author"] != owner for r in old["rows"]):
        raise RuntimeError("History account mismatch")
    rows = {r["id"]: r for r in old["rows"]}
    cutoff = datetime.fromisoformat(old["cutoff"])
    before = ""
    while True:
        reply = get("/users/self/alphas?limit=100&offset=0&order=-dateCreated" + before)
        page = reply.get("body")
        if reply["status"] != 200 or not isinstance(page, dict) or not page.get("results"):
            raise RuntimeError("Cannot refresh simulation history")
        for r in page["results"]:
            if r["author"] != owner:
                raise ValueError("Account changed")
            if r["type"] == "REGULAR" and r.get("regular") and scope(r["settings"]):
                rows[r["id"]] = r
        date = datetime.fromisoformat(page["results"][-1]["dateCreated"])
        if date < cutoff or not page.get("next"):
            break
        token = "&dateCreated%3C" + quote((date + timedelta(seconds=1)).isoformat(), safe="")
        if before == token:
            raise RuntimeError("Cannot advance account history")
        before = token
    record = dict(old, cutoff=max(r["dateCreated"] for r in rows.values()), rows=list(rows.values()))
    save(folder / "consultant-history.json", record)
    return record


def compatible(job, history, trial):
    d = job["detail"]
    if (not matches(job, d) or d["author"] != history["account"] or d["id"] != job["alpha"]
            or d.get("dateSubmitted") or datetime.fromisoformat(d["dateCreated"]) < datetime.fromisoformat(trial["start"])):
        return "identity"
    if decision(d["is"]["checks"], simulation=True) != "passed":
        return "simulation"
    return None


def account_pairs(job, submitted, active):
    out = []
    refs = [("submitted", dict(alpha=d["id"], detail=d)) for d in submitted]
    refs.extend(("reserve", r) for r in active)
    for group, other in refs:
        if not bank.curve(other["alpha"]):
            report = other.get("reserveAdmission", {}).get("report")
            local = (ROOT / report).parent / "daily-pnl" / (other["alpha"] + ".json") if report else None
            if not local or not local.exists():
                raise ValueError("Missing daily PnL " + other["alpha"])
            bank.policy().tools.evidence._curves[other["alpha"]] = local
        p, reverse = bank.coexistence_pair(job, other, group)
        out.append(dict(p, against=other["alpha"], group=group,
                        forward=p["allowed"], allowed=bool(p["allowed"] or (group == "reserve" and reverse))))
    return sorted(out, key=lambda p: p["r"] if p["r"] is not None else 2, reverse=True)


def overlaps(pairs):
    return not pairs or any(p["days"] < 500 or p["r"] is None or not p["allowed"] for p in pairs)


def decompose(frame):
    """Slope exposures with intercept. Attribute mean dollars, including the unexplained intercept."""
    y = frame.iloc[:, 0].to_numpy()
    x = frame.iloc[:, 1:].to_numpy()
    beta = np.linalg.lstsq(x - x.mean(axis=0), y - y.mean(), rcond=None)[0]
    contributions = x.sum(axis=0) * beta
    residual = y - x @ beta
    return dict(days=len(y), total=float(y.sum()), beta=beta.tolist(), amounts=contributions.tolist(),
                unexplained=float(residual.sum()), r2=float(1 - residual.var() / y.var()),
                yearly={str(year): float(val) for year, val in frame.iloc[:,0].groupby(frame.index.year).sum().items()})


def attribution(folder, job, parents):
    a, ids = job["alpha"], job["sources"]
    evidence = bank.policy().tools.evidence
    frame = pd.concat([evidence.series(i).rename(i) for i in [a, *ids]], axis=1, join="inner").dropna()
    frame = frame.loc["2014-01-01":"2022-12-30"]
    if len(frame) < 500 or not (frame.std() > 0).all():
        raise ValueError("Insufficient attribution data")
    calc = decompose(frame)
    period = f"{frame.index[0].date()} 至 {frame.index[-1].date()}，共同交易日 {len(frame)} 天"
    frame.to_csv(folder / (a + ".csv"), encoding="utf-8")
    sources = [dict(alpha=i, expression=parents[i]["regular"]["code"], settings=parents[i]["settings"])
               for i in ids]
    note = dict(alpha=a, period=period, daily=a + ".csv", method="带截距的同期日盈亏最小二乘，斜率乘参照全期日盈亏之和",
                expression=job["request"]["regular"], sources=sources, **calc)
    source = parents[ids[0]]
    changes = []
    for field,title in [("decay","衰减天数"),("neutralization","中性化范围"),("truncation","单股权重上限")]:
        before,after = source["settings"][field],job["detail"]["settings"][field]
        if before != after:
            changes.append(f"{title}从 {before} 调为 {after}")
    old = frame[ids[0]]
    value = frame[a]
    paired = dict(original=float(old.sum()), difference=float((value-old).sum()),
                  originalVol=float(old.std()), realizedVol=float(value.std()),
                  originalTurnover=source["train"]["turnover"], realizedTurnover=job["detail"]["train"]["turnover"],
                  sourceUp=float(value[old>0].sum()), sourceDown=float(value[old<=0].sum()),
                  yearsImproved=int(((value-old).groupby(value.index.year).sum() > 0).sum()))
    note.update(paired=paired, changes=changes)
    if job.get("ml"):
        from ml_attribution import learned_note
        if changes or len(ids) != 1 or job["controlCode"] != source["regular"]["code"]:
            raise ValueError("Unmatched learning ablation")
        summary = learned_note(note, frame, job["ml"])
        initial = job.get("omission")
        if initial:
            note["omission"] = initial
            reference = initial.get("description","去掉新列")
            summary += (f"另以{reference}为参照，{initial['alpha']} 在 {initial['days']} 个共同日中"
                        f"有 {initial['differenceDays']} 日盈亏与学习版不同，相关 {initial['correlation']:.3f}。"
                        f"学习版相对该参照的增量为 {initial['total']['total']/10000:+.2f} 万美元，"
                        f"其中 2019 至 2022 年为 {initial['validation']['total']/10000:+.2f} 万美元。")
        save(folder / (a + ".json"), note)
        return dict(period=period, summary=summary, evidence=a + ".json")
    save(folder / (a + ".json"), note)
    summary = (f"保留原交易 {ids[0]} 的选股规则，{'，'.join(changes)}。"
               f"按共同样本的平台日盈亏，原交易合计 {paired['original']/10000:.2f} 万，"
               f"新交易 {calc['total']/10000:.2f} 万，差额 {paired['difference']/10000:+.2f} 万。"
               f"按日盈亏的同期回归，持有原交易 {calc['beta'][0]:.3f} 份可复现约 "
               f"{calc['amounts'][0]/10000:.2f} 万，剩余 {calc['unexplained']/10000:.2f} 万未解释。")
    return dict(period=period, summary=summary, evidence=a + ".json")


def proof_state(job):
    a = job["alpha"]
    facts = {}
    for reply in job.get("checks", []):
        ev.merge(a, facts, reply)
    if "failed" in facts:
        return "failed"
    full = facts.get("check", {})
    checks = ev.rows_of(a, full)
    if (len({row["name"] for row in checks}) != len(checks) or decision(checks, simulation=True) != "passed" or
            not any(row["name"] == "DATA_DIVERSITY" and row["result"] == "PASS" for row in checks)):
        return "check"
    status = ev.correlation_state(a, facts, ev.PROD, None)
    if status == "passed":
        direct = {ev.PROD:facts[ev.PROD]} if ev.PROD in facts else {}
        job["advisorEvidence"] = dict(alpha=a, fullCheck=full, direct=direct)
        job["fullCheck"] = full
        return "ready"
    if status == "rejected":
        return "prod_overlap"
    return "prod" if status == ev.PROD else "check"


def admit(folder, job, trial, history_keys, parents):
    """No network while holding the shared reserve lock. Re-evaluate all current peers."""
    a = job["alpha"]
    if job["binding"] != authorize(folder, "admit"):
        raise ValueError("Wrong binding")
    check_platform(a, job, dict(trial, closed=now()))
    note = attribution(folder, job, parents)
    target = bank.BANK / "representatives.json"
    current = bank.BANK / "分类" / CURRENT_IDEA_FILE
    path = folder / ("admission-" + a + ".json")
    with bank.reserve_transaction():
        submitted = read(bank.BANK / "submitted-current.json")["body"]["results"]
        rows = read(target)
        active = [r for r in rows if category(r) == CURRENT_IDEA_FILE]
        if active != read(current) or {r["author"] for r in submitted} != {job["detail"]["author"]}:
            raise RuntimeError("Reserve snapshot mismatch")
        for r in active:
            if r["alpha"] == a and r.get("binding") == job["binding"]:
                return "admitted"
        token = key(job["detail"])
        all_known = [*submitted, *(r["detail"] for r in rows)]
        if token in history_keys or any(d["id"] == a or (d.get("regular") and key(d) == token) for d in all_known):
            return "duplicate"
        pairs = account_pairs(job, submitted, active)
        if overlaps(pairs):
            save(path, dict(alpha=a, status="conflict", pairs=pairs))
            return "conflict"
        row = {k:job[k] for k in ("alpha", "binding", "detail", "request", "id", "state", "advisorEvidence", "fullCheck")}
        row.update(reserveByAlpha=True, family="discovery-" + a, formula=job["request"]["regular"],
                   metrics=job["detail"]["is"], reservePredecessors=sorted(p["against"] for p in pairs if
                   p["group"]=="reserve" and p["r"] >= .70 and p["forward"]),
                   reserveOrder=1 + max((r.get("reserveOrder") or 0 for r in rows), default=0),
                   researchEvidence=dict(submissionVerified=True, attribution=note))
        bank.refresh_local_self(row, submitted)
        if row["researchEvidence"]["localSelfCheck"]["result"] != "PASS":
            raise ValueError("Failed local self test")
        if authorize(folder, "admit") != job["binding"]:
            raise ValueError("Binding changed")
        adm = dict(active=True, asOf=now(), submittedIds=sorted(r["id"] for r in submitted),
                   report=path.relative_to(ROOT).as_posix(), researchRoute="currentIdea",
                   referenceScope="submitted_and_current_idea", platformCheckRequired=True,
                   highCorrelationExceptions=[p for p in pairs if p["r"] >= .7])
        adm["sources"] = [adm["report"]]
        row["reserveAdmission"] = adm
        check_pairs(a, pairs, adm, {d["id"]:d for d in submitted}, {r["alpha"]:r for r in [*active,row]})
        if category(row) != CURRENT_IDEA_FILE:
            raise ValueError("Wrong category")
        if not bank.policy().tools.evidence.remember_curve(a, read(folder / "daily-pnl" / (a + ".json"))):
            raise RuntimeError("Unable to preserve daily PnL")
        old = deepcopy(rows)
        after = {p["against"] for p in pairs if p["group"] == "reserve" and not p["forward"]}
        for peer in active:
            if peer["alpha"] in after:
                peer["reservePredecessors"] = sorted(set(peer.get("reservePredecessors", [])) | {a})
        notes = read(folder / "attribution.json", {})
        notes[a] = note
        rows.append(row)
        try:
            save(target, rows)
            save(current, [*active, row])
            if read(target) != rows or read(current) != [*active,row]:
                raise RuntimeError("Reserve readback mismatch")
            save(path, dict(alpha=a, binding=job["binding"], status="admitted", action="new", pairs=pairs))
            save(folder / "attribution.json", notes)
        except Exception:
            save(target, old)
            save(current, [r for r in old if category(r) == CURRENT_IDEA_FILE])
            raise
    return "admitted"
