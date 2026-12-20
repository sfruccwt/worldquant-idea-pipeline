"""Local, single-writer research trials. No login, simulation or submission client."""
import argparse
from copy import deepcopy
from collections import Counter
from datetime import datetime, timezone
import importlib.util
import json
from functools import lru_cache
from pathlib import Path
import subprocess

from brain_theme import active, bind, evidence, instant, plan, refresh, validate_fields
from brain_theme_research import evaluate, formula_key, simulation, pnl


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


spec = importlib.util.spec_from_file_location("polling", Path(__file__).with_name("brain-factor-library.py"))
lib = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lib)
write = lib.write


def now():
    return datetime.now(timezone.utc).isoformat()


def version():
    root = Path(__file__).resolve().parents[1]
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root, text=True).strip()
    if git("status", "--porcelain"):
        raise ValueError("Commit changes before starting a timed trial")
    return git("rev-parse", "HEAD")


def references(bank, submitted, account):
    """Use a reconciled current account snapshot and both local reserve views."""
    rows = submitted["body"]["results"]
    if (submitted["status"] != 200 or submitted["body"].get("next")
            or len({d["id"] for d in rows}) != len(rows) or len(rows) != submitted["body"]["count"]):
        raise ValueError("Incomplete submitted snapshot")
    submitted_ids = {d["id"] for d in rows}
    all_rows = [j["detail"] for j in read(bank / "representatives.json")]
    latest = [j["detail"] for j in read(bank / "分类" / "最新Idea管线.json")
              if j["alpha"] not in submitted_ids]
    if not {d["id"] for d in latest} <= {d["id"] for d in all_rows}:
        raise ValueError("Reserve views not synchronized")
    return dict(account=account, submitted=rows, latest=latest, all_reserve=all_rows)


def curves(bank):
    """Use ID-named local series. Missing series must be requested by the worker."""
    paths = {p.stem: p for p in bank.parent.glob("*/daily-pnl/*.json")}
    paths.update({p.name.removesuffix("-daily-pnl.json"): p
                  for p in bank.parent.glob("*/*-daily-pnl.json")})
    paths.update({p.stem: p for p in bank.glob("daily-pnl/*.json")})

    @lru_cache(maxsize=512)
    def load(alpha, path):
        receipt = read(path)
        archived = (path.parent.name == "daily-pnl" and path.stem == alpha
                and path.parent.parent.name == "idea-consultant-audit-20261218"
                and set(receipt["body"]) == {"records"} and "path" not in receipt)
        return pnl(receipt, alpha, archived_daily=archived)

    def curve(alpha):
        local = bank / "daily-pnl" / f"{alpha}.json"
        path = local if local.exists() else paths.get(alpha)
        return load(alpha, path) if path else {}
    return curve


class Trials:
    """One independent producer controls this file across starts."""
    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.path = self.folder / "theme-trials.json"
        self.runs = read(self.path) if self.path.exists() else []

    def guard(self, action):
        from brain_theme_runtime import HOME, OUTPUT, state, require_executor
        if self.folder.resolve()==HOME:
            s=state()
            if not s or s['phase']!='observe':
                raise PermissionError("No released trial")
            return require_executor(OUTPUT/s['release']['folder'],action)
        return None

    def save(self):
        write(self.path, self.runs)

    def start(self, slots, other_slots, producer):
        origin = self.guard("run")
        if not (1 <= slots <= 8 and 0 <= other_slots <= 8 - slots):
            raise ValueError("Outside the agreed research allocation")
        if self.runs and not self.runs[-1].get("end"):
            raise ValueError("Resume or close the current run")
        if origin:
            from brain_theme_runtime import state
            g = state()["release"]
            if producer != g["executor"] or slots != g["slots"]:
                raise PermissionError("Release does not match")
        self.runs.append(dict(version=version(), producer=producer, slots=slots, origin=origin,
                              start=g["start"] if origin else now(), proposals={}, results={}, events=[], admitted=[]))
        self.save()

    def current(self):
        r = self.runs[-1]
        if r.get("end") or version() != r["version"]:
            raise ValueError("No open trial on this commit")
        return r

    def register(self, proposal, target, choices, get):
        return self.batch([proposal], target, choices, get)[0]

    def batch(self, proposals, target, choices, get):
        """Use one catalog snapshot for the whole economic comparison."""
        self.guard("register")
        r = self.current()
        if len({p["id"] for p in proposals}) != len(proposals):
            raise ValueError("Repeated proposal")
        markets = plan(refresh(get), choices, now())["markets"]
        batch = [self._bind(r, p, target, markets) for p in proposals]
        r["proposals"].update({p["id"]: deepcopy(p) for p in batch})
        self.save()
        return batch

    @staticmethod
    def _bind(r, proposal, target, markets):
        if proposal["id"] in r["proposals"]:
            raise ValueError("Proposal already registered")
        if (proposal["role"] not in {"control", "candidate"} or not proposal.get("prediction")
                or not all(proposal["thesis"].get(k) for k in
                           ("actor", "mechanism", "horizon", "observations", "comparison", "rejectIf"))):
            raise ValueError("Missing economic prediction or comparison")
        validate_fields(proposal)
        binding = bind(markets, proposal["request"], target)
        return dict(proposal, binding=binding, registeredAt=now())

    def record(self, job, *, get, references, curve, pc=None, review=None):
        """Read fresh evidence under the producer's shared reference lock."""
        self.guard("admit")
        r = self.current()
        pid = job["id"]
        original = r["proposals"][pid]
        if any(job[k] != original[k] for k in ("request", "role", "registeredAt", "binding",
                                                "thesis", "prediction")):
            raise ValueError("Registered proposal changed")
        previous = r["results"].get(pid, {})
        if previous.get("alpha") not in (None, job["alpha"]):
            raise ValueError("Different Alpha for the same proposal")
        if previous.get("status") == "admitted":
            return previous
        prior = [a["detail"] for trial in self.runs for a in trial["admitted"]]
        themes = refresh(get)
        refs = references()
        # Previously admitted signals may since have joined the submitted pool.
        known = {d["id"] for d in refs["submitted"] + refs["latest"]}
        prior = [d for d in prior if d["id"] not in known]
        at = now()
        status, data = evaluate(job, themes=themes, start=r["start"], now=at,
                                get=get, prior=prior, curve=curve, pc=pc, review=review, **refs)
        if status == "eligible":
            at = now()
            valid = active(themes, at)
            if data["target"] not in valid:
                status, data = "inactive", {}
            else:
                alpha = job["alpha"]
                data["themes"] = {k: v for k, v in data["themes"].items() if k in valid}
                r["admitted"].append(dict(data, alpha=alpha, at=at, proposal=pid, pc=pc,
                                           review=review, dispatch=job["dispatch"],
                                           progress=job["progress"]))
                status, data = "admitted", {}
        result = dict(status=status, alpha=job["alpha"], at=at, **data)
        r["results"][pid] = result
        event = dict(proposal=pid, status=status, at=at)
        if pc is not None:
            event.update(response=pc["status"], retryAfter=(pc.get("headers") or {}).get("retry-after"))
        r["events"].append(event)
        self.save()
        saved = read(self.path)[-1]
        if status == "admitted" and saved["admitted"][-1]["alpha"] != job["alpha"]:
            raise RuntimeError("Theme reserve readback failed")
        return saved["results"][pid]

    def close(self):
        from brain_theme_runtime import HOME, state, actor
        if self.folder.resolve() == HOME and self.runs[-1]["producer"] != actor():
            raise PermissionError("Only the original executor can close")
        r = self.runs[-1]
        if r.get("end"):
            return
        try:
            r["sameVersion"] = version() == r["version"]
        except ValueError:
            r["sameVersion"] = False
        r["end"] = now()
        self.save()


def report(trials, themes, when):
    """Aggregate by build and allocation, never by the best subinterval."""
    current = active(themes, when)
    by_version, seen, formulas = {}, set(), set()
    inventory = []
    previous = None
    for t in trials:
        start = instant(t["start"])
        end = instant(t.get("end", when))
        if end <= start or (previous and start < previous):
            raise ValueError("Invalid or overlapping trial periods")
        previous = end
        new = 0
        for a in t["admitted"]:
            if not start <= instant(a["at"]) <= end:
                raise ValueError("Admission outside trial")
            if a["alpha"] != a["detail"]["id"]:
                raise ValueError("Mismatched admission")
            if a["target"] not in active(a["themes"].values(), a["at"]):
                raise ValueError("Ineligible theme at admission")
            key = formula_key(a["detail"])
            if a["alpha"] in seen or key in formulas:
                continue
            seen.add(a["alpha"])
            formulas.add(key)
            new += 1
            if any(k in current and current[k]["requirements"] == v["requirements"]
                   and current[k]["powerPool"] == v["powerPool"] for k, v in a["themes"].items()):
                inventory.append(a["alpha"])
        group = by_version.setdefault((t["version"], t["slots"]), [])
        seconds = (end - start).total_seconds()
        counts = Counter(e["status"] for e in t["results"].values())
        counts["unresolved"] = len(t["proposals"].keys() - t["results"].keys())
        group.append(dict(start=t["start"], producer=t.get("producer"), seconds=seconds,
                          new=new, rate=3600*new/seconds,
                          complete=bool(t.get("end") and t.get("sameVersion")),
                          outcomes=counts, events=Counter(e["status"] for e in t["events"])))
    summaries = []
    for (commit, slots), group in by_version.items():
        elapsed = sum(g["seconds"] for g in group)
        count = sum(g["new"] for g in group)
        rate = 3600*count/elapsed
        rates = [g["rate"] for g in group]
        best = max(group, key=lambda g: g["rate"])
        rest = elapsed - best["seconds"]
        without_best = 3600*(count-best["new"])/rest if rest > 0 else None
        ready = len(group) > 1 and all(g["complete"] for g in group)
        zeros = sum(g["seconds"] for g in group if not g["new"])
        summaries.append(dict(version=commit, slots=slots, trials=group, total=count,
                              hours=elapsed/3600, hourly=rate, range=[min(rates), max(rates)],
                              withoutBest=without_best, zeroYieldHours=zeros/3600, repeated=ready,
                              averageReached=rate >= 8,
                              distributionReview=ready and rate >= 8))
    return dict(series=summaries, historical=len(seen), current=inventory)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("catalog", type=Path)
    cli.add_argument("--options", type=Path)
    cli.add_argument("--detail", type=Path)
    cli.add_argument("--ledger", type=Path)
    cli.add_argument("--at", help="ISO timestamp with UTC offset for replay")
    args = cli.parse_args()
    catalog = read(args.catalog)
    if catalog["status"] != 200:
        cli.error("No valid catalog")
    themes, when = catalog["body"], args.at or now()
    out = {"asOf": when, "catalogAt": catalog["at"], "active": list(active(themes, when))}
    if args.options:
        out.update(plan(themes, read(args.options)["body"], when))
    if args.detail:
        d = read(args.detail)["body"]
        out["match"] = evidence(d, themes, when)
        out["simulation"] = simulation(d)
    if args.ledger:
        out.update(report(read(args.ledger), themes, when))
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
