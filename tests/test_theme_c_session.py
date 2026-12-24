"""Isolated C execution against fabricated BRAIN responses and the real ledger checks."""

from copy import deepcopy
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs, unquote, urlsplit


HERE = Path(__file__).resolve()
ROOT = next(p for p in HERE.parents if (p / "research-runtime/run").is_dir())
sys.path[:0] = [str(HERE.parents[1] / "run"), str(ROOT / "run"), str(ROOT / "pipelines/theme/run")]

import theme_c_session as session
import brain_formula_preflight as preflight
from brain_consultant import BASIC
from brain_reserve_categories import WINDOW
from receipts import CURRENT_IDEA_FILE, products
from theme_c_book import Reserve
from theme_c_inventory import scan
from theme_c_transport import FileRunner, instant, read, stamp, write


BASE = datetime(2025, 1, 10, 14, tzinfo=timezone.utc).timestamp()
CHECKS = [dict(name=n, result="PASS") for n in sorted(BASIC | {"LOW_2Y_SHARPE", "DATA_DIVERSITY"})]
BINDING = dict(cycle=1, version="synthetic-fixed", executor="synthetic-executor")
TRIAL = dict(BINDING, lane="C", folder="round", kind="trial", slots=2, start=stamp(BASE-5),
             claimed=stamp(BASE-4), drain=stamp(BASE+720), end=stamp(BASE+900))


def settings(region="KOR"):
    return dict(WINDOW, instrumentType="EQUITY", region=region, universe="TOP600", delay=1,
                simulationMode="FULL", testPeriod="P1Y")


def options():
    def choices(value):
        return dict(choices=dict(instrumentType=dict(EQUITY=dict(region={
            k: [dict(value=value)] for k in ("KOR", "USA")
        }))))
    return dict(actions=dict(POST=dict(settings=dict(children=dict(universe=choices("TOP600"), delay=choices(1))))))


def item(theme_id, region):
    return dict(id=theme_id, startDate="2025-01-10", endDate="2025-01-10",
                requirements=f"Delay-1 Alphas in the {region} region.", powerPool=False)


def proposal(ident, region="KOR", role="candidate", baseline=None):
    result = dict(id=ident, themeId="theme-" + region, role=role,
                  request=dict(type="REGULAR", regular="field_" + ident, settings=settings(region)),
                  thesis=dict(observations=[dict(fields=["field_" + ident], meaning="Synthetic field")]))
    if role == "candidate":
        result.update(baselineAlpha=baseline or "old-" + region)
    return result


def detail(alpha, code, s, created=BASE-7200, sharpe=1.2, theme_result="PASS"):
    checks = deepcopy(CHECKS)
    checks.append(dict(name="MATCHES_THEMES", result=theme_result, themes=[dict(id="theme-" + s["region"])]))
    return dict(id=alpha, author="fixture", type="REGULAR", settings=s, regular=dict(code=code),
                dateCreated=stamp(created), **{"is": dict(startDate="2020-01-01", sharpe=sharpe, checks=checks)})


class FakeBrain:
    def __init__(self, clock):
        self.clock = clock
        self.calls = []
        self.commands = {}
        self.simulations = {}
        self.timeout = set()
        self.throttled = set()
        self.theme_warning = set()
        self.fail_prod = set()
        self.short = set()
        self.same_curve = {}
        self.details = {
            "old-KOR": detail("old-KOR", "history_kor", settings()),
            "old-USA": detail("old-USA", "history_usa", settings("USA")),
            "other-regional": detail("other-regional", "other_regional", settings()),
            "foreign-regional": detail("foreign-regional", "foreign_regional", settings("EUR")),
            "submitted": dict(detail("submitted", "submitted_formula", settings("USA")),
                              dateSubmitted=stamp(BASE-3600)),
        }

    def available(self):
        return True

    def receipt(self, ident):
        return self.commands.get(ident)

    def response(self, path, body=None, status=200, **headers):
        return dict(path=path, body=body, status=status, headers=headers, at=stamp(self.clock()))

    def request(self, ident, method, path, body=None):
        self.calls.append((self.clock(), ident, method, path, body))
        if method == "POST":
            code = body["regular"]
            if code in self.throttled:
                result = self.response(path, status=429, **{"retry-after": "90"})
            else:
                sim = f"simulation-{len(self.simulations)+1}"
                alpha = f"alpha-{len(self.simulations)+1}"
                self.simulations[sim] = (alpha, body)
                warning = "WARNING" if code in self.theme_warning else "PASS"
                self.details[alpha] = detail(alpha, code, body["settings"], self.clock(), theme_result=warning)
                result = self.response(path, status=201, location="https://api.worldquantbrain.com/simulations/" + sim)
            if code in self.timeout:
                return None
        elif method == "OPTIONS":
            result = self.response(path, options())
        elif path == "/users/self":
            result = self.response(path, dict(id="fixture"))
        elif path == "/users/self/themes":
            result = self.response(path, [item("theme-KOR", "KOR"), item("theme-USA", "USA")])
        elif path.startswith("/users/self/alphas"):
            terms = parse_qs(urlsplit(path).query)
            if terms.get("status") == ["ACTIVE"]:
                rows = [self.details["submitted"]]
            else:
                before_text = unquote(path.split("dateCreated%3C", 1)[1])
                before = instant(before_text)
                markets = (terms["settings.region"][0], int(terms["settings.delay"][0]))
                rows = [d for d in self.details.values() if instant(d["dateCreated"]) < before
                        and (d["settings"]["region"], d["settings"]["delay"]) == markets]
                rows.sort(key=lambda d: d["dateCreated"], reverse=True)
            result = self.response(path, dict(results=rows, count=len(rows), next=None))
        elif path.startswith("/data-fields/"):
            name = urlsplit(path).path.rsplit("/", 1)[1]
            result = self.response(path, dict(id=name, data=[settings(), settings("USA")]))
        elif path.startswith("/simulations/"):
            simulation = path.rsplit("/", 1)[1]
            alpha, request = self.simulations[simulation]
            progress_settings = {k: v for k, v in request["settings"].items() if k not in WINDOW
                                 and k not in ("simulationMode", "testPeriod")}
            result = self.response(path, dict(status="COMPLETE", alpha=alpha, id=simulation, type="REGULAR",
                                             regular=request["regular"], settings=progress_settings))
        elif path.endswith("/recordsets/daily-pnl"):
            alpha = path.split("/")[2]
            phase = sum(map(ord, self.same_curve.get(alpha, alpha)))
            days = [datetime(2021, 1, 4) + timedelta(days=i) for i in range(1000)]
            values = [[d.date().isoformat(), float((i*(phase % 29 + 1) + phase) % 113) - 45]
                      for i, d in enumerate(days) if d.weekday() < 5]
            if alpha in self.short:
                values = values[:100]
            result = self.response(path, dict(schema=dict(name="daily-pnl"), records=values))
        elif path.endswith("/check"):
            result = self.response(path, {"is": dict(checks=CHECKS + [dict(name="PROD_CORRELATION",
                                                                         result="PENDING")])})
        elif path.endswith("/correlations/prod"):
            alpha = path.split("/")[2]
            result = self.response(path, dict(schema=dict(name="prodCorrelation"),
                                              max=.78 if alpha in self.fail_prod else .19))
        else:
            result = self.response(path, self.details[path.split("/")[2]])
        self.commands[ident] = result
        return result


class PipelineTests(unittest.TestCase):
    def setUp(self):
        temporary = self.enterContext(TemporaryDirectory())
        self.root = Path(temporary)
        self.folder = self.root / "output" / TRIAL["folder"]
        self.folder.mkdir(parents=True)
        self.bank = self.root / "output/alpha-submit-ready-40-20261121"
        (self.bank / "分类").mkdir(parents=True)
        (self.root / "output/research-runtime-v2").mkdir()
        self.enterContext(patch.object(session.bank, "BANK", self.bank))
        self.actions = []
        self.block = False
        self.enterContext(patch.object(session, "authorize", self.gate))
        self.enterContext(patch.object(session.c, "authorize", self.gate))
        self.enterContext(patch.object(session.wq_runtime, "load", return_value={"C": {"history": []}}))
        self.time = BASE
        self.api = FakeBrain(lambda: self.time)
        self.reserve = Reserve(self.root, self.folder)
        write(self.reserve.master, [])
        write(self.reserve.current, [])
        self.foreign = [
            dict(alpha=a, detail=self.api.details[a], reserveAdmission=dict(active=True, asOf=stamp(BASE-900)),
                 binding=dict(cycle=7, executor="untouched-foreign-result"))
            for a in ("other-regional", "foreign-regional")
        ]
        write(self.reserve.regional, self.foreign)
        write(self.bank / "submitted-current.json", dict(body=dict(results=[self.api.details["submitted"]])))
        write(self.folder / "slot-allocation.json", dict(slots=2))
        write(self.folder / "attribution.json", {})
        self.session = self.new_session()

    def new_session(self):
        return session.Session(self.folder, TRIAL, BINDING, self.api, self.reserve,
                               clock=lambda: self.time, sleep=self.advance)

    def advance(self, seconds):
        self.time += seconds

    def gate(self, folder, action):
        self.assertEqual(folder, self.folder)
        self.actions.append(action)
        if action != "settle" and self.block:
            raise ValueError("Injected runtime stop")
        return BINDING

    def step(self):
        try:
            run = self.session.work()
        except session.Defer:
            run = True
        self.session.checkpoint()
        self.advance(1)
        return run

    def until(self, condition, steps=999):
        for _ in range(steps):
            self.step()
            if condition():
                return
        self.fail("Timed out: " + str(read(self.folder / "checkpoint.json")))

    def posts(self):
        return [row for row in self.api.calls if row[2] == "POST"]

    def counted(self):
        return products(self.root, dict(TRIAL, closed=self.session.now()), self.session.jobs, [])

    def test_reserved_assignments_reject_only_bad_jobs_and_fill_both_slots(self):
        def with_formula(ident, code, fields):
            item = proposal(ident, role="control")
            item["request"]["settings"]["language"] = "FASTEXPR"
            item["request"]["regular"] = code
            item["thesis"]["observations"][0]["fields"] = fields
            return item

        self.enterContext(patch.object(preflight, "operator_names", return_value={"rank"}))
        bad_cap = with_formula("bad-cap", "cap=rank(field_bad);cap", ["field_bad"])
        bad_eps = with_formula("bad-eps", "v=rank(field_bad);\n  eps = v;eps", ["field_bad"])
        good_read = with_formula("field-cap", "rank(cap)", ["cap"])
        good_local = with_formula("local-eps", "eps_input=rank(eps);eps_input", ["eps"])
        write(self.folder / "proposals.json", [bad_cap, bad_eps, good_read, good_local])

        self.until(lambda: len(self.posts()) == 2)
        recorded = read(self.folder / "results-state.json")
        for job, reason in zip(recorded[:2], ["reserved_assignment:cap:1:1",
                                             "reserved_assignment:eps:2:3"]):
            self.assertEqual((job["state"], job["reason"], job["binding"]), ("rejected", reason, BINDING))
            self.assertNotIn("dispatchCommand", job)
            self.assertNotIn("requestStartedAt", job)
        self.assertEqual([post[4] for post in self.posts()], [good_read["request"], good_local["request"]])
        self.assertEqual(len(self.session.live()), 2)
        self.until(lambda: all(job.get("stage") == "control" for job in self.session.jobs[2:]))

    def test_baseline_history_window_mismatch_stops_before_post(self):
        self.api.details["old-KOR"]["settings"]["startDate"] = "2015-01-01"
        write(self.folder / "proposals.json", [proposal("one")])
        self.until(lambda: self.session.jobs and self.session.jobs[0]["state"] == "rejected")
        self.assertEqual(self.session.jobs[0]["reason"], "Baseline backtest window differs: startDate")
        self.assertEqual(self.posts(), [])

    def test_same_round_control_window_mismatch_stops_candidate_post(self):
        control = proposal("control", role="control")
        candidate = proposal("one")
        del candidate["baselineAlpha"]
        candidate["baselineJob"] = control["id"]
        candidate["request"]["settings"]["endDate"] = "2022-12-31"
        write(self.folder / "proposals.json", [control, candidate])
        self.until(lambda: len(self.session.jobs) == 2 and self.session.jobs[1]["state"] == "rejected")
        self.assertEqual(self.session.jobs[1]["reason"], "Baseline backtest window differs: endDate")
        self.assertEqual([row[4]["regular"] for row in self.posts()], ["field_control"])

    def test_unstated_window_can_be_checked_after_readback(self):
        candidate = proposal("one")
        del candidate["request"]["settings"]["startDate"]
        candidate["request"]["settings"]["testPeriod"] = "P1Y0M0D"
        write(self.folder / "proposals.json", [candidate])
        self.until(lambda: bool(self.posts()))
        self.assertEqual(len(self.posts()), 1)

    def test_two_slots_regional_admission_and_real_receipts(self):
        write(self.folder / "proposals.json", [proposal("one"), proposal("two", role="control"),
                                               proposal("three", role="control")])
        self.until(lambda: len(self.posts()) == 2)
        self.assertEqual(self.session.peak, 2)
        self.assertEqual(len(self.session.live()), 2)
        self.assertEqual(len(self.posts()), 2)
        self.until(lambda: self.session.jobs[0].get("stage") == "admitted")
        [product] = self.counted()
        self.assertEqual(product["themeId"], "theme-KOR")
        rows = read(self.reserve.regional)
        self.assertEqual(rows[:2], self.foreign)
        self.assertEqual(rows[-1]["alpha"], product["alpha"])
        self.assertEqual(read(self.reserve.master), [])
        report = read(self.folder / "admission-alpha-1.json")
        self.assertEqual({p["against"] for p in report["pairs"]}, {"submitted", "other-regional"})
        evidence = read(self.folder / "paired-alpha-1.json")
        self.assertGreaterEqual(evidence["days"], 500)
        self.assertAlmostEqual(evidence["difference"], evidence["candidatePnL"] - evidence["baselinePnL"])
        self.assertTrue({"study", "dispatch", "admit", "settle"} <= set(self.actions))

    def test_usa_category_and_early_drain(self):
        write(self.folder / "proposals.json", [proposal("usa", "USA")])
        self.until(lambda: self.session.jobs[0].get("stage") == "admitted")
        self.assertEqual(read(self.reserve.current), read(self.reserve.master))
        self.assertEqual(read(self.reserve.regional), self.foreign)
        self.assertEqual(len(self.counted()), 1)
        self.time = instant(TRIAL["drain"])
        self.assertFalse(self.step())

    def test_two_targets_switch_scope_and_protect_regional_order(self):
        self.foreign[0]["detail"]["is"]["sharpe"] = 2.4
        write(self.reserve.regional, self.foreign)
        self.api.same_curve["alpha-1"] = "other-regional"
        write(self.folder / "proposals.json", [proposal("kor"), proposal("usa", "USA")])
        self.until(lambda: sum(j.get("stage") == "admitted" for j in self.session.jobs) == 2)
        self.assertEqual({p["themeId"] for p in self.counted()}, {"theme-KOR", "theme-USA"})
        rows = read(self.reserve.regional)
        self.assertEqual(rows[:2], self.foreign)
        self.assertIn("other-regional", rows[-1]["reserveAdmission"]["precedes"])
        self.assertEqual(set(read(self.folder / "consultant-history.json")["scopes"]), {"KOR/1", "USA/1"})

    def test_stop_settles_accepted_and_withdraws_queue(self):
        write(self.folder / "proposals.json", [proposal("first"), proposal("second"), proposal("third")])
        self.until(lambda: len(self.posts()) == 1)
        self.block = True
        (self.folder / "STOP").touch()
        self.until(lambda: not self.session.live(), steps=200)
        self.assertEqual(len(self.posts()), 1)
        self.assertEqual(self.session.jobs[0]["state"], "complete")
        self.assertEqual(self.session.jobs[1]["state"], "withdrawn")
        self.assertEqual(self.counted(), [])

    def test_throttle_cools_other_requests_and_does_not_resend(self):
        self.api.throttled.add("field_one")
        write(self.folder / "proposals.json", [proposal("one"), proposal("two", role="control")])
        self.until(lambda: len(self.posts()) == 2)
        self.assertGreaterEqual(self.posts()[1][0] - self.posts()[0][0], 90)
        self.assertEqual([p[-1]["regular"] for p in self.posts()], ["field_one", "field_two"])

    def test_uncertain_command_recovers_late_receipt_across_drain(self):
        self.api.timeout.add("field_one")
        write(self.folder / "proposals.json", [proposal("one"), proposal("two", role="control")])
        self.until(lambda: self.session.jobs and self.session.jobs[0]["state"] == "uncertain")
        started, command, *_ = self.posts()[0]
        for _ in range(3):
            self.step()
        self.assertEqual(len(self.posts()), 1)
        self.api.commands[command] = dict(self.api.response("/simulations", status=201, location="/simulations/simulation-1"),
                                          at=stamp(started))
        self.time = instant(TRIAL["drain"]) + 1
        self.session = self.new_session()
        self.assertIsNotNone(self.session.choices)
        self.until(lambda: self.session.jobs[0].get("stage") == "admitted")
        self.assertEqual(len(self.posts()), 1)
        self.assertEqual(len(self.counted()), 1)

    def test_known_accepted_is_settled_after_end(self):
        write(self.folder / "proposals.json", [proposal("one")])
        self.until(lambda: len(self.posts()) == 1)
        self.time = instant(TRIAL["end"]) + 150
        self.assertTrue(self.step())
        self.assertTrue(self.step())
        self.assertEqual(self.session.jobs[0]["state"], "complete")
        self.assertEqual(self.session.jobs[0]["stage"], "settled_after_stop")
        self.assertFalse(self.step())

    def test_wrong_target_and_production_fail_are_not_admitted(self):
        self.api.theme_warning.add("field_warning")
        self.api.fail_prod.add("alpha-2")
        write(self.folder / "proposals.json", [proposal("warning"), proposal("prod")])
        self.until(lambda: len(self.session.jobs) == 2 and all(j.get("stage") == "rejected" for j in self.session.jobs))
        self.assertIn("缺少目标主题通过回执", self.session.jobs[0]["reason"])
        self.assertEqual(self.session.jobs[1]["reason"], "Production correlation failed")
        self.assertEqual(self.counted(), [])

    def test_inadequate_common_days_blocks_admission(self):
        self.api.short.add("other-regional")
        write(self.folder / "proposals.json", [proposal("one")])
        self.until(lambda: self.session.jobs and self.session.jobs[0].get("stage") == "rejected")
        report = read(self.folder / "admission-alpha-1.json")
        self.assertEqual(report["status"], "conflict")
        self.assertEqual(read(self.reserve.regional), self.foreign)

    def test_duplicate_history_stops_new_send(self):
        self.api.details["past"] = detail("past", " field_one ", settings())
        write(self.folder / "proposals.json", [proposal("one")])
        self.until(lambda: self.session.jobs and self.session.jobs[0]["state"] == "rejected")
        self.assertEqual(self.posts(), [])
        self.assertIn("duplicate", self.session.jobs[0]["reason"])

    def test_partial_usa_transaction_recovers_without_counting(self):
        write(self.folder / "proposals.json", [proposal("usa", "USA")])
        self.until(lambda: self.session.jobs[0].get("stage") == "admitted")
        job = self.session.jobs[0]
        intent = self.folder / ("admission-intent-" + job["alpha"] + ".json")
        write(intent, dict(read(intent), closed=False))
        job.pop("admission")
        job["stage"] = "admit"
        write(self.reserve.current, [])
        write(self.folder / "attribution.json", {})
        self.reserve.recover(self.session.jobs)
        self.assertEqual(read(self.reserve.master), [])
        self.assertEqual(read(self.reserve.current), [])
        self.assertEqual(read(self.reserve.regional), self.foreign)
        self.assertTrue(read(intent)["rolledBack"])
        self.assertEqual(self.counted(), [])

    def test_browser_transport_denies_submission(self):
        t = FileRunner(self.folder)
        with self.assertRaisesRegex(ValueError, "Unsupported research"):
            t.request("a", "POST", "/alphas/something/submit", {})


class HistoryTests(unittest.TestCase):
    def test_rollover_and_increment_preserve_full_unsubmitted_history(self):
        rows = [detail(f"history-{i}", f"code_{i}", settings(), BASE-2*(i+1)) for i in range(2401)]
        paths = []

        def get(path):
            paths.append(path)
            before = instant(unquote(path.split("dateCreated%3C", 1)[1]))
            offset = int(parse_qs(urlsplit(path).query)["offset"][0])
            subset = [r for r in rows if instant(r["dateCreated"]) < before]
            return dict(status=200, body=dict(count=len(subset), results=subset[offset:offset+100],
                                              next="next" if len(subset) > offset+100 else None))

        first = scan(get, "fixture", stamp(BASE), ("KOR", 1))
        self.assertEqual(len(first["rows"]), 2401)
        self.assertGreaterEqual(sum("offset=0&" in p for p in paths), 3)
        rows.insert(0, detail("new", "new", settings(), BASE+1))
        paths.clear()
        updated = scan(get, "fixture", stamp(BASE+2), ("KOR", 1), first)
        self.assertEqual(len(updated["rows"]), 2402)
        self.assertEqual(len(paths), 1)

    def test_missing_full_history_page_rejected(self):
        with self.assertRaisesRegex(ValueError, "reported count"):
            scan(lambda _: dict(status=200, body=dict(count=7, results=[], next=None)),
                 "fixture", stamp(BASE), ("KOR", 1))

    def test_ignored_scope_filter_rejected(self):
        with self.assertRaisesRegex(ValueError, "changed while paging"):
            row = detail("other-market", "other_code", settings("USA"))
            scan(lambda _: dict(status=200, body=dict(count=1, results=[row], next=None)),
                 "fixture", stamp(BASE), ("KOR", 1))


if __name__ == "__main__":
    unittest.main()
