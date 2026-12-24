"""Offline regression tests for the USA D1 Idea trial."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import brain_idea_checks as checks
import brain_idea_trial as trial
from brain_v5_selection import apply_reviews

PC = checks.PC
SC = checks.evidence.SELF


def at(seconds):
    return datetime.fromtimestamp(1700000000 + seconds, timezone.utc).isoformat()


def report(t=310, pc="PENDING", sc="ERROR", dd="PASS"):
    rows = [dict(name=name, result="PASS") for name in sorted(checks.rules.BASIC | {"LOW_2Y_SHARPE"})]
    rows += [dict(name=PC, result=pc, limit=.70), dict(name=SC, result=sc),
             dict(name="DATA_DIVERSITY", result=dd)]
    return dict(at=at(t), status=200, path=checks.evidence.path("example", "check"),
                body={"id": "example", "is": dict(checks=rows)})


def direct(t=90, value=.59):
    return dict(at=at(t), status=200, path=checks.evidence.path("example", PC),
                body={"id": "example", "schema": {"name": "prodCorrelation"}, "max": value})


def blank(t=0, prod=False):
    r = direct(t) if prod else report(t)
    r["body"] = ""
    return dict(response=r, status=200, at=r["at"], retryAfter=0)


class Checks(unittest.TestCase):
    def test_first_request_is_always_a_report_with_one_arm_per_pair(self):
        start = checks.queue.seconds(at(0))
        for cycle, expected in [(8, ["during", "after", "after", "during"]),
                                (9, ["after", "during", "during", "after"])]:
            jobs = []
            for i, arm in enumerate(expected):
                alpha = str(i)
                row = dict(id=alpha, alpha=alpha, binding={"cycle": cycle}, checkHistory=[],
                           admission=dict(status="pending", coexistenceChecked=True),
                           economicReview={"reviewedAt": at(0)}, detail={"is": dict(sharpe=2.1)})
                jobs.append(row)
                t = 312 + i * 302
                self.assertIs(checks.choose(jobs, start + t), row)
                schedule = row.pop("advisorSchedule")
                self.assertEqual(schedule["route"], checks.evidence.path(alpha, "check"))
                self.assertEqual((schedule["pair"], schedule["productionStart"]), (1 + i//2, arm))
                event = dict(blank(t), schedule=schedule)
                event["response"]["path"] = schedule["route"]
                row["checkHistory"].append(event)
                row["admission"]["status"] = "advisor_deferred"

    def paths(self, history, t, allow=True):
        row = dict(alpha="example", checkHistory=history)
        now = checks.queue.seconds(at(t))
        return [url for _, due, url in checks.routes(row, now, allow_refresh=allow) if due <= now]

    def test_early_direct_after_the_first_accepted_report_request(self):
        prod = checks.evidence.path("example", PC)
        full = checks.evidence.path("example", "check")
        first = dict(blank(), schedule={"productionStart": "during", "pair": 1})
        history = [first]
        self.assertEqual(self.paths(history, 164), [])
        self.assertEqual(self.paths(history, 165), [prod])
        first["retryAfter"] = 180
        self.assertEqual(self.paths(history, 179), [])
        self.assertEqual(self.paths(history, 180), [prod])
        history.append(blank(180, prod=True))
        self.assertEqual(self.paths(history, 209), [])
        self.assertEqual(self.paths(history, 210), [prod])
        history.append(blank(211, prod=True))
        self.assertEqual(self.paths(history, 309), [])
        self.assertEqual(self.paths(history, 310), [full])
        history.append(blank(311))
        self.assertEqual(self.paths(history, 460), [])
        self.assertEqual(self.paths(history, 461), [full])
        history.append(blank(462))
        self.assertEqual(self.paths(history, 761), [])
        self.assertEqual(self.paths(history, 762), [full])

    def test_at_most_three_blank_direct_observations_without_an_extra_report(self):
        prod = checks.evidence.path("example", PC)
        history = [blank(), blank(170, prod=True), blank(202, prod=True)]
        self.assertNotIn(prod, self.paths(history, 900))
        history.append(dict(at=at(520), status=200, response=report(520), verdicts={PC: "PENDING"}))
        self.assertEqual(self.paths(history, 549), [])
        self.assertEqual(self.paths(history, 550), [prod])
        history.append(blank(551, prod=True))
        self.assertEqual(self.paths(history, 1499), [])

    def test_a_new_report_cannot_hide_an_explicit_fail(self):
        history = [blank(), blank(180, prod=True), blank(300, prod=True),
                   dict(at=at(600), status=200, response=report(600), verdicts={PC: "PENDING"})]
        row = dict(alpha="example", checkHistory=history)
        now = checks.queue.seconds(at(930))
        self.assertEqual([url for _, due, url in checks.routes(row, now) if due <= now],
                         [checks.evidence.path("example", PC)])
        history.append(blank(930, prod=True))
        response = report(1280, pc="FAIL")
        row["advisorPath"] = checks.evidence.path("example", "check")
        result, raw = checks.next_review(row, lambda url: response)
        self.assertEqual(result["state"], "rejected")
        self.assertIs(response, raw)
        history.append(dict(at=at(1280), status=200, response=response))
        proof = checks.assess("example", [h["response"] for h in history] + [direct(t=1350)])
        self.assertEqual(proof["state"], "rejected")

    def test_high_value_without_a_fresh_pass_cannot_extend_the_window(self):
        begin = checks.queue.seconds(at(0))
        row = dict(id="test", alpha="example", advisorStarted=begin,
                   checkHistory=[blank(), dict(at=at(310), status=200, response=report()),
                                 dict(at=at(345), status=200, response=direct(345, .72))],
                   admission=dict(status="pending", coexistenceChecked=True),
                   economicReview=dict(reviewedAt=at(0)))
        self.assertIs(checks.choose([row], begin + 1499), row)
        self.assertEqual(row["advisorPath"], checks.evidence.path("example", "check"))
        self.assertIsNone(checks.choose([row], begin + 1500))
        self.assertIsNone(checks.choose([row], begin + 1000, begin + 1000))

    def test_never_approve_without_diversity_production_and_local_pairs(self):
        for receipts in ([direct()], [report()], [report(dd="ERROR"), direct()],
                         [report(), dict(direct(), path="/alphas/other/correlations/prod")]):
            self.assertEqual(checks.assess("example", receipts)["state"], "pending")
        for sc in ("FAIL",):
            self.assertEqual(checks.assess("example", [direct(), report(sc=sc)])["state"], "rejected")
        for sc in ("ERROR", "PENDING", "PASS"):
            p = checks.assess("example", [direct(), report(sc=sc)])
            self.assertTrue(checks.verified("example", p))
            pair = dict(group="submitted", against="first", days=790, allowed=True, r=.53)
            record = checks.record("example", p, [pair])
            self.assertEqual(record["localSelfCheck"]["submittedIds"], ["first"])
            self.assertEqual(record["prodMax"], .59)
            self.assertIsNone(record["selfMax"])
            for bad in ([], [dict(pair, days=499)], [dict(pair, allowed=False)], [dict(pair, group="reserve")]):
                with self.assertRaises(ValueError):
                    checks.record("example", p, bad)

    def test_production_exception_and_error_chronology(self):
        self.assertEqual(checks.assess("example", [direct(value=.7), report()])["state"],
                         "correlation_review")
        self.assertTrue(checks.verified("example", checks.assess(
            "example", [direct(value=.74), report(pc="PASS")])))
        stale = [direct(), report(pc="ERROR"), report(t=370)]
        self.assertEqual(checks.assess("example", stale)["state"], "pending")
        self.assertEqual(checks.assess("example", stale + [direct(t=390)])["state"], "passed")
        self.assertEqual(checks.assess("example", [report(pc="FAIL"), report(t=650), direct(t=700)])["state"],
                         "rejected")

    def test_late_group_waits_for_content_and_skips_approved_singles(self):
        first = dict(blank(), schedule={"productionStart": "after", "pair": 1})
        history = [first]
        full, prod = checks.evidence.path("example", "check"), checks.evidence.path("example", PC)
        self.assertEqual(self.paths(history, 309), [])
        self.assertEqual(self.paths(history, 310), [full])
        history.append(blank(311))
        self.assertEqual(self.paths(history, 460), [])
        self.assertEqual(self.paths(history, 461), [full])
        history.append(dict(at=at(465), status=200, response=report(465), retryAfter=60))
        self.assertEqual(self.paths(history, 524), [])
        self.assertEqual(self.paths(history, 525), [prod])
        history.append(dict(blank(530, prod=True), retryAfter=170))
        self.assertEqual(self.paths(history, 699), [])
        self.assertEqual(self.paths(history, 700), [prod])
        history.append(blank(700, prod=True))
        self.assertEqual(self.paths(history, 999), [])
        self.assertEqual(self.paths(history, 1000), [prod])
        history.append(blank(1000, prod=True))
        self.assertEqual(self.paths(history, 1499), [])
        complete = dict(at=at(465), status=200, response=report(465, pc="PASS"))
        self.assertEqual(self.paths([first, complete], 700), [None])

    def test_final_window_prioritizes_checks_that_can_be_collected(self):
        row = dict(id="one", alpha="example", checkHistory=[],
                   admission=dict(status="pending", coexistenceChecked=True),
                   detail={"is": dict(sharpe=2.4, fitness=1.6)},
                   economicReview=dict(reviewedAt=at(0)))
        now = checks.queue.seconds(at(312))
        self.assertIsNone(checks.choose([row], now, now + 110))
        self.assertIsNone(checks.choose([row], now, now + 340))
        self.assertIs(checks.choose([row], now, now + 341), row)
        row["checkHistory"] = [blank(), blank(123)]
        self.assertIs(checks.choose([row], now, now + 110), row)
        self.assertEqual(row["advisorPath"], checks.evidence.path("example", "check"))

    def test_only_a_fresh_platform_pass_can_clear_a_high_direct_value(self):
        observed = [report(), direct(370, .76)]
        self.assertEqual(checks.assess("example", observed)["next"],
                         checks.evidence.path("example", "check"))
        self.assertEqual(checks.assess("example", observed + [report(530)])["state"],
                         "correlation_review")
        failed = observed + [report(530, pc="FAIL"), report(800, pc="PASS")]
        self.assertEqual(checks.assess("example", failed)["state"], "rejected")
        passed = checks.assess("example", observed + [report(530, pc="PASS")])
        self.assertTrue(checks.verified("example", passed))
        self.assertEqual(passed["direct"], {})

    def test_start_group_survives_a_throttled_request(self):
        event = dict(blank(), status=429, retryAfter=120, schedule={"productionStart":"during", "pair":1})
        event["response"].update(status=429, body={"detail":"THROTTLED"})
        history = [event]
        prod, full = checks.evidence.path("example", PC), checks.evidence.path("example", "check")
        self.assertEqual(self.paths(history, 119), [])
        self.assertEqual(self.paths(history, 120), [full])
        history.append(blank(130))
        self.assertEqual(self.paths(history, 294), [])
        self.assertEqual(self.paths(history, 295), [prod])
        history.append(dict(at=at(300), status=200, response=direct(300)))
        self.assertEqual(self.paths(history, 439), [])
        self.assertEqual(self.paths(history, 440), [full])

    def test_throttles_back_off_without_consuming_successful_starts(self):
        row = dict(id="one", alpha="example", checkHistory=[], economicReview=dict(reviewedAt=at(0)),
                   admission=dict(status="pending", coexistenceChecked=True),
                   detail={"is": dict(sharpe=2., fitness=1.4)})
        now = checks.queue.seconds(at(0))
        elapsed = 0
        for attempt, gap in enumerate([60, 90, 150, 300, 380], 1):
            event = dict(blank(elapsed), status=429, retryAfter=380 if attempt == 5 else 0)
            event["response"].update(status=429, body={"detail": "THROTTLED"})
            row["checkHistory"].append(event)
            health = checks.check_health([row], now + elapsed)
            self.assertEqual(health["recentStarts"], 0)
            self.assertEqual(health["consecutiveThrottles"], attempt)
            elapsed += gap
            self.assertIsNone(checks.choose([row], now + elapsed - 1))
            self.assertIs(checks.choose([row], now + elapsed), row)
        row["checkHistory"].append(blank(elapsed))
        health = checks.check_health([row], now + elapsed)
        self.assertEqual(health["recentStarts"], 1)
        self.assertEqual(health["consecutiveThrottles"], 0)

    def test_throttled_request_is_not_an_active_check(self):
        rejected = dict(blank(), status=429, retryAfter=150)
        rejected["response"] = dict(rejected["response"], status=429, body={"detail": "THROTTLED"})
        row = dict(alpha="example", checkHistory=[rejected], economicReview={"reviewedAt": at(0)})
        def due(t):
            now = checks.queue.seconds(at(t))
            return [url for _, when, url in checks.routes(row, now) if when <= now]
        self.assertEqual(due(149), [])
        self.assertEqual(due(150), [checks.evidence.path("example", "check")])
        row["checkHistory"].append(blank(160))
        self.assertEqual(due(189), [])
        self.assertEqual(due(469), [])
        self.assertEqual(due(470), [checks.evidence.path("example", "check")])

    def test_pending_on_another_id_does_not_change_the_first_query(self):
        now = checks.queue.seconds(at(0))
        cold = dict(at=at(310), status=200, kind="advisor", response=report(), verdicts={PC: "PENDING"})
        first = dict(id="one", alpha="example", checkHistory=[blank(), cold],
                     admission={"status": "advisor_deferred"})
        other = dict(id="two", alpha="next", checkHistory=[], economicReview={"reviewedAt":at(0)},
                     admission=dict(status="pending", coexistenceChecked=True),
                     detail={"is":dict(sharpe=2.2, fitness=1.5)})
        self.assertIs(checks.choose([first, other], now + 312), other)
        self.assertEqual(other["advisorPath"], checks.evidence.path("next", "check"))
        self.assertEqual(other["advisorSchedule"]["productionStart"], "after")

    def test_retry_delay_and_priority_apply_on_both_routes(self):
        limited = dict(blank(170, prod=True), retryAfter=90, status=429)
        limited["response"].update(status=429, body={"detail":"THROTTLED"})
        history = [dict(blank(), schedule={"productionStart":"during"}), limited]
        self.assertEqual(self.paths(history, 259), [])
        self.assertEqual(self.paths(history, 260), [checks.evidence.path("example", PC)])
        row = dict(id="one", alpha="example", checkHistory=history,
                   admission=dict(status="pending", coexistenceChecked=True),
                   economicReview=dict(reviewedAt=at(0)))
        self.assertIsNone(checks.choose([row], checks.queue.seconds(at(259))))
        self.assertIs(checks.choose([row], checks.queue.seconds(at(315))), row)
        self.assertEqual(row["advisorPath"], checks.evidence.path("example", "check"))
        limited_report = dict(blank(316), status=429, retryAfter=80)
        limited_report["response"].update(status=429, body={"detail":"THROTTLED"})
        history.append(limited_report)
        self.assertEqual(self.paths(history, 395), [])
        self.assertEqual(self.paths(history, 396), [checks.evidence.path("example", "check")])

    def test_high_measurement_after_a_pending_report_needs_a_new_verdict(self):
        history = [blank(), dict(at=at(310), status=200, response=report()),
                   dict(at=at(345), status=200, response=direct(345, .72))]
        full = checks.evidence.path("example", "check")
        self.assertEqual(self.paths(history, 619), [])
        self.assertEqual(self.paths(history, 620, allow=False), [])
        self.assertEqual(self.paths(history, 620), [full])
        history.append(dict(at=at(630), status=200, response=report(630, pc="PASS")))
        self.assertEqual(self.paths(history, 950), [None])
        self.assertTrue(checks.verified("example", checks.assess("example", [h["response"] for h in history])))

    def test_first_success_needs_time_for_recovery(self):
        now = checks.queue.seconds(at(0))
        retry = dict(blank(0), status=429)
        retry["response"].update(status=429, body={"detail":"THROTTLED"})
        first = dict(id="old", alpha="example", economicReview=dict(reviewedAt=at(0)),
                     checkHistory=[retry], advisorStarted=now,
                     admission=dict(status="pending", coexistenceChecked=True),
                     detail={"is": dict(sharpe=2.5, fitness=1.75)})
        other = dict(first, id="new", alpha="other", checkHistory=[], advisorStarted=None)
        self.assertIs(checks.choose([first, other], now + 330), first)
        self.assertIs(checks.choose([first, other], now + 1230), other)
        self.assertIs(checks.choose([first], now + 1230), first)

    def test_due_report_precedes_blank_single_and_new_ids(self):
        def item(alpha, sr, reviewed):
            return dict(id=alpha, alpha=alpha, checkHistory=[],
                        economicReview={"reviewedAt": at(reviewed)},
                        admission=dict(status="pending", coexistenceChecked=True),
                        detail={"is": dict(sharpe=sr, fitness=1.5)})
        first, second = item("one", 1.9, 0), item("two", 2.6, 60)
        primary = item("example", 2.2, 0)
        primary["checkHistory"] = [blank(0), blank(180, prod=True)]
        now = checks.queue.seconds(at(320))
        jobs = [first, second, primary]
        self.assertIs(checks.choose(jobs, now), primary)
        self.assertEqual(primary["advisorPath"], checks.evidence.path("example", "check"))
        self.assertIs(checks.choose(jobs, now - 120), second)
        self.assertIs(checks.choose(jobs, now - 100), primary)
        self.assertEqual(primary["advisorPath"], checks.evidence.path("example", PC))
        primary["checkHistory"].append(dict(at=at(321), status=200, response=report(321)))
        self.assertIs(checks.choose(jobs, now + 40), primary)
        self.assertEqual(primary["advisorPath"], checks.evidence.path("example", PC))

    def test_available_direct_check_does_not_substitute_for_explicit_fail(self):
        for name in ("LOW_FITNESS", "DATA_DIVERSITY", SC, PC):
            full = report()
            next(r for r in full["body"]["is"]["checks"] if r["name"] == name)["result"] = "FAIL"
            self.assertEqual(checks.assess("example", [direct(), full])["state"], "rejected")

    def test_pending_reports_keep_their_slots_across_the_start_window(self):
        rows = []
        for i in range(4):
            alpha = f"test{i}"
            event = blank(i * 30)
            event["response"]["path"] = checks.evidence.path(alpha, "check")
            rows.append(dict(alpha=alpha, id=alpha, detail={"is": {"sharpe": 2.3}},
                             economicReview={"reviewedAt":at(0)}, checkHistory=[event] if i < 3 else [],
                             checkDue=checks.queue.seconds(at(500 if i < 3 else 50)),
                             admission=dict(status="pending", coexistenceChecked=True)))
        self.assertIsNone(checks.choose(rows, checks.queue.seconds(at(400))))
        self.assertIs(checks.choose(rows, checks.queue.seconds(at(501))), rows[0])
        rows[0]["admission"]["status"] = "rejected"
        self.assertIs(checks.choose(rows, checks.queue.seconds(at(400))), rows[3])


class Measurement(unittest.TestCase):
    def test_forecasts_and_frozen_conditions(self):
        rule = dict(minSharpe=1.6, minConstrainedReturn=.035)
        item = dict(id="one", role="candidate", state="complete", alpha="example",
                    admission=dict(status="pending", coexistenceChecked=True),
                    thesis=dict(mode="predictive", rejectIf="thresholds", measurement=rule),
                    completedAt=at(0), detail={"is": dict(sharpe=1.6, bookSize=100,
                    investabilityConstrained=dict(bookSize=100, returns=.036))})
        self.assertTrue(trial.forecast_reviews([item])["one"]["retain"])
        alt = item["detail"]["is"]["investabilityConstrained"]
        alt["bookSize"] = 12
        self.assertEqual(trial.forecast_reviews([item]), {})
        alt.update(bookSize=100, returns=.035)
        self.assertEqual(apply_reviews([item], trial.forecast_reviews([item]), lambda *x: None), ["one"])
        self.assertEqual(item["admission"]["status"], "economic_rejected")

    def test_explained_amount_includes_neither_intercept_nor_unmatched_dates(self):
        idx = pd.date_range("2016-01-01", periods=700)
        x = pd.Series(np.arange(700) % 37, index=idx)
        y = pd.Series(np.arange(700) % 18, index=idx)
        pnl = 4*x - .5*y + 10
        daily, d = trial.attribution(pnl, {"a": x.iloc[8:], "b": y})
        self.assertAlmostEqual(d["slopes"]["a"], 4)
        self.assertAlmostEqual(d["slopes"]["b"], -.5)
        self.assertEqual(d["matched"], 692)
        self.assertAlmostEqual(d["residual"], 6920 + pnl.iloc[:8].sum())
        self.assertAlmostEqual(d["total"], sum(d["components"].values()) + d["residual"])
        self.assertAlmostEqual(d["total"], sum(v["actual"] for v in d["byYear"].values()))
        self.assertTrue((daily.explained[:8] == 0).all())
        self.assertAlmostEqual(d["rSquared"], 1)
        self.assertNotAlmostEqual(d["fraction"], 1)

    def test_ambiguous_benchmark_falls_back_to_periods(self):
        x = pd.Series(np.arange(700), index=pd.date_range("2020-01-01", periods=700))
        _, d = trial.attribution(x, {"a": x, "b": x})
        self.assertFalse(d["components"])
        self.assertIn("2021", trial.account_text("按相对价格排序", {}, d))

    def test_close_preserves_real_inflight_and_uncertain_state(self):
        jobs = [dict(state="planned"), dict(state="running", simulation="live"),
                dict(state="uncertain"), dict(state="complete", alpha="pending",
                detail=dict(type="REGULAR", settings=dict(instrumentType="EQUITY", region="USA",
                            delay=1, simulationMode="FULL", **checks.rules.WINDOW)),
                admission=dict(status="pending", reason="no receipt"))]
        trial.deferred(jobs, lambda *x: None)
        self.assertEqual([r["state"] for r in jobs], ["superseded", "running", "uncertain", "complete"])
        self.assertEqual(jobs[-1]["admission"]["status"], "window_pending")
        self.assertEqual(jobs[-1]["admission"]["reason"], "no receipt")


class TrialIntegration(unittest.TestCase):
    def test_preview_saves_both_reference_groups_without_admission(self):
        from types import SimpleNamespace
        from brain_idea_opening import read, write
        import brain_parallel_reserve as reserve
        rules = SimpleNamespace(read=read, write=write, hard_reason=lambda *_: None,
                                tools=SimpleNamespace(daily=SimpleNamespace(family=lambda _: ("idea",))))
        settings = dict(instrumentType="EQUITY", region="USA", delay=1, simulationMode="FULL",
                        **checks.rules.WINDOW)
        job = dict(id="example-job", binding={"cycle":2}, alpha="example", reserveByAlpha=True,
                   thesis={"mode":"predictive"}, detail=dict(type="REGULAR", author="test",
                   settings=settings, **report()["body"]))
        for mode in ("clear", "conflict", "missing"):
            with self.subTest(mode=mode), TemporaryDirectory(prefix="alpha-idea-v5-r2-A-") as tmp:
                folder = Path(tmp)
                bank = folder / "bank"
                bank.mkdir()
                write(bank / "submitted-current.json", {"body":{"results":[dict(id="one", author="test")]}})
                write(bank / "representatives.json", [dict(alpha="two")])
                pair = dict(r=.4, days=1200, allowed=True)
                other = dict(r=.85, days=1200, allowed=False) if mode == "conflict" else pair
                with (patch.object(reserve, "BANK", bank), patch.object(reserve, "policy", return_value=rules),
                      patch.object(reserve, "category", return_value=reserve.CURRENT_IDEA_FILE),
                      patch("brain_v5_runtime.require_executor"),
                      patch.object(reserve, "curve", side_effect=lambda a, _: mode != "missing" or a != "two"),
                      patch.object(reserve, "coexistence_pair", side_effect=[(pair, False), (other, False)])):
                    result = reserve.admit(job, self.fail, folder, current_idea=True, allow_platform_check=False)
                file = folder / "coexistence-example.json"
                self.assertEqual(read(bank / "representatives.json"), [dict(alpha="two")])
                if mode == "missing":
                    self.assertFalse(file.exists())
                    self.assertFalse(result.get("coexistenceChecked"))
                    continue
                snapshot = read(file)
                self.assertEqual(snapshot["binding"], job["binding"])
                self.assertEqual((snapshot["submittedIds"], snapshot["reserveIds"]), (["one"], ["two"]))
                self.assertEqual([(x["group"], x["against"]) for x in snapshot["pairs"]],
                                 [("submitted", "one"), ("reserve", "two")])
                self.assertEqual(bool(snapshot["issues"]), mode == "conflict")
                self.assertEqual(result["status"], "rejected" if mode == "conflict" else "pending")
                self.assertEqual((folder / "admission-example.json").exists(), mode == "conflict")

    def test_late_history_reloads_the_original_second_across_time_zones(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from brain_idea_opening import read, write
        with TemporaryDirectory() as tmp:
            archive = Path(tmp) / "alpha-idea-v5-r2-A-old"
            folder = Path(tmp) / "alpha-idea-v5-r2-A-new"
            start = "2022-01-07T01:30:25.813838+00:00"
            grant = dict(job="past", ticket="example", requestStartedAt=start, replayAllowed=False,
                         countsTowardAdditions=False, requestCopy={"file":"original.json"})
            write(archive / "original.json", {"key":"test"})
            write(archive / "manual-settlement-example.json", grant)
            def event(key, stamp):
                return dict(key="test", id=key, dateCreated=stamp, author="current")
            earlier = event("before", "2022-01-06T20:30:24-05:00")
            delayed = event("same_second", "2022-01-06T20:30:25-05:00")
            other = dict(event("other", "2022-01-06T20:32:00-05:00"), key="different")
            fresh = {v["id"]:v for v in (earlier, delayed, other)}
            transport = SimpleNamespace(account=Mock(return_value=fresh), now=lambda:start,
                                        actual_key=lambda d:d["key"], request_key=lambda r:r["key"])
            trial.refresh_history(folder, transport, "current", "2022-01-07T18:50:00-05:00")
            transport.account.assert_called_once_with(full=False, cutoff="2022-01-06T20:30:25-05:00")
            window = read(folder / "settlement-window.json")
            self.assertEqual(window["liveRows"], 3)
            self.assertEqual(window["visibleIds"], ["other", "same_second"])
            self.assertEqual(window["matchedRecords"], [delayed])
            # Check both a new record without results and a record already present in the cache.
            for data in ({}, fresh):
                self.assertEqual(trial.check_settlements(folder, transport, data), {"test": "past"})
                check = read(folder / "settlement-readback.json")["checks"][0]
                self.assertEqual(check["matches"], ["same_second"])
                self.assertFalse(check["countsTowardAdditions"] or check["replayAllowed"])
            trial.refresh_history(folder, transport, "current", earlier["dateCreated"])
            transport.account.assert_called_with(full=False, cutoff=earlier["dateCreated"])
            trial.refresh_history(folder, transport, "current", None)
            transport.account.assert_called_with(full=True, cutoff=None)
            with self.assertRaises(RuntimeError):
                trial.refresh_history(folder, transport, "unrelated", start)

    def test_manual_settlement_excludes_replay_and_only_records_late_matches(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from brain_idea_opening import read, write
        from brain_v5_session import worker
        from brain_v5_runtime import bind_transport
        with TemporaryDirectory() as tmp:
            archive = Path(tmp) / "alpha-idea-v5-r2-A-past"
            folder = Path(tmp) / "alpha-idea-v5-r2-A-new"
            worker_api = worker(folder).research
            original = dict(type="REGULAR", regular="rank(close)", settings=dict(worker_api.BASE_SETTINGS))
            receipt = dict(job="old", ticket="past", requestStartedAt=at(5), replayAllowed=False,
                           countsTowardAdditions=False, requestCopy=dict(file="original.json"))
            write(archive / "original.json", original)
            write(archive / "manual-settlement-old.json", receipt)
            transport = SimpleNamespace(api=Mock(), HERE=folder, now=lambda:at(20),
                                        request_key=worker_api.request_key, actual_key=worker_api.actual_key)
            equivalent = dict(original, regular="rank( close )", settings=dict(original["settings"], testPeriod="P1Y0M0D"))
            alternate = dict(original, settings=dict(original["settings"], decay=12))
            def observed(request, name, t):
                return dict(id=name, dateCreated=at(t), regular=dict(code=request["regular"]),
                            settings={**request["settings"], **worker_api.FULL_WINDOW})
            past = observed(original, "past", 2)
            other = observed(alternate, "other", 7)
            late = observed(equivalent, "late", 10)
            evidence = folder / "settlement-readback.json"
            for rowset, expected in (([past, other], []), ([past, other, late], ["late"])):
                blocked = trial.check_settlements(folder, transport, {row["id"]:row for row in rowset})
                self.assertEqual(blocked, {transport.request_key(equivalent):"old"})
                self.assertEqual(read(evidence)["checks"][0]["matches"], expected)
                self.assertFalse(read(evidence)["checks"][0]["countsTowardAdditions"])
            send = transport.api
            bind_transport(transport)
            with patch("brain_v5_runtime.require_executor"):
                with self.assertRaises(PermissionError):
                    transport.api("/simulations", "POST", equivalent)
                send.assert_not_called()
                transport.api("/simulations", "POST", alternate)
                self.assertEqual(send.call_count, 1)
            self.assertEqual(read(archive / "original.json"), original)

    def test_worker_registers_an_independent_wave_and_uses_real_assigned_settings(self):
        from brain_v5_session import worker
        from brain_v5_selection import register
        from brain_idea_opening import write
        marker = dict(cycle=22, executor="example", version="test")
        proposal = dict(id="Example", family="synthetic", formula="rank(close)", settings={"decay": 4},
                        prediction="positive", test="compare", designReview="contrast", formulaReview="verified",
                        source="synthetic", role="candidate", binding=marker,
                        thesis=dict(mode="predictive", comparison="zero", rejectIf="negative"))
        with TemporaryDirectory(prefix="alpha-idea-v5-r2-") as tmp:
            folder = Path(tmp)
            write(folder / "slot-allocation.json", {"slots":4, "pipeline":"V5"})
            api = worker(folder)
            register([proposal])
            batch = folder / "batch-example.json"
            write(batch, [proposal])
            jobs = []
            with patch("brain_v5_runtime.require_executor", return_value=marker), \
                    patch.object(api.reserve, "reference", return_value=([], [])):
                api.register(jobs, {}, [batch], account_details={})
            self.assertEqual(jobs[0]["state"], "planned")
            self.assertEqual(jobs[0]["binding"], marker)
            self.assertEqual(jobs[0]["request"]["settings"]["region"], "USA")
            self.assertEqual(jobs[0]["request"]["settings"]["delay"], 1)

    def test_independent_advisor_uses_full_then_production_only(self):
        from types import SimpleNamespace
        from brain_v5_advisor import evaluate
        from brain_v5_session import worker
        with TemporaryDirectory(prefix="alpha-idea-v5-r2-") as tmp:
            folder = Path(tmp)
            api = worker(folder)
            row = dict(id="one", role="candidate", state="complete", simulation="test",
                       completedAt=at(0), alpha="example", dispatch={"status":201}, detail={},
                       admission=dict(status="pending", coexistenceChecked=True),
                       thesis=dict(rejectIf="negative"),
                       economicReview=dict(alpha="example", retain=True, reviewedAt=at(1),
                                           finding="positive", rejectIf="negative"))
            port = SimpleNamespace(save=api.save, HERE=folder, research=api.research,
                                   dispatch=api.dispatch, check_attempt=api.check_attempt)
            requests = []
            def get(url):
                requests.append(url)
                return report(sc="ERROR") if url.endswith("/check") else direct(420)
            with patch("brain_v5_runtime.current_trial", return_value={"kind":"trial"}), \
                    patch("brain_v5_advisor.identity", return_value=True), \
                    patch("brain_v5_advisor.readback", return_value={"example"}), \
                    patch.object(api.reserve, "admit", return_value=dict(status="admitted", researchEvidence={})):
                evaluate(row, get, port, True)
                self.assertEqual(row["admission"]["status"], "pending")
                evaluate(row, get, port, True)
            self.assertEqual(requests, ["/alphas/example/check", "/alphas/example/correlations/prod", "/alphas/example"])
            self.assertEqual(row["admission"]["status"], "admitted")



class Selection(unittest.TestCase):
    def test_source_rejects_inherited_unit_conflicts_only(self):
        from brain_idea_search import source_code
        settings = dict(universe="TOP3000", instrumentType="EQUITY", region="USA", delay=1,
                        testPeriod="P1Y", maxTrade="OFF", maxPosition="OFF", simulationMode="FULL",
                        nanHandling="OFF", pasteurization="ON", **checks.rules.WINDOW)
        source = dict(type="REGULAR", settings=settings, regular={"code":"rank(close)"},
                      train=dict(turnover=.14))
        def eligible(*flags):
            info = {"sharpe": -1., "checks": [dict(name=k, result=v) for k, v in flags]}
            return source_code({**source, "is":info}, settings, "2022-12-30")
        self.assertEqual(eligible(), ("rank(close)", 1))
        self.assertEqual(eligible(("UNITS", "PASS"), ("CLUSTER_TEST", "WARNING")), eligible())
        self.assertIsNone(eligible(("UNITS", "WARNING")))
        self.assertIsNone(eligible(("UNITS", "FAIL")))

    def test_local_names_do_not_collide(self):
        from brain_idea_search import combine
        from brain_formula_preflight import input_names, inspect_request
        code = combine(["a=rank(close);a", "a=rank(open);ts_mean(a,5)", "rank(volume)"])
        self.assertEqual(input_names(code), {"close", "open", "volume"})
        self.assertIn("ts_mean(src1x0,5)", code)
        check = inspect_request(dict(type="REGULAR", regular=code, settings={"language":"FASTEXPR"}))
        self.assertEqual(check["errors"], [])

    def test_exact_size_and_operator_budget(self):
        from itertools import combinations
        from brain_idea_search import affordable_groups, LIMIT
        ops = [22, 10, 35, 20, 61, 8, 30, 10, 32, 30]
        for n in (2, 3, 4):
            expected = {ids for ids in combinations(range(len(ops)), n)
                        if sum(ops[i] for i in ids) + n + 1 <= LIMIT}
            self.assertCountEqual(affordable_groups(ops, n), expected)
        self.assertEqual(list(affordable_groups([10, 22, 28], 3)), [(0, 1, 2)])
        self.assertEqual(list(affordable_groups([10, 22, 29], 3)), [])

    def test_selection_preserves_control_dates_and_applies_limit(self):
        from brain_idea_search import controls, representatives, proposals, exposure_matrix
        idx = pd.bdate_range("2014-01-01", "2023-12-29")
        rng = np.random.default_rng(77)
        settings = dict(universe="TOP3000", instrumentType="EQUITY", region="USA", delay=1,
                        testPeriod="P1Y", maxTrade="OFF", maxPosition="OFF", simulationMode="FULL",
                        nanHandling="OFF", pasteurization="ON", **checks.rules.WINDOW)
        details, paths = [], {}
        for k in range(7):
            key = str(k)
            paths[key] = pd.Series(rng.normal(.15, 1, len(idx)), index=idx)
            paths[key].loc["2023":] = -99
            details.append(dict(id=key, type="REGULAR", settings=settings,
                                regular={"code":f"ts_mean(close,{5+k})"}, train=dict(turnover=.15)))
        paths["6"] = paths["4"].copy()
        rows = controls(details, paths, settings, "2022-12-30")
        dates = rows[0]["series"].index
        self.assertEqual(len(rows), 7)
        self.assertEqual(dates.max().year, 2022)
        sources = representatives(rows, dates)
        self.assertEqual(len(sources), 6)
        refs = exposure_matrix(paths, dates, {"2":"submitted","1":"reserve"})
        self.assertEqual(len(refs), 2)
        self.assertLess(refs[0][1].sum(), refs[1][1].sum())
        pool, cov = proposals(sources, dates, refs, [2,3])
        self.assertTrue(pool)
        self.assertTrue(all(item[-1] < .8 for item in pool))
        self.assertEqual(cov.shape, (6,6))

    def test_batched_overlap_matches_signed_correlations(self):
        from brain_idea_search import maximum_overlap, normalized
        rng = np.random.default_rng(934)
        data = normalized(rng.normal(size=(14, 600)))
        groups = [(4, 5), (0, 1, 12), (1, 3, 6, 10), (8, 11)]
        prior = [(7, 13), (9, 11, 12), (1, 4, 5, 6)]
        actual = maximum_overlap(groups, prior, data @ data.T)
        expected = [max(np.corrcoef(data[list(a)].sum(axis=0),
                                   data[list(b)].sum(axis=0))[0,1] for b in prior) for a in groups]
        np.testing.assert_allclose(actual, expected, atol=1.e-12)
        np.testing.assert_array_equal(maximum_overlap(groups, [], data @ data.T), np.zeros(len(groups)))
        self.assertEqual(maximum_overlap([], prior, data @ data.T).size, 0)

    def test_lower_ranked_sources_remain_available_after_overlap_filter(self):
        from brain_idea_search import Search
        from itertools import combinations, islice
        from types import SimpleNamespace
        selector = Search.__new__(Search)
        selector.cycle, selector.binding = 1, {"cycle": 1}
        selector.api = SimpleNamespace(BASE_SETTINGS={"language":"FASTEXPR"}, request_key=lambda r:r["regular"])
        selector.plan = dict(question="mix", prediction="positive", comparison="threshold",
                             minSharpe=1.65, minConstrainedReturn=.02)
        selector.sources = [dict(alpha=str(i), code=f"ts_mean(close,{5+i})",
                                 settings={"neutralization":"MARKET","decay":2,"truncation":.08})
                            for i in range(84)]
        selector.index = {str(i):i for i in range(84)}
        selector.cov = np.eye(84)
        selector.cov[:82, :82] = .60 + .40*np.eye(82)
        selector.rng = np.random.default_rng(33)
        selector.pool = [(4., ids, 2., .6) for ids in islice(combinations(range(2, 82), 2), 3000)]
        selector.pool.append((.1, (82, 83), 1.9, .4))
        selector.scanned, selector.seen, selector.exclusions = set(), set(), Counter()
        prev = dict(id="old", state="complete", benchmarks={"0": "a", "1": "b"},
                    admission=dict(status="pending", coexistenceChecked=True))
        result = selector.wave([prev], 1)
        self.assertEqual(len(result), 1)
        self.assertEqual(set(result[0]["benchmarks"]), {"82", "83"})

    def test_dynamic_wave_reacts_to_failures_and_excludes_known_formula(self):
        from brain_idea_search import Search, combine
        from types import SimpleNamespace
        selector = Search.__new__(Search)
        selector.cycle, selector.binding = 1, {"cycle":1}
        selector.api = SimpleNamespace(BASE_SETTINGS={"language":"FASTEXPR"},
                                       request_key=lambda r:r["regular"])
        selector.plan = dict(question="independent sources", prediction="positive under constraints",
                             comparison="predefined benchmark", minSharpe=1.6, minConstrainedReturn=.01)
        selector.sources = [dict(alpha=str(i), code=f"ts_mean(close,{5+i})",
                                 settings={"neutralization":"MARKET","decay":2,"truncation":.08})
                            for i in range(6)]
        selector.index = {str(i):i for i in range(6)}
        selector.cov = np.eye(6)
        selector.rng = np.random.default_rng(8)
        selector.pool = [(3.,(0,1),2.7,.2), (2.8,(2,3),2.3,.2), (2.1,(4,5),2.0,.2)]
        selector.scanned = set()
        selector.exclusions = Counter()
        selector.seen = {combine([r["code"] for r in selector.sources[:2]])}
        first = selector.wave([],1)[0]
        self.assertEqual(set(first["benchmarks"]), {"2","3"})
        previous = dict(first, state="complete", admission=dict(status="correlation_review"))
        second = selector.wave([previous],1)[0]
        self.assertEqual(set(second["benchmarks"]), {"4","5"})
        self.assertEqual(second["forecast"]["failures"], {first["id"]:"correlation_review"})
        self.assertEqual(selector.wave([previous, dict(second, state="complete")], 1), [])
        self.assertEqual(selector.shortfall["duplicateRequest"], 1)
        self.assertEqual(selector.shortfall["registered"], 2)
        self.assertEqual(selector.shortfall["pool"], 3)
        selector.scanned.clear()
        selector.exclusions.clear()
        selector.seen.clear()
        selector.pool.append((1.5, (1, 3, 5), 1.85, .4))
        sizes = [len(r["benchmarks"]) for r in selector.wave([], 3)]
        self.assertEqual(sizes, [2, 3, 2])


if __name__ == "__main__":
    unittest.main()
