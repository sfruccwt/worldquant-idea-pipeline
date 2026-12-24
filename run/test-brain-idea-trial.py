"""Offline regression tests for the USA D1 Idea trial."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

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
        for cycle, expected in [(8, ["report", "direct", "direct", "report"]),
                                (9, ["direct", "report", "report", "direct"])]:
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
                self.assertEqual((schedule["pair"], schedule["lateRead"]), (1 + i//2, arm))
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
        first = dict(blank(), schedule={"lateRead": "report", "pair": 1})
        history = [first]
        self.assertEqual(self.paths(history, 99), [])
        self.assertEqual(self.paths(history, 100), [prod])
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
        self.assertEqual(self.paths(history, 1179), [])
        self.assertEqual(self.paths(history, 1180), [prod])
        history.append(blank(1181, prod=True))
        self.assertEqual(self.paths(history, 1499), [])

    def test_a_new_report_cannot_hide_an_explicit_fail(self):
        history = [blank(), blank(180, prod=True), blank(300, prod=True),
                   dict(at=at(600), status=200, response=report(600), verdicts={PC: "PENDING"})]
        row = dict(alpha="example", checkHistory=history)
        now = checks.queue.seconds(at(1260))
        self.assertEqual([url for _, due, url in checks.routes(row, now) if due <= now],
                         [checks.evidence.path("example", PC)])
        history.append(blank(1260, prod=True))
        response = report(1310, pc="FAIL")
        row["advisorPath"] = checks.evidence.path("example", "check")
        result, raw = checks.next_review(row, lambda url: response)
        self.assertEqual(result["state"], "rejected")
        self.assertIs(response, raw)
        history.append(dict(at=at(1310), status=200, response=response))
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

    def test_direct_retry_when_full_report_was_received_first(self):
        prod = checks.evidence.path("example", PC)
        history = [dict(blank(), schedule={"lateRead":"direct","pair":1}),
                   dict(at=at(465), status=200, response=report(465), retryAfter=60)]
        self.assertEqual(self.paths(history, 524), [])
        self.assertEqual(self.paths(history, 525), [prod])
        history.append(dict(blank(530, prod=True), retryAfter=170))
        self.assertEqual(self.paths(history, 699), [])
        self.assertEqual(self.paths(history, 700), [prod])
        history.append(blank(700, prod=True))
        self.assertEqual(self.paths(history, 1124), [])
        self.assertEqual(self.paths(history, 1125), [prod])
        history.append(blank(1130, prod=True))
        self.assertEqual(self.paths(history, 1499), [])
        complete = dict(at=at(465), status=200, response=report(465, pc="PASS"))
        self.assertEqual(self.paths([history[0], complete], 700), [None])

    def test_late_routes_use_the_same_clock_but_only_one_endpoint(self):
        for name, route in [("direct", PC), ("report", "check")]:
            history = [dict(blank(), schedule={"lateRead":name,"pair":1}),
                       blank(100, prod=True), blank(132, prod=True),
                       dict(at=at(310), status=200, response=report())]
            self.assertEqual(self.paths(history, 969), [])
            self.assertEqual(self.paths(history, 970), [checks.evidence.path("example", route)])
            if name == "report":
                self.assertEqual(self.paths(history, 970, allow=False), [])
                history.append(dict(at=at(980), status=200, response=report(980)))
            else:
                history.append(blank(980, prod=True))
            self.assertEqual(self.paths(history, 1499), [])

    def test_late_recheck_can_wait_for_a_fresh_table_even_when_the_queue_is_full(self):
        full = checks.evidence.path("example", "check")
        history = [dict(blank(), schedule={"lateRead":"report","pair":1}),
                   blank(100, prod=True), blank(132, prod=True),
                   dict(at=at(310), status=200, response=report()), blank(970)]
        self.assertEqual(self.paths(history, 1279), [])
        self.assertEqual(self.paths(history, 1280, allow=False), [full])
        history.append(dict(at=at(1282), status=200, response=report(1282, pc="PASS")))
        self.assertEqual(self.paths(history, 1350), [None])
        self.assertTrue(checks.verified("example", checks.assess("example", [h["response"] for h in history])))

    def test_late_throttled_report_is_retried_on_the_same_route(self):
        limited = dict(blank(971), status=429, retryAfter=108)
        limited["response"].update(status=429, body={"detail":"THROTTLED"})
        history = [dict(blank(), schedule={"lateRead":"report","pair":1}),
                   blank(100, prod=True), blank(132, prod=True),
                   dict(at=at(310), status=200, response=report()), limited]
        self.assertEqual(self.paths(history, 1078), [])
        self.assertEqual(self.paths(history, 1079), [checks.evidence.path("example", "check")])
        history.append(dict(at=at(1080), status=200, response=report(1080, pc="FAIL")))
        self.assertEqual(checks.assess("example", [h["response"] for h in history])["state"], "rejected")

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
        event = dict(blank(), status=429, retryAfter=120, schedule={"lateRead":"report", "pair":1})
        event["response"].update(status=429, body={"detail":"THROTTLED"})
        history = [event]
        prod, full = checks.evidence.path("example", PC), checks.evidence.path("example", "check")
        self.assertEqual(self.paths(history, 119), [])
        self.assertEqual(self.paths(history, 120), [full])
        history.append(blank(130))
        self.assertEqual(self.paths(history, 229), [])
        self.assertEqual(self.paths(history, 230), [prod])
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
        self.assertEqual(due(259), [])
        self.assertEqual(due(260), [checks.evidence.path("example", PC)])
        self.assertIn(checks.evidence.path("example", "check"), due(470))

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
        self.assertEqual(other["advisorSchedule"]["lateRead"], "direct")

    def test_retry_delay_and_priority_apply_on_both_routes(self):
        limited = dict(blank(170, prod=True), retryAfter=90, status=429)
        limited["response"].update(status=429, body={"detail":"THROTTLED"})
        history = [dict(blank(), schedule={"lateRead":"report"}), limited]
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


class FirstCheckDispatch(unittest.TestCase):
    def setUp(self):
        self.now=checks.queue.seconds(at(1000))

    def job(self, label, age, sharpe, cycle=2):
        return dict(id=label,alpha=label,completedAt=at(1000-age),binding=dict(cycle=cycle),
                    detail={"is":dict(sharpe=sharpe,fitness=1.1)},economicReview={"reviewedAt":at(1000-age)},
                    admission=dict(status="pending",coexistenceChecked=True))

    def test_eligible_age_boundaries_and_best_in_each_group(self):
        fresh=self.job("young",180,3)
        first=self.job("best",600,2.4)
        prior=self.job("prior",910,1.9)
        choice=checks.choose([fresh,prior,first],self.now)
        self.assertIs(choice,first)
        decision=choice["advisorSchedule"]["ageChoice"]
        self.assertEqual(decision,dict(position=1,selected="held",original="young",
                                      alternatives={"prompt":"young","held":"best"}))
        self.assertNotIn("advisorSchedule",fresh)

    def test_new_trial_reverses_first_choice(self):
        fresh=self.job("now",50,2,cycle=3)
        prior=self.job("prior",700,3,cycle=3)
        self.assertIs(checks.choose([fresh,prior],self.now),fresh)
        self.assertEqual(fresh["advisorSchedule"]["ageChoice"]["selected"],"prompt")

    def test_only_recorded_starts_advance_the_alternation(self):
        fresh=self.job("now",50,2)
        old=self.job("old",800,2.7)
        previous=self.job("previous",960,3.0)
        rows=[fresh,old,previous]
        self.assertIs(checks.choose(rows,self.now),previous)
        self.assertIs(checks.choose(rows,self.now),previous)
        first=previous["advisorSchedule"]
        previous["admission"]["status"]="rejected"
        previous["checkHistory"]=[dict(at=at(1000),schedule=first,status=200,kind="advisor",response={"body":""})]
        self.assertIs(checks.choose(rows,self.now+80),fresh)
        self.assertEqual(fresh["advisorSchedule"]["ageChoice"]["position"],2)

    def test_no_idle_when_one_side_is_absent(self):
        for age in (0,179,181,599,600):
            only=self.job("solo",age,2.2)
            self.assertIs(checks.choose([only],self.now),only)
            self.assertNotIn("ageChoice",only["advisorSchedule"])

    def test_do_not_displace_a_leading_intermediate_age(self):
        rows=[self.job("mid",360,2.9),self.job("older",630,2.1),self.job("newer",30,2.2)]
        self.assertIs(checks.choose(rows,self.now),rows[0])
        self.assertNotIn("ageChoice",rows[0]["advisorSchedule"])

    def test_no_competition_if_held_id_is_not_yet_due(self):
        fresh=self.job("now",40,2)
        old=self.job("old",710,3)
        old["checkDue"]=self.now+10
        self.assertIs(checks.choose([fresh,old],self.now),fresh)
        self.assertNotIn("ageChoice",fresh["advisorSchedule"])

    def test_due_reports_still_precede_new_ids(self):
        pair=[self.job("young",45,3.1),self.job("prior",650,2.5)]
        in_progress=self.job("example",700,2.1)
        in_progress["checkHistory"]=[blank(500)]
        self.assertIs(checks.choose(pair+[in_progress],self.now),in_progress)
        self.assertNotIn("ageChoice",in_progress["advisorSchedule"])

    def test_no_start_if_cutoff_or_prior_throttle_prevents_it(self):
        pair=[self.job("young",45,3.1),self.job("prior",650,2.5)]
        self.assertIsNone(checks.choose(pair,self.now,self.now+checks.FIRST_REPORT+checks.GAP))
        prior=self.job("previous",960,3.0)
        prior["admission"]["status"]="rejected"
        prior["checkHistory"]=[dict(status=429,at=at(990),retryAfter=240,response={})]
        self.assertIsNone(checks.choose(pair+[prior],self.now))


class Overlap(unittest.TestCase):
    def setUp(self):
        from brain_idea_opening import write
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.folder = Path(self.directory.name)
        self.universe = {"prior": "submitted", "held": "reserve"}
        write(self.folder / "development.json", dict(comparisonUniverse=self.universe))

    def row(self, index, predicted, actual, size=2):
        from brain_idea_opening import write
        job = dict(id=f"T{index:04d}", role="candidate", binding={"cycle":1},
                   alpha=f"alpha{index}", state="complete", benchmarks=list(range(size)),
                   forecast=dict(maximumCorrelationProxy=predicted))
        if actual is not None:
            rows = [dict(group=group, against=name, days=1000, r=value)
                    for group, name, value in [("submitted","prior",actual),("reserve","held",-.80),
                                               ("reserve","new",.95)]]
            write(self.folder / f"coexistence-{job['alpha']}.json",
                  dict(job=job["id"], alpha=job["alpha"], binding=job["binding"], pairs=rows))
        return job

    def test_pair_order_is_frozen_and_new_reserve_ids_cannot_change_the_maximum(self):
        import brain_idea_overlap as overlap
        from brain_idea_opening import read
        rows = [self.row(1,.52,.63), self.row(2,.42,.61,3), self.row(3,.43,.47),
                self.row(4,.48,.56,3), self.row(5,.55,.31)]
        summary = overlap.reconcile(self.folder, list(reversed(rows)))
        report = read(self.folder / "overlap-comparison.json")
        self.assertEqual(summary["counts"], {"correct":1,"reversed":1})
        self.assertEqual(summary["bounds"], [.5,.5])
        self.assertEqual(report["unpaired"], ["T0005"])
        a, b = report["pairs"]
        self.assertEqual(a["registered"], ["T0001","T0003"])
        self.assertEqual(a["low"]["nearest"], "prior")
        self.assertAlmostEqual(a["realizedGap"], .16)
        self.assertEqual(b["size"], 3)

    def test_missing_measurements_keep_their_places_and_widen_the_bounds(self):
        import brain_idea_overlap as overlap
        rows = [self.row(1,.43,None), self.row(2,.50,.63), self.row(3,.20,.15),
                self.row(4,.60,.64), self.row(5,.32,.22), self.row(6,.41,None)]
        rows[-1]["state"] = "superseded"
        report = overlap.compare(self.folder, rows, self.universe)
        self.assertEqual(report["summary"]["counts"], {"correct":1,"unknown":2})
        self.assertEqual(report["summary"]["bounds"], [1/3,1])
        self.assertEqual(report["pairs"][0]["low"]["missing"], "no_comparison")
        self.assertEqual(report["pairs"][-1]["high"]["missing"], "not_completed")

    def test_tied_forecasts_do_not_vote_and_tied_results_do_not_win(self):
        import brain_idea_overlap as overlap
        rows = [self.row(1,.52,.57), self.row(2,.52,.64), self.row(3,.41,.44), self.row(4,.51,.44)]
        outcome = overlap.compare(self.folder, rows, self.universe)["summary"]
        self.assertEqual(outcome["counts"], {"forecast_tie":1, "tie":1})
        self.assertEqual(outcome["directional"], 1)
        self.assertEqual(outcome["bounds"], [0,0])
        self.assertIsNone(overlap.compare(self.folder, rows[:2], self.universe)["summary"]["bounds"])

    def test_reference_changes_and_mismatched_bindings(self):
        import brain_idea_overlap as overlap
        from brain_idea_opening import read, write
        rows = [self.row(1,.42,.62),self.row(2,.62,.70)]
        path = self.folder / "coexistence-alpha1.json"
        sample = read(path)
        sample["pairs"][0]["group"] = "reserve"
        write(path, sample)
        r = overlap.compare(self.folder, rows, self.universe)["pairs"][0]
        self.assertEqual(r["low"]["uncovered"],1)
        self.assertEqual(r["direction"],"unknown")
        sample["binding"] = {"cycle": 2}
        write(path, sample)
        with self.assertRaises(ValueError):
            overlap.compare(self.folder, rows, self.universe)


class Settlement(unittest.TestCase):
    def setUp(self):
        import brain_v5_session
        self.session = brain_v5_session
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.folder = Path(root.name)
        self.binding = dict(cycle=1, version='pinned', executor='original')
        self.job = dict(id='job', state='running', simulation='one', binding=self.binding,
                        dispatch=dict(status=201, headers=dict(location='/simulations/one')))
        self.previous = dict(closed=True, remaining=0, at=at(120))
        self.store = {'binding.json': self.binding, 'browser-cleanup.json': self.previous,
                      'worker.json': dict(binding=self.binding), 'trial-start.json': dict(binding=self.binding),
                      'results-state.json': [self.job], 'consultant-history.json': dict(account='owner'),
                      'baseline.json': dict(reserve=[], submitted=[])}
        self.port = Mock()
        self.port.ACTIVE = {'running','awaiting_detail','uncertain','sending','unresolved'}
        self.port.load.side_effect = self.store.get
        self.port.save.side_effect = self.store.__setitem__
        self.port.research.get.return_value = {'body':dict(id='owner')}
        self.port.research.brain.simulation_poll_wait.return_value = 0
        self.port.reserve.reference.return_value = ([],[])
        self.port.progress.side_effect = lambda jobs, base, slots: dict(
            slots=slots, inflight=[j['id'] for j in jobs if j['state'] in self.port.ACTIVE])

    def test_recovery_requires_an_accepted_simulation_under_the_same_binding(self):
        for change in (dict(state='uncertain'), dict(state='sending'), dict(state='unresolved'),
                       dict(binding={}), dict(simulation='other'), dict(simulation=None),
                       dict(dispatch=dict(status=401)), dict(dispatch=dict(status=201))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.session.accepted_flight(self.port, [dict(self.job, **change)], self.binding)
        with self.assertRaises(ValueError):
            self.session.accepted_flight(self.port, [dict(state='complete')], self.binding)

    def test_reads_only_accepted_ids_and_preserves_original_poll_delay(self):
        other = dict(self.job, id='job2', simulation='two', state='awaiting_detail', alpha='result',
                     dispatch=dict(status=201, headers=dict(location='https://example.org/simulations/two/')))
        ready = dict(id='queued', state='planned')
        jobs = self.store['results-state.json']
        jobs.extend([other, ready])
        def receive(job, all_rows):
            self.assertIs(all_rows, jobs)
            if job is other:
                job.update(state='complete', role='candidate',detail=dict(author='owner'))
            else:
                job.update(state='failed')
        self.port.dispatch.receive.side_effect = receive
        self.port.research.brain.simulation_poll_wait.side_effect = [1, 0]
        def connected(folder, mod, *, on_ready):
            self.assertFalse(self.store['browser-cleanup.json']['closed'])
            on_ready()
            self.store['browser-cleanup.json'] = dict(closed=True, remaining=0, at=at(420))
        with patch.object(self.session,'worker',return_value=self.port), \
                patch.object(self.session,'settlement_access',return_value=self.binding), \
                patch.object(self.session,'connected',side_effect=connected), patch('time.sleep'):
            self.session.settle(self.folder)
        self.assertEqual([e.args[0]['id'] for e in self.port.dispatch.receive.call_args_list], ['job2','job'])
        self.assertEqual(ready['state'], 'superseded')
        self.assertEqual(self.store['checkpoint.json']['inflight'], [])
        self.assertEqual(self.store['checkpoint.json']['slots'], 0)
        self.assertTrue(any(v.get('cleanup')==self.previous for k,v in self.store.items() if k.startswith('settle-start-')))
        self.port.research.get.assert_called_once_with('/users/self')
        self.port.run.assert_not_called()
        self.port.dispatch.send.assert_not_called()
        self.port.evaluate_admission.assert_not_called()

    def test_saved_201_is_polled_without_another_dispatch_and_late_alpha_stays_out(self):
        from brain_idea_opening import write
        write(self.folder / 'slot-allocation.json', dict(slots=3, pipeline='V5'))
        mod = self.session.worker(self.folder)
        self.port.dispatch = mod.dispatch
        self.job.update(requestStartedAt=at(0), request=dict(code='same'), role='candidate',
                        attempts=[dict(start=at(0))])
        self.job['dispatch']['at'] = at(1)
        last = dict(at=at(300), path='/simulations/one', status=200, body=dict(progress=.1))
        self.job.update(progress=last, pollReceipts=[last])
        complete = dict(at=at(500), path='/simulations/one', status=200, body=dict(alpha='new'))
        info = dict(id='new', author='owner', dateCreated=at(499), type='REGULAR', grade='EXCELLENT',
                    settings=dict(instrumentType='EQUITY', region='USA', delay=1, simulationMode='FULL',
                                  **checks.rules.WINDOW), **{'is':dict(sharpe=2., fitness=1.1)})
        with patch.object(self.session,'settlement_access',return_value=self.binding), \
                patch.object(mod.dispatch.research,'api',return_value=complete) as call, \
                patch.object(mod.dispatch,'get',return_value=dict(status=200,body=info)) as detail, \
                patch.object(mod.dispatch.research,'actual_key',return_value='same'), \
                patch.object(mod.dispatch.research,'request_key',return_value='same'), \
                patch.object(mod.dispatch,'send',side_effect=AssertionError('new dispatch')), \
                patch('builtins.print'):
            self.session.drain_receipts(self.folder,self.port,[self.job],[self.job],self.binding)
        call.assert_called_once_with('/simulations/one')
        detail.assert_called_once_with('/alphas/new',attempts=2)
        self.assertEqual(self.job['state'],'complete')
        self.assertEqual(self.job['admission']['status'],'window_pending')
        self.assertEqual(self.job['pollReceipts'],[last, complete])
        self.assertEqual(len(self.job['attempts']),1)
        self.assertEqual(self.store['checkpoint.json']['inflight'],[])

    def test_failed_close_keeps_its_original_outcome_when_the_host_has_exited(self):
        import json
        close = dict(closed=False, error='timeout')
        status = Mock(stdout=b'{"running":false}')
        old = dict(pid=410)
        for live in ('worker', 'profile', 'transport', None):
            counts = dict(worker=0, profile=0, transport=0)
            if live:
                counts[live] = 1
            with self.subTest(live=live), patch.object(self.session.subprocess,'run',
                    side_effect=[status, Mock(stdout=json.dumps(counts))]) as inspect:
                if live:
                    with self.assertRaises(RuntimeError):
                        self.session.verify_previous_exit(self.folder,old,close)
                else:
                    checked = self.session.verify_previous_exit(self.folder,old,close)
                    self.assertFalse(checked['sharedRunning'])
                    self.assertFalse(close['closed'])
                    self.assertEqual(checked['counts'],counts)
                self.assertEqual(inspect.call_args_list[0].args[0][-1],'status')
        with patch.object(self.session.subprocess,'run',return_value=Mock(stdout=b'{"running":true}')):
            with self.assertRaises(RuntimeError):
                self.session.verify_previous_exit(self.folder,old,close)

    def test_original_and_new_cleanup_must_both_be_verified(self):
        with patch.object(self.session,'worker',return_value=self.port), \
                patch.object(self.session,'settlement_access',return_value=self.binding), \
                patch.object(self.session,'connected') as connect:
            self.store['browser-cleanup.json'] = dict(closed=False)
            with self.assertRaises(RuntimeError):
                self.session.settle(self.folder)
            connect.assert_not_called()
            self.store['browser-cleanup.json'] = self.previous
            with self.assertRaises(RuntimeError):
                self.session.settle(self.folder)
            connect.assert_called_once()

    def test_original_owner_and_settlement_authorization_before_receiving(self):
        with patch.object(self.session,'settlement_access',return_value=self.binding):
            self.port.research.get.return_value = {'body':dict(id='different')}
            with self.assertRaises(PermissionError):
                self.session.drain_receipts(self.folder,self.port,[self.job],[self.job],self.binding)
            self.port.dispatch.receive.assert_not_called()

    def test_disconnect_and_stop_keep_outstanding_record(self):
        with patch.object(self.session,'settlement_access',return_value=self.binding):
            self.port.dispatch.receive.side_effect = RuntimeError('connection lost')
            with self.assertRaisesRegex(RuntimeError, 'connection lost'):
                self.session.drain_receipts(self.folder,self.port,[self.job],[self.job],self.binding)
            self.assertEqual(self.store['checkpoint.json']['inflight'], ['job'])
            (self.folder/'STOP').touch()
            self.port.research.brain.simulation_poll_wait.return_value = 200
            self.session.drain_receipts(self.folder,self.port,[self.job],[self.job],self.binding)
        self.port.dispatch.receive.assert_called_once()
        self.assertEqual(self.job['state'],'running')
        self.assertEqual(self.store['checkpoint.json']['inflight'], ['job'])

    def test_cutoff_and_stop_signal_are_read_from_the_active_task(self):
        task = dict(self.binding, kind='trial', end=at(100))
        runtime = Mock()
        runtime.load.return_value = {'A':{}}
        with patch('brain_v5_runtime.current_trial',return_value=task) as access, \
                patch.dict('sys.modules', wq_runtime=runtime), patch('time.time',return_value=1700000000):
            with self.assertRaises(PermissionError):
                self.session.settlement_access(self.folder)
            task['end'] = at(-1)
            self.assertEqual(self.session.settlement_access(self.folder),self.binding)
            access.assert_called_with(self.folder,'settle')
            runtime.quota.assert_called_once_with('A')
            runtime.load.return_value = {'A':dict(hold='pause')}
            with self.assertRaises(PermissionError):
                self.session.settlement_access(self.folder)
            runtime.load.return_value = {'A':{}}
            (self.folder/'STOP').touch()
            with self.assertRaises(PermissionError):
                self.session.settlement_access(self.folder)


class Stop(unittest.TestCase):
    def test_only_hard_stop_limits_recovery_and_keeps_the_original_flight(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            saved = {}
            view = dict(inflight=["accepted"], queued=["waiting"])
            now = 2_000_000_000
            self.assertFalse(trial.pause_inflight(folder, view, saved.__setitem__, now))
            stop = folder / "STOP"
            stop.touch()
            when = stop.stat().st_mtime
            self.assertFalse(trial.pause_inflight(folder, view, saved.__setitem__, when + 89))
            self.assertFalse(trial.pause_inflight(folder, dict(inflight=[]), saved.__setitem__, when + 90))
            self.assertFalse(saved)
            self.assertTrue(trial.pause_inflight(folder, view, saved.__setitem__, when + 90))
            self.assertEqual(saved, {"checkpoint.json": dict(view, phase="paused", pauseReason="stop")})
            self.assertEqual(view, dict(inflight=["accepted"], queued=["waiting"]))
            self.assertTrue(stop.is_file())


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

    def test_summary_sensitivity_keeps_daily_reference_amounts(self):
        idx = pd.date_range("2020-01-01", periods=600)
        x = pd.Series(np.arange(600) % 7, index=idx)
        _, d = trial.attribution(2*x + 1, {"a": x})
        original = d["reproduced"]
        pnl = original - 10
        d["totals"] = trial.compare_platform(d, pnl)
        self.assertAlmostEqual(d["totals"]["dailyMinusIS"], 610)
        self.assertAlmostEqual(d["totals"]["residualAtIS"], -10)
        self.assertTrue(d["totals"]["signChanged"])
        self.assertIn("方向随口径改变", trial.account_text("多高空低", {"a": "交易甲"}, d))
        self.assertEqual(d["reproduced"], original)
        self.assertFalse(trial.compare_platform(d, d["total"])["signChanged"])
        self.assertIsNone(trial.compare_platform(d, None))
        self.assertIsNone(trial.compare_platform(d, float("nan")))

    def test_period_decomposition_does_not_imply_fitted_residual(self):
        x = pd.Series(np.arange(20), index=pd.date_range("2020-01-01", periods=20))
        _, d = trial.attribution(x, {})
        d["totals"] = trial.compare_platform(d, 0)
        self.assertEqual(d["totals"], {"platformIS": 0, "dailyMinusIS": 190})
        note = trial.account_text("多高空低", {}, d)
        self.assertIn("平台 IS 汇总 0", note)
        self.assertNotIn("余差", note)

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


class TestPeriodAttribution(unittest.TestCase):
    def setUp(self):
        self.idx = pd.date_range("2017-01-01", periods=700)
        self.a = pd.Series(np.arange(700) % 13, index=self.idx)
        self.b = pd.Series(np.arange(700) % 19, index=self.idx)
        self.y = 2*self.a - 3*self.b + 5
        self.test = dict(startDate=str(self.idx[500].date()), pnl=120.)

    def estimate(self, target, refs, info=None):
        daily, detail = trial.attribution(target, refs)
        return trial.test_breakdown(daily, detail, info or self.test)

    def test_cut_is_inclusive_and_uses_preceding_common_dates_only(self):
        info = self.estimate(self.y, {"a":self.a,"b":self.b})
        self.assertEqual((info["fitDays"],info["days"],info["matched"]), (500,200,200))
        self.assertEqual(info["fitEnd"], str(self.idx[499].date()))
        self.assertEqual(info["first"], self.test["startDate"])
        self.assertAlmostEqual(info["components"]["a"], 2*self.a.iloc[500:].sum())
        self.assertAlmostEqual(info["components"]["b"], -3*self.b.iloc[500:].sum())
        self.assertAlmostEqual(info["residual"], 1000.)
        self.assertEqual(info["dailyMinusTest"], self.y.iloc[500:].sum()-120.)

    def test_test_changes_do_not_move_prefit_weights(self):
        target = self.y.copy()
        target.iloc[500:] += 10*self.a.iloc[500:]
        info = self.estimate(target, {"a":self.a,"b":self.b})
        self.assertAlmostEqual(info["slopes"]["a"], 2.)
        self.assertAlmostEqual(info["slopes"]["b"], -3.)
        self.assertGreater(info["withFullSlopes"]["a"], info["components"]["a"])
        self.assertAlmostEqual(info["total"], info["residual"]+sum(info["components"].values()))

    def test_unmatched_test_pnl_stays_in_residual(self):
        info = self.estimate(self.y, {"a":self.a.iloc[:-20], "b":self.b})
        self.assertEqual(info["matched"], 180)
        self.assertAlmostEqual(info["residual"], 180*5+self.y.iloc[-20:].sum())

    def test_partial_training_history_is_not_padded(self):
        self.assertIsNone(self.estimate(self.y, {"a":self.a.iloc[1:]}))

    def test_full_rank_may_depend_on_the_test_window(self):
        b = self.b.copy()
        b.iloc[:500] = self.a.iloc[:500]
        daily, detail = trial.attribution(self.y, {"a":self.a, "b":b})
        self.assertTrue(detail["components"])
        self.assertIsNone(trial.test_breakdown(daily, detail, self.test))

    def test_absent_test_reference_or_boundary(self):
        self.assertIsNone(self.estimate(self.y, {"a":self.a.iloc[:500]}))
        daily, detail = trial.attribution(self.y, {"a":self.a})
        self.assertIsNone(trial.test_breakdown(daily, detail, None))
        self.assertIsNone(trial.test_breakdown(daily, detail, {"pnl":3}))
        self.assertIsNone(self.estimate(self.y, {}))

    def test_test_totals_are_optional_and_zero_is_valid(self):
        for value in (None, float("nan"), 0):
            info = self.estimate(self.y, {"a":self.a}, dict(self.test, pnl=value))
            self.assertEqual("platformTest" in info, value==0)
            if value==0:
                self.assertEqual(info["dailyMinusTest"], info["total"])

    def test_text_refers_to_full_component_order(self):
        daily, detail = trial.attribution(self.y, {"b":self.b,"a":self.a})
        point = trial.test_breakdown(daily, detail, self.test)
        point["components"] = dict(reversed(list(point["components"].items())))
        detail["testBreakdown"] = point
        note = trial.account_text("按两项信号排序", {"b":"乙", "a":"甲"}, detail)
        terms = "、".join(f"{point['components'][k]:+,.0f}" for k in ("b","a"))
        self.assertIn("各参照按上文顺序贡献 "+terms, note)


class TrialIntegration(unittest.TestCase):
    def test_three_slot_trial_counts_outstanding_work_before_refilling(self):
        from brain_v5_session import worker
        from brain_idea_opening import write
        with TemporaryDirectory(prefix="alpha-idea-v5-r2-A-") as tmp:
            folder = Path(tmp)
            write(folder / "slot-allocation.json", {"slots":3, "pipeline":"V5"})
            api = worker(folder)
            jobs = [dict(id=str(i), state="planned") for i in range(6)]
            jobs[0]["state"] = "running"
            jobs[1]["state"] = "awaiting_detail"

            def accept(job, batch):
                job["state"] = "running"

            with patch.object(api.dispatch, "send", side_effect=accept) as send, \
                    patch.object(api, "check_health", return_value={"pauseSimulations":False}):
                api.fill_slots(jobs, None, None, 4, float("inf"))
                self.assertEqual(send.call_count, 1)
                api.fill_slots(jobs, None, None, 3, float("inf"))
                self.assertEqual(send.call_count, 1)
                jobs[0]["state"] = "complete"
                jobs[1]["state"] = "unresolved"
                api.fill_slots(jobs, None, None, 3, float("inf"))
                self.assertEqual(send.call_count, 2)
                self.assertEqual(sum(j["state"] in api.ACTIVE for j in jobs), 3)

    def test_reconcile_pages_in_the_account_timezone_and_match_in_absolute_time(self):
        from brain_v5_session import worker
        for month, hour, zone in [(1, 7, "-05:00"), (7, 8, "-04:00")]:
            with self.subTest(month=month), TemporaryDirectory(prefix="alpha-idea-v5-r2-A-") as tmp:
                api = worker(Path(tmp))
                day = f"2026-{month:02d}-10T"
                local = day + f"{hour:02d}:"
                job = dict(id="one", state="running", dispatchCommand="sample", request={"key":"new"},
                           requestStartedAt=day + "12:01:02.100000+00:00")
                first = [dict(id=f"other{i}", key="other", dateCreated=local+"05:05"+zone)
                         for i in range(100)]
                pages = [dict(body=dict(results=first, next=True)),
                         dict(body=dict(results=[dict(id="match", key="new", dateCreated=local+"01:05"+zone),
                                                 dict(id="prior", key="new", dateCreated=local+"01:01"+zone)],
                                        next=True))]
                with patch.object(api.research,"get", side_effect=pages) as get, \
                        patch.object(api.research,"request_key",side_effect=lambda x:x["key"]), \
                        patch.object(api.research,"actual_key",side_effect=lambda x:x["key"]):
                    api.dispatch.reconcile(job,[job])
                self.assertEqual(get.call_count, 2)
                self.assertIn("offset=100", get.call_args.args[0])
                window = job["reconciliation"]
                self.assertEqual(window["matches"], ["match"])
                self.assertEqual(window["rows"], 102)
                self.assertEqual(window["cutoff"], local+"01:02"+zone)
                self.assertEqual(window["earliest"], local+"01:01"+zone)
                self.assertEqual(window["latest"], local+"05:05"+zone)
                self.assertEqual((job["state"],job["alpha"]), ("awaiting_detail","match"))

    def test_whole_second_match_is_evidence_only(self):
        from brain_v5_session import worker
        with TemporaryDirectory(prefix="alpha-idea-v5-r2-A-") as tmp:
            api = worker(Path(tmp))
            job = dict(id="one", state="running", dispatchCommand="sample", request={},
                       requestStartedAt="2026-07-10T12:01:02.100000+00:00")
            visible = {"possible": dict(id="possible", dateCreated="2026-07-10T08:01:02-04:00")}
            with patch.object(api.research, "account", return_value=visible), \
                    patch.object(api.research, "request_key", return_value="key"), \
                    patch.object(api.research, "actual_key", return_value="key"):
                api.dispatch.reconcile(job,[job])
            self.assertEqual(job["reconciliation"]["sameSecond"], ["possible"])
            self.assertEqual(job["reconciliation"]["matches"], [])
            self.assertEqual(job["state"], "running")
            self.assertNotIn("alpha", job)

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
            write(folder / "slot-allocation.json", {"slots":3, "pipeline":"V5"})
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
    def test_reconnect_keeps_forecast_universe_and_checks_new_names_for_duplicates(self):
        from types import SimpleNamespace
        import brain_idea_search as search
        from brain_idea_opening import read
        dates = pd.bdate_range("2020-01-01", "2023-01-06").strftime("%Y-%m-%d")
        rng = np.random.default_rng(17)
        curves = {k:pd.Series(rng.normal(size=len(dates)), index=dates) for k in "abcd"}
        sources = [dict(alpha=k, ops=2, turnover=.08, sr=2., series=curves[k].loc[:"2022-12-30"])
                   for k in "ab"]
        data = SimpleNamespace(series=curves.__getitem__)
        api = SimpleNamespace(actual_key=lambda item:item["id"], BASE_SETTINGS={})
        provenance = {"c":dict(path="sample/c.json", method="daily-pnl")}
        policy = SimpleNamespace(tools=SimpleNamespace(evidence=data, PNL_SOURCES=provenance))
        trial = dict(cycle=2, version="v", executor="owner", ticket="87654321")
        current = [dict(id="c")]
        with TemporaryDirectory() as tmp, patch.object(search, "current_trial", return_value=trial), \
                patch.object(search,"curve",side_effect=curves.__contains__), \
                patch.object(search,"policy",return_value=policy), \
                patch.object(search,"reference",return_value=(current, [])), \
                patch.object(search,"controls",return_value=sources) as controls:
            folder = Path(tmp)
            history = {k:dict(id=k) for k in "ab"}
            plan = dict(dimensions=[2])
            before = search.Search(folder, api, history, plan)
            opening = read(folder / "development.json")
            self.assertEqual(read(folder / "pnl-sources.json")[0]["sources"], provenance)
            self.assertEqual(opening["comparisonUniverse"], {"c":"submitted"})
            self.assertTrue(before.pool)
            current.append(dict(id="d"))
            after = search.Search(folder, api, history, plan)
            self.assertEqual(controls.call_count, 1)
            self.assertEqual(before.pool, after.pool)
            self.assertNotIn("d", before.seen)
            self.assertIn("d", after.seen)
            self.assertEqual(read(folder / "development.json"), opening)
            curves.pop("c")
            with self.assertRaisesRegex(ValueError, "Missing original comparison"):
                search.Search(folder, api, history, plan)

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


class DailySourceProvenance(unittest.TestCase):
    def test_original_and_reconnected_curve(self):
        from brain_idea_search import record_sources, read
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "pnl-sources.json"
            prior = dict(path="old/daily-pnl/sample.json", method="daily-pnl")
            later = dict(prior, path="new/daily-pnl/sample.json")
            extra = dict(path="components/new-pnl.json", method="difference")
            record_sources(root, {"sample": prior})
            record_sources(root, {"sample": prior})
            record_sources(root, {"sample": later, "new": extra})
            record_sources(root, {"new": extra})
            records = read(path)
            self.assertEqual([r["sources"] for r in records],
                             [{"sample": prior}, {"sample": later, "new": extra}])
            self.assertTrue(all(datetime.fromisoformat(r["at"]).tzinfo for r in records))

    def test_no_records_for_unused_curves(self):
        from brain_idea_search import record_sources
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            record_sources(root, {})
            self.assertFalse((root / "pnl-sources.json").exists())


if __name__ == "__main__":
    unittest.main()
