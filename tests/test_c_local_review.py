"""Synthetic coverage for C's local review suspension and separator check."""

from datetime import date, timedelta
from pathlib import Path
import sys
from unittest import TestCase, main
from unittest.mock import patch


THEME = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(THEME / "run"), str(THEME / "tests")]

import theme_c_session as circuit
from theme_c_queued_review import known_conflict
from theme_c_review_reads import Read, ev
from theme_c_transport import read, stamp, write
import test_theme_c_session as base


def curve(start, count):
    return {(start + timedelta(days=i)).isoformat(): float((i * 13) % 227) for i in range(count)}


class PairTests(TestCase):
    def test_complete_shared_curves_and_directional_exception(self):
        left = base.detail("candidate", "field_a", base.settings(), sharpe=1.2)
        right = base.detail("peer", "field_b", base.settings(), sharpe=1.2)
        data = curve(date(2021, 1, 1), 650)
        curves = {"candidate": data, "peer": data}
        against = (("reserve", [right]),)
        evidence = known_conflict(left, against, curves.__getitem__)
        self.assertEqual((evidence["days"], evidence["r"], evidence["allowed"]), (650, 1, False))
        right["is"]["sharpe"] = 1.5
        self.assertIsNone(known_conflict(left, against, curves.__getitem__))
        self.assertFalse(known_conflict(left, (("submitted", [right]),), curves.__getitem__)["allowed"])
        left["is"]["sharpe"] = 1.8
        self.assertIsNone(known_conflict(left, (("submitted", [right]),), curves.__getitem__))
        right["settings"]["universe"] = "another-universe"
        self.assertFalse(known_conflict(left, against, curves.__getitem__)["allowed"])
        right["is"]["sharpe"] = None
        self.assertIsNone(known_conflict(left, against, curves.__getitem__))

    def test_minimum_overlap_submitted_window_and_unknown_curves(self):
        left = base.detail("candidate", "field_a", base.settings())
        right = base.detail("peer", "field_b", base.settings())
        old = curve(date(2017, 1, 1), 600)
        usable = curve(date(2021, 1, 1), 500)
        data = {"candidate": old | usable, "peer": old | usable}
        result = known_conflict(left, (("submitted", [right]),), data.__getitem__)
        self.assertEqual((result["days"], result["start"]), (500, "2021-01-01"))
        data["peer"].pop(max(usable))
        self.assertIsNone(known_conflict(left, (("submitted", [right]),), data.__getitem__))
        self.assertEqual(known_conflict(left, (("reserve", [right]),), data.__getitem__)["days"], 1099)
        data["peer"] = {d: 1.0 for d in usable}
        self.assertIsNone(known_conflict(left, (("reserve", [right]),), data.__getitem__))
        del data["peer"]
        self.assertIsNone(known_conflict(left, (("reserve", [right]),), data.__getitem__))

    def test_separator_points_to_second_token_and_preserves_valid_shapes(self):
        negatives = {"x=rank(close);;x": "empty_statement:1:15",
                     "x=rank(close);\n  ;x": "empty_statement:2:3",
                     "x=rank(close); ; ;x": "empty_statement:1:16"}
        for code, reason in negatives.items():
            with self.subTest(code=code):
                self.assertEqual(circuit.c.scoped_issue({"regular": code}, {}), reason)
        for code in ("rank(close);", "x=rank(close);\ny=rank(open); x+y",
                     'x="a;;b"; x', "x='a; ;b'; x", "x=group_rank(close,industry); x"):
            with self.subTest(code=code):
                self.assertIsNone(circuit.c.scoped_issue({"regular": code}, {}))


class PipelineTests(TestCase):
    setUp = base.PipelineTests.setUp
    new_session = base.PipelineTests.new_session
    advance = base.PipelineTests.advance
    gate = base.PipelineTests.gate
    step = base.PipelineTests.step
    until = base.PipelineTests.until
    counted = base.PipelineTests.counted
    posts = base.PipelineTests.posts

    def test_holds_only_current_conflict_and_resumes_after_removal(self):
        self.api.same_curve["alpha-1"] = "other-regional"
        full, prod = ev.path("alpha-1", "check"), ev.path("alpha-1", ev.PROD)
        original = self.api.request
        released = False

        def request(ident, method, path, body=None):
            reply = original(ident, method, path, body)
            if path == prod and not released:
                reply["body"] = ""
            return reply

        self.enterContext(patch.object(self.api, "request", request))
        write(self.folder / "proposals.json", [base.proposal("one"), base.proposal("two", "USA")])
        self.until(lambda: (read(self.folder / "review-blockers.json", {}).get("alpha-1") or {})
                   .get("coexistence") is not None)
        self.assertEqual(self.session.jobs[0]["stage"], "prod")
        blocker = read(self.folder / "review-blockers.json")["alpha-1"]["coexistence"]
        self.assertEqual(blocker["against"], "other-regional")
        before = [call for call in self.api.calls if call[3] in (full, prod)]
        self.until(lambda: self.session.jobs[1].get("stage") == "admitted")
        for _ in range(130):
            self.step()
        self.assertEqual([call for call in self.api.calls if call[3] in (full, prod)], before)
        self.assertEqual(len(self.posts()), 2)
        self.assertEqual(self.session.queued_review.reads.attempts["check", "alpha-1"], 1)
        self.assertEqual([p["alpha"] for p in self.counted()], ["alpha-2"])
        with circuit.bank.reserve_transaction():
            write(self.reserve.regional, self.foreign[1:])
        released = True
        self.until(lambda: self.session.jobs[0].get("stage") == "admitted")
        self.assertEqual({p["alpha"] for p in self.counted()}, {"alpha-1", "alpha-2"})
        report = read(self.folder / "admission-alpha-1.json")
        self.assertEqual({p["against"] for p in report["pairs"]}, {"submitted", "alpha-2"})

    def test_future_or_foreign_reserve_does_not_suspend_candidate(self):
        self.api.same_curve["alpha-1"] = "foreign-regional"
        future = self.foreign[0]
        future["reserveAdmission"]["asOf"] = stamp(base.BASE + 500)
        self.api.same_curve[future["alpha"]] = "foreign-regional"
        original = self.api.request

        def request(ident, method, path, body=None):
            reply = original(ident, method, path, body)
            if path == ev.path("alpha-1", ev.PROD):
                reply["body"] = ""
            return reply

        self.enterContext(patch.object(self.api, "request", request))
        write(self.reserve.regional, self.foreign)
        source = original("fixture-curve", "GET", Read("curve", "foreign-regional").path)
        local_folder = self.folder / "daily-pnl"
        local_folder.mkdir()
        write(local_folder / "foreign-regional.json", source)
        write(self.folder / "proposals.json", [base.proposal("one")])
        review = self.session.queued_review
        self.until(lambda: {"alpha-1", "other-regional"} <= review.curves.keys())
        self.assertEqual(review.curve("foreign-regional"), review.curve("alpha-1"))
        self.assertFalse(review.local_conflicts(self.session.pending()))
        self.assertTrue(any(call[3] == ev.path("alpha-1", ev.PROD) for call in self.api.calls))
        future["reserveAdmission"]["asOf"] = stamp(self.time - 1)
        with circuit.bank.reserve_transaction():
            write(self.reserve.regional, self.foreign)
        self.assertEqual(review.local_conflicts(self.session.pending())["alpha-1"]["against"], "other-regional")

    def test_global_cooldown_remains_in_force_for_other_advisor_reads(self):
        scheduler = self.session.queued_review.reads
        origin = Read("check", "one")
        other = Read("prod", "two")
        scheduler.record(origin, dict(status=503, at=stamp(self.time),
                                      headers={"retry-after": "95"}), self.time)
        self.assertIsNone(scheduler.pick({other: self.time}, self.time + 94))
        self.assertEqual(scheduler.pick({other: self.time}, self.time + 95), other)

    def test_bad_separator_is_terminal_before_any_simulation_dispatch(self):
        bad = base.proposal("bad")
        bad["request"]["regular"] = "temp=rank(field_bad);\n ;temp"
        write(self.folder / "proposals.json", [bad])
        self.until(lambda: self.session.jobs and self.session.jobs[0]["state"] == "rejected")
        self.assertEqual(self.session.jobs[0]["reason"], "empty_statement:2:2")
        self.assertEqual(self.posts(), [])


if __name__ == "__main__":
    main(verbosity=2)
