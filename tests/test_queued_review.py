"""Synthetic regressions for the C integrated review path."""

from datetime import datetime, timezone
from email.utils import format_datetime
from unittest import TestCase, main
from unittest.mock import patch

import test_theme_c_session as base
from theme_c_review_reads import Read, ReviewReads, curve_path, ev, platform_next, verify_original
from theme_c_transport import instant, read, stamp, write


class ReadTests(TestCase):
    def test_empty_curve_only_delays_its_own_request_across_restart(self):
        waiting, other, check = Read("curve", "waiting"), Read("curve", "other", 1), Read("check", "alpha")
        reply = dict(at=stamp(100), status=200, headers={"retry-after": "90"})
        queue = ReviewReads([dict(kind="curve", alpha="waiting", receipt=reply, observed=100)])
        offered = {waiting: 100, other: 100, check: 100}
        self.assertEqual(queue.pick(offered, 101), check)
        queue.record(check, dict(at=stamp(101), status=200), 101)
        self.assertEqual(queue.pick(offered, 102), other)
        self.assertEqual(queue.pick({waiting: 100}, 189), None)
        self.assertEqual(queue.pick({waiting: 100}, 190), waiting)
        self.assertEqual(queue.ready_at(Read("check", "next"), 100), 161)
        self.assertEqual(queue.ready_at(check, 100), 221)

    def test_http_date_throttle_is_global_and_persists(self):
        check, curve = Read("check", "one"), Read("curve", "two")
        target = format_datetime(datetime.fromtimestamp(200, timezone.utc), usegmt=True)
        event = dict(kind="check", alpha="one", observed=100,
                     receipt=dict(at=stamp(100), status=429, headers={"retry-after": target}))
        queue = ReviewReads([event])
        self.assertIsNone(queue.pick({curve: 100}, 199))
        self.assertEqual(queue.pick({curve: 100}, 200), curve)
        self.assertEqual(queue.ready_at(check, 100), 220)

    def test_exact_id_freshness_diversity_and_fail_are_required(self):
        alpha, now = "actual", base.BASE
        claimed = stamp(now - 60)
        job = dict(alpha=alpha, completedAt=stamp(now - 20))
        direct = dict(at=stamp(now), path=ev.path(alpha, ev.PROD), status=200,
                      body=dict(schema=dict(name="prodCorrelation"), max=.19))
        full = dict(at=stamp(now - 2), path=ev.path(alpha, "check"), status=200,
                    body={"is": dict(checks=base.CHECKS + [dict(name=ev.PROD, result="PENDING")])})
        self.assertEqual(platform_next(dict(job, checks=[direct]), claimed, now), "check")
        self.assertEqual(platform_next(dict(job, checks=[full, direct]), claimed, now), "admit")
        with self.assertRaisesRegex(ValueError, "outside the current run"):
            platform_next(dict(job, checks=[dict(full, at=stamp(now - 21)), direct]), claimed, now)
        with self.assertRaisesRegex(ValueError, "another Alpha"):
            platform_next(dict(job, checks=[full, dict(direct, body=dict(direct["body"], id="wrong"))]),
                          claimed, now)
        no_diversity = {"is": dict(checks=[c for c in base.CHECKS if c["name"] != "DATA_DIVERSITY"])}
        self.assertEqual(platform_next(dict(job, checks=[dict(full, body=no_diversity), direct]),
                                       claimed, now), "check")
        failed = {"is": dict(checks=base.CHECKS + [dict(name=ev.SELF, result="FAIL")])}
        with self.assertRaisesRegex(ValueError, "Platform check failed"):
            platform_next(dict(job, checks=[dict(full, body=failed), direct]), claimed, now)


class PipelineRegression(TestCase):
    setUp = base.PipelineTests.setUp
    new_session = base.PipelineTests.new_session
    advance = base.PipelineTests.advance
    gate = base.PipelineTests.gate
    step = base.PipelineTests.step
    until = base.PipelineTests.until
    counted = base.PipelineTests.counted

    def route_response(self, path, limit=None, retry="75", status=200):
        original = self.api.request
        empty_calls = []

        def request(ident, method, request_path, body=None):
            if request_path == path and (limit is None or len(empty_calls) < limit):
                empty_calls.append(self.time)
                self.api.calls.append((self.time, ident, method, request_path, body))
                result = self.api.response(path, "", status=status, **{"retry-after": retry})
                self.api.commands[ident] = result
                return result
            return original(ident, method, request_path, body)

        self.enterContext(patch.object(self.api, "request", request))
        return empty_calls

    def test_reference_backoff_does_not_block_full_checks_or_other_curves(self):
        path = curve_path("other-regional")
        empty = self.route_response(path, limit=2)
        write(self.folder / "proposals.json", [base.proposal("one"), base.proposal("two", role="control")])
        self.until(lambda: self.session.jobs[0].get("stage") == "admitted")
        [job] = [job for job in self.session.jobs if job["role"] == "candidate"]
        [check] = [call[0] for call in self.api.calls if call[3] == ev.path(job["alpha"], "check")]
        ref = [call[0] for call in self.api.calls if call[3] == path]
        self.assertEqual(len(ref), 3)
        self.assertGreaterEqual(ref[1] - ref[0], 75)
        self.assertGreaterEqual(ref[2] - ref[1], 75)
        self.assertLess(check, ref[2])
        self.assertLess(instant(job["platformReadyAt"]), ref[2])
        self.assertTrue(any(empty[0] < call[0] < empty[1] and call[3] == curve_path("submitted")
                            for call in self.api.calls))
        self.assertEqual(len(self.counted()), 1)
        print("fixture A, seconds from launch:",
              dict(quality=instant(job["completedAt"])-base.BASE, firstCheck=check-base.BASE,
                   platformReady=instant(job["platformReadyAt"])-base.BASE,
                   lastReference=ref[-1]-base.BASE, admitted=instant(job["admission"]["at"])-base.BASE))

    def test_never_available_regional_curve_does_not_block_another_market(self):
        empty = self.route_response(curve_path("other-regional"), retry="1")
        write(self.folder / "proposals.json", [base.proposal("regional"), base.proposal("usa", "USA")])
        self.until(lambda: self.session.jobs[1].get("stage") == "admitted")
        first, second = self.session.jobs
        self.assertEqual(first["stage"], "admit")
        self.assertGreaterEqual(len(empty), 2)
        self.assertGreaterEqual(empty[1] - empty[0], 30)
        persisted = read(self.folder / "review-blockers.json")
        self.assertIn("other-regional", persisted[first["alpha"]]["missing"])
        self.assertEqual([p["alpha"] for p in self.counted()], [second["alpha"]])
        self.time = instant(base.TRIAL["end"])
        self.assertFalse(self.step())
        self.assertEqual(first["stage"], "expired")
        self.assertEqual(read(self.reserve.regional), self.foreign)

    def test_full_check_can_resolve_while_direct_prod_remains_empty(self):
        full = ev.path("alpha-1", "check")
        direct = ev.path("alpha-1", ev.PROD)
        empty = self.route_response(direct, retry="1")
        original = self.api.request
        full_times = []

        def request(ident, method, path, body=None):
            reply = original(ident, method, path, body)
            if path == full:
                full_times.append(self.time)
                if len(full_times) == 2:
                    reply["body"] = {"is": dict(checks=base.CHECKS + [dict(name=ev.PROD, result="PASS")])}
            return reply

        self.enterContext(patch.object(self.api, "request", request))
        write(self.folder / "proposals.json", [base.proposal("one")])
        self.until(lambda: self.session.jobs[0].get("stage") == "admitted")
        self.assertEqual(len(full_times), 2)
        self.assertGreaterEqual(full_times[1] - full_times[0], 120)
        self.assertTrue(all(full_times[0] < at < full_times[1] for at in empty))
        self.assertTrue(empty)
        [job] = self.session.jobs
        self.assertEqual(job["advisorEvidence"]["direct"], {})
        self.assertEqual(len(self.counted()), 1)

    def test_new_peer_is_read_and_compared_inside_actual_isolated_admission(self):
        original = self.reserve.admit
        injected = []
        name = "arrived-during-review"
        self.api.same_curve["alpha-1"] = name
        self.api.details[name] = base.detail(name, "new_independent_formula", base.settings())
        self.route_response(curve_path(name), limit=1)

        def admit(*args):
            if not injected:
                row = dict(alpha=name, detail=self.api.details[name],
                           reserveAdmission=dict(active=True, asOf=stamp(self.time - 1)))
                with base.session.bank.reserve_transaction():
                    write(self.reserve.regional, self.foreign + [row])
                injected.append(row)
            return original(*args)

        self.enterContext(patch.object(self.reserve, "admit", admit))
        write(self.folder / "proposals.json", [base.proposal("one")])
        self.until(lambda: self.session.jobs[0].get("stage") == "rejected")
        [job] = self.session.jobs
        report = read(self.folder / ("admission-" + job["alpha"] + ".json"))
        self.assertEqual(report["status"], "conflict")
        pair = next(p for p in report["pairs"] if p["against"] == name)
        self.assertFalse(pair["allowed"])
        self.assertEqual(read(self.reserve.regional), self.foreign + injected)
        self.assertEqual(self.counted(), [])

    def test_valid_archive_is_usable_for_references_and_corruption_is_not(self):
        ref = curve_path("submitted")
        original = self.api.request
        sample = original("archive", "GET", ref)
        self.api.calls.clear()
        path = self.folder / "prior-submitted.json"
        write(path, sample)
        _, metadata = verify_original(path, "submitted")
        relative = path.relative_to(self.root).as_posix()
        manifest = self.folder / "source-manifest.json"
        write(manifest, dict(entries={"submitted": dict(metadata, file=relative)}))
        write(self.folder / "reference-cache.json", dict(manifest=manifest.relative_to(self.root).as_posix()))
        self.session = self.new_session()
        write(self.folder / "proposals.json", [base.proposal("one")])
        self.until(lambda: self.session.jobs[0].get("stage") == "admitted")
        self.assertNotIn(ref, [call[3] for call in self.api.calls])
        write(path, dict(sample, at=stamp(base.BASE - 3)))
        self.assertEqual(self.session.queued_review.archive.load("submitted"), {})


if __name__ == "__main__":
    main(verbosity=2)
