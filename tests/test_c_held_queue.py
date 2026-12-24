"""Drive the real C session and ledger with an isolated account and transport."""

from hashlib import sha256
from pathlib import Path
import sys
from unittest import TestCase, main
from unittest.mock import patch


THEME = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(THEME / "run"), str(THEME / "tests")]

import theme_c_session as c
from theme_c_review_reads import Read
from theme_c_transport import read, stamp, write
import test_theme_c_session as base


FULL = Read("check", "alpha-1").path
PROD = Read("prod", "alpha-1").path
FIELD = "/data-fields/backup-field"


class HeldQueueTests(TestCase):
    setUp = base.PipelineTests.setUp
    new_session = base.PipelineTests.new_session
    advance = base.PipelineTests.advance
    gate = base.PipelineTests.gate
    step = base.PipelineTests.step
    until = base.PipelineTests.until
    counted = base.PipelineTests.counted
    posts = base.PipelineTests.posts

    def defer_prod(self, *alphas, retry=0):
        original = self.api.request
        self.release_prod = False
        held_paths = {Read("prod", alpha).path for alpha in alphas}

        def request(ident, method, path, body=None):
            response = original(ident, method, path, body)
            if path in held_paths and not self.release_prod:
                response["body"] = ""
                if retry:
                    response["headers"]["retry-after"] = str(retry)
            return response

        self.enterContext(patch.object(self.api, "request", request))

    def calls(self, *paths):
        return [call for call in self.api.calls if call[3] in paths]

    def held(self, alpha="alpha-1"):
        return read(self.folder / "review-blockers.json", {}).get(alpha, {}).get("coexistence")

    def seed_hold(self, retry=0):
        self.api.same_curve["alpha-1"] = "other-regional"
        self.defer_prod("alpha-1", retry=retry)
        write(self.folder / "proposals.json", [base.proposal("initial")])
        self.until(self.held)
        self.assertEqual(self.session.jobs[0]["stage"], "prod")
        self.assertEqual(self.held()["against"], "other-regional")

    def remove_peer(self):
        with c.bank.reserve_transaction():
            write(self.reserve.regional, self.foreign[1:])

    def test_all_held_releases_research_and_a_backup_can_use_it(self):
        self.seed_hold()
        prior = self.calls(FULL, PROD)
        roster = len([call for call in self.api.calls if "status=ACTIVE" in call[3]])
        research = self.folder / "research-backup.json"
        write(self.folder / "research-requests.json", [dict(id="backup", path=FIELD)])
        for _ in range(180):
            self.step()
        self.assertEqual(self.calls(FULL, PROD), prior)
        self.assertEqual(len([call for call in self.api.calls if "status=ACTIVE" in call[3]]), roster)
        self.assertTrue(self.held())
        self.assertTrue(research.exists(), "All-held queue starved the authorized research request")
        self.assertEqual(len(self.calls(FIELD)), 1)
        request = base.proposal("backup", "USA")
        write(self.folder / "proposals.json", [request])
        self.until(lambda: len(self.posts()) == 2)
        self.until(lambda: self.session.jobs[1].get("stage") == "admitted")
        self.assertEqual(self.calls(FULL, PROD), prior)
        self.assertEqual(self.session.jobs[0]["stage"], "prod")

    def test_already_prepared_backup_does_not_depend_on_research_read(self):
        self.seed_hold()
        write(self.folder / "proposals.json", [base.proposal("prepared", "USA")])
        self.until(lambda: len(self.posts()) == 2)
        self.until(lambda: self.session.jobs[1].get("stage") == "admitted")
        self.assertTrue(self.held())

    def test_two_held_candidates_release_one_history_request(self):
        self.api.same_curve.update({"alpha-1": "other-regional", "alpha-2": "other-regional"})
        self.defer_prod("alpha-1", "alpha-2")
        write(self.folder / "proposals.json", [base.proposal("first"), base.proposal("second")])
        self.until(lambda: self.held() and self.held("alpha-2"))
        prior = len(self.session.queued_review.events)
        market = dict(theme="theme-USA", region="USA", delay=1)
        write(self.folder / "research-requests.json", [dict(id="backup-history", market=market)])
        for _ in range(130):
            self.step()
        record = read(self.folder / "research-backup-history.json", {})
        history_calls = [t for t in self.api.calls if "settings.region=USA" in t[3]]
        self.assertEqual(record.get("status"), "complete", "Two held candidates starved history preparation")
        self.assertEqual(len(history_calls), 1)
        self.assertEqual(len(self.session.queued_review.events), prior)
        self.assertTrue(self.held() and self.held("alpha-2"))

    def test_roster_removal_resumes_same_id_at_original_due(self):
        self.seed_hold(retry=170)
        until = self.session.queued_review.reads.due[("prod", "alpha-1")]
        prior = self.calls(PROD)
        self.assertLess(self.time, until)
        self.remove_peer()
        self.release_prod = True
        self.until(lambda: not self.held())
        while self.time < until:
            self.step()
        self.assertEqual(self.calls(PROD), prior)
        self.until(lambda: self.session.jobs[0].get("stage") == "admitted")
        self.assertGreaterEqual(self.calls(PROD)[-1][0], until)
        checks = self.calls(FULL)
        self.assertTrue(all(b[0] - a[0] >= 120 for a, b in zip(checks, checks[1:])))
        self.assertEqual({p["against"] for p in read(self.folder / "admission-alpha-1.json")["pairs"]},
                         {"submitted"})

    def test_restart_after_drain_uses_current_round_curve_before_advisor(self):
        self.seed_hold()
        self.check_restart()

    def test_restart_with_archive_only_reference_before_advisor(self):
        self.seed_hold()
        local = self.folder / "daily-pnl/other-regional.json"
        archive = self.root / "archived-reference.json"
        archive.write_bytes(local.read_bytes())
        local.unlink()
        manifest = self.root / "reference-manifest.json"
        write(manifest, dict(entries={"other-regional": dict(file=archive.name,
                                                             sha256=sha256(archive.read_bytes()).hexdigest())}))
        write(self.folder / "reference-cache.json", dict(manifest=manifest.name))
        self.check_restart(after_drain=False)

    def check_restart(self, after_drain=True):
        prior = self.calls(FULL, PROD)
        self.release_prod = True
        self.time = self.session.drain + 1 if after_drain else self.session.drain - 100
        self.session = self.new_session()
        self.assertEqual(self.session.jobs[0]["stage"], "prod")
        self.assertFalse(self.session.account_verified)
        for _ in range(6):
            self.step()
        routes = [call[3] for call in self.calls(FULL, PROD)[len(prior):]]
        self.assertEqual(routes, [], "Restart queried an already proved conflict")
        self.assertEqual(self.session.jobs[0]["stage"], "prod")
        self.assertTrue(self.held())

    def test_missing_candidate_curve_does_not_suppress_advisor_retry(self):
        self.check_missing("alpha-1")

    def test_missing_reference_curve_does_not_suppress_advisor_retry(self):
        self.check_missing("other-regional")

    def check_missing(self, absent):
        self.api.same_curve["alpha-1"] = "other-regional"
        self.defer_prod("alpha-1")
        write(self.folder / "proposals.json", [base.proposal("initial")])
        base_request = self.api.request
        route = Read("curve", absent).path

        def request(ident, method, path, body=None):
            response = base_request(ident, method, path, body)
            if path == route:
                response["body"] = {"schema": {"name": "daily-pnl"}, "records": []}
            return response

        with patch.object(self.api, "request", request):
            self.until(lambda: len(self.calls(PROD)) >= 2)
        self.assertFalse(self.held())
        self.assertEqual(self.session.jobs[0]["stage"], "prod")
        self.assertGreaterEqual(self.calls(PROD)[-1][0] - self.calls(PROD)[-2][0], 60)

    def test_same_field_and_pnl_do_not_hold_either_before_admission(self):
        self.remove_peer()
        self.api.same_curve["alpha-2"] = "alpha-1"
        self.defer_prod("alpha-2")
        second_full = Read("check", "alpha-2").path
        original = self.api.request

        def request(ident, method, path, body=None):
            response = original(ident, method, path, body)
            if path == PROD and not self.calls(second_full):
                response["body"] = ""
            return response

        self.enterContext(patch.object(self.api, "request", request))
        first, second = base.proposal("first"), base.proposal("second")
        second["request"]["regular"] = "rank(field_first)"
        second["thesis"] = first["thesis"]
        write(self.folder / "proposals.json", [first, second])
        self.until(lambda: bool(self.calls(second_full)))
        self.assertFalse(self.held("alpha-2"))
        self.until(lambda: self.session.jobs[0].get("stage") == "admitted")
        self.until(lambda: self.held("alpha-2"))
        self.assertEqual(self.held("alpha-2")["against"], "alpha-1")
        self.assertNotIn("alpha-2", {p["alpha"] for p in self.counted()})

    def test_all_held_expires_without_queries(self):
        self.seed_hold()
        n = len(self.api.calls)
        self.time = self.session.drain + 1
        self.session.run()
        self.assertEqual(self.session.jobs[0]["stage"], "expired")
        self.assertEqual(len(self.api.calls), n)
        self.assertEqual(read(self.folder / "checkpoint.json")["pendingAdmissions"], [])

    def test_stop_does_not_restart_held_or_start_research(self):
        self.seed_hold()
        write(self.folder / "research-requests.json", [dict(id="backup", path=FIELD)])
        (self.folder / "STOP").touch()
        n = len(self.api.calls)
        self.session.run()
        self.assertEqual(self.session.jobs[0]["stage"], "stopped")
        self.assertEqual(len(self.api.calls), n)
        self.assertEqual(read(self.folder / "checkpoint.json")["pendingAdmissions"], [])

    def test_main_rejects_bad_separator_and_sends_unchanged_legal_expressions(self):
        inputs = [base.proposal(name, role="control") for name in ("bad", "valid", "trailing")]
        inputs[0]["request"]["regular"] = "v=rank(field_bad);\n ;v"
        inputs[1]["request"]["regular"] = "v=rank(field_valid);\nw=rank(field_valid); v+w"
        inputs[2]["request"]["regular"] = "rank(field_trailing);"
        write(self.folder / "proposals.json", inputs)
        fixture = self.api
        lifecycle = []

        class Transport:
            def __init__(self, folder):
                assert folder == self_folder

            def start(self, binding, stop):
                assert binding == base.BINDING and not stop()
                lifecycle.append("start")

            def close(self, deadline):
                lifecycle.append("close")
                write(self_folder / "browser-cleanup.json", dict(closed=True, remaining=0, at=stamp(self_clock())))

            available = staticmethod(fixture.available)
            request = staticmethod(fixture.request)
            receipt = staticmethod(fixture.receipt)

        self_folder = self.folder
        self_clock = lambda: self.time
        session_type = type(self.session)
        with (patch.object(c, "FileRunner", Transport), patch.object(c, "ROOT", self.root),
              patch.object(c, "Session", side_effect=lambda f, t, b, a, r:
                           session_type(f, t, b, a, r, clock=self_clock, sleep=self.advance)),
              patch.object(c.wq_runtime, "load", return_value={"C": {"active": base.TRIAL, "history": []}})):
            c.main(self.folder)
        self.assertEqual(lifecycle, ["start", "close"])
        self.assertEqual([p[4]["regular"] for p in self.posts()], [p["request"]["regular"] for p in inputs[1:]])
        outcomes = read(self.folder / "results-state.json")
        self.assertEqual(outcomes[0]["reason"], "empty_statement:2:2")
        self.assertEqual([o["stage"] for o in outcomes[1:]], ["control", "control"])
        self.assertIn("dispatch", self.actions)
        self.assertIn("settle", self.actions)


if __name__ == "__main__":
    main(verbosity=2)
