"""Offline C adapter tests with fabricated receipts and an injected gate."""
from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch


PIPELINE = Path(__file__).resolve().parents[1]
ROOT = next(p for p in PIPELINE.parents if (p / "research-runtime" / "run").is_dir())
sys.path[:0] = [str(PIPELINE / "run"), str(ROOT / "pipelines" / "theme" / "run")]

import theme_c as c


OBSERVED = "2025-01-10T14:00:00Z"
START = "2025-01-10T14:02:00Z"
END = "2025-01-10T14:06:00Z"
IDENTITY = dict(cycle=1, version="fixture-version", executor="fixture-executor")
REGULAR = dict(id="regular-theme", name="Regular fixture", startDate="2025-01-10",
               endDate="2025-01-11", powerPool=False, multiplier=1.2,
               requirements="Delay-1 Alphas in the KOR or TWN regions.")
POOL = dict(id="pool-theme", name="Power Pool fixture", startDate="2025-01-10",
            endDate="2025-01-10", powerPool=True, multiplier=1.4,
            requirements="<p>a Power Pool Alpha must meet all of the following:</p> ASI region, Delay 1")


def catalog():
    return dict(path="/users/self/themes", status=200, at=OBSERVED, body=[REGULAR, POOL],
                headers={"location": None, "retry-after": None})


def choices():
    def equity(rows):
        return dict(instrumentType=dict(EQUITY=dict(region=rows)))
    return dict(delay=equity({r: [{"value": 1}] for r in ("KOR", "ASI")}),
                universe=equity(dict(KOR=[{"value": "TOP600"}], ASI=[{"value": "MINVOL1M"}])))


def match(result, *ids):
    return dict(name="MATCHES_THEMES", result=result, themes=[dict(id=i) for i in ids])


def request(region="KOR", universe="TOP600"):
    return dict(type="REGULAR", regular="fixture_field", settings=dict(
        region=region, delay=1, universe=universe, instrumentType="EQUITY", simulationMode="FULL"))


def candidate(name="job-1"):
    return dict(id=name, role="candidate", request=request(),
                thesis=dict(observations=[dict(fields=["fixture_field"], meaning="Example observation")]))


class ThemeTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.authorize = self.enterContext(patch.object(c, "authorize", return_value=IDENTITY))
        self.write("slot-allocation.json", dict(slots=2))
        self.write("theme-catalog.json", catalog())

    def write(self, name, data):
        c.wq_runtime.write(self.folder / name, data)

    def job(self, name="job-1"):
        return c.register(self.folder, candidate(name), catalog(), choices(), "regular-theme", OBSERVED)

    def complete(self):
        job = self.job()
        return dict(job, state="complete", alpha="alpha-1", requestStartedAt=START,
                    detail={"id": "alpha-1", "is": {"checks": [
                        match("PASS", "regular-theme", "extra"), match("WARNING", "pool-theme")]}})

    def test_catalog_is_captured_once_and_preserves_the_receipt(self):
        (self.folder / "theme-catalog.json").unlink()
        get = Mock(return_value=catalog())
        self.assertEqual(c.round_catalog(self.folder, get), catalog())
        self.assertEqual(c.round_catalog(self.folder, get), catalog())
        get.assert_called_once_with("/users/self/themes")
        self.authorize.assert_called_with(self.folder, "study")

    def test_denied_or_failed_read_does_not_create_catalog(self):
        path = self.folder / "theme-catalog.json"
        path.unlink()
        get = Mock(return_value={**catalog(), "status": 429, "body": None})
        self.authorize.side_effect = ValueError("study closed")
        with self.assertRaisesRegex(ValueError, "study closed"):
            c.round_catalog(self.folder, get)
        get.assert_not_called()
        self.authorize.side_effect = None
        with self.assertRaisesRegex(RuntimeError, "catalog unavailable"):
            c.round_catalog(self.folder, get)
        self.assertFalse(path.exists())

    def test_market_selection_intersects_account_options_and_date(self):
        plan = c.market_plan(catalog(), choices(), START)
        self.assertEqual([(m["theme"], m["region"]) for m in plan["markets"]],
                         [("regular-theme", "KOR"), ("pool-theme", "ASI")])
        self.assertIn({"theme": "regular-theme", "reason": "market", "region": "TWN"}, plan["review"])
        after_expiry = c.market_plan(catalog(), choices(), "2025-01-11T05:00:00Z")
        self.assertEqual([m["theme"] for m in after_expiry["markets"]], ["regular-theme"])
        with self.assertRaisesRegex(ValueError, "later than"):
            c.market_plan(catalog(), choices(), "2025-01-10T13:59:59Z")
        with self.assertRaisesRegex(ValueError, "No current theme"):
            c.register(self.folder, candidate(), catalog(), choices(), "pool-theme", START)

    def test_ready_limits_two_and_preserves_c_binding(self):
        first, second, third = (self.job(f"job-{n}") for n in range(3))
        result, hold = c.ready(self.folder, [first, second, third], [request()], Mock(), START)
        self.assertEqual(result, [first, second])
        self.assertFalse(hold)
        self.assertEqual(result[0]["binding"], IDENTITY)
        self.assertEqual(result[0]["themeMarket"]["theme"], result[0]["themeId"])
        first["state"] = "running"
        self.assertEqual(c.ready(self.folder, [first, second, third], [request()], Mock(), START)[0],
                         [second])
        first["state"] = "uncertain"
        self.assertEqual(c.ready(self.folder, [first, second], [request()], Mock(), START)[0], [])

    def test_ready_requires_field_coverage_in_the_same_options_row(self):
        job = self.job()
        get = Mock(return_value=dict(status=200, body=dict(id="fixture_field", data=[
            dict(region="KOR", delay=1, universe="OTHER"),
            dict(region="ASI", delay=1, universe="TOP600")])))
        chosen, hold = c.ready(self.folder, [job], [], get, START)
        self.assertFalse(chosen)
        self.assertEqual(hold, {job["id"]: "outside_coverage:fixture_field"})

    def test_scoped_preflight_rejects_only_direct_vector_input(self):
        fields = {"event_value": "VECTOR", "sample_value": "MATRIX"}
        for argument in ("event_value", "x=event_value"):
            with self.subTest(argument=argument):
                self.assertEqual(c.scoped_issue(dict(regular=f"ts_backfill({argument}, 12)"), fields),
                                 "vector_requires_reduction:event_value")
        for expression in ("ts_backfill(vec_avg(event_value), 12)",
                           "ts_backfill(sample_value, 12)", "ts_backfill(unknown, 12)",
                           "vec_sum(event_value)", "event_value=sample_value;ts_backfill(event_value,12)"):
            with self.subTest(expression=expression):
                self.assertIsNone(c.scoped_issue(dict(regular=expression), fields))

    def test_reserved_name_applies_to_assignment_only(self):
        fields = dict.fromkeys(("cap", "eps", "sales", "sample_value"), "MATRIX")
        for name in ("cap", "eps", "sales"):
            bad = {
                f"{name}=sample_value;{name}": f"reserved_assignment:{name}:1:1",
                f"local=sample_value;\n  {name} = local;{name}": f"reserved_assignment:{name}:2:3",
            }
            for expression, reason in bad.items():
                with self.subTest(expression=expression):
                    self.assertEqual(c.scoped_issue(dict(regular=expression), fields), reason)
            for expression in (f"rank({name})", f"other({name}=sample_value)",
                               f"{name}==sample_value", f"ts_backfill(x={name}, 12)",
                               f"local_{name}=sample_value;local_{name}",
                               f"{name}_local=sample_value;{name}_local",
                               f"{name.upper()}=sample_value;{name.upper()}",
                               f"{name.title()}=sample_value;{name.title()}",
                               f'other(label=";{name}=sample_value",x=sample_value)'):
                with self.subTest(expression=expression):
                    self.assertIsNone(c.scoped_issue(dict(regular=expression), fields))

    def test_ready_skips_invalid_proposals_without_consuming_slots_or_extra_reads(self):
        vector, reserved, first, second = (self.job(f"job-{n}") for n in range(4))
        vector["request"]["regular"] = "ts_backfill(fixture_field,12)"
        reserved["request"]["regular"] = "sales=vec_sum(fixture_field);sales"
        first["request"]["regular"] = "ts_backfill(vec_avg(fixture_field),12)"
        second["request"]["regular"] = "vec_sum(fixture_field)"
        get = Mock(return_value=dict(status=200, body=dict(id="fixture_field", type="VECTOR",
                   data=[dict(region="KOR", delay=1, universe="TOP600")])))
        chosen, hold = c.ready(self.folder, [vector, reserved, first, second], [], get, START)
        self.assertEqual(chosen, [first, second])
        self.assertEqual(hold, {vector["id"]: "vector_requires_reduction:fixture_field",
                                reserved["id"]: "reserved_assignment:sales:1:1"})
        get.assert_called_once()

    def test_dispatch_rechecks_slots_and_gate(self):
        a = dict(self.job(), state="sending", requestStartedAt=START)
        b = dict(self.job("job-2"), state="running")
        c.before_dispatch(self.folder, a, [a, b], choices())
        self.authorize.assert_called_with(self.folder, "dispatch")
        self.write("slot-allocation.json", dict(slots=1))
        with self.assertRaisesRegex(ValueError, "No free"):
            c.before_dispatch(self.folder, a, [a, b], choices())
        self.write("slot-allocation.json", dict(slots=2))
        self.authorize.side_effect = ValueError("stop")
        with self.assertRaisesRegex(ValueError, "stop"):
            c.before_dispatch(self.folder, a, [a, b], choices())

    def test_settlement_restricts_to_accepted_request_and_its_own_detail(self):
        path = "/simulations/sim-1"
        job = dict(self.job(), state="running", simulation=path,
                   dispatch=dict(status=201, headers=dict(location=path)))
        c.before_settle(self.folder, job, path)
        self.authorize.assert_called_with(self.folder, "settle")
        with self.assertRaisesRegex(ValueError, "Outside"):
            c.before_settle(self.folder, job, "/simulations/sim-2")
        job.update(state="awaiting_detail", alpha="alpha-1",
                   progress=dict(status=200, path=path, body=dict(alpha="alpha-1")))
        c.before_settle(self.folder, job, "/alphas/alpha-1")
        with self.assertRaisesRegex(ValueError, "own Alpha"):
            c.before_settle(self.folder, job, "/alphas/alpha-2")

    def test_only_a_pass_row_for_the_target_and_same_alpha_qualifies(self):
        job = self.complete()
        c.check_target(job, catalog(), END)
        with self.assertRaisesRegex(ValueError, "缺少目标主题通过"):
            c.check_target(dict(job, themeId="pool-theme"), catalog(), END)
        with self.assertRaisesRegex(ValueError, "有效期"):
            c.check_target(dict(job, themeId="extra"), catalog(), END)
        wrong = deepcopy(job)
        wrong["detail"]["id"] = "alpha-2"
        with self.assertRaisesRegex(ValueError, "Different Alpha"):
            c.check_target(wrong, catalog(), END)

    def test_catalog_must_precede_send_and_target_must_survive_through_admission(self):
        job = self.complete()
        for at in (START, END):
            with self.subTest(at=at), self.assertRaisesRegex(ValueError, "must precede"):
                c.check_target(job, {**catalog(), "at": at}, END)
        c.before_admit(self.folder, job, "2025-01-12T04:59:59Z")
        self.authorize.assert_called_with(self.folder, "admit")
        with self.assertRaisesRegex(ValueError, "有效期"):
            c.before_admit(self.folder, job, "2025-01-12T05:00:00Z")
        with self.assertRaisesRegex(ValueError, "有效期"):
            c.check_target(dict(job, requestStartedAt="2025-01-10T04:59:59Z"),
                           {**catalog(), "at": "2025-01-10T04:30:00Z"}, END)

    def test_admission_requires_candidate_and_matching_runtime_binding(self):
        job = self.complete()
        with self.assertRaisesRegex(ValueError, "completed candidate"):
            c.before_admit(self.folder, dict(job, role="control"), END)
        self.authorize.return_value = {**IDENTITY, "cycle": 2}
        with self.assertRaisesRegex(ValueError, "binding"):
            c.before_admit(self.folder, job, END)


if __name__ == "__main__":
    unittest.main()
