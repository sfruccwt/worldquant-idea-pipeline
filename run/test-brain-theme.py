import copy
from datetime import date, datetime, timedelta, timezone
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import brain_theme as theme
import brain_theme_research as admission
import brain_theme_trial as trial


BASE = datetime(2026, 1, 10, 16, tzinfo=timezone.utc)


def at(seconds):
    return (BASE + timedelta(seconds=seconds)).isoformat()


def stream(category):
    return {(date(2020, 1, 1) + timedelta(days=i)).isoformat(): (i % category)
            for i in range(800)}


class ThemeTest(unittest.TestCase):
    def setUp(self):
        self.item = dict(id="primary", name="Test", requirements="Delay-1 Alphas in the AAA or BBB regions.",
                         startDate="2026-01-10", endDate="2026-01-10", powerPool=False, multiplier=1)
        self.catalog = [self.item]
        self.opts = {k: dict(instrumentType=dict(EQUITY=dict(region={"AAA": [dict(value=v)]})))
                     for k, v in [("delay", 1), ("universe", "POOL")]}
        self.req = dict(type="REGULAR", regular="test_input",
                        settings=dict(instrumentType="EQUITY", simulationMode="FULL", region="AAA",
                                      universe="POOL", delay=1, testPeriod="P1Y"))
        self.market = theme.plan(self.catalog, self.opts, at(0))
        self.binding = theme.bind(self.market["markets"], self.req, "primary")
        self.checks = [dict(name=k, result="PASS") for k in sorted(admission.BASIC | {"LOW_2Y_SHARPE"})]
        self.checks += [dict(name="SELF_CORRELATION", result="PENDING"),
                        dict(name="DATA_DIVERSITY", result="PENDING"),
                        dict(name="PROD_CORRELATION", result="PENDING"),
                        dict(name=theme.MATCH, result="PASS", multiplier=9,
                             themes=[dict(id="primary", multiplier=1), dict(id="pyramid")]),
                        dict(name=theme.MATCH, result="WARNING", themes=[dict(id="other")])]
        self.d = dict(id="a", type="REGULAR", regular=dict(code="test_input"),
                      author="account", dateCreated=at(75),
                      settings=dict(self.req["settings"], startDate="2014-01-01", endDate="2023-12-31"))
        self.d["is"] = dict(checks=self.checks, sharpe=1.76, startDate="2014-01-01")
        self.sub = copy.deepcopy(self.d)
        self.sub["id"] = "b"
        self.sub["regular"]["code"] = "different_input"
        self.sub["is"]["sharpe"] = 1.60
        self.pc = dict(status=200, at=at(120), path="/alphas/a/correlations/prod",
                       body=dict(schema=dict(name="prodCorrelation"), max=.55))
        self.review = dict(alpha="a", finding="comparison outcome", rejectIf="invalid", retain=True,
                           reviewedAt=at(90))
        self.proposal = dict(id="p", request=self.req, role="candidate", prediction="prediction",
                             thesis=dict(actor="group", mechanism="mechanism", horizon="month",
                                         observations=[dict(fields=["test_input"], meaning="signal")], comparison="other", rejectIf="invalid"))
        self.job = dict(self.proposal, alpha="a", registeredAt=at(1), binding=self.binding,
                        requestStartedAt=at(2), completedAt=at(85), detail=self.d,
                        dispatch=dict(status=201, at=at(3), headers=dict(location="/simulations/s")),
                        progress=dict(status=200, at=at(80), body=dict(id="s", type="REGULAR",
                                      status="COMPLETE", regular="test_input", alpha="a")))
        self.refs = dict(account="account", submitted=[self.sub], latest=[], all_reserve=[])
        self.args = dict(self.refs, start=at(0), now=at(130), themes=self.catalog, prior=[],
                         get=lambda path: self.fail(path), curve=lambda k: stream(3 if k == "a" else 5),
                         review=self.review, pc=self.pc)

    def verdict(self, **kwargs):
        return admission.evaluate(self.job, **dict(self.args, **kwargs))[0]

    def test_discovery(self):
        self.assertEqual([m["region"] for m in self.market["markets"]], ["AAA"])
        self.assertEqual(self.market["review"][0]["region"], "BBB")
        with self.assertRaises(ValueError):
            theme.bind([], self.req, "primary")
        self.item["requirements"] += " Additional constraint."
        self.assertEqual(self.verdict(), "rule_changed")
        self.assertEqual(theme.plan(self.catalog, self.opts, at(0))["markets"], [])

    def test_miss_and_pending_survive_ledger_write(self):
        def get(path):
            self.assertEqual(path, theme.CATALOG)
            return dict(status=200, body=self.catalog)
        with TemporaryDirectory() as folder, patch.object(trial, "version", return_value="test"), \
                patch.object(trial, "now", side_effect=[at(n) for n in (0, 1, 1, 100, 110, 120)]):
            ledger = trial.Trials(folder)
            ledger.start(4, 4, "producer")
            self.job.update(ledger.register(self.proposal, "primary", self.opts, get))
            row = next(c for c in self.checks if c["name"] == theme.MATCH)
            for verdict, expected, match in (("WARNING", "theme_miss", "unmatched"),
                                             ("PENDING", "theme_pending", "pending")):
                row["result"] = verdict
                ledger.record(self.job, get=get, references=lambda: self.refs,
                              curve=self.args["curve"])
                saved = trial.read(ledger.path)[-1]
                result = saved["results"][self.job["id"]]
                self.assertEqual(result["status"], expected)
                self.assertEqual(result["match"]["status"], match)
                self.assertFalse(saved["admitted"])
            ledger.close()

    def test_mixed_rows(self):
        self.assertEqual(self.verdict(), "eligible")
        self.checks.reverse()
        self.assertEqual(self.verdict(), "eligible")
        self.assertEqual(list(theme.evidence(self.d, self.catalog, at(0))["themes"]), ["primary"])
        self.checks[1]["themes"] = [dict(id="pyramid")]
        self.assertEqual(self.verdict(), "theme_miss")

    def test_time_boundaries(self):
        self.assertEqual(self.verdict(now="2026-01-11T04:59:59Z"), "eligible")
        self.assertEqual(self.verdict(now="2026-01-11T05:00:00Z"), "inactive")
        self.item.update(startDate="2026-07-04", endDate="2026-07-04")
        self.assertTrue(theme.active(self.catalog, "2026-07-05T03:59:59Z"))
        self.assertFalse(theme.active(self.catalog, "2026-07-05T04:00:00Z"))
        with self.assertRaises(ValueError):
            theme.active(self.catalog, "2026-07-04")

    def test_single_read(self):
        clean = copy.deepcopy(self.d)
        clean["is"]["checks"] = self.checks[:-2]
        self.job["detail"] = clean
        calls = []
        def get(path):
            calls.append(path)
            return dict(status=200, body=self.d, path=path)
        self.assertEqual(self.verdict(get=get), "eligible")
        self.assertEqual(calls, ["/alphas/a"])

    def test_invalid_simulation(self):
        self.checks[0]["result"] = "FAIL"
        self.assertEqual(self.verdict(), "simulation_failed")
        self.checks[0]["result"] = "PASS"
        self.d["settings"]["region"] = "BBB"
        self.assertEqual(self.verdict(), "different_run")
        self.job["role"] = "control"
        self.assertEqual(self.verdict(), "control")

    def test_pc(self):
        for code, body, expected in [(200, "", "pc_empty"), (429, None, "pc_limited"),
                                     (200, dict(max=.2), "pc_pending"), (500, None, "pc_unavailable")]:
            self.assertEqual(self.verdict(pc=dict(self.pc, status=code, body=body)), expected)
        self.assertEqual(self.verdict(pc=dict(self.pc, path="/alphas/b/correlations/prod")), "pc_pending")
        self.pc["body"]["max"] = .70
        self.assertEqual(self.verdict(), "pc_review")
        self.pc["body"].update(max=.61, limit=.60)
        self.assertEqual(self.verdict(), "pc_review")

    def test_duplicates(self):
        self.assertEqual(self.verdict(prior=[self.d]), "duplicate")
        same = dict(self.d, id="z", regular=dict(code=" test_input "))
        self.assertEqual(self.verdict(all_reserve=[same]), "duplicate")

    def test_coexistence(self):
        def aligned(k):
            return stream(2)
        self.assertEqual(self.verdict(curve=aligned), "eligible")
        self.d["is"]["sharpe"] = 1.759
        self.assertEqual(self.verdict(curve=aligned), "conflict")
        self.d["is"]["sharpe"] = 2
        self.sub["settings"]["region"] = "CCC"
        self.assertEqual(self.verdict(curve=aligned), "conflict")
        self.assertEqual(self.verdict(curve=lambda k: {}), "missing_curve")
        self.assertEqual(self.verdict(curve=lambda k: {"2022-01-03": 1}), "insufficient_overlap")

    def test_review(self):
        self.assertEqual(self.verdict(review=None), "review_pending")
        self.assertEqual(self.verdict(review=dict(self.review, retain=False)), "economic_rejection")
        self.assertEqual(self.verdict(review=dict(self.review, reviewedAt=at(50))), "review_pending")

    def test_trial_resume(self):
        with TemporaryDirectory() as folder, patch.object(trial, "version", return_value="release"), \
                patch.object(trial, "now", side_effect=[at(n) for n in [0, 1, 1, 130, 131, 1800]]):
            ledger = trial.Trials(folder)
            with self.assertRaises(ValueError):
                ledger.start(3, 6, "producer")
            ledger.start(3, 5, "producer")
            def get(path):
                self.assertEqual(path, theme.CATALOG)
                return dict(status=200, body=self.catalog)
            self.job.update(ledger.register(self.proposal, "primary", self.opts, get))
            for _ in range(2):
                ledger = trial.Trials(folder)
                result = ledger.record(self.job, get=get, references=lambda: self.refs,
                                       curve=self.args["curve"], pc=self.pc, review=self.review)
                self.assertEqual(result["status"], "admitted")
            ledger.close()
            report = trial.report(trial.read(ledger.path), self.catalog, at(1900))
            self.assertEqual(report["historical"], 1)
            self.assertEqual(report["current"], ["a"])
            self.assertEqual(trial.report(ledger.runs, [], at(1900))["current"], [])
            self.assertEqual(report["series"][0]["hourly"], 2)

    def test_multiple_active_themes(self):
        self.catalog.append(dict(self.item, id="second"))
        self.checks[-2]["themes"].append({"id": "second", "multiplier": 5})
        decision, data = admission.evaluate(self.job, **self.args)
        self.assertEqual(decision, "eligible")
        self.assertEqual(set(data["themes"]), {"primary", "second"})
        self.assertFalse(data["submissionVerified"])
        self.assertEqual(data["themes"]["primary"]["multiplier"], 1)

    def test_replay_isolation(self):
        self.assertEqual(self.verdict(start=at(4)), "different_run")
        self.job["progress"]["body"]["id"] = "other"
        self.assertEqual(self.verdict(), "different_run")

    def test_unknown_warning(self):
        self.checks.append(dict(name="EXTRA_MARKET_CHECK", result="WARNING"))
        self.assertEqual(self.verdict(), "simulation_pending")

    def test_power_pool(self):
        self.item.update(powerPool=True, requirements="<p>a Power Pool Alpha must meet "
                         "<strong>all</strong> of the following:</p><ul><li>AAA region, Delay 1</li></ul>")
        self.assertEqual(theme.rule(self.item), (["AAA"], 1))
        self.assertEqual(self.verdict(), "rule_changed")
        self.job["binding"] = theme.bind(theme.plan(self.catalog, self.opts, at(0))["markets"],
                                         self.req, "primary")
        self.checks[-2]["result"] = "WARNING"
        self.assertEqual(self.verdict(), "theme_miss")

    def test_batch_registration(self):
        with TemporaryDirectory() as folder, patch.object(trial, "version", return_value="x"), \
                patch.object(trial, "now", return_value=at(0)):
            ledger = trial.Trials(folder)
            ledger.start(3, 5, "independent")
            calls = []
            def get(path):
                calls.append(path)
                return dict(status=200, body=self.catalog)
            control = dict(self.proposal, role="control", id="c")
            batch = ledger.batch([self.proposal, control], "primary", self.opts, get)
            self.assertEqual(calls, [theme.CATALOG])
            batch[0]["request"]["regular"] = "changed"
            with self.assertRaises(ValueError):
                ledger.record(dict(self.job, **batch[0]), get=get, references=lambda: self.refs,
                              curve=self.args["curve"])
            with self.assertRaises(ValueError):
                ledger.start(3, 5, "new")

    def test_version_groups(self):
        t = dict(start=at(0), end=at(600), version="v", slots=3, admitted=[], sameVersion=True,
                 proposals={}, results={}, events=[])
        other = dict(t, start=at(600), end=at(1200), version="u")
        last = dict(t, start=at(1200), end=at(1800), slots=2)
        self.assertEqual(len(trial.report([t, other, last], [], at(2000))["series"]), 3)
        with self.assertRaises(ValueError):
            trial.report([t, t], [], at(2000))

    def test_dispatch_scopes(self):
        def request(region):
            return dict(self.req, settings=dict(self.req["settings"], region=region))
        other = dict(self.job, id="other", request=request("BBB"),
                     binding=dict(self.binding, region="BBB"))
        second = dict(self.job, id="second")
        calls = []
        def get(path):
            calls.append(path)
            return dict(status=200, body={"id": "test_input", "data": [
                dict(region=r, delay=1, universe="POOL") for r in ("AAA", "BBB")]})
        send, hold = theme.select([self.job, second, other], [], [request("CCC")], get, 3,
                                  self.catalog, at(0))
        self.assertEqual(send, [self.job, second, other])
        self.assertEqual(hold, {})
        self.assertEqual(len(calls), 2)
        self.assertIn("region=BBB", calls[1])
        self.assertEqual(theme.select([second], [self.req], [], get, 3,
                                      self.catalog, at(0))[0], [second])
        self.assertEqual(theme.select([second], [], [self.req], get, 3,
                                      self.catalog, at(0))[0], [second])
        self.assertEqual(len(calls), 3)
        self.assertFalse(theme.select([second], [self.req], [], get, 1,
                                      self.catalog, at(0))[0])
        self.assertEqual(len(calls), 3)
        self.assertFalse(theme.select([second], [], [], get, 3, [], at(0))[0])
        self.assertFalse(theme.select([other], [], [], lambda p: dict(status=404), 3,
                                      self.catalog, at(0))[0])

    def test_fields_require_one_row_with_full_scope(self):
        # Every requested value exists separately, never together in one row.
        rows = [dict(region="AAA", delay=0, universe="POOL"),
                dict(region="AAA", delay=1, universe="OTHER"),
                dict(region="BBB", delay=1, universe="POOL")]
        def get(path):
            return dict(status=200, body=dict(id="test_input", data=rows))
        other = copy.deepcopy(self.job)
        other["id"] = "local"
        other["request"]["settings"]["region"] = "BBB"
        other["binding"]["region"] = "BBB"
        jobs = [self.job, dict(self.job, id="shared"), other]
        send, hold = theme.select(jobs, [], [], get, 2, self.catalog, at(0))
        self.assertEqual(send, [other])
        self.assertEqual(hold, {j["id"]: "outside_coverage:test_input" for j in jobs[:2]})
        rows.clear()
        self.assertFalse(theme.select(jobs, [], [], get, 2, self.catalog, at(0))[0])

    def test_unconfirmed_shared_input(self):
        for status, body in ((200, {"id": "different"}), (200, {"id": "test_input"}),
                             (429, None), (404, None)):
            jobs = [self.job, dict(self.job, id="second")]
            send, hold = theme.select(jobs, [], [], lambda _: dict(status=status, body=body),
                                      2, self.catalog, at(0))
            self.assertFalse(send)
            self.assertIn(self.job["id"], hold)

    def test_field_mapping(self):
        self.req["regular"] = 'x=rank(test_input); group_mean(x,1,sector)'
        self.assertEqual(theme.inputs(self.req), {"test_input", "sector"})
        with self.assertRaises(ValueError):
            theme.validate_fields(self.proposal)
        self.proposal["thesis"]["observations"].append(dict(fields=["sector"], meaning="group"))
        theme.validate_fields(self.proposal)

    def test_warning_retains_identity(self):
        self.job["progress"]["body"].update(status="WARNING", message="review")
        self.assertEqual(self.verdict(), "simulation_warning")
        self.checks[0]["result"] = "FAIL"
        self.assertEqual(self.verdict(), "simulation_failed")
        self.job["progress"]["body"]["alpha"] = "unrelated"
        self.assertEqual(self.verdict(), "different_run")

    def test_slots_are_supplied_per_trial(self):
        with TemporaryDirectory() as folder, patch.object(trial, "version", return_value="x"):
            ledger = trial.Trials(folder)
            with self.assertRaises(ValueError):
                ledger.start(4, 5, "worker")
            ledger.start(4, 4, "worker")
            self.assertEqual(ledger.runs[0]["slots"], 4)

    def test_rates(self):
        def trial_data(counts, durations):
            seconds, trials = 0, []
            for i, (count, duration) in enumerate(zip(counts, durations)):
                results = []
                for j in range(count):
                    key = f"a{i}_{j}"
                    detail = dict(self.d, id=key, regular=dict(code=key))
                    results.append(dict(alpha=key, detail=detail, at=at(seconds+60),
                                        target="primary", themes={"primary": self.item}))
                trials.append(dict(start=at(seconds), end=at(seconds+duration), version="v", slots=3,
                                   proposals={}, results={}, admitted=results, sameVersion=True, events=[]))
                seconds += duration
            return trial.report(trials, self.catalog, at(seconds))["series"][0]
        rates = trial_data([4, 5, 2], [1800]*3)
        self.assertAlmostEqual(rates["hourly"], 11/1.5)
        self.assertFalse(rates["averageReached"])
        self.assertTrue(trial_data([4, 5, 3], [1800]*3)["distributionReview"])
        self.assertEqual(trial_data([1, 5], [600, 3000])["hourly"], 6)
        self.assertEqual(trial_data([0, 0, 12], [1800]*3)["withoutBest"], 0)


if __name__ == "__main__":
    unittest.main()
