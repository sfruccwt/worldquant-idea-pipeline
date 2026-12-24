"""Offline acceptance using generated curves. No account actions."""
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from discovery_book import decompose, proof_state, key, overlaps
from discovery_search import propose, detail_key
from discovery_session import Session, next_review, review_delay, epoch
from brain_consultant import BASIC
import numpy as np
import pandas as pd


class Tests(unittest.TestCase):
    def test_capacity_uses_each_round_reservation(self):
        from discovery_audit import check_capacity
        def trial(cycle, slots):
            return dict(cycle=cycle,folder="r"+str(cycle),slots=slots,version="sample",executor="temp")
        line=dict(active=trial(2,3),history=[trial(1,4)])
        with patch("discovery_audit.wq_runtime.load",return_value=dict(B=line)):
            for run in [line["active"], *line["history"]]:
                identity = {k:run[k] for k in ["cycle","version","executor"]}
                folder = Path(run["folder"])
                check_capacity(folder,identity,dict(peak=run["slots"]))
                with self.assertRaises(AssertionError):
                    check_capacity(folder,identity,dict(peak=run["slots"]+1))

    def test_session_follows_the_active_quota_policy(self):
        from discovery_runtime import wq_runtime
        import json
        import time
        with tempfile.TemporaryDirectory() as tmp, patch.object(wq_runtime,"HOME",Path(tmp)), \
             patch.object(wq_runtime,"OUT",Path(tmp)), patch.object(wq_runtime,"load",return_value={"B":{}}):
            folder = Path(tmp)
            (folder/"slot-allocation.json").write_text('{"slots":3}')
            session = Session.__new__(Session)
            session.folder = folder
            session.trial = dict(slots=3)
            q = dict(mode="credits",status="watching",remainingPercent=0,creditFloor=500,
                     remainingCredits=501,validUntil=time.time()+60,weeklyReset=100,expectedWeeklyReset=100)
            def check(limit,**changes):
                session.paused=False
                (folder/"quota.json").write_text(json.dumps(dict(q,**changes)))
                self.assertEqual(session.guard(),limit)
            check(3,mode="refill",remainingCredits=0)
            check(0,mode="refill",validUntil=time.time()-1)
            check(3)
            check(0,remainingCredits=500)
            check(0,weeklyReset=101)
            check(0,status="paused")
            check(0,validUntil=time.time()-2)
            check(0,mode="weekly",remainingPercent=5)
            check(3,mode="weekly",remainingPercent=6)
            (folder/"STOP").touch()
            check(0)

    def test_first_direct_read_has_a_place_in_the_queue(self):
        at = "2026-01-01T00:00:00+00:00"
        start = epoch(at)
        info = dict(stage="prod",ml=True,detail=dict(train=dict(sharpe=2,fitness=1.2)),completedAt=at)
        old = dict(info,checks=[dict(status=200,at=at,path="/alphas/old/check"),
                                dict(status=200,at=at,path="/alphas/old/correlations/prod")],due=start+60)
        second = dict(info,checks=[dict(status=200,at=at,path="/alphas/new/check")],due=start+30)
        self.assertIsNone(next_review([old,second],start+29))
        self.assertIs(next_review([old,second],start+74),second)
        old["checks"][-1].update(status=429,headers={"retry-after":"121"})
        self.assertIsNone(next_review([old,second],start+120))
        self.assertIs(next_review([old,second],start+121),second)
        old.update(due=start+10)
        self.assertIs(next_review([old,second],start+121),old)

    def test_generation(self):
        rng = np.random.default_rng(20261224)
        idx = pd.bdate_range("2014-01-01", "2022-12-30")
        curves = {}
        parents = {}
        for i in range(23):
            name = str(i)
            curves[name] = pd.Series(rng.normal(.10,1,len(idx)),index=idx)
            parents[name] = dict(id=name,dateCreated="2026-01-01T00:00:00+00:00",regular=dict(code=f"v=ts_mean(close,{i+2}); rank(v)",operatorCount=2),
                                 train=dict(sharpe=1.5,fitness=1.0,turnover=.23),
                                 settings=dict(region="USA",universe="TOP3000",instrumentType="EQUITY",
                                               delay=1,startDate="2014-01-01",endDate="2023-12-31",
                                               neutralization="INDUSTRY",truncation=.04,decay=3,simulationMode="FULL",testPeriod="P1Y"))
        tools = SimpleNamespace(curve=curves.get, evidence=SimpleNamespace(series=curves.get))
        tools.curve = lambda a: a in curves
        queue, info = propose(parents, [dict(id="1")], [], dict(ticket="effa",start="2026-01-02T00:00:00+00:00"), tools)
        self.assertGreater(len(queue), 20)
        formulas = {j["request"]["regular"] for j in queue}
        self.assertEqual(len(queue),len(formulas))
        for j in queue:
            parent = parents[j["sources"][0]]
            self.assertEqual(j["request"]["regular"],parent["regular"]["code"])
            self.assertNotEqual(detail_key(j["request"]),key(parent))
            self.assertNotIn("startDate",j["request"]["settings"])
        self.assertEqual(info["distinct"],23)

    def test_attribution(self):
        frame = pd.DataFrame(dict(x=[2,8,3,6,1], y=[3,4,8,3,4]), index=pd.date_range("2018-12-30",periods=5))
        frame.insert(0, "z", 2*frame.x - .8*frame.y + 1)
        r = decompose(frame)
        np.testing.assert_allclose(r["beta"],[2,-.8])
        self.assertAlmostEqual(r["unexplained"],5)
        self.assertAlmostEqual(sum(r["yearly"].values()),r["total"])
        self.assertAlmostEqual(sum(r["amounts"])+r["unexplained"],r["total"])

    def test_receipts(self):
        at = datetime.now(timezone.utc).isoformat()
        checks = [dict(name=n,result="PASS") for n in [*BASIC,"IS_LADDER_SHARPE","DATA_DIVERSITY"]]
        checks.extend(dict(name=n,result="PENDING") for n in ("SELF_CORRELATION","PROD_CORRELATION"))
        full = dict(at=at,path="/alphas/foo/check",status=200,body={"is":{"checks":checks}})
        job = dict(alpha="foo",checks=[full])
        self.assertEqual(proof_state(job),"prod")
        direct = dict(at=at,path="/alphas/foo/correlations/prod",status=200,
                      body=dict(max=.55,schema=dict(name="prodCorrelation")))
        job["checks"].append(direct)
        self.assertEqual(proof_state(job),"ready")
        direct["body"]["max"] = .71
        self.assertEqual(proof_state(job),"prod_overlap")
        checks[-2]["result"] = "FAIL"
        self.assertEqual(proof_state(job),"failed")

    def test_account(self):
        x = dict(regular=dict(code=" rank( x ) "),settings=dict(testPeriod="P1Y0M0D",maxTrade="OFF"))
        y = dict(regular=dict(code="rank(x)"),settings=dict(testPeriod="P1Y"))
        self.assertEqual(key(x),key(y))
        y["settings"]["decay"] = 4
        self.assertNotEqual(key(x),key(y))
        self.assertTrue(overlaps([dict(days=499,r=.2,allowed=True)]))
        self.assertTrue(overlaps([dict(days=800,r=.79,allowed=False)]))

    def test_review_pacing(self):
        at = "2026-01-01T00:00:00+00:00"
        first = dict(stage="check",nearest=[dict(r=.58)],detail=dict(train=dict(sharpe=2,fitness=1.3)),
                     completedAt=at,checks=[dict(at=at,path="/alphas/foo/check",status=200)])
        other = dict(first,checks=[],nearest=[dict(r=.33)])
        jobs = [first,other]
        self.assertIsNone(next_review(jobs,epoch(at)+29))
        self.assertIs(next_review(jobs,epoch(at)+30),first)
        first["checks"][0].update(status=429)
        self.assertIsNone(next_review(jobs,epoch(at)+59))
        self.assertIs(next_review(jobs,epoch(at)+60),other)
        first["checks"][0].update(headers={"retry-after":"151"})
        self.assertIsNone(next_review(jobs,epoch(at)+150))
        self.assertIs(next_review(jobs,epoch(at)+151),other)
        self.assertEqual(next_review([*jobs,dict(stage="pnl")],epoch(at))["stage"],"pnl")

    def test_slow_checks_keep_their_turn(self):
        def stamp(t):
            return datetime.fromtimestamp(t, timezone.utc).isoformat()

        for lag in (25, 90, 140, 360, 900):
            with self.subTest(lag=lag):
                jobs = []
                answered = []
                for t in range(150, 1800):
                    if (t-150) % 23 == 0 and t <= 1280:
                        jobs.append(dict(stage="check", nearest=[dict(r=.35)], checks=[],
                                         detail=dict(train=dict(sharpe=2, fitness=1.3)),
                                         completedAt=stamp(t)))
                    job = next_review(jobs, t)
                    if not job:
                        continue
                    started = job.setdefault("start", t)
                    job["checks"].append(dict(at=stamp(t), status=200, path="/alphas/item/check"))
                    if t-started >= lag:
                        job.update(stage="complete")
                        answered.append(job)
                    else:
                        job.update(due=t+review_delay("check", "check", len(job["checks"])))
                self.assertGreaterEqual(len(answered), 24 if lag <= 140 else 10 if lag <= 360 else 5)
                self.assertIn(jobs[0], answered)

    def test_throttle_prioritizes_existing_work(self):
        at = "2026-01-01T00:00:00+00:00"
        start = epoch(at)
        base = dict(stage="check", nearest=[dict(r=.40)], completedAt=at,
                    detail=dict(train=dict(sharpe=2.0, fitness=1.3)))
        older = dict(base, checks=[dict(status=200, at=at, path="/alphas/old/check")]*2, due=start+75)
        fresh = dict(base, checks=[dict(status=429, at=at, path="/alphas/new/check")])
        direct = dict(base, stage="prod")
        self.assertIsNone(next_review([older, fresh, direct], start+59))
        self.assertIs(next_review([older, fresh, direct], start+60), direct)
        self.assertIs(next_review([older, fresh], start+75), older)
        self.assertIs(next_review([older, fresh], start+120), older)
        older.update(stage="complete")
        self.assertIsNone(next_review([older, fresh], start+119))
        self.assertIs(next_review([older, fresh], start+120), fresh)
        old = dict(base, stage="complete", checks=[dict(status=200, at=at, path="/alphas/done/check")])
        new = dict(base, checks=[])
        self.assertIsNone(next_review([old, new], start+59))
        self.assertIs(next_review([old, new], start+60), new)

    def test_read_while_renaming(self):
        from discovery_book import read
        with patch.object(Path,"read_text",side_effect=[PermissionError(), '{"status":200}']):
            self.assertEqual(read(Path("reply.json")),{"status":200})

    def test_transport(self):
        s = Session.__new__(Session)
        s.paused = False
        j = {}
        s.accept(j,dict(status=201,headers=dict(location="/simulations/abc")))
        self.assertEqual(j["simulation"],"abc")
        self.assertEqual(j["state"],"running")
        s.accept({},None)
        self.assertTrue(s.paused)



    def test_round_trip(self):
        """An admitted fixture must pass the independent controller's receipt reconciliation."""
        import json
        from contextlib import nullcontext
        import receipts
        import discovery_book as b
        from brain_reserve_categories import CURRENT_IDEA_FILE
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root / "output" / "fixture"
            target = root / "output" / "alpha-submit-ready-40-20261121"
            (target / "分类").mkdir(parents=True)
            (folder / "daily-pnl").mkdir(parents=True)

            def write(path, obj):
                path.write_text(json.dumps(obj),encoding="utf-8")
            settings = dict(instrumentType="EQUITY",region="USA",delay=1,simulationMode="FULL",
                            startDate="2014-01-01",endDate="2023-12-31")
            early = "2024-01-01T00:00:00+00:00"
            settings.update(decay=4,truncation=.04,neutralization="MARKET")
            d = dict(id="new", author="one",type="REGULAR",settings=settings,regular=dict(code="rank(close)"),train=dict(turnover=.14),
                     dateCreated=early, **{"is":dict(sharpe=2,checks=[dict(name=n,result="PASS")
                        for n in [*BASIC,"IS_LADDER_SHARPE","DATA_DIVERSITY","PROD_CORRELATION"]])})
            other = dict(d,id="other",dateSubmitted=early,settings=dict(settings,decay=1))
            write(target/"submitted-current.json", dict(body=dict(results=[other])))
            write(target/"representatives.json", [])
            write(target/"分类"/CURRENT_IDEA_FILE, [])
            write(folder/"consultant-history.json",dict(account="one",rows=[other]))
            write(folder/"daily-pnl/new.json",{})
            trial = dict(cycle=3,version="v",lane="B",executor="exec",folder="fixture",start=early,claimed=early,
                         drain="2050-01-01T00:00:00+00:00",end="2050-01-01T00:10:00+00:00")
            bind = receipts.binding(trial)
            job = dict(alpha="new", id="example",role="candidate",state="complete",binding=bind,detail=d,
                       request=dict(type="REGULAR",settings=settings,regular="rank(close)"),sources=["other"],
                       requestStartedAt=early,completedAt=early,dispatch=dict(at=early,status=201),simulation="sim",
                       checks=[dict(path="/alphas/new/check",at=early,status=200,body=d)])
            self.assertEqual(proof_state(job),"ready")
            series = pd.Series(np.arange(600),index=pd.bdate_range("2018-01-01",periods=600))
            evidence = SimpleNamespace(series=lambda a:series,remember_curve=lambda a,r:True)
            rules = SimpleNamespace(write=write,tools=SimpleNamespace(evidence=evidence))
            fake = SimpleNamespace(BANK=target, policy=lambda:rules,reserve_transaction=nullcontext,
                curve=lambda a:True, coexistence_pair=lambda *args:(dict(days=600,r=.1,allowed=True),False),
                refresh_local_self=lambda r,s:r["researchEvidence"].update(localSelfCheck=dict(result="PASS")))
            with (patch.object(b,"ROOT",root),patch.object(b,"bank",fake),
                  patch.object(b,"authorize",return_value=bind), patch.object(receipts,"reserve_transaction",nullcontext)):
                result = b.admit(folder,job,trial,set(),{"other":other})
                job["admission"] = dict(status=result)
                trial["closed"] = b.now()
                self.assertEqual(receipts.products(root,trial,[job],[])[0]["alpha"],"new")

if __name__ == "__main__":
    unittest.main()
