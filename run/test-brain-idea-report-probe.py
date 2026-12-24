import unittest
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import patch

import brain_idea_report_probe as probe


def ts(s):
    return datetime.fromtimestamp(s, timezone.utc).isoformat()


def old(n=3):
    return [dict(pair=k, alpha=label + str(k), arm=label)
            for k in range(1, n + 1)
            for label in (("pending", "unopened") if k % 2 else ("unopened", "pending"))]


def new(n=3):
    return [dict(pair=k, alpha=f"new{k}", arm="fresh") for k in range(1, n+1)]


def event(alpha, at, result, index=0, retry=1):
    return dict(alpha=alpha, at=ts(at), result=result, index=index, retryAfter=retry)


def response(result, alpha="a"):
    return dict(path="/alphas/a/check", at=ts(42), status=200, body=dict(id=alpha, **{
         "is":{"checks":[{"name":"PROD_CORRELATION", "result":result}]}}))


class ReportStudy(unittest.TestCase):
    def test_declared_budget_only(self):
        for task in (None, dict(kind="trial",slots=2), dict(kind="study", slots=3)):
            with patch.object(probe, "current_trial", return_value=task):
                with self.assertRaises(PermissionError):
                    probe.authorize(".")
        for count in (0,1,2):
            with patch.object(probe,"current_trial", return_value=dict(kind="study", slots=count)):
                self.assertEqual(probe.authorize(".")["slots"],count)

    def test_same_identity_complete_reports(self):
        for status in ("PASS", "FAIL", "PENDING", "ERROR"):
            self.assertEqual(probe.check_result("a", response(status)),status)
        self.assertEqual(probe.check_result("a", response("PASS", "another")), "invalid")
        self.assertEqual(probe.check_result("a", {**response("PASS"),"path":"/alphas/a/correlations/prod"}), "invalid")
        self.assertEqual(probe.check_result("a", {**response("PASS"),"status":429}),"throttled")
        self.assertEqual(probe.check_result("a", {**response("PASS"),"body":""}),"empty")
        invalid = response("PASS")
        invalid["body"]["is"]["checks"].append({"name":"PROD_CORRELATION","result":"FAIL"})
        self.assertEqual(probe.check_result("a",invalid),"invalid")

    def test_fresh_position_rotates(self):
        batch=probe.roster(old(),new())
        self.assertEqual([i for i,r in enumerate(batch) if r["arm"]=="fresh"],[0,4,8])
        self.assertEqual(probe.roster(old(),[]),old())
        self.assertEqual(len(probe.roster(old(),new(2))),8)

    def test_starts_and_revisits(self):
        batch=probe.roster(old(),new())
        events=[]
        while x:=probe.schedule(batch,events):
            events.append(event(x["alpha"],x["due"]+1,"empty", x["index"]))
            self.assertLessEqual(len(events),36)
        self.assertEqual(len(events),36)
        times = [probe.seconds(e["at"]) for e in events]
        self.assertTrue(all(b-a>=30 for a,b in zip(times,times[1:])))
        starts = [probe.seconds(e["at"]) for e in events if e["index"]==0]
        self.assertTrue(all(b-a>=300 for a,b in zip(starts,starts[3:])))
        for a in batch:
            idx=[probe.seconds(e["at"]) for e in events if e["alpha"]==a["alpha"]]
            self.assertTrue(all(x-idx[0]>=y for x,y in zip(idx,probe.LOOKS,strict=True)))
            self.assertLessEqual(idx[1]-idx[0],180)

    def test_pending_report_is_not_blank(self):
        batch=old(1)
        events=[event("pending1",42,"PENDING",retry=200)]
        self.assertEqual(probe.schedule(batch,events)["due"],242)
        events.append(event("unopened1",250,"ERROR"))
        self.assertIsNone(probe.schedule(batch,events))

    def test_no_false_positive_for_partial_observations(self):
        batch=probe.roster(old(2),new(1))
        events=[event("new1",100,"empty"),event("new1",280,"FAIL",1),event("pending1",400,"empty"),
                event("pending1",581,"PASS",1),event("unopened1",620,"PENDING")]
        out=probe.comparisons(batch,events)
        self.assertEqual(len(out),5)
        self.assertEqual([r["terminal"] for r in out],[True,True,False,False,False])
        self.assertEqual([r["within180"] for r in out],[True,False,False,False,False])
        self.assertEqual([r["observed180"] for r in out],[True,False,True,False,False])
        self.assertEqual(out[-1]["result"],"not_started")

    def test_cutoff_sends_nothing(self):
        with TemporaryDirectory() as tmp:
            status,events=probe.acquire(Path(tmp),None,old(),0)
            self.assertEqual((status,events),("cutoff",[]))

    def test_throttle_stops_study(self):
        mod=NS(dispatch=NS(retry=lambda r:90),research=NS(now=lambda:ts(250)),
               timed_check=lambda path:dict(path=path,status=429,body={}))
        with TemporaryDirectory() as tmp,patch.object(probe,"daily_resume_after",return_value=0), \
             patch.object(probe,"daily_busy",return_value=False),patch.object(probe,"authorize"):
            folder=Path(tmp)
            status,events=probe.acquire(folder,mod,old(),1e12)
            self.assertEqual((status,len(events)),("throttled",1))
            self.assertEqual(events[0]["retryAfter"],90)
            self.assertEqual(probe.read(folder/"report-events.json"),events)

    def test_checkpoint_preserves_active(self):
        saved={}
        mod=NS(ACTIVE={"running","uncertain","unresolved"},dispatch=NS(save=lambda jobs:None),
               research=NS(now=lambda:ts(100)),save=saved.__setitem__)
        jobs=[dict(id="first", state="running",dispatch={"status":201}),
              dict(id="second",state="uncertain"),dict(id="third",state="planned")]
        probe.snapshot(mod,jobs,"paused")
        cp=saved["checkpoint.json"]
        self.assertEqual((cp["accepted"],cp["inflight"],cp["queued"]),(1,["first","second"],["third"]))
        self.assertEqual(cp["admitted"],{})

    def test_no_new_requests_in_a_zero_slot_study(self):
        mod=NS(dispatch=NS(save=lambda jobs:None),research=NS(now=lambda:ts(200)),save=lambda *a:None)
        self.assertEqual(probe.sample(None,mod,dict(slots=0),old(),{},{},"owner"),[])


class SealedRead(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root=Path(tmp.name)
        self.folder=root/"alpha-idea-v5-r2-A-next"
        self.folder.mkdir()
        self.source=root/"alpha-idea-v5-r2-A-origin"
        self.entry=dict(job="only",ticket="origin",countsTowardAccepted=True,lateReview={"requested":True},
                        platformSimulationId="old",originals={"results-state.json":{"file":"prior.json"}})
        self.job=dict(id="only",simulation="old",request="formula",
                      progress=dict(status=200,at=ts(100),body={"progress":.1},headers={"retry-after":"5"}),
                      dispatch=dict(status=201,headers=dict(location="/simulations/old")))
        probe.write(self.source/"prior.json",[self.job])
        probe.write(self.source/"consultant-history.json",dict(account="owner"))
        self.access=[]
        def api(path):
            self.assertEqual(path,"/simulations/old")
            self.access.append(path)
            return dict(status=200,at=ts(800),path=path,body={"progress":.1})
        self.port=NS(request_key=lambda x:x,api=api)

    def check(self,t,account="owner"):
        with patch("brain_idea_trial.settled_requests",return_value={"formula":self.entry}),\
             patch.object(probe.time,"time",return_value=t),patch.object(probe,"authorize"):
            probe.monitor_accepted(self.folder,self.port,account)

    def test_no_confirmation_means_no_lookup(self):
        self.entry["countsTowardAccepted"]=False
        self.check(900)
        self.assertFalse(self.access)

    def test_delay_no_replay_and_separate_records(self):
        self.check(699)
        self.assertFalse(self.access)
        self.check(800)
        self.check(1100)
        self.assertEqual(len(self.access),1)
        self.assertEqual(probe.read(self.source/"prior.json"),[self.job])
        self.assertEqual(probe.read(self.folder/"accepted-followup.json")[0]["ticket"],"origin")

    def test_stop_after_late_result(self):
        target=self.folder/"accepted-followup.json"
        probe.write(target,[dict(ticket="origin",response=dict(
            at=ts(820),path="/simulations/old",body=dict(alpha="finished"),status=200))])
        self.check(1700)
        self.assertFalse(self.access)

    def test_wait_for_server_backoff(self):
        self.job["progress"]["headers"]["retry-after"]="1800"
        probe.write(self.source/"prior.json",[self.job])
        self.check(1000)
        self.assertFalse(self.access)

    def test_reject_different_id_or_account(self):
        with self.assertRaises(PermissionError):
            self.check(900,"different")
        self.entry["platformSimulationId"]="another"
        with self.assertRaises(PermissionError):
            self.check(900)
        self.assertFalse(self.access)


class StudyPort:
    ACTIVE = {"running", "sending", "uncertain", "unresolved", "awaiting_detail"}

    def __init__(self, folder, states):
        self.folder = folder
        self.states = iter(states)
        self.history = []
        self.reads = []
        self.dispatch = NS(stopped=lambda:False, receive=self.receive, save=lambda jobs:None,
                           reconcile=lambda j, jobs:None)
        self.research = NS(now=lambda:ts(120), actual_key=lambda r:r["id"])

    def save(self, name, snapshot):
        self.history.append(snapshot)

    def register(self, jobs, history, batch, account_details):
        for _ in range(batch[0]):
            jobs.append(dict(id=str(len(jobs)), state="planned", benchmarks={"a":1,"b":1}))

    def fill_slots(self, jobs, scoped, idea, slots, deadline, measured):
        assert len([j for j in jobs if j["state"] in self.ACTIVE | {"planned"}]) <= slots
        for j in jobs:
            if j["state"] == "planned":
                j["state"] = next(self.states)
                if j["state"] == "running":
                    j["dispatch"] = {"status":201}
                elif j["state"] == "throttled":
                    break

    def receive(self, job, jobs):
        self.reads.append(job["id"])
        job.update(state="complete", alpha="sim"+job["id"], completedAt=ts(130))

    def authentication_rejection(self, job):
        return False


class SampleStudy(unittest.TestCase):
    def sample(self, folder, port, *, qualifies=True, **changes):
        plan=dict(slots=2, drain=ts(2200), binding=dict(cycle=1))
        plan.update(changes)
        search=NS(seen=set(),refill=lambda jobs,free:free)
        with patch.object(probe,"Search",return_value=search),patch.object(probe,"authorize"), \
             patch.object(probe,"current_trial"),patch.object(probe,"measure",return_value=qualifies), \
             patch.object(probe.time,"time",return_value=100),patch.object(probe.time,"sleep"):
            return probe.sample(folder,port,plan,old(),{},{},"owner")

    def test_snapshot_and_budget(self):
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            port=StudyPort(folder,["running"]*6)
            result=self.sample(folder,port)
            self.assertEqual(len(result),3)
            self.assertEqual(port.reads,list("012"))
            self.assertTrue(all(len(s["inflight"])<=2 for s in port.history))
            self.assertEqual(port.history[-1]["accepted"],3)
            self.assertEqual(port.history[-1]["inflight"],[])
            self.assertEqual(port.history[-1]["admitted"],{})

    def test_unqualified_sample_respects_maximum(self):
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            port=StudyPort(folder,["running"]*6)
            self.assertEqual(self.sample(folder,port,qualifies=False),[])
            self.assertEqual(port.reads,list("012345"))
            self.assertEqual(port.history[-1]["inflight"],[])

    def test_throttle_drains_other_accepted_id(self):
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            port=StudyPort(folder,["running","throttled"])
            result=self.sample(folder,port)
            self.assertEqual(port.reads,["0"])
            self.assertEqual(len(result),1)
            self.assertEqual(port.history[-1]["queued"],[])

    def test_unconfirmed_dispatch_blocks_new_starts(self):
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            port=StudyPort(folder,["running","uncertain"])
            with self.assertRaisesRegex(RuntimeError,"Unresolved"):
                self.sample(folder,port)
            self.assertEqual(port.history[-1]["inflight"],["1"])
            self.assertEqual(port.history[-1]["accepted"],1)

    def test_preexisting_stop_prevents_start(self):
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            (folder/"STOP").touch()
            port=StudyPort(folder,[])
            self.assertEqual(self.sample(folder,port),[])
            self.assertEqual(port.history[-1]["accepted"],0)

    def test_no_new_request_after_cutoff(self):
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            port=StudyPort(folder,[])
            self.assertEqual(self.sample(folder,port,drain=ts(300)),[])
            self.assertEqual(port.history[-1]["accepted"],0)


if __name__=="__main__":
    unittest.main()
