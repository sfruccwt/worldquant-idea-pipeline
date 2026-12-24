"""Offline tests of the paired, preregistered signal addition study."""
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from brain_consultant import BASIC
import brain_idea_extension as study
from brain_idea_opening import read, write


def iso(ts):
    return datetime.fromtimestamp(ts, timezone.utc).isoformat()


def search(seed="0110"):
    settings = dict(neutralization="INDUSTRY", truncation=.01, decay=5)
    sources = [dict(code=f"ts_rank(close, {i+2})", settings=dict(settings, decay=i+2),
                    alpha=c) for i,c in enumerate("abcdefghi")]
    api = NS(BASE_SETTINGS=dict(universe="TOP3000", region="USA", instrumentType="EQUITY", delay=1),
             request_key=lambda r: (r["regular"], tuple(sorted(r["settings"].items()))))
    binding = dict(cycle=90, executor="independent", version="snapshot")
    plan = dict(question="Question", prediction="Prediction", comparison="Against the base",
                rejectIf="No material improvement", minSharpe=1.58, minConstrainedReturn=.02,
                axis="overlap", threshold=.035, seed=seed, binding=binding, slots=2, pairs=2, drain=iso(2400))
    pool = [(3., (0,1), 2., .68), (2., (0,2), 2., .69), (3.1, (0,1,2), 2.2, .6),
            (2.9, (0,1,3), 2.2, .54), (2.6, (3,4), 2., .68), (3., (3,4,5), 2.2, .63)]
    return NS(sources=sources, api=api, binding=binding, cycle=90, pool=pool, plan=plan, seen=set())


def observed(row, value=.04, checks=None):
    if checks is None:
        checks = [dict(name=n,result="PASS") for n in sorted(BASIC|{"LOW_2Y_SHARPE"})]
    data = dict(bookSize=200, checks=checks, sharpe=1.58, turnover=.17, returns=.10,
                investabilityConstrained=dict(bookSize=200, returns=value, turnover=.09))
    return dict(row, state="complete", alpha="sim"+row["id"],
                detail={"id":"sim"+row["id"],"is":data, "author":"owner", "status":"UNSUBMITTED"})


def snap(row, r=.45):
    return dict(alpha=row["alpha"], binding=row["binding"], job=row["id"], conflicts=[], missing=[],
                pairs=[dict(group="submitted", against="fixed", days=501, r=r, allowed=r<.7)])


class Design(unittest.TestCase):
    def test_no_unpaired_triples_or_weak_base(self):
        pool = search().pool
        result = study.extensions(pool, "overlap", .035)
        self.assertEqual(len(result),3)
        self.assertEqual(result[0][2][1],(0,1))
        self.assertEqual(result[0][3][1],(0,1,2))
        self.assertFalse(study.extensions([pool[2]], "overlap", .02))
        self.assertFalse(study.extensions([pool[0], (3.,(0,1,2),1.8,.44)], "overlap", .02))
        self.assertFalse(study.extensions([pool[0], (3.,(0,1,2),2.8,.72)], "quality", .05))
        self.assertEqual(3,len(study.extensions(pool,"quality",.15)))
        for axis, gap in (("other", .01), ("quality", float("nan")), ("overlap", -.1)):
            with self.assertRaises(ValueError):
                study.extensions(pool,axis,gap)

    def test_no_reuse_and_fixed_trading(self):
        for seed,order in (("40","base"),("41","third")):
            batch, flow = study.draw(search(seed), 4)
            self.assertEqual(len(batch),4)
            self.assertEqual(flow["distinctSources"],6)
            self.assertEqual(batch[0]["arm"],order)
            self.assertNotEqual(batch[2]["arm"],order)
            self.assertFalse(set(batch[0]["benchmarks"]) & set(batch[2]["benchmarks"]))
            self.assertEqual(batch[0]["settings"],batch[1]["settings"])
            self.assertEqual(batch[0]["settings"]["decay"],3)
            self.assertEqual(len({r["thesis"]["plannedAt"] for r in batch}),1)
            self.assertEqual([r["role"] for r in batch].count("control"),2)

    def test_previous_request_removes_whole_block(self):
        s=search()
        first=study.draw(s,1)[0][0]
        s.seen.add(s.api.request_key(dict(regular=first["formula"],settings=s.api.BASE_SETTINGS|first["settings"])))
        batch,flow=study.draw(s,2)
        self.assertEqual(len(batch),2)
        self.assertEqual(flow["excluded"]["priorRequest"],2)
        self.assertNotIn("a",batch[0]["benchmarks"])

    def test_local_rejection_excludes_both(self):
        with patch.object(study,"inspect_request",return_value={"errors":["error"]}):
            batch,flow=study.draw(search(),2)
        self.assertFalse(batch)
        self.assertEqual(flow["excluded"]["invalid"],3)

    def test_requires_two_slots_and_preregistered_hypothesis(self):
        args=NS(folder=Path("."),question="q",prediction="p",reject="r",pairs=2,threshold=.03,axis="overlap")
        s=search()
        trial=dict(s.binding,slots=2,drain=iso(100),ticket="ab")
        with patch.object(study,"authorize",return_value=trial),patch.object(study,"open_study") as run:
            study.main(args)
            self.assertEqual(run.call_args.args[2]["rejectIf"],"r")
            for prop,bad in (("question"," "),("prediction",""),("reject",""),("pairs",0),("threshold",0)):
                with self.assertRaises(ValueError):
                    study.main(NS(**(vars(args)|{prop:bad})))
            trial["slots"]=1
            with self.assertRaises(ValueError):
                study.main(args)
            self.assertEqual(run.call_count,1)


class Measurement(unittest.TestCase):
    opening={("submitted","fixed")}

    @classmethod
    def setUpClass(cls):
        cls.assignment=study.draw(search(),1)[0]

    def test_strict_constrained_return_and_unreported(self):
        for value,expected in ((.02,False),(.02001,True),(None,None),(float("inf"),None)):
            job=observed(self.assignment[0],value)
            result=study.observation(job,snap(job),self.opening)
            self.assertIs(result["initial"],expected)
        job=observed(self.assignment[0])
        job["detail"]["is"]["investabilityConstrained"]["bookSize"]=300
        self.assertIsNone(study.observation(job,snap(job),self.opening)["investable"])

    def test_checked_and_unknown_are_different(self):
        job=observed(self.assignment[0],checks=[])
        self.assertIsNone(study.observation(job,snap(job),self.opening)["initial"])
        self.assertFalse(study.observation(job,snap(job,.85),self.opening)["initial"])
        job=observed(self.assignment[0],checks=[dict(name="LOW_SHARPE",result="FAIL")])
        self.assertFalse(study.observation(job,{},self.opening)["initial"])

    def test_fixed_comparison_and_current_standard(self):
        job=observed(self.assignment[0])
        snapshot=snap(job)
        snapshot["pairs"].append(dict(group="reserve",against="later",days=600,r=.82,allowed=False))
        result=study.observation(job,snapshot,self.opening)
        self.assertEqual(result["maxR"],.45)
        self.assertFalse(result["coexistence"])
        snapshot["pairs"][0]["days"]=499
        self.assertIsNone(study.observation(job,snapshot,self.opening)["maxR"])
        self.assertIsNone(study.observation(job,dict(snap(job),missing=["absent"]),self.opening)["initial"])

    def test_wrong_identity_or_duplicate(self):
        job=observed(self.assignment[1])
        for key in ("alpha","binding","job"):
            with self.assertRaises(ValueError):
                study.observation(job,dict(snap(job),**{key:"other"}),self.opening)
        snapshot=snap(job)
        snapshot["pairs"]*=2
        with self.assertRaises(ValueError):
            study.observation(job,snapshot,self.opening)

    def test_assigned_missing_bounds(self):
        rows=[dict(base=dict(x=False),third=dict(x=True)), dict(base=dict(x=None),third=dict(x=False)),
              dict(base=dict(x=True),third=dict(x=True)),dict(base={},third={})]
        self.assertEqual(study.contrast(rows,"x")["bounds"],[-.25,.5])
        self.assertIsNone(study.contrast([],"x")["bounds"])

    def test_no_mixing_groups_or_settings(self):
        base,third=[dict(r,outcome={}) for r in self.assignment]
        for rows in ([base],[third,third],[base,dict(third,settings={})],[base,dict(third,benchmarks={"a","x","y"})]):
            with self.assertRaises(ValueError):
                study.paired(rows)

    def test_unchanged_assignments_only(self):
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            write(folder/"development.json",{"comparisonUniverse":{"fixed":"submitted"}})
            row=observed(self.assignment[0])
            for jobs in ([row,row],[dict(row,formula="another")],[dict(row,id="new")]):
                with self.assertRaises(ValueError):
                    study.report(folder,self.assignment,jobs)
            report=study.report(folder,self.assignment,[row])
            self.assertEqual(report["metrics"]["investable"]["measured"],0)
            self.assertEqual(report["initial"]["bounds"],[-1.,1.])


class Simulations:
    ACTIVE={"running","sending","uncertain","unresolved","awaiting_detail"}

    def __init__(self,folder,states):
        self.folder=folder
        self.states=iter(states)
        self.waves=[]
        self.reads=[]
        self.jobs=[]
        self.dispatch=NS(receive=self.receive, save=self.save,
                         stopped=lambda:(folder/"STOP").exists(), reconcile=lambda j,jobs:None)
        self.research=NS(now=lambda:iso(110), get=lambda _:None,
                         actual_key=lambda d:d["id"], request_key=lambda k:k)
        self.reserve=NS(idea_diagnostics=lambda j,get:snap(j, .48 if j["arm"]=="base" else .39))

    def save(self,jobs,value=None):
        if isinstance(jobs,str):
            write(self.folder/jobs,value)
        else:
            self.jobs=jobs

    def register(self,jobs,history,paths,account_details):
        for r in read(paths[0]):
            jobs.append(dict(r,request="sim"+r["id"],state="planned"))
        return []

    def fill_slots(self,jobs,scoped,idea,slots,deadline,measured):
        assert not any(r["state"] in self.ACTIVE for r in jobs)
        assert len(scoped) == slots == 2 and set(x["id"] for x in jobs) >= scoped
        self.waves.append(scoped)
        for j in jobs:
            if j["id"] in scoped:
                j.update(state=next(self.states))
                if j["state"]=="running":
                    j["dispatch"]={"status":201}
                elif j["state"] in {"throttled","uncertain"}:
                    break

    def receive(self,j,jobs):
        self.reads.append(j["id"])
        j.update(observed(j,.05 if j["arm"]=="third" else .04))

    def authentication_rejection(self,j):
        return False


class Integration(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder=Path(tmp.name)
        self.s=search()
        write(self.folder/"development.json",dict(comparisonUniverse={"fixed":"submitted"}))

    def sample(self,states):
        self.port=port=Simulations(self.folder,states)
        with patch.object(study,"ownership",return_value=("owner",{},{},set())), \
             patch.object(study,"Search",return_value=self.s), patch.object(study,"monitor_accepted"), \
             patch.object(study,"authorize"), patch.object(study,"current_trial"), \
             patch.object(study.time,"time",return_value=100),patch.object(study.time,"sleep"):
            study.run(self.folder,port,self.s.plan)
        return read(self.folder/"extension-results.json")["summary"]

    def test_measured_pair_and_zero_admissions(self):
        stats=self.sample(["running"]*4)
        self.assertEqual(len(self.port.waves),2)
        self.assertEqual(stats["groups"],2)
        self.assertEqual(stats["metrics"]["maxR"]["lower"],2)
        self.assertAlmostEqual(stats["metrics"]["investable"]["median"],.01)
        self.assertEqual(stats["initial"]["counts"],{"both":2})
        self.assertTrue(all(j["admission"]["status"]=="study" for j in self.port.jobs))
        self.assertEqual(len(list(self.folder.glob("study-pairs-*.json"))),4)
        self.assertEqual(read(self.folder/"checkpoint.json")["inflight"],[])

    def test_unaccepted_requests_are_not_retried(self):
        report=self.sample(["running","throttled"])
        self.assertEqual(len(self.port.waves),1)
        self.assertEqual(len(self.port.reads),1)
        self.assertEqual(report["groups"],2)
        self.assertEqual(report["initial"]["counts"],{"unknown":2})
        cp=read(self.folder/"checkpoint.json")
        self.assertFalse(cp["queued"] or cp["inflight"])
        self.assertEqual(cp["accepted"],1)

    def test_wait_for_every_201_and_preserve_uncertain(self):
        with self.assertRaisesRegex(RuntimeError,"Pending receipts"):
            self.sample(["running","uncertain"])
        cp=read(self.folder/"checkpoint.json")
        self.assertEqual((cp["accepted"],cp["completed"],len(cp["inflight"])),(1,1,1))
        self.assertEqual(len(self.port.waves),1)

    def test_rejection_leaves_missing_arm_observable(self):
        report=self.sample(["rejected","running","running","running"])
        self.assertEqual(report["metrics"]["maxR"]["measured"],1)
        self.assertEqual(report["initial"]["bounds"],[0.,.5])
        self.assertEqual(read(self.folder/"checkpoint.json")["accepted"],3)

    def test_no_new_request_after_stop(self):
        (self.folder/"STOP").touch()
        stats=self.sample([])
        self.assertFalse(self.port.waves)
        self.assertEqual(stats["initial"]["bounds"],[-1.,1.])

    def test_no_new_pair_near_cutoff(self):
        self.s.plan["drain"]=iso(240)
        self.sample([])
        self.assertFalse(self.port.waves)

    def test_no_matching_pair(self):
        self.s.pool=[]
        self.assertEqual(self.sample([])["groups"],0)
        self.assertEqual(read(self.folder/"extension-close.json")["outcome"],"no_pairs")

    def test_inconsistent_detail_or_missing_receipt(self):
        port=Simulations(self.folder,[])
        row=observed(study.draw(self.s,1)[0][0])
        row["request"]=row["alpha"]
        with self.assertRaises(PermissionError):
            study.measure(self.folder,port,row,"unrelated")
        with self.assertRaises(RuntimeError):
            study.measure(self.folder,port,row,"owner")


class Decay(unittest.TestCase):
    def setUp(self):
        self.s=search()
        self.s.plan["experiment"]="decay"
        self.batch,self.flow=study.draw(self.s,2)

    def test_identical_three_signal_formula(self):
        self.assertEqual(len(self.batch),4)
        self.assertEqual(self.flow["distinctSources"],6)
        self.assertEqual([r["arm"] for r in self.batch],["standard","longer","longer","standard"])
        for a,b in (self.batch[:2],self.batch[2:]):
            self.assertEqual(a["formula"],b["formula"])
            self.assertEqual(a["benchmarks"],b["benchmarks"])
            self.assertEqual(len(a["benchmarks"]),3)
            self.assertEqual({a["settings"]["decay"],b["settings"]["decay"]},{8,12})
            self.assertEqual(a["settings"]|{"decay":0},b["settings"]|{"decay":0})
            self.assertEqual({a["role"],b["role"]},{"candidate","control"})

    def test_eliminate_previously_measured_formula_at_any_decay(self):
        prior=self.s.api.request_key(dict(regular=self.batch[0]["formula"],settings={"decay":30}))
        self.s.seen.add(prior)
        batch,stats=study.draw(self.s,2)
        self.assertGreaterEqual(stats["excluded"]["priorFormula"],1)
        self.assertFalse(any(r["formula"]==self.batch[0]["formula"] for r in batch))

    def test_extra_trading_or_signal_changes_rejected(self):
        a,b=[dict(r,outcome={}) for r in self.batch[:2]]
        for other in (dict(b,formula="different"),dict(b,benchmarks={"a":"a"}),
                      dict(b,settings=dict(b["settings"],decay=11)),dict(b,settings=dict(b["settings"],truncation=.2))):
            with self.assertRaisesRegex(ValueError,"decay"):
                study.paired([a,other],study.DECAY)

    def test_same_book_and_test_period(self):
        j=observed(self.batch[0])
        j["detail"]["test"]=dict(bookSize=200, startDate="2022-12-31", sharpe=.42, turnover=.15,
                                  investabilityConstrained=dict(bookSize=200,returns=.03,turnover=.08))
        row=study.observation(j,{},set())
        self.assertEqual((row["testSharpe"],row["testInvestable"],row["testConstrainedTurnover"]),(.42,.03,.08))
        j["detail"]["test"]["investabilityConstrained"]["bookSize"]=1
        self.assertIsNone(study.observation(j,{},set())["testInvestable"])
        j["detail"]["test"]["startDate"]="2020-01-01"
        self.assertNotIn("testSharpe",study.observation(j,{},set()))

    def test_missing_test_keeps_primary_effect_and_unseen_groups(self):
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            write(folder/"extension-plan.json", self.s.plan)
            write(folder/"development.json",dict(comparisonUniverse={"fixed":"submitted"}))
            jobs=[observed(self.batch[0],.01),observed(self.batch[1],.05)]
            for j in jobs:
                write(folder/("study-pairs-"+j["alpha"]+".json"),snap(j))
            out=study.report(folder,self.batch,jobs)
            self.assertEqual(out["metrics"]["testInvestable"]["measured"],0)
            self.assertAlmostEqual(out["metrics"]["investable"]["median"],.04)
            self.assertEqual(out["initial"],dict(counts=dict(longer=1,unknown=1),bounds=[0.,1.]))
            self.assertEqual(read(folder/"extension-results.json")["pairs"][0]["standard"]["job"],jobs[0]["id"])

    def test_true_duplicate_forced_alternate_formula(self):
        self.s.sources[3]["code"]=self.s.sources[0]["code"]
        self.s.sources[4]["code"]=self.s.sources[1]["code"]
        self.s.sources[5]["code"]=self.s.sources[2]["code"]
        batch,stats=study.draw(self.s,2)
        self.assertEqual(len(batch),2)
        self.assertEqual(stats["excluded"]["priorFormula"],1)


if __name__=="__main__":
    unittest.main()
