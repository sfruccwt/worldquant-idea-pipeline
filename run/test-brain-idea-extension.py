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
        assert 1 <= len(scoped) <= slots == 2 and set(x["id"] for x in jobs) >= scoped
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


class Weight(unittest.TestCase):
    def setUp(self):
        self.s = search()
        self.s.plan["experiment"] = "weight"
        self.batch, self.flow = study.draw(self.s, 2)
        self.arms = {r["arm"]:r for r in self.batch[:3]}

    def entries(self):
        return [dict(row,outcome=dict(sharpe=2.,testOrdinary=.01,initial=True)) for row in self.batch]

    def test_registered_order_and_only_new_term_changes(self):
        self.assertEqual(self.flow["groups"], 2)
        self.assertEqual(len(self.batch), 6)
        self.assertEqual(self.flow["distinctSources"], 6)
        self.assertEqual([r["arm"] for r in self.batch[:3]], list(study.WEIGHT))
        base, half, full = [self.arms[k] for k in study.WEIGHT]
        self.assertEqual(list(half["benchmarks"]), list(full["benchmarks"]))
        self.assertEqual(set(full["benchmarks"]) - set(base["benchmarks"]), {"c"})
        self.assertEqual(half["formula"], full["formula"].replace("zscore(src2xout)", "0.5*zscore(src2xout)"))
        self.assertNotIn("sharpeProxy", half["forecast"])
        self.assertEqual([x["forecast"]["multiplier"] for x in self.batch[:3]], [0,.5,1])
        self.assertTrue(all(x["settings"] == base["settings"] for x in self.batch[:3]))
        self.assertEqual(base["settings"]["decay"], 8)

    def test_added_signal_can_be_first_or_middle(self):
        for pos in (0, 1):
            s = search()
            s.plan["experiment"]="weight"
            basis = tuple(k for k in range(3) if k!=pos)
            s.pool = [(3., basis, 2., .7), (3., (0,1,2), 2.2, .6)]
            rows, _ = study.draw(s,1)
            self.assertEqual(len(rows),3)
            self.assertIn(f"0.5*zscore(src{pos}xout)", rows[1]["formula"])
            self.assertEqual(rows[1]["forecast"]["additional"], s.sources[pos]["alpha"])

    def test_balance_every_six_orders(self):
        for offset in range(6):
            orders = [tuple(study.ordered_weight(study.WEIGHT, offset, i)) for i in range(6)]
            self.assertEqual(len(set(orders)),6)
            for k in range(3):
                for arm in study.WEIGHT:
                    self.assertEqual(sum(row[k]==arm for row in orders),2)

    def test_preexisting_formula_drops_the_group(self):
        for member in self.arms.values():
            s = search()
            s.plan["experiment"] = "weight"
            s.seen = {(member["formula"], (("decay", 19),))}
            rows, flow = study.draw(s,2)
            self.assertTrue(all(member["formula"]!=r["formula"] for r in rows))
            self.assertGreater(flow["excluded"]["priorFormula"],0)

    def test_modified_arm_or_source_is_rejected(self):
        for mutation in ("coefficient","term","source","settings","weight"):
            from copy import deepcopy
            entries = deepcopy(self.entries())
            half = entries[1]
            if mutation=="coefficient":
                half["formula"]=half["formula"].replace("0.5*","0.9*")
            elif mutation=="term":
                half["formula"]=half["formula"].replace("0.5*","").replace("zscore(src0xout)","0.5*zscore(src0xout)")
            elif mutation=="source":
                half["benchmarks"]={"a":"a","b":"b","d":"d"}
            elif mutation=="weight":
                half["forecast"]["multiplier"]=1
            else:
                half["settings"]["decay"]=9
            with self.assertRaises(ValueError):
                study.weight_effects(entries,{"fixed"})

    def test_unknown_group_is_retained_in_every_comparison(self):
        entries = self.entries()
        for row in entries:
            if row["block"] == 2:
                row["outcome"] = {"state":"unsent"}
            else:
                w = row["forecast"]["multiplier"]
                row["outcome"].update(investable=.04+w*.02, initial=bool(w))
        result = study.weight_effects(entries, {"fixed"})
        by = result["summary"]["effects"]
        self.assertEqual(len(result["groups"]),2)
        for arm, expected in (("half-base", .01), ("third-base", .02), ("half-third", -.01)):
            self.assertEqual(by[arm]["metrics"]["testOrdinary"]["measured"],1)
            self.assertAlmostEqual(by[arm]["metrics"]["investable"]["median"],expected)
        self.assertEqual(by["half-base"]["initial"]["bounds"],[0.,1.])
        self.assertEqual(by["half-third"]["initial"]["bounds"],[-.5,.5])

    def test_missing_arm_is_not_an_assigned_but_unobserved_group(self):
        rows = self.entries()
        for invalid in (rows[1:], rows+[rows[0]]):
            with self.assertRaises(ValueError):
                study.weight_effects(invalid,{"fixed"})

    def test_two_simulations_at_once_for_three_arms(self):
        run = Integration()
        run.setUp()
        self.addCleanup(run.doCleanups)
        run.s.plan["experiment"] = "weight"
        write(run.folder/"extension-plan.json",run.s.plan)
        stats = run.sample(["running"]*6)
        self.assertEqual(len(run.port.waves),3)
        self.assertEqual(len(run.port.reads),6)
        self.assertEqual(stats["groups"],2)
        self.assertEqual(stats["effects"]["half-base"]["initial"]["counts"],{"both":2})
        self.assertTrue(all(j["admission"]["status"]=="study" for j in run.port.jobs))
        self.assertFalse(read(run.folder/"checkpoint.json")["inflight"])

    def test_odd_number_of_groups_uses_only_the_remaining_request(self):
        run = Integration()
        run.setUp()
        self.addCleanup(run.doCleanups)
        run.s.plan.update(experiment="weight",pairs=1)
        write(run.folder/"extension-plan.json",run.s.plan)
        stats=run.sample(["running"]*3)
        self.assertEqual([len(w) for w in run.port.waves],[2,1])
        self.assertEqual(stats["groups"],1)

    def test_throttle_preserves_all_members_with_no_retry(self):
        run=Integration()
        run.setUp()
        self.addCleanup(run.doCleanups)
        run.s.plan["experiment"]="weight"
        write(run.folder/"extension-plan.json",run.s.plan)
        stats=run.sample(["running","throttled"])
        self.assertEqual(len(run.port.reads),1)
        self.assertEqual(len(run.port.waves),1)
        self.assertEqual(stats["groups"],2)
        self.assertEqual(stats["effects"]["half-third"]["initial"]["bounds"],[-1.,1.])
        self.assertFalse(read(run.folder/"checkpoint.json")["inflight"])


class Neutral(unittest.TestCase):
    def setUp(self):
        self.s = search()
        self.s.plan["experiment"] = "neutral"
        self.batch, self.flow = study.draw(self.s, 2)

    def test_only_neutralization_changes(self):
        self.assertEqual(self.flow["distinctSources"], 6)
        self.assertEqual([r["arm"] for r in self.batch], ["industry","subindustry","subindustry","industry"])
        for pair in (self.batch[:2], self.batch[2:]):
            a,b = sorted(pair, key=lambda r:r["arm"])
            self.assertEqual(a["formula"], b["formula"])
            self.assertEqual(list(a["benchmarks"]), list(b["benchmarks"]))
            self.assertEqual(len(a["benchmarks"]), 3)
            self.assertEqual(a["settings"], dict(neutralization="INDUSTRY",truncation=.01,decay=8))
            self.assertEqual(b["settings"], dict(a["settings"],neutralization="SUBINDUSTRY"))
            self.assertEqual((a["role"], b["role"]), ("control", "candidate"))

    def test_that_formula_at_a_third_setting_excludes_the_pair(self):
        self.s.seen.add(self.s.api.request_key(dict(regular=self.batch[0]["formula"],
                                                     settings={"neutralization":"MARKET"})))
        fresh, stats = study.draw(self.s, 2)
        self.assertGreaterEqual(stats["excluded"]["priorFormula"], 1)
        self.assertFalse(any(j["formula"]==self.batch[0]["formula"] for j in fresh))

    def test_unplanned_formula_decay_and_missing_side(self):
        a,b = [dict(r,outcome={}) for r in self.batch[:2]]
        for change in (dict(formula="x"),dict(settings=dict(b["settings"],decay=12)),
                       dict(settings=dict(b["settings"],neutralization="MARKET")),dict(benchmarks={})):
            with self.assertRaisesRegex(ValueError, "neutralization"):
                study.paired([a,dict(b,**change)], study.NEUTRAL)
        with self.assertRaisesRegex(ValueError, "Both assignments"):
            study.paired([a],study.NEUTRAL)

    def test_displayed_equality_keeps_platform_decision(self):
        row = dict(name="LOW_SUB_UNIVERSE_SHARPE", value=.99,limit=.99,result="FAIL")
        self.assertEqual(study.subpool([row]), dict(subMargin=0.,subPass=False,subSharpe=.99,subLimit=.99))
        self.assertIs(study.subpool([dict(row,result="PASS")])["subPass"],True)
        self.assertIsNone(study.subpool([dict(row,result="PENDING")])["subPass"])

    def test_partial_and_ambiguous_checks(self):
        row = dict(name="LOW_SUB_UNIVERSE_SHARPE",value=.73,result="PASS")
        self.assertEqual(study.subpool([]), {})
        self.assertEqual(study.subpool([row,row]), {})
        self.assertEqual(study.subpool([row]), dict(subSharpe=.73,subLimit=None,subMargin=None,subPass=True))
        for v in (True, "0.7", float("inf")):
            self.assertIsNone(study.subpool([dict(row,limit=v)])["subMargin"])

    def test_margin_pass_test_and_unknown_denominators(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            write(folder/"extension-plan.json",self.s.plan)
            write(folder/"development.json",dict(comparisonUniverse={"fixed":"submitted"}))
            jobs = []
            for row,value,limit,result in zip(self.batch,[.91,.93,1.1],[.94,.91,.9],["FAIL","PASS","PASS"]):
                job = observed(row)
                checks = job["detail"]["is"]["checks"]
                selected = next(c for c in checks if c["name"]=="LOW_SUB_UNIVERSE_SHARPE")
                selected.update(value=value,limit=limit,result=result)
                job["detail"]["test"] = dict(bookSize=200,startDate="2022-12-31",returns=.05)
                write(folder/("study-pairs-"+job["alpha"]+".json"),snap(job))
                jobs.append(job)
            stats = study.report(folder,self.batch,jobs)
            changes = read(folder/"extension-results.json")["pairs"][0]["change"]
            self.assertEqual([changes[key] for key in study.SUBPOOL], [.02,-.03,.05])
            self.assertEqual(stats["metrics"]["subMargin"],dict(measured=1,median=.05,higher=1,lower=0))
            self.assertEqual(stats["metrics"]["testOrdinary"]["measured"],1)
            self.assertEqual(stats["subPass"], dict(counts={"subindustry":1,"unknown":1},bounds=[.5,1.]))
            self.assertEqual(stats["subPass"], stats["initial"])


class MarketComparison(unittest.TestCase):
    def setUp(self):
        self.search = search("0111")
        self.search.plan["experiment"] = "market"
        self.batch, self.flow = study.draw(self.search, 2)

    def test_same_positions_rule_with_alternating_order(self):
        self.assertEqual([j["arm"] for j in self.batch], ["market","industry","industry","market"])
        self.assertEqual(self.flow["distinctSources"],6)
        self.assertEqual(len({j["id"] for j in self.batch}),4)
        for pair in (self.batch[:2],self.batch[2:]):
            left,right=sorted(pair,key=lambda j:j["arm"])
            self.assertEqual(left["role"],"control")
            self.assertEqual(right["role"],"candidate")
            self.assertEqual(left["settings"],dict(neutralization="INDUSTRY",decay=8,truncation=.01))
            self.assertEqual(right["settings"],dict(left["settings"],neutralization="MARKET"))
            self.assertEqual(left["formula"],right["formula"])
            self.assertEqual(list(left["benchmarks"]),list(right["benchmarks"]))
            self.assertEqual(right["forecast"]["neutralization"],"MARKET")
            self.assertEqual(left["forecast"]["contrast"],"market")

    def test_registration_excludes_formulas_seen_at_other_settings(self):
        prior = dict(regular=self.batch[0]["formula"],settings={"neutralization":"SUBINDUSTRY"})
        self.search.seen.add(self.search.api.request_key(prior))
        chosen,stats = study.draw(self.search,2)
        self.assertGreaterEqual(stats["excluded"]["priorFormula"],1)
        self.assertNotIn(prior["regular"], {j["formula"] for j in chosen})

    def test_crossed_group_and_changed_turnover_settings_rejected(self):
        right,left=[dict(j,outcome={}) for j in self.batch[:2]]
        for change in (dict(neutralization="SUBINDUSTRY"),dict(decay=6),dict(truncation=.03)):
            other = dict(right,settings=right["settings"] | change)
            with self.assertRaisesRegex(ValueError,"neutralization"):
                study.paired([left,other],study.MARKET)
        with self.assertRaisesRegex(ValueError,"Both assignments"):
            study.paired([left,right],study.NEUTRAL)

    def test_market_minus_industry_preserves_unknowns_and_test_book(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root/"extension-plan.json",self.search.plan)
            write(root/"development.json",dict(comparisonUniverse={"fixed":"submitted"}))
            jobs=[]
            for r in self.batch[:3]:
                market = r["arm"]=="market"
                j = observed(r,.07 if market else .05)
                sub = next(x for x in j["detail"]["is"]["checks"] if x["name"]=="LOW_SUB_UNIVERSE_SHARPE")
                sub.update(value=.8 if market else .9,limit=.85,result="FAIL" if market else "PASS")
                j["detail"]["test"]=dict(startDate="2022-12-31",bookSize=200,returns=.03,
                    investabilityConstrained=dict(bookSize=200,returns=.025 if market else .02))
                jobs.append(j)
                write(root/("study-pairs-"+j["alpha"]+".json"),snap(j))
            stats=study.report(root,self.batch,jobs)
            table=read(root/"extension-results.json")
            first,second=table["pairs"]
            self.assertAlmostEqual(first["change"]["investable"],.02)
            self.assertAlmostEqual(first["change"]["testInvestable"],.005)
            self.assertEqual(first["change"]["subMargin"],-.1)
            self.assertEqual(second["market"]["state"],"unsent")
            self.assertEqual(stats["subPass"],dict(counts={"industry":1,"unknown":1},bounds=[-1.,-.5]))
            self.assertEqual(stats["initial"],stats["subPass"])
            self.assertEqual(stats["metrics"]["investable"]["measured"],1)


class Reconnect(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = root = Path(temp.name)
        config = search()
        self.plan = dict(config.plan, experiment="addition")
        self.ticket = dict(config.binding, slots=2, ticket=config.plan["seed"],
                           drain=config.plan["drain"], start=iso(10))
        self.batch,_ = study.draw(config,2)
        self.port = port = Simulations(root,["running","running"])
        port.research.BASE_SETTINGS = config.api.BASE_SETTINGS
        port.research.get = lambda _:{"body":{"id":"owner"}}
        port.research.account = lambda **kw:{}
        port.research.request_key = config.api.request_key
        port.research.actual_key = lambda r: (r["key"][0], tuple(map(tuple,r["key"][1])))
        def receive(j,jobs):
            port.receive(j,jobs)
            j["detail"]["key"] = port.research.request_key(j["request"])
        port.dispatch.receive = receive
        start = dict(pid=99,startedAt=self.ticket["start"],binding=config.binding)
        self.jobs = []
        for i,r in enumerate(self.batch):
            request = dict(type="REGULAR",regular=r["formula"],settings=port.research.BASE_SETTINGS | r["settings"])
            j = dict(r,state="planned",request=request)
            if i<2:
                name = "dispatch-"+str(i)
                sid = "pending"+str(i)
                receipt = dict(status=201,headers={"location":"/simulations/"+sid})
                j.update(state="running",dispatch=receipt,simulation=sid,attempts=[name],dispatchCommand=name)
                write(root/(name+".json"),receipt)
            self.jobs.append(j)
        self.error = "Error: MCP request timeout"
        self.command = dict(id="read-id", action="api", request=dict(method="GET",path="/simulations/pending0"))
        for name,value in {"worker":start, "trial-start":start, "binding":config.binding,
                "browser-cleanup":dict(closed=True,remaining=0,at=iso(90)),
                "consultant-history":dict(account="owner",cutoff=iso(10),rows=[]),
                "development":dict(comparisonUniverse={"fixed":"submitted"}),
                "extension-plan":self.plan,"extension-batch":self.batch,
                "command":self.command,"read-id":dict(error=self.error)}.items():
            write(root/(name+".json"),value)
        for mock in (patch.object(study, "worker", return_value=port),
                     patch.object(study, "authorize", return_value=self.ticket),
                     patch.object(study, "current_trial"), patch.object(study,"monitor_accepted"),
                     patch.object(study.time,"time",return_value=100),patch.object(study.time,"sleep")):
            mock.start()
            self.addCleanup(mock.stop)

    def prepare(self):
        self.assertTrue(study.pause_on_read(self.folder,self.port,self.jobs,0,self.error))
        write(self.folder/"results-state.json",self.jobs)
        study.snapshot(self.port,self.jobs,"interrupted")

    def connect(self,folder,mod,on_ready):
        on_ready()
        write(folder/"browser-cleanup.json",dict(closed=True,remaining=0,at=iso(160)))

    def resume(self):
        with patch.object(study,"connected",self.connect):
            study.resume(self.folder)

    def test_continue_original_block_before_next_two_sends(self):
        self.prepare()
        self.resume()
        ids = [j["id"] for j in self.jobs]
        self.assertEqual(self.port.waves,[set(ids[2:])])
        self.assertEqual(self.port.reads,ids)
        self.assertEqual(read(self.folder/"checkpoint.json")["completed"],4)
        self.assertEqual(read(self.folder/"extension-resume.json")["jobs"],self.jobs)
        with self.assertRaises(PermissionError):
            self.resume()

    def test_partial_completion_and_remaining_detail(self):
        self.port.dispatch.receive(self.jobs[1],self.jobs)
        self.port.reads.clear()
        self.jobs[0].update(state="awaiting_detail",alpha="detail")
        self.command["request"]["path"] = "/alphas/detail"
        write(self.folder/"command.json",self.command)
        self.prepare()
        self.resume()
        self.assertNotIn(self.jobs[1]["id"],self.port.reads)
        self.assertEqual(len(self.port.waves),1)

    def test_no_continuation_of_uncertain_post_or_unrelated_get(self):
        for method,path in (("POST","/simulations"),("GET","/simulations/other")):
            write(self.folder/"command.json",dict(self.command,request=dict(method=method,path=path)))
            self.assertFalse(study.pause_on_read(self.folder,self.port,self.jobs,0,self.error))
        write(self.folder/"command.json",self.command)
        self.jobs[1]["state"]="uncertain"
        self.assertFalse(study.pause_on_read(self.folder,self.port,self.jobs,0,self.error))

    def test_no_new_dispatch_after_an_intervening_match(self):
        self.prepare()
        key=self.port.research.request_key(self.jobs[-1]["request"])
        self.port.research.account=lambda **kw: {"new":dict(author="owner",type="REGULAR",key=key)}
        self.resume()
        self.assertEqual(read(self.folder/"extension-close.json")["outcome"],"history_changed")
        self.assertEqual(read(self.folder/"extension-refresh.json")["conflicts"],[self.jobs[-1]["id"]])
        self.assertEqual(len(self.port.reads),2)
        self.assertFalse(self.port.waves or read(self.folder/"checkpoint.json")["queued"])

    def test_reject_modified_plan_worker_wave_or_queue(self):
        self.prepare()
        for filename,field,value in (("extension-plan","drain",iso(4000)),("worker","binding",{}),
                ("extension-interruption","index",1),("checkpoint","phase","paused"),("dispatch-0","status",403)):
            path=self.folder/(filename+".json")
            item=read(path)
            write(path, dict(item,**{field:value}))
            with self.assertRaises((PermissionError,ValueError)):
                self.resume()
            write(path,item)
        for name,value in (("request",{}),("dispatchCommand","sent"),("attempts",[]),
                            ("state","superseded"),("requestStartedAt",iso(75))):
            write(self.folder/"results-state.json",self.jobs[:-1]+[dict(self.jobs[-1],**{name:value})])
            with self.assertRaises(ValueError):
                self.resume()
        self.assertFalse(self.port.waves or self.port.reads)

    def test_stop_deadline_and_unclean_exit_precede_connection(self):
        self.prepare()
        with patch.object(study.time,"time",return_value=2400), self.assertRaises(PermissionError):
            self.resume()
        write(self.folder/"browser-cleanup.json",dict(closed=False))
        with self.assertRaises(RuntimeError):
            self.resume()
        (self.folder/"STOP").touch()
        with self.assertRaises(PermissionError):
            self.resume()
        self.assertFalse(self.port.reads)

    def test_confirm_same_account_before_queries(self):
        self.prepare()
        self.port.research.get=lambda _ : {"body":{"id":"other"}}
        with self.assertRaises(PermissionError):
            self.resume()
        self.assertFalse(self.port.waves or self.port.reads)

    def test_no_new_pair_with_little_time(self):
        self.prepare()
        with patch.object(study.time,"time",return_value=2300):
            self.resume()
        self.assertEqual(len(self.port.reads),2)
        self.assertFalse(self.port.waves)
        self.assertEqual(read(self.folder/"extension-close.json")["outcome"],"cutoff")

    def test_interruption_keeps_tail_only_once(self):
        port=self.port
        def register(jobs,*args,**kwargs):
            jobs.extend(self.jobs)
            return []
        port.register=register
        for job in self.jobs[:2]:
            job["state"]="planned"
            for k in ("dispatch", "simulation", "attempts", "dispatchCommand"):
                job.pop(k)
        def disconnect(j,jobs):
            raise RuntimeError(self.error)
        port.dispatch.receive=disconnect
        def dispatch(jobs,scoped,*args,**kwargs):
            port.waves.append(scoped)
            for i,j in enumerate(jobs[:2]):
                name="dispatch-"+str(i)
                j.update(state="running",dispatch=read(self.folder/(name+".json")),attempts=[name],
                         dispatchCommand=name,simulation="pending"+str(i))
        port.fill_slots=dispatch
        with self.assertRaisesRegex(RuntimeError,"MCP request timeout"):
            study.test_blocks(self.folder,port,self.plan,"owner",{},{},self.batch)
        self.assertEqual(read(self.folder/"checkpoint.json")["queued"],[j["id"] for j in self.jobs[2:]])
        write(self.folder/"results-state.json",self.jobs)
        with self.assertRaisesRegex(RuntimeError,"MCP request timeout"):
            self.resume()
        self.assertFalse(read(self.folder/"checkpoint.json")["queued"])
        self.assertEqual(read(self.folder/"checkpoint.json")["inflight"],[j["id"] for j in self.jobs[:2]])
        self.assertEqual(port.waves,[{j["id"] for j in self.jobs[:2]}])

    def test_same_formula_and_other_settings_on_a_new_id(self):
        self.plan["experiment"]="neutral"
        key=self.port.research.request_key(self.jobs[2]["request"])
        self.port.research.account=lambda **kw: {
            "new":dict(author="owner",type="REGULAR",key=(key[0],(("decay",12),)))}
        conflicts=study.recent_requests(self.folder,self.port,"owner",self.jobs,self.plan,{"cutoff":iso(15)})
        self.assertIn(self.jobs[2]["id"],conflicts)

    def test_permanent_seal_and_same_wave_completion(self):
        self.port.dispatch.receive(self.jobs[0],self.jobs)
        key=self.port.research.request_key(self.jobs[3]["request"])
        self.port.research.account=lambda **kw: {
            self.jobs[0]["alpha"]:dict(author="owner",type="REGULAR",key=key)}
        query=(self.folder,self.port,"owner",self.jobs,self.plan,{"cutoff":iso(15)})
        self.assertEqual(study.recent_requests(*query),[])
        with patch.object(study,"settled_requests",return_value={key:"closed"}):
            self.assertEqual(study.recent_requests(*query),[self.jobs[3]["id"]])

    def test_stale_close_insufficient(self):
        self.prepare()
        def lost_exit(folder,mod,on_ready):
            on_ready()
        with patch.object(study,"connected",lost_exit), self.assertRaisesRegex(RuntimeError,"closure"):
            study.resume(self.folder)


if __name__=="__main__":
    unittest.main()
