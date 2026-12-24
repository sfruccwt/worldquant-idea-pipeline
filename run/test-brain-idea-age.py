"""Receipt and schedule tests for a paired study of age at the first check."""
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from brain_consultant import BASIC
from brain_idea_opening import read, write
import brain_idea_age as age


def iso(t):
    return datetime.fromtimestamp(t,timezone.utc).isoformat()


def completed(name, t):
    return dict(id=name,alpha="result"+name,state="complete",completedAt=iso(t),
                economicReview=dict(retain=True),admission=dict(status="study",coexistenceChecked=True))


def response(alpha, state, now):
    checks=[dict(name=n,result="PASS") for n in sorted(BASIC | {"LOW_2Y_SHARPE","DATA_DIVERSITY","SELF_CORRELATION"})]
    checks.append(dict(name="PROD_CORRELATION",result=state,limit=.7))
    body="" if state in {"empty","throttled"} else {"id":alpha,"is":{"checks":checks}}
    return dict(status=429 if state=="throttled" else 200,path=age.evidence.path(alpha,"check"),body=body,at=iso(now))


def event(row,t,index,state,retry=1):
    alpha="result"+row["job"]
    reply=response(alpha,state,t)
    return dict(row,index=index,alpha=alpha,route="check",response=reply,at=iso(t),
                result=age.result_of(alpha,"check",reply),retryAfter=retry)


def replay(seed,mode,delay=95,stop=3500):
    jobs={str(i):dict(id=str(i),state="planned") for i in range(8)}
    slots=age.placement(list(jobs.values()),seed)
    held=[s["job"] for s in slots if s["arm"]=="held"]
    for i,name in enumerate(held):
        jobs[name]=completed(name,(i//2+1)*delay)
    now=2*delay
    logs=[]
    for _ in range(40):
        item=age.next_task(slots,jobs,logs,now,stop)
        if not item:
            return slots,jobs,logs
        assert item["due"]>=now and item["due"]<stop
        name=item["job"]
        if item["action"]=="simulate":
            assert jobs[name]["state"]=="planned" and item["arm"]=="prompt"
            now=item["due"]+delay
            jobs[name]=completed(name,now)
        else:
            now=item["due"]+1
            state=mode(item["index"],len(logs))
            logs.append(event(item,now,item["index"],state))
    raise AssertionError("Schedule did not converge")


class Placement(unittest.TestCase):
    def test_balanced_across_seeds(self):
        jobs=[dict(id=i+1) for i in range(8)]
        prompt=[0]*8
        for seed in range(32):
            rows=age.placement(jobs,f"{seed//2:x}{seed%2:x}")
            self.assertEqual(len(rows),8)
            self.assertEqual(sum(s["arm"]=="prompt" for s in rows[::2]),2)
            for i in range(4):
                pair=rows[2*i:2*i+2]
                self.assertEqual({s["job"] for s in pair},{2*i+1,2*i+2})
                self.assertEqual({s["arm"] for s in pair},{"prompt","held"})
                for s in pair:
                    prompt[s["job"]-1]+=(s["arm"]=="prompt")
        self.assertEqual(prompt,[16]*8)

    def test_keep_missing_slots(self):
        slots=age.placement([dict(id="x")],"1e")
        self.assertEqual(sum(x["job"] is None for x in slots),7)
        self.assertIsNone(age.next_task(slots,{"x":dict(state="failed",id="x")},[],0,3600))

    def test_reject_reuse_or_oversupply(self):
        for ids in (["a","a"],range(9)):
            with self.assertRaises(ValueError):
                age.placement([dict(id=i) for i in ids],"11")


class Timing(unittest.TestCase):
    def test_delayed_start_and_gap(self):
        row=dict(pair=1,arm="held",job="x")
        j={"x":completed("x",50)}
        self.assertEqual(age.next_task([row],j,[],50,3600)["due"],650)
        self.assertEqual(age.next_task([row],j,[],50,3600,750)["due"],750)
        self.assertIsNone(age.next_task([row],j,[],50,1295))

    def test_crossed_order_and_fresh_waits(self):
        for seed in ("20","91","a0","e1"):
            slots,jobs,logs=replay(seed,lambda i,n:"PASS" if i else "empty")
            self.assertEqual([s["job"] for s in slots],[e["job"] for e in logs if e["index"]==0])
            self.assertEqual(len(logs),16)
            results=[age.result(r,jobs,logs) for r in slots]
            self.assertTrue(all(x["observed"] and x["qualified"] and x["inWindow"] for x in results),results)
            self.assertTrue(all(360<=r["elapsed"]<=600 for r in results))

    def test_sparse_service_preserves_clocks(self):
        for seed in ("01","30","b1","a0"):
            slots,jobs,logs=replay(seed,lambda i,n:"empty")
            last=start=-1e5
            for e in logs:
                self.assertGreaterEqual(e["due"]-last,75)
                last=age.seconds(e["at"])
                if not e["index"]:
                    self.assertGreaterEqual(e["due"]-start,240)
                    start=last
            for s in slots:
                result=age.result(s,jobs,logs)
                self.assertLessEqual(result["attempts"],3)
                if result["observed"]:
                    self.assertEqual(result["attempts"],3)
                    self.assertFalse(result["explicit"] or result["qualified"])
                else:
                    self.assertIsNone(result["explicit"])

    def test_followup_has_priority_before_a_conflicting_simulation(self):
        rows=[dict(job="x",pair=1,arm="held"),dict(job="y",pair=1,arm="prompt")]
        jobs={"x":completed("x",0),"y":dict(id="y",state="planned")}
        log=event(rows[0],650,0,"empty",310)
        item=age.next_task(rows,jobs,[log],652,3400)
        self.assertEqual((item["job"],item["index"],item["due"]),("x",1,1010))

    def test_throttled_id_left_unobserved_and_cooldown_honored(self):
        rows=[dict(job=n,arm="held",pair=i+1)for i,n in enumerate("xy")]
        jobs={n:completed(n,0) for n in "xy"}
        for delay in (1,330):
            log=event(rows[0],650,0,"throttled",delay)
            item=age.next_task(rows,jobs,[log],660,3600)
            self.assertEqual((item["job"],item["due"]),("y",650+max(240,delay)))
            self.assertIsNone(age.result(rows[0],jobs,[log])["explicit"])

    def test_no_budget_for_new_id_still_receive_a_report(self):
        rows=[dict(job=n,arm="held",pair=i+1)for i,n in enumerate("xy")]
        log=event(rows[0],650,0,"empty")
        item=age.next_task(rows,{n:completed(n,0) for n in "xy"},[log],720,1150)
        self.assertEqual(item["job"],"x")

    def test_registration_and_screening_both_required(self):
        j=completed("x",10)
        for item in (dict(j,state="running"),dict(j,admission={}),dict(j,economicReview=dict(retain=False))):
            self.assertFalse(age.retained(item))


class Results(unittest.TestCase):
    def test_age_and_time_boundaries_use_raw_seconds(self):
        for arm,elapsed,ok in [("prompt",180,True),("prompt",180.001,False),("held",599.999,False),("held",600,True)]:
            row=dict(job="x",arm=arm,pair=1)
            j={"x":completed("x",0)}
            logs=[event(row,elapsed,0,"empty"),event(row,elapsed+600,1,"FAIL")]
            r=age.result(row,j,logs)
            self.assertEqual((r["inWindow"],r["observed"],r["explicit"],r["qualified"]),(ok,True,True,False))
            logs[1]=event(row,elapsed+600.001,1,"PASS")
            self.assertIsNone(age.result(row,j,logs)["explicit"])

    def test_pending_or_error_is_not_a_verdict(self):
        row=dict(job="x",arm="held",pair=1)
        for state in ("PENDING","ERROR"):
            r=age.result(row,{"x":completed("x",0)},[event(row,600,0,state)])
            self.assertTrue(r["observed"])
            self.assertFalse(r["explicit"] or r["qualified"])
            self.assertEqual((r["prod"],r["selfResult"]),(state,"PASS"))

    def test_unknown_if_interrupted(self):
        row=dict(job="x",arm="held",pair=1)
        for logs in ([],[event(row,600,0,"empty")],[event(row,600,0,"empty"),event(row,980,1,"throttled")]):
            self.assertIsNone(age.result(row,{"x":completed("x",0)},logs)["explicit"])


class Run(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.now=100
        self.sent=[]
        self.visits=[]
        self.skipped=set()
        self.count=8
        self.stop_at=None
        self.throttled=False
        self.limited=False
        self.retry=1
        self.plan=dict(seed="b1",drain=iso(3700))
        self.search=NS(seen=set(),refill=self.refill)
        self.mod=NS(ACTIVE={"running","uncertain"},register=self.register,fill_slots=self.send,
                    timed_check=self.check,authentication_rejection=lambda j:False,
                    research=NS(now=lambda:iso(self.now)),reserve=None,
                    dispatch=NS(stopped=lambda:self.stop_at is not None and self.now>=self.stop_at,
                                save=lambda jobs:write(self.root/"results-state.json",jobs),
                                retry=lambda r:self.retry),save=lambda n,v:write(self.root/n,v))
        for mock in (patch.object(age,"authorize"),patch.object(age,"ownership",return_value=("user",{},{},set())),
                     patch.object(age,"Search",return_value=self.search),patch.object(age,"measure",self.measure),
                     patch.object(age,"monitor_accepted"),patch.object(age,"daily_resume_after",return_value=0),
                     patch.object(age,"daily_busy",return_value=False),patch.object(age,"drain_pair",self.collect),
                     patch.object(age.time,"time",lambda:self.now),patch.object(age.time,"sleep",self.step)):
            mock.start()
            self.addCleanup(mock.stop)

    def step(self,seconds):
        self.now+=seconds
        if self.now>4000:
            raise AssertionError("Time budget exceeded")

    def refill(self,jobs,n):
        self.assertEqual(n,8)
        self.assertFalse(jobs)
        if not self.count:
            return None
        p=self.root/"batch.json"
        write(p,[dict(id=str(i)) for i in range(self.count)])
        return p

    def register(self,jobs,history,batches,account_details):
        jobs.extend(dict(r,state="planned") for r in read(batches[0]))
        return []

    def send(self,jobs,scoped,idea,slots,deadline,measured):
        self.assertTrue((self.root/"service-batch.json").is_file())
        self.assertLessEqual(len(scoped),2)
        self.assertEqual(slots,2)
        self.assertLess(self.now,deadline)
        self.assertFalse(any(j["state"]=="running" for j in jobs))
        for j in jobs:
            if j["id"] not in scoped:
                continue
            self.assertNotIn(j["id"],self.sent)
            self.sent.append(j["id"])
            if self.limited:
                j.update(state="throttled")
                break
            j.update(state="running",dispatch=dict(status=201),simulation="original"+j["id"])

    def collect(self,folder,mod,jobs):
        self.step(95)
        for j in jobs:
            if j["state"]=="running":
                j.update(state="complete",completedAt=iso(self.now),alpha="result"+j["id"])

    def measure(self,mod,j,owner):
        if j["id"] not in self.skipped:
            j["admission"]["coexistenceChecked"]=True
            j["economicReview"]=dict(retain=True)
            return True
        return False

    def check(self,path):
        self.assertTrue(path.endswith("/check"))
        alpha=path.split("/")[2]
        self.step(1)
        r=response(alpha,"throttled" if self.throttled else "PASS" if alpha in self.visits else "empty",self.now)
        self.visits.append(alpha)
        return r

    def execute(self):
        age.run(self.root,self.mod,self.plan)
        cp=read(self.root/"checkpoint.json")
        self.assertFalse(cp["inflight"] or cp["queued"] or cp["admitted"])
        self.assertEqual(len(self.sent),len(set(self.sent)))
        self.assertEqual(len(self.visits),len(read(self.root/"service-events.json")))
        return read(self.root/"service-results.json")

    def test_end_to_end(self):
        result=self.execute()
        self.assertEqual((result["outcome"],len(self.sent),len(self.visits)),("complete",8,16))
        self.assertTrue(all(r["qualified"] and r["inWindow"] for r in result["rows"]))
        self.assertEqual(read(self.root/"service-request.json"),None)

    def test_ineligible_positions_are_never_replaced(self):
        self.count=7
        self.skipped={"0","6"}
        rows=self.execute()["rows"]
        self.assertEqual((len(rows),len(self.sent),sum(r["eligible"] for r in rows)),(8,7,5))
        self.assertFalse(set(self.visits)&{"result0","result6"})

    def test_cutoff_and_calendar(self):
        with patch.object(age,"daily_resume_after",return_value=3400):
            self.assertEqual(self.execute()["outcome"],"cutoff")
        self.assertEqual(len(self.sent),4)
        self.assertFalse(self.visits)

    def test_closed_before_more_research(self):
        self.stop_at=150
        self.assertEqual(self.execute()["outcome"],"dispatch_paused")
        self.assertEqual(len(self.sent),2)
        self.assertFalse(self.visits)

    def test_two_throttles_stop_reads_and_more_starts(self):
        self.retry=315
        self.throttled=True
        self.assertEqual(self.execute()["outcome"],"throttled")
        a,b=read(self.root/"service-events.json")
        self.assertGreaterEqual(age.seconds(b["requestedAt"])-age.seconds(a["at"]),315)
        self.assertNotEqual(a["job"],b["job"])

    def test_never_replay_rejected_simulation(self):
        self.limited=True
        self.assertEqual(self.execute()["outcome"],"dispatch_paused")
        self.assertEqual(len(self.sent),1)

    def test_unassigned(self):
        self.count=0
        outcome=self.execute()
        self.assertEqual((outcome["outcome"],len(outcome["rows"])),("unassigned",8))
        self.assertFalse(self.sent or self.visits)


if __name__=="__main__":
    unittest.main()
