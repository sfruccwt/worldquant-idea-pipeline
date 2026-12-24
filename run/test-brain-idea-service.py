"""Synthetic receipts and clocks for the low-frequency production-check study."""
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from brain_consultant import BASIC
import brain_idea_service as svc


def ts(t):
    return datetime.fromtimestamp(t, timezone.utc).isoformat()


def member(name):
    return dict(alpha=name, job="job-"+name, arm="fresh")


def reply(name, result, t, route="check"):
    body = ""
    if result in ("PASS", "FAIL", "PENDING", "ERROR", "missing"):
        rows = [dict(name=k,result="PASS") for k in sorted(BASIC | {"DATA_DIVERSITY","LOW_2Y_SHARPE"})]
        if result != "missing":
            rows.append(dict(name=svc.PC,result=result,limit=.7))
        body = {"id":name,"is":{"checks":rows}}
    elif isinstance(result,(int,float)):
        body = dict(id=name, schema=dict(name="prodCorrelation"), max=result)
    return dict(path=svc.evidence.path(name,route), status=429 if result=="throttled" else 200,
                at=ts(t),body=body)


def event(name, result, t, index=0, retry=1, route="check"):
    response=reply(name,result,t,route)
    return dict(member(name),response=response,index=index,at=ts(t),route=route,
                retryAfter=retry,result=svc.result_of(name,route,response))


def walkthrough(batch, mode):
    events=[]
    now=100
    for _ in range(28):
        item=svc.schedule(batch,events,now)
        if not item:
            return events
        name,route,n=item["alpha"],item["route"],item["index"]
        now=item["due"]+1
        value=mode(name,route,n)
        events.append(event(name,value,now,n,route=route))
    raise AssertionError("Too many reads")


class Schedule(unittest.TestCase):
    def setUp(self):
        self.batch=[member(x) for x in "abcd"]

    def test_full_then_direct(self):
        events=walkthrough(self.batch,lambda a,p,i:
                         .42 if p==svc.PC else "empty" if i<2 else "PENDING")
        self.assertEqual(len(events),16)
        self.assertEqual(len({x["alpha"] for x in events}),4)
        previous,opened=-1e5,-1e5
        for e in events:
            when=svc.seconds(e["at"])
            self.assertGreaterEqual(when-previous,svc.GAP)
            previous=when
            if e["index"]==0 and e["route"]=="check":
                self.assertGreaterEqual(when-opened,svc.START_GAP)
                opened=when
        for m in self.batch:
            o=svc.audit(m,events)
            self.assertTrue(o["knownInWindow"] and o["passedInWindow"])
            self.assertGreaterEqual(o["reportAt"],460)
            self.assertIsNone(o["explicit"])

    def test_limited_full_reports(self):
        events=walkthrough(self.batch,lambda *args:"empty")
        self.assertEqual(len(events),16)
        for row in self.batch:
            self.assertFalse(svc.audit(row,events)["knownInWindow"])
            logs=[e for e in events if e["alpha"]==row["alpha"]]
            self.assertEqual([e["index"] for e in logs],[0,1,2,3])
            for r,delay in zip(logs,svc.REPORT):
                self.assertGreaterEqual(svc.seconds(r["at"])-svc.seconds(logs[0]["at"]),delay)
        self.assertTrue(all(e["route"]=="check" for e in events))

    def test_finish_due_reports_before_starting(self):
        earlier=[event("a","empty",100)]
        self.assertEqual(svc.schedule(self.batch,earlier,370)["alpha"],"a")
        earlier.append(event("a","empty",372,1))
        self.assertEqual(svc.schedule(self.batch,earlier,448)["alpha"],"b")

    def test_no_third_waiting_for_an_empty_report(self):
        events=[event("a","empty",100),event("a","empty",245,1),
                event("b","empty",340),event("b","empty",485,1),event("a","empty",560,2)]
        self.assertEqual(svc.schedule(self.batch,events,650)["alpha"],"b")

    def test_throttle_recovery_stays_on_same_id(self):
        log=[event("a","throttled",100)]
        nxt=svc.schedule(self.batch,log,102)
        self.assertEqual((nxt["alpha"],nxt["index"],nxt["due"]),("a",0,340))
        log.append(event("a","throttled",341))
        self.assertIsNone(svc.schedule(self.batch,log,350))

    def test_retry_after_and_cutoff(self):
        self.assertEqual(svc.schedule(self.batch,[event("a","throttled",100,retry=900)],102)["due"],1000)
        self.assertEqual(svc.schedule(self.batch,[event("a","empty",100,retry=800)],101)["due"],900)
        self.assertIsNone(svc.schedule(self.batch[:1],[event("a","empty",100)],1180))

    def test_first_empty_then_pending_retries_only_direct(self):
        events=walkthrough(self.batch[:1],lambda a,p,i:"PENDING" if p=="check" else "empty")
        self.assertEqual([(e["route"],e["index"]) for e in events],[("check",0),(svc.PC,0),(svc.PC,1)])
        self.assertFalse(svc.audit(self.batch[0],events)["passedInWindow"])

    def test_direct_waits_until_report_and_first_deadline(self):
        events=[event("a","empty",100),event("a","PENDING",815,1)]
        action=svc.schedule(self.batch[:1],events,816)
        self.assertEqual((action["route"],action["due"]),(svc.PC,890))
        early=svc.schedule(self.batch[:1],[event("a","PENDING",100)],150)
        self.assertEqual(early["due"],745)

    def test_explicit_verdict_does_not_trigger_other_reads(self):
        for result in ("PASS","FAIL"):
            logs=[event("a",result,100)]
            self.assertIsNone(svc.next_read(logs))
            out=svc.audit(self.batch[0],logs)
            self.assertEqual(out["passedInWindow"],result=="PASS")
            self.assertTrue(out["knownInWindow"] and out["timelyReport"])
            self.assertEqual(out["explicit"],result)


class Measures(unittest.TestCase):
    def test_wrong_response_does_not_count_as_observed(self):
        record=event("a","PASS",100)
        record["response"]=reply("b","PASS",100)
        record["result"]=svc.result_of("a","check",record["response"])
        out=svc.audit(member("a"),[record])
        self.assertFalse(out["timelyObserved"] or out["timelyReport"] or out["accepted"])
        self.assertEqual(svc.result_of("a","check",dict(transportError="responseTimeout")),"unavailable")

    def test_silent_window_and_no_sample(self):
        for log in ([],[event("a","throttled",10)],[event("a","empty",100)]):
            o=svc.audit(member("a"),log)
            self.assertFalse(o["timelyObserved"] or o["knownInWindow"])
            self.assertIsNone(o["firstKnown"])
        self.assertTrue(svc.audit(member("a"),[event("a","empty",0),event("a","empty",156,1)])["timelyObserved"])

    def test_180_seconds_after_first_success(self):
        for elapsed in (179,180,181):
            log=[event("a","throttled",10),event("a","empty",400),event("a","PASS",400+elapsed,1)]
            out=svc.audit(member("a"),log)
            self.assertEqual(out["timelyReport"],elapsed<=180)
            self.assertEqual(out["firstKnown"],elapsed)
            self.assertEqual(out["attempts"],3)

    def test_high_direct_result_is_not_an_explicit_fail(self):
        events=[event("a","PENDING",100),event("a",.79,800,route=svc.PC)]
        out=svc.audit(member("a"),events)
        self.assertIsNone(out["explicit"])
        self.assertEqual(out["direct"],.79)
        self.assertTrue(out["knownInWindow"])
        self.assertFalse(out["passedInWindow"])
        self.assertIsNone(svc.next_read(events))

    def test_late_direct_value_stays_separate(self):
        events=[event("a","PENDING",100),event("a",.39,1181,route=svc.PC)]
        out=svc.audit(member("a"),events)
        self.assertEqual(out["direct"],.39)
        self.assertEqual(out["firstKnown"],1081)
        self.assertFalse(out["passedInWindow"] or out["knownInWindow"])

    def test_wrong_identity_and_invalid_numbers(self):
        for bad in (True,1.01,-1.1,float("nan"),float("inf")):
            self.assertEqual(event("a",bad,1,route=svc.PC)["result"],"invalid")
        self.assertEqual(svc.result_of("a",svc.PC,reply("b",.3,10,svc.PC)),"invalid")
        self.assertEqual(svc.result_of("a",svc.PC,reply("a","PASS",20)),"invalid")
        self.assertEqual(svc.result_of("a","check",reply("b","PENDING",20)),"invalid")


class LiveClock(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder=Path(tmp.name)
        self.time=100
        self.receipts=[]
        self.port=NS(research=NS(now=lambda:ts(self.time)),timed_check=self.read,
                     dispatch=NS(retry=lambda r:1))

    def tick(self,x):
        self.time+=x

    def read(self,path):
        self.tick(1)
        response=reply("a",next(self.source),self.time,svc.PC if path.endswith("prod") else "check")
        self.receipts.append(response)
        return response

    def perform(self,sequence,*,stop=1800,busy=False):
        self.source=iter(sequence)
        with patch.object(svc,"daily_resume_after",return_value=0),patch.object(svc,"daily_busy",return_value=busy), \
             patch.object(svc,"authorize"),patch.object(svc,"monitor_accepted") as old, \
             patch.object(svc.time,"time",side_effect=lambda:self.time),patch.object(svc.time,"sleep",side_effect=self.tick):
            outcome,logs=svc.acquire(self.folder,self.port,"owner",[member("a")],stop)
            self.followups=old.call_count
        self.assertEqual(logs,svc.read(self.folder/"service-events.json"))
        return outcome,logs

    def test_early_result_and_direct(self):
        result,log=self.perform(["empty","PENDING",.52])
        self.assertEqual(result,"complete")
        self.assertEqual([r["result"] for r in log],["empty","PENDING","measured"])
        self.assertEqual(self.followups,1)
        self.assertIsNone(svc.read(self.folder/"service-request.json"))

    def test_two_throttles_stop(self):
        result,log=self.perform(["throttled","throttled"])
        self.assertEqual(result,"throttled")
        self.assertEqual(len(log),2)
        self.assertTrue(svc.seconds(log[-1]["requestedAt"])-svc.seconds(log[0]["at"])>=240)

    def test_daily_and_stop(self):
        self.assertEqual(self.perform([],busy=True),("daily",[]))
        (self.folder/"STOP").touch()
        self.assertEqual(self.perform([]),("cutoff",[]))

    def test_expired_clock(self):
        result,log=self.perform(["empty"],stop=250)
        self.assertEqual(result,"cutoff")
        self.assertEqual(len(log),1)

    def test_missing_hypothesis_or_capacity(self):
        args=NS(folder=self.folder,question="q",prediction="p",reject="r")
        trial=dict(cycle=1,version="v",executor="e",slots=2,ticket="f",drain=ts(2000))
        with patch.object(svc,"authorize",return_value=trial),patch.object(svc,"open_study") as launch:
            svc.main(args)
            self.assertEqual(launch.call_args.args[2]["target"],4)
            for slots in (0,1):
                trial["slots"]=slots
                with self.assertRaises(ValueError):
                    svc.main(args)
            trial["slots"]=2
            args.reject=" "
            with self.assertRaises(ValueError):
                svc.main(args)
            self.assertEqual(launch.call_count,1)


def routed(batch, model):
    changes = []
    clock = 100
    for _ in range(36):
        action = svc.schedule(batch,changes,clock,routing=True)
        if not action:
            return changes
        clock = action["due"]+1
        value = model(action)
        record = event(action["alpha"], value, clock, action["index"], route=action["route"])
        changes.append(dict(record,arm=action["arm"],pair=action["pair"]))
    raise AssertionError("Too many follow-ups")


class Follow(unittest.TestCase):
    def setUp(self):
        self.raw=[member(k) for k in "abcdef"]
        self.batch=svc.assign_routes(self.raw,"fixed seed")

    def test_one_each_per_pair(self):
        self.assertEqual(self.batch,svc.assign_routes(self.raw,"fixed seed"))
        self.assertEqual([r["alpha"] for r in self.batch],list("abcdef"))
        for k in range(1,4):
            self.assertEqual({r["arm"] for r in self.batch if r["pair"]==k},{"refresh","component"})
        self.assertEqual(len(svc.assign_routes(self.raw[:5],"fixed seed")),5)
        self.assertTrue(all(m["arm"]=="fresh" for m in self.raw))

    def test_full_results_skip_the_experiment(self):
        for result in ("FAIL","PASS","ERROR","missing"):
            log=routed(self.batch,lambda r:result)
            self.assertEqual(len(log),6)
            for row in self.batch:
                stats=svc.route_audit(row,log)
                self.assertFalse(stats["pending"])
                self.assertFalse(stats["observed"])

    def test_two_empty_reports_before_usable_table(self):
        def simulate(r):
            return .48 if r["route"]==svc.PC else ("empty","empty","PENDING","PASS")[r["index"]]
        log=routed(self.batch,simulate)
        for row in self.batch:
            proof=svc.route_audit(row,log)
            self.assertTrue(proof["pending"])
            self.assertGreaterEqual(proof["reportSeconds"],720)
            self.assertTrue(proof["qualified"])
            self.assertGreaterEqual(proof["knownSeconds"],90)
            self.assertEqual(proof["followSuccess"],1)
            self.assertEqual(proof["explicit"],"PASS" if row["arm"]=="refresh" else None)
            self.assertEqual(proof["component"],.48 if row["arm"]=="component" else None)

    def test_same_interval_and_no_crossovers(self):
        def simulate(r):
            return "PENDING" if r["route"]=="check" and r["index"]==0 else "empty"
        events=routed(self.batch,simulate)
        self.assertEqual(len(events),18)
        for row in self.batch:
            log=[e for e in events if e["alpha"]==row["alpha"]]
            self.assertEqual([e["route"] for e in log[1:]], ["check" if row["arm"]=="refresh" else svc.PC]*2)
            t=[svc.seconds(e["at"]) for e in log]
            self.assertGreaterEqual(t[1]-t[0],90)
            self.assertGreaterEqual(t[2]-t[1],425)
            self.assertLessEqual(t[2]-t[0],900)
            stats=svc.route_audit(row,events)
            self.assertTrue(stats["observed"])
            self.assertIsNone(stats["knownSeconds"])
        for p,c in zip(events,events[1:]):
            self.assertGreaterEqual(svc.seconds(c["at"])-svc.seconds(p["at"]),75)

    def test_component_high_is_not_an_explicit_failure(self):
        log=routed(self.batch,lambda r:.78 if r["route"]==svc.PC else "PENDING" if r["index"]==0 else "FAIL")
        for row in self.batch:
            p=svc.route_audit(row,log)
            self.assertIsNotNone(p["knownSeconds"])
            self.assertEqual(p["explicit"],None if row["arm"]=="component" else "FAIL")
            self.assertFalse(p["qualified"])
            self.assertTrue(p["observed"])

    def test_empty_report_never_becomes_a_pending_case(self):
        log=routed(self.batch,lambda r:"empty")
        self.assertEqual(len(log),18)
        for row in self.batch:
            p=svc.route_audit(row,log)
            self.assertFalse(p["pending"])
            self.assertFalse(p["observed"])
            self.assertEqual(p["attempts"],3)

    def test_missing_checks_cannot_be_filled_with_zeros(self):
        for row in self.batch:
            p=svc.route_audit(row,[])
            self.assertFalse(p["opened"])
            self.assertFalse(p["observed"])
        log=routed(self.batch[:1],lambda r:"PENDING" if r["route"]=="check" and r["index"]==0 else "empty")
        p=svc.route_audit(self.batch[0],log[:2])
        self.assertTrue(p["pending"])
        self.assertFalse(p["observed"])
        self.assertEqual(p["followSuccess"],1)

    def test_delayed_call_cannot_start_outside_follow_window(self):
        for row in self.batch[:2]:
            opening=dict(event(row["alpha"],"PENDING",100),arm=row["arm"],pair=1)
            self.assertIsNone(svc.schedule([row],[opening],1000,routing=True))
            log=routed([row],lambda r:"PENDING" if r["route"]=="check" and r["index"]==0 else "empty")
            log[-1]["at"]=ts(1010)
            self.assertFalse(svc.route_audit(row,log)["observed"])

    def test_two_throttles_end_reads(self):
        events=routed(self.batch,lambda r:"throttled")
        self.assertEqual(len(events),2)
        self.assertGreaterEqual(svc.seconds(events[1]["at"])-svc.seconds(events[0]["at"]),240)

    def test_gate_other_failures_before_allocation(self):
        e=dict(event("a","PENDING",20),arm="refresh")
        rows=e["response"]["body"]["is"]["checks"]
        next(r for r in rows if r["name"]=="DATA_DIVERSITY")["result"]="FAIL"
        self.assertIsNone(svc.route_read([e]))

    def test_four_positions_fit_both_initial_delays(self):
        for first_table in (1,2):
            ends=set()
            for seed in range(12):
                batch=svc.assign_routes(self.raw[:4], seed)
                events=routed(batch,lambda r:"PENDING" if r["route"]=="check" and r["index"]==first_table else "empty")
                self.assertTrue(all(svc.route_audit(row,events)["observed"] for row in batch))
                ends.add(svc.seconds(events[-1]["at"])-100)
            self.assertEqual(len(ends),1)
            self.assertLess(max(ends),2700)

    def test_plan_is_locked_before_the_first_check(self):
        args=NS(folder=Path.cwd(),question="q",prediction="p",reject="r",study="follow")
        trial=dict(cycle=6,version="fixed",executor="independent",slots=2,ticket="test",drain=ts(3600))
        with patch.object(svc,"authorize",return_value=trial),patch.object(svc,"open_study") as start:
            svc.main(args)
        plan=start.call_args.args[2]
        self.assertEqual(plan["target"],4)
        self.assertEqual(plan["report"],(0,420,720))
        self.assertEqual((plan["followWait"],plan["followGap"],plan["followWindow"]),(90,425,900))
        self.assertNotIn("direct",plan)


if __name__=="__main__":
    unittest.main()
