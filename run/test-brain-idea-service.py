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


if __name__=="__main__":
    unittest.main()
