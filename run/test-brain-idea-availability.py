"""Synthetic service clocks for the historical production-read comparison."""
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import brain_idea_availability as study


def at(t):
    return datetime.fromtimestamp(1700000000 + t, timezone.utc).isoformat()


def item(alpha, arm, t=0, cycle=3, size=2):
    return dict(alpha=alpha, job="job"+alpha, cycle=cycle, arm=arm, size=size, completedAt=at(t))


def candidate(alpha="one"):
    return dict(role="candidate", state="complete", id="job"+alpha, alpha=alpha, completedAt=at(0),
                binding=dict(cycle=2, version="one", executor="two"), request={"key":alpha},
                benchmarks=["first","second"], admission={"status":"window_pending"},
                economicReview=dict(retain=True), checkHistory=[])


def observed(name="one"):
    j = candidate(name)
    rows = [dict(name="DATA_DIVERSITY",result="PASS"),dict(name=study.PC,result="PENDING")]
    full = dict(at=at(340),status=200,path=f"/alphas/{name}/check",body={"id":name,"is":{"checks":rows}})
    blank = dict(at=at(60),status=200,path=study.prod.endpoint(name),body="")
    j["checkHistory"] = [dict(at=at(60),response=blank),dict(at=at(340),response=full),
                         dict(at=at(450),response=blank)]
    return j


class Availability(unittest.TestCase):
    def test_only_unresolved_older_approved_ids(self):
        now = study.seconds(at(2400))
        self.assertEqual(study.group(observed(), now), "pending")
        self.assertIsNone(study.group(observed(), now-151))
        self.assertEqual(study.group(candidate(), now), "unopened")
        self.assertIsNone(study.group(candidate(), now-601))
        for field, change in (("role","control"),("admission",{"status":"admitted"}),
                              ("economicReview",{"retain":False}),("state","running")):
            j = observed()
            j[field] = change
            self.assertIsNone(study.group(j, now))
        j = observed()
        j["checkHistory"][-1]["retryAfter"] = 2000
        self.assertIsNone(study.group(j,now))
        j = observed()
        j["checkHistory"].pop()
        self.assertIsNone(study.group(j, now))
        for change in (dict(result="PASS"),dict(result="FAIL"),dict(value=.72),dict(result="ERROR")):
            j=observed()
            j["checkHistory"][1]["response"]["body"]["is"]["checks"][1].update(change)
            self.assertIsNone(study.group(j,now))

    def test_identity_and_closed_trials(self):
        query=SimpleNamespace(actual_key=lambda d:d["key"],request_key=lambda r:r["key"])
        details={"one":{"status":"UNSUBMITTED","key":"one"}}
        t=dict(kind="trial", folder="test", cycle=2, version="one", executor="two", closed=at(1000))
        with TemporaryDirectory() as tmp, patch.object(study,"OUTPUT",Path(tmp)):
            folder=Path(tmp)/"test"
            study.write(folder/"results-state.json",[observed()])
            def result(excluded=()):
                return study.eligible([t], details, query, set(excluded), study.seconds(at(2500)))
            self.assertEqual(len(result()),1)
            self.assertEqual(result(["one"]),[])
            details["one"]["status"]="ACTIVE"
            self.assertEqual(result(),[])
            details["one"].update(key="other",status="UNSUBMITTED")
            self.assertEqual(result(),[])
            details["one"]["key"]="one"
            (folder/"STOP").touch()
            self.assertEqual(result(),[])

    def test_match_same_cycle_size_and_near_time(self):
        rows=[item("a","pending"),item("b","pending",500),item("c","unopened",20),
              item("d","unopened",491),item("e","unopened",0,cycle=1),
              item("f","unopened",0,size=3),item("g","unopened",810)]
        matched=study.match(rows,"sample",4)
        self.assertEqual(matched,study.match(rows,"sample",4))
        self.assertEqual({r["alpha"] for r in matched},set("abcd"))
        self.assertEqual([r["arm"] for r in matched],["pending","unopened","unopened","pending"])
        self.assertEqual([r["pair"] for r in matched],[1,1,2,2])
        self.assertEqual(study.match(rows[:2]+rows[4:],"sample",4),[])

    def test_limit_gaps_and_one_terminal_read(self):
        rows=[dict(item(str(i),"pending"),pair=i) for i in range(8)]
        events=[]
        start=study.seconds(at(0))
        while x:=study.next_item(rows,events):
            t=max(0,x["due"]-start)
            value="measured" if x["alpha"]=="0" else "empty"
            events.append(dict(x,at=at(t+1),retryAfter=81 if len(events)==1 else 1,result=value))
            self.assertLessEqual(len(events),24)
        self.assertEqual(len(events),22)
        fresh=[study.seconds(e["at"]) for e in events if e["index"]==0]
        self.assertTrue(all(b-a>=300 for a,b in zip(fresh,fresh[3:])))
        for a,b in zip(events,events[1:]):
            self.assertGreaterEqual(b["due"]-study.seconds(a["at"]),max(30,a["retryAfter"]))
        for e in events:
            self.assertGreaterEqual(study.seconds(e["at"])-fresh[int(e["alpha"])],study.LOOKS[e["index"]])

    def test_due_early_revisit_precedes_another_start(self):
        rows=[item("x","pending"), item("y","unopened")]
        received=dict(rows[0],index=0,at=at(0),result="empty",retryAfter=1)
        next_read=study.next_item(rows,[received])
        self.assertEqual((next_read["alpha"],next_read["index"],next_read["due"]),
                         ("x",1,study.seconds(at(32))))

    def test_stop_on_throttle_and_keep_receipt(self):
        with (TemporaryDirectory() as tmp,patch.object(study,"authorize"),
              patch.object(study,"daily_resume_after",return_value=0),
              patch.object(study.prod,"daily_busy",return_value=False)):
            folder=Path(tmp)
            plan=dict(drain=at(10**9),batch=[dict(item("x","unopened"),pair=1)])
            def api(path):
                return {"path":path,"status":429,"headers":{"retry-after":"120"}}
            self.assertEqual(study.acquire(folder,plan,api),"limited")
            saved=study.read(folder/"availability-events.json")
            self.assertEqual([r["retryAfter"] for r in saved],[120.0])
            self.assertIsNone(study.read(folder/"availability-pending.json"))


if __name__ == "__main__":
    unittest.main()
