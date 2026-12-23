"""Isolated, offline tests of Theme role separation and end-to-end research evidence."""
import copy
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import runpy
import tempfile
import time
import unittest
from unittest.mock import patch

import brain_theme_runtime as rt
import brain_theme_worker as worker
import brain_theme_trial as trial


class RuntimeTest(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        out=Path(self.temp.name).resolve()
        self.folder=out/"alpha-theme-test"
        self.folder.mkdir()
        self.who="owner"
        for p in (patch.object(rt,"OUTPUT",out),patch.object(rt,"HOME",out/"local"),
                  patch.object(rt,"actor",side_effect=lambda:self.who),
                  patch.object(rt,"clean_version",return_value="commit"),
                  patch.object(trial,"version",return_value="commit")):
            p.start()
            self.addCleanup(p.stop)
        rt.apply("init",goal="test")
        rt.apply("design",kind="experiment",hypothesis="compare",criterion="quality")
        base=datetime.now(timezone.utc)
        self.cfg=dict(pipeline="Theme",slots=4,shutdown=dict(
            drainAt=(base+timedelta(minutes=10)).isoformat(),
            pauseAt=(base+timedelta(minutes=15)).isoformat()))
        self.save()

    def save(self):
        rt.persist(self.folder/"slot-allocation.json",self.cfg)

    def release(self,executor="producer"):
        rt.apply("release",folder=self.folder,executor=executor,researchers=["analyst"])

    def test_quota_guard_blocks_new_trials_and_dispatch_but_allows_closing(self):
        guard = self.folder.parent/'codex-weekly-quota-guard.json'
        end = time.time()+600
        rt.persist(guard, dict(weeklyReset=end, paused=False, validUntil=0))
        with self.assertRaisesRegex(PermissionError, '失去新读数'):
            self.release()
        rt.persist(guard, dict(weeklyReset=end, paused=False, validUntil=end))
        self.release()
        self.who="producer"
        self.assertTrue(rt.require_executor(self.folder,"dispatch"))
        rt.persist(guard, dict(weeklyReset=end, paused=True, validUntil=end))
        with self.assertRaisesRegex(PermissionError, '达到暂停线'):
            rt.require_executor(self.folder,"dispatch")
        self.assertTrue(rt.require_executor(self.folder,"admit"))
        rt.persist(guard, dict(weeklyReset=0, paused=True, validUntil=0))
        self.assertTrue(rt.require_executor(self.folder,"dispatch"))

    def test_permissions(self):
        with self.assertRaises(PermissionError):
            self.release("owner")
        self.release()
        for self.who in ["owner","analyst","stranger"]:
            for action in ["run","register","dispatch","POST /simulations","admit"]:
                with self.assertRaises(PermissionError):
                    rt.require_executor(self.folder,action)
        self.who="analyst"
        self.assertTrue(rt.permission(self.folder,"batch",research=True))
        self.who="producer"
        self.assertTrue(rt.require_executor(self.folder,"run"))
        with self.assertRaises(PermissionError):
            rt.require_executor(self.folder.parent,"run")
        self.cfg["slots"]=5
        self.save()
        with self.assertRaises(PermissionError):
            rt.require_executor(self.folder,"run")
        self.cfg["slots"]=0
        self.save()
        self.assertTrue(rt.require_executor(self.folder,"admit"))
        with self.assertRaises(PermissionError):
            rt.require_executor(self.folder,"dispatch")

    def test_receipt_recovery_requires_the_original_trial(self):
        self.release()
        self.who="producer"
        with self.assertRaises(PermissionError):
            rt.require_executor(self.folder,"readback")
        marker=rt.marker(rt.state())
        rt.persist(self.folder/"checkpoint.json",dict(origin=marker,account="owner"))
        with self.assertRaises(PermissionError):
            rt.require_executor(self.folder,"readback")
        past=(datetime.now(timezone.utc)-timedelta(minutes=1)).isoformat()
        self.cfg["shutdown"]=dict(drainAt=past,pauseAt=past)
        self.save()
        for self.who in ("owner","analyst","unbound"):
            with self.assertRaises(PermissionError):
                rt.require_executor(self.folder,"readback")
        self.who="producer"
        for action in ("run","dispatch","POST /simulations","admit","resume"):
            with self.assertRaises(PermissionError):
                rt.require_executor(self.folder,action)
        self.assertEqual(rt.require_executor(self.folder,"readback"),marker)
        with patch.object(worker,"BANK",self.folder):
            def api(path):
                if path=="/simulations/s":
                    return dict(at=rt.now(),status=200,path=path,body={"alpha":"a"})
                self.assertEqual(path,"/alphas/a")
                return dict(status=200,body={"id":"a","author":"owner","is":{"checks":[]}})
            w=worker.Worker(self.folder,api,marker)
            w.jobs=[dict(id="test",state="running",simulation="/simulations/s",dispatch=dict(status=201)),
                    dict(id="queue",state="queued")]
            rt.persist(self.folder/"catalog.json",dict(body=[]))
            live=dict(start=rt.state()["release"]["start"],producer="producer",origin=marker)
            with patch.object(w.trials,"current",return_value=live), \
                    patch.object(worker.lib,"simulation_poll_wait",return_value=0), \
                    patch.object(worker.time,"sleep"):
                w.readback()
            self.assertEqual([j["state"] for j in w.jobs],["unreviewed_tail","not_dispatched"])
            self.assertEqual(rt.read(self.folder/"checkpoint.json")["admitted"],[])
            w.jobs[0]["state"]="uncertain"
            with patch.object(w.trials,"current",return_value=live), self.assertRaises(RuntimeError):
                w.readback()
        rt.persist(self.folder/"checkpoint.json",dict(origin={}))
        with self.assertRaises(PermissionError):
            rt.require_executor(self.folder,"readback")

    def test_hold_and_unfinished(self):
        self.release()
        with self.assertRaises(ValueError):
            rt.apply("collect")
        rt.apply("hold",reason="pause")
        self.who="producer"
        self.assertFalse(rt.apply("status")["production"])
        with self.assertRaises(PermissionError):
            rt.require_executor(self.folder,"run")

    def test_pc(self):
        base=time.time()
        def attempt(t, retry=0):
            return dict(at=datetime.fromtimestamp(base+t,timezone.utc).isoformat(),
                        body="",status=200,headers={"retry-after":retry})
        history=[]
        for t,target in [(0,30),(30,60),(60,165),(165,465),(465,765)]:
            history.append(attempt(t))
            self.assertAlmostEqual(worker.pc_due(history,base+t)[0]-base,target,places=4)
        self.assertAlmostEqual(worker.pc_due(history[:2],base+91)[0]-base,165,places=4)
        self.assertAlmostEqual(worker.pc_due([attempt(0,80)],base)[0]-base,80,places=4)

    def test_retry_local_command_replacement(self):
        target=self.folder/"command.json"
        real=Path.replace
        calls=[]
        def replace(path,dest):
            calls.append(dest)
            if len(calls)==1:
                raise PermissionError("File in use")
            return real(path,dest)
        with patch.object(Path,"replace",replace):
            trial.write(target,dict(id="one"))
        self.assertEqual(calls,[target,target])
        self.assertEqual(rt.read(target),dict(id="one"))

    def test_pair_retry_yields_to_other_requests(self):
        self.release()
        self.who="analyst"
        rows=[dict(left="a",right="b",question="Common source?"),
              dict(left="a",right="c",question="Increment?")]
        first=worker.queue(self.folder,"pair",rows)
        next_req=worker.queue(self.folder,"lookup",["/operators"])
        self.who="producer"
        calls=[]
        def api(path):
            calls.append(path)
            body={"schema":{"name":"daily-pnl"},"records":[["2016-01-05",1]]}
            if path.startswith("/alphas/a/") and calls.count(path)==1:
                body=""
            return dict(status=200,at=rt.now(),path=path,headers={},body=body)

        w=worker.Worker(self.folder,api,rt.require_executor(self.folder,"run"))
        w.account="fixture"
        w.bank_curve=lambda _: {}
        config=dict(region="AAA",universe="POOL",delay=1,startDate="2014-01-01",
                    endDate="2023-12-31",simulationMode="FULL",testPeriod="P1Y")
        w.measurements=lambda:{k:dict(settings=config,bookSize=1000) for k in "abc"}
        answer=self.folder/first.replace("input-","answer-")
        base=time.time()
        with patch.object(worker.time,"time",return_value=base):
            w.inbox(False)
            w.inbox(False)
        self.assertFalse(answer.exists())
        self.assertTrue((self.folder/next_req.replace("input-","answer-")).exists())
        with patch.object(worker.time,"time",return_value=base+14):
            w.inbox(False)
        self.assertEqual(len(calls),4)
        with patch.object(worker.time,"time",return_value=base+15.1):
            w.inbox(False)
        self.assertEqual(len(calls),5)
        self.assertEqual([r["status"] for r in rt.read(answer)["result"]],["measured"]*2)
        events=rt.read(self.folder/"curve-reads.json")
        self.assertEqual([r["rows"] for r in events["a"]],[0,1])
        self.assertTrue(events["a"][0]["empty"])

    def test_curve_respects_server_deadline_across_restart(self):
        self.release()
        self.who="producer"
        def limited(path):
            return dict(status=429,at=rt.now(),path=path,headers={"retry-after":95},body="busy")
        with patch.object(worker.time,"time",return_value=2000):
            w=worker.Worker(self.folder,limited,"fixture")
            w.bank_curve=lambda _: {}
            self.assertFalse(w.series("test"))
            self.assertEqual(w.curve_events["test"][-1]["after"],2095)
        with patch.object(worker.time,"time",return_value=2094):
            w=worker.Worker(self.folder,self.fail,"fixture")
            w.bank_curve=lambda _: {}
            self.assertFalse(w.series("test"))

    def test_full_cycle(self):
        example=runpy.run_path(str(Path(__file__).with_name("test-brain-theme.py")))["ThemeTest"]()
        example.setUp()
        example.item.update(startDate="2020-01-01",endDate="2030-12-31")
        self.release()
        self.who="analyst"
        worker.queue(self.folder,"batch",[example.proposal],"primary")
        def api(path,method="GET",body=None):
            if path=="/simulations" and method=="OPTIONS":
                raw={k:{"choices":example.opts.get(k,{})}
                     for k in ("region","delay","universe","neutralization")}
                obj={"actions":{"POST":{"settings":{"children":raw}}}}
            elif path.startswith("/users/self/alphas"):
                obj=dict(results=[example.sub],count=1)
            elif path=="/users/self/themes":
                obj=example.catalog
            elif path.startswith("/data-fields/"):
                obj=dict(id="test_input",data=[dict(region="AAA",delay=1,universe="POOL")])
            elif path=="/simulations":
                self.assertEqual(method,"POST")
                return dict(example.job["dispatch"],at=rt.now())
            elif path=="/simulations/s":
                obj=example.job["progress"]["body"]
            elif path=="/alphas/a":
                obj=dict(example.d,dateCreated=rt.now())
            elif path.endswith("/correlations/prod"):
                obj=example.pc["body"]
            else:
                self.fail(path)
            return dict(status=200,at=rt.now(),path=path,body=obj)
        self.who="producer"
        with patch.object(worker,"BANK",self.folder):
            rt.persist(self.folder/"submitted-current.json",dict(body=dict(results=[example.sub])))
            w=worker.Worker(self.folder,api,rt.require_executor(self.folder,"run"))
            w.open()
            w.refs=lambda: example.refs
            w.series=example.args["curve"]
            w.inbox(False)
            self.assertEqual(len(w.jobs),1)
            w.dispatch(4)
            with patch.object(worker.lib,"simulation_poll_wait",return_value=0):
                w.poll()
            j=w.jobs[0]
            self.assertNotIn(j["alpha"], w.controls)
            current=w.measurements()
            self.assertIn(j["alpha"], current)
            self.assertEqual(current[j["alpha"]]["request"],j["request"])
            w.assess(j)
            self.assertEqual(j["state"],"review_pending")
            self.who="analyst"
            worker.queue(self.folder,"review",[dict(example.review,id="p")])
            self.who="producer"
            w.inbox(False)
            w.assess(j)
            self.assertEqual(j["state"],"waiting_pc")
            w.pc()
            self.assertEqual(j["state"],"admitted")
            w.save("completed")
            rt.persist(self.folder/"browser-cleanup.json",dict(at=rt.now(),closed=True,remaining=0))
            w.trials.close()
        self.who="owner"
        self.assertEqual(rt.apply("collect")["evidence"]["additions"],1)
        rt.apply("decide",conclusion="tested",hold=True)
        self.assertEqual(rt.state()["phase"],"hold")


if __name__=="__main__":
    unittest.main()
