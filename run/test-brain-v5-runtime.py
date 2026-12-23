"""Offline controller/worker contracts and the two-arm, GET-only timing study."""
from datetime import datetime, timezone, timedelta
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import brain_v5_probe as probes
import brain_v5_runtime as rt
import brain_v5_session as session
import brain_v5_research as research
import brain_v5_promote as promote
import brain_parallel_reserve as reserve


def example():
    return dict(id='V5-sample',family='trial',role='candidate',settings={},formula='rank(volume)',
                title='Example',prediction='forecast',source='observation',test='contrast',
                designReview='mechanism',formulaReview='one field',
                thesis=dict(actor='A',mechanism='M',horizon='H',comparison='C',rejectIf='R',
                            observations=[dict(fields=['volume'],meaning='daily volume')]))


class Controller(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.out=Path(self.temp.name).resolve()
        self.folder=self.out/'alpha-idea-v5-isolated'
        self.folder.mkdir()
        self.end=datetime.now(timezone.utc)+timedelta(hours=3)
        self.allocation=dict(pipeline='V5',slots=2,shutdown=dict(
            drainAt=(self.end-timedelta(minutes=10)).isoformat(),pauseAt=self.end.isoformat()))
        rt.persist(self.folder/'slot-allocation.json',self.allocation)
        for p in (patch.dict(os.environ,CODEX_THREAD_ID='developer'),
                  patch.object(rt,'OUTPUT',self.out),patch.object(rt,'HOME',self.out/'runtime'),
                  patch.object(session,'OUTPUT',self.out),
                  patch.object(rt,'clean_version',return_value='revision-one')):
            p.start()
            self.addCleanup(p.stop)
        rt.apply('init',goal='independent trials')

    def design(self,kind='experiment'):
        return rt.apply('design',kind=kind,hypothesis='question',criterion='criterion')

    def release(self,actor='worker'):
        return rt.apply('release',folder=self.folder,executor=actor)

    def running(self):
        self.design()
        self.release()
        os.environ['CODEX_THREAD_ID']='worker'
        return rt.require_executor(self.folder,'run')

    def test_quota_guard_blocks_new_trials_and_dispatch_but_allows_closing(self):
        self.design()
        guard = self.out/'codex-weekly-quota-guard.json'
        end = self.end.timestamp()
        rt.persist(guard, dict(weeklyReset=end, paused=False, validUntil=0))
        with self.assertRaisesRegex(PermissionError, '失去新读数'):
            self.release()
        rt.persist(guard, dict(weeklyReset=end, paused=False, validUntil=end))
        self.release()
        os.environ['CODEX_THREAD_ID']='worker'
        self.assertTrue(rt.require_executor(self.folder,'dispatch'))
        rt.persist(guard, dict(weeklyReset=end, paused=True, validUntil=end))
        with self.assertRaisesRegex(PermissionError, '达到暂停线'):
            rt.require_executor(self.folder,'dispatch')
        self.assertIsNone(rt.execution_window(self.folder,self.allocation))
        self.assertTrue(rt.require_executor(self.folder,'admit'))
        rt.persist(guard, dict(weeklyReset=0, paused=True, validUntil=0))
        self.assertTrue(rt.require_executor(self.folder,'dispatch'))

    def test_new_process_obtains_current_role_and_next_action(self):
        self.design()
        script=("import brain_v5_runtime as r,sys,json;from pathlib import Path;"
                "r.HOME=Path(sys.argv[1]);print(json.dumps(r.apply('status')))")
        def status(actor):
            return json.loads(subprocess.check_output([sys.executable,'-B','-c',script,str(rt.HOME)],
                cwd=Path(__file__).parent,env=dict(os.environ,CODEX_THREAD_ID=actor)))
        self.assertEqual(status('developer')['role'],'controller')
        self.assertEqual(status('developer')['criterion'],'criterion')
        self.assertEqual(status('new')['role'],'observer')
        self.assertFalse(status('')['production'])
        rt.apply('hold',reason='wait for user')
        self.assertEqual(status('developer')['phase'],'hold')
        self.assertEqual(status('developer')['next'],rt.NEXT['hold'])
        with self.assertRaises(ValueError):
            self.release()

    def test_init_cannot_replace_the_owner_and_a_new_thread_cannot_advance(self):
        os.environ['CODEX_THREAD_ID']='worker'
        with self.assertRaises(ValueError):
            rt.apply('init',goal='replace')
        with self.assertRaises(PermissionError):
            self.design()
        with self.assertRaises(PermissionError):
            rt.require_executor(self.folder,'stage')
        os.environ.pop('CODEX_THREAD_ID')
        with self.assertRaises(PermissionError):
            rt.apply('hold',reason='new')
        self.assertEqual(rt.state()['owner'],'developer')
        self.assertEqual(len(rt.state()['history']),1)

    def test_developer_cannot_self_assign_or_accept_an_unmeasured_experiment(self):
        self.design()
        with self.assertRaises(PermissionError):
            self.release('developer')
        with self.assertRaises(ValueError):
            rt.apply('decide',conclusion='invalid')
        with self.assertRaises(ValueError):
            rt.apply('evidence',file=str(rt.HOME/'state.json'))
        self.release()
        self.assertFalse(rt.apply('status')['production'])
        with self.assertRaises(PermissionError):
            rt.require_executor(self.folder,'stage')
        with self.assertRaises(ValueError):
            rt.apply('collect')

    def test_a_diagnostic_is_never_a_production_grant(self):
        self.design('diagnostic')
        rt.require_diagnostic()
        with self.assertRaises(PermissionError):
            self.release()
        report=self.out/'diagnosis.json'
        rt.persist(report,dict(kind='diagnostic',metrics={'measured':1},simulations=1))
        with self.assertRaises(ValueError):
            rt.apply('evidence',file=report)
        rt.persist(report,dict(kind='diagnostic',metrics={'measured':1},simulations=0))
        rt.apply('evidence',file=report)
        rt.apply('decide',conclusion='wait',hold=True)
        for act in [lambda:self.design(),rt.require_diagnostic]:
            with self.assertRaises((ValueError,PermissionError)):
                act()
        rt.apply('align',agreement='new work')
        view=self.design()
        self.assertEqual(view['cycle'],2)
        self.assertEqual(view['agreement'],'new work')
        self.assertEqual(view['previousDecision'],'wait')
        self.assertIsNone(rt.state()['release'])

    def test_real_entry_points_refuse_controller_before_a_side_effect(self):
        self.design('diagnostic')
        module=session.worker(self.folder)
        job=example()
        with patch.object(session,'connected') as connect,patch.object(reserve,'policy') as bank:
            for label,invoke in (
                    ('session',lambda:session.run(self.folder,None)),
                    ('stage',lambda:research.stage(self.folder,'one',[job])),
                    ('campaign',module.run),
                    ('dispatch',lambda:module.dispatch.send(job,[job])),
                    ('publish',lambda:reserve.admit(job,None,self.folder)),
                    ('promote',lambda:promote.review(self.folder,True))):
                with self.subTest(label=label),self.assertRaises(PermissionError):
                    invoke()
            connect.assert_not_called()
            bank.assert_not_called()
        self.assertNotIn('requestStartedAt',job)
        self.assertEqual({p.name for p in self.folder.iterdir()},{'slot-allocation.json'})

    def test_shared_api_checks_all_writes_even_after_reloading(self):
        api=Mock(return_value={'ok':1})
        transport=SimpleNamespace(HERE=self.folder,api=api)
        rt.bind_transport(transport)
        rt.bind_transport(transport)
        with self.assertRaises(PermissionError):
            transport.api('/simulations','POST',{})
        with self.assertRaises(PermissionError):
            transport.api('/alphas/X/submit','POST')
        api.assert_not_called()
        transport.api('/users/self')
        api.assert_called_once_with('/users/self','GET',None,None)
        self.running()
        transport.api('/simulations','POST',{'demo':True},'test')
        self.assertEqual(api.call_count,2)
        with self.assertRaises(PermissionError):
            transport.api('/alphas/X/submit','POST')
        self.assertEqual(api.call_count,2)

    def test_authorized_worker_registers_actual_stage_and_preserves_origin(self):
        marker=self.running()
        self.assertTrue(rt.apply('status')['production'])
        research.stage(self.folder,'one',[example()])
        module=session.worker(self.folder)
        path=self.folder/'batch-one.json'
        batch=research.read(path)
        self.assertEqual(batch[0]['binding'],marker)
        queue=[]
        module.register(queue,{},[path])
        self.assertEqual(queue[0]['binding'],marker)
        self.assertEqual(queue[0]['state'],'planned')
        with self.assertRaises(PermissionError):
            rt.check_origin(self.folder,dict(batch[0],binding=dict(marker,executor='another')))
        with patch.object(session,'supervise') as runner:
            session.run(self.folder,None)
            runner.assert_called_once()
        self.assertEqual(research.read(self.folder/'trial-start.json')['binding'],marker)
        os.environ['CODEX_THREAD_ID']='developer'
        with self.assertRaises(PermissionError):
            module.dispatch.send(queue[0],queue)
        self.assertNotIn('dispatchCommand',queue[0])

    def test_v5_reserves_four_account_slots_for_the_other_session(self):
        self.design()
        self.assertEqual(rt.apply('status')['slotLimit'],4)
        path=self.folder/'slot-allocation.json'
        for slots in (5,8):
            rt.persist(path,dict(self.allocation,slots=slots))
            with self.assertRaisesRegex(ValueError,'4 路'):
                self.release()
        self.assertEqual(rt.state()['phase'],'develop')
        rt.persist(path,dict(self.allocation,slots=4))
        self.release()
        os.environ['CODEX_THREAD_ID']='worker'
        self.assertTrue(rt.apply('status')['production'])
        rt.persist(path,dict(self.allocation,slots=5))
        self.assertFalse(rt.apply('status')['production'])
        with self.assertRaises(PermissionError):
            rt.require_executor(self.folder,'dispatch')

    def test_worker_scope_and_release_are_rechecked_at_each_operation(self):
        self.running()
        self.assertTrue(rt.execution_window(self.folder,self.allocation))
        with self.assertRaises(PermissionError):
            rt.require_executor(self.out/'alpha-idea-v5-second','stage')
        with self.assertRaises(PermissionError):
            rt.require_executor(self.out/'prior'/'late','admit',late=True)
        with patch.object(rt,'clean_version',return_value='changed'),self.assertRaises(PermissionError):
            rt.require_executor(self.folder,'stage')
        rt.persist(self.folder/'slot-allocation.json',dict(self.allocation,slots=3))
        with self.assertRaises(PermissionError):
            rt.require_executor(self.folder,'stage')
        rt.persist(self.folder/'slot-allocation.json',self.allocation)
        with patch.dict(os.environ,CODEX_THREAD_ID='developer'):
            rt.apply('hold',reason='no more')
        self.assertIsNone(rt.execution_window(self.folder,self.allocation))
        with self.assertRaises(PermissionError):
            rt.require_executor(self.folder,'stage')

    def test_drain_and_expiry_across_a_long_idle_period(self):
        self.running()
        class AtDrain(datetime):
            @classmethod
            def now(cls,tz=None):
                return self.end-timedelta(minutes=5)
        class Later(datetime):
            @classmethod
            def now(cls,tz=None):
                return self.end+timedelta(days=3)
        with patch.object(rt,'datetime',AtDrain):
            with self.assertRaises(PermissionError):
                rt.require_executor(self.folder,'dispatch')
            self.assertEqual(rt.require_executor(self.folder,'admit')['executor'],'worker')
        with patch.object(rt,'datetime',Later):
            self.assertIsNone(rt.execution_window(self.folder,self.allocation))
            with self.assertRaises(PermissionError):
                rt.require_executor(self.folder,'admit')

    def test_zero_slots_allow_only_bound_worker_to_finish_existing_queue(self):
        marker=self.running()
        rt.persist(self.folder/'slot-allocation.json',dict(self.allocation,slots=0))
        with self.assertRaises(PermissionError):
            rt.require_executor(self.folder,'run')
        rt.persist(self.folder/'trial-start.json',dict(binding=marker))
        rt.persist(self.folder/'results-state.json',[dict(binding=marker)])
        for task in ('run','campaign','admit'):
            self.assertEqual(rt.require_executor(self.folder,task),marker)
        for task in ('stage','dispatch','POST /simulations'):
            with self.assertRaises(PermissionError):
                rt.require_executor(self.folder,task)
        self.assertFalse(rt.apply('status')['production'])

    def test_local_shutdown_can_shorten_but_cannot_extend_the_release(self):
        self.running()
        drain,end=rt.execution_window(self.folder,self.allocation)
        changed=dict(self.allocation,shutdown=dict(drainAt=rt.now(),pauseAt=(self.end+timedelta(days=2)).isoformat()))
        earlier,closing=rt.execution_window(self.folder,changed)
        self.assertLess(earlier,drain)
        self.assertEqual(closing,end)
        rt.persist(self.folder/'slot-allocation.json',changed)
        with self.assertRaises(PermissionError):
            rt.require_executor(self.folder,'stage')
        self.assertEqual(rt.require_executor(self.folder,'admit')['executor'],'worker')
        (self.folder/'STOP').touch()
        self.assertIsNone(rt.execution_window(self.folder,changed))
        with self.assertRaises(PermissionError):
            rt.require_executor(self.folder,'admit')

    def test_historical_review_is_limited_to_released_scope(self):
        existing=self.out/'alpha-idea-v5-existing'
        previous=self.out/'alpha-idea-v5-previous'
        alloc=dict(self.allocation,reviewFolder=existing.name,recoverTrials=[previous.name])
        rt.persist(self.folder/'slot-allocation.json',alloc)
        marker=self.running()
        self.assertEqual(rt.require_executor(existing,'promote'),marker)
        self.assertEqual(rt.require_executor(previous/'late','admit',late=True),marker)
        with self.assertRaises(PermissionError):
            rt.require_executor(existing,'stage')
        with self.assertRaises(PermissionError):
            rt.require_executor(previous,'promote')
        rt.persist(self.folder/'slot-allocation.json',self.allocation)
        with self.assertRaises(PermissionError):
            rt.require_executor(existing,'promote')
        with self.assertRaises(PermissionError):
            rt.require_executor(previous/'late','admit',late=True)

    def test_collect_rechecks_independent_receipts_and_actor(self):
        marker=self.running()
        os.environ['CODEX_THREAD_ID']='developer'
        t=rt.now()
        for name,data in {
            'trial-start':dict(binding=marker,startedAt=rt.state()['release']['start']),
            'worker':dict(binding=marker,startedAt=t),
            'checkpoint':dict(phase='paused',accepted=2,at=t),
            'browser-cleanup':dict(closed=True,remaining=0,at=t),
            'results-state':[dict(binding=marker),dict(binding=marker)]}.items():
            rt.persist(self.folder/(name+'.json'),data)
        proof=dict(seconds=3600,accepted=2,measured=2,simulationsInProgress=0,additions=1,perHour=1)
        with patch('brain_v5_ledger.reconcile',return_value=proof) as compare:
            rt.persist(self.folder/'results-state.json',[dict(binding=dict(marker,executor='developer'))])
            with self.assertRaises(ValueError):
                rt.apply('collect')
            rt.persist(self.folder/'results-state.json',[dict(binding=marker),dict(binding=marker)])
            rt.persist(self.folder/'worker.json',dict(binding=marker,startedAt=(self.end-timedelta(hours=1)).isoformat()))
            with self.assertRaises(ValueError):
                rt.apply('collect')
            compare.assert_not_called()
            rt.persist(self.folder/'worker.json',dict(binding=marker,startedAt=t))
            rt.persist(self.folder/'checkpoint.json',dict(phase='completed',accepted=2,at=t))
            record=rt.apply('collect')
            self.assertEqual(record['evidence']['additions'],1)
            compare.assert_called_once()
        self.assertEqual(record['phase'],'review')
        self.assertFalse(rt.apply('decide',conclusion='further measurement')['production'])

    def test_short_window_keeps_receipts_and_counts_no_incomplete_results(self):
        from brain_v5_advisor import close_window
        at='2026-04-01T00:00:00+00:00'
        history=[dict(at=at,status=200,response=dict(body=''))]
        def waiting(name):
            return dict(id=name,alpha=name,state='complete',role='candidate',completedAt=at,
                        thesis=dict(rejectIf='criterion'),admission=dict(status='pending',coexistenceChecked=True))
        x=waiting('X')
        x.update(checkHistory=history,advisorStarted=1,economicReview=dict(
            alpha='X',reviewedAt=at,retain=True,rejectIf='criterion',finding='complete'))
        y=waiting('Y')
        queue=dict(id='Q',state='planned')
        running=dict(id='R',state='running',simulation='active')
        passed=dict(id='P',state='complete',role='candidate',admission=dict(status='admitted'))
        other=dict(id='U',state='uncertain',requestStartedAt=at)
        jobs=[x,y,queue,running,passed,other]
        saved={}
        self.assertEqual(close_window(jobs,42,saved.__setitem__),['X','Y','Q'])
        self.assertEqual(saved['admission-X.json']['status'],'advisor_deferred')
        self.assertIs(x['checkHistory'],history)
        self.assertEqual(saved['admission-Y.json']['status'],'window_pending')
        self.assertEqual(queue['state'],'superseded')
        self.assertEqual(running['state'],'running')
        self.assertEqual(other['state'],'uncertain')
        self.assertEqual(passed['admission']['status'],'admitted')
        self.assertFalse(close_window(jobs,43,saved.__setitem__))

    def test_missing_state_is_closed(self):
        with patch.object(rt,'HOME',self.out/'empty'):
            self.assertFalse(rt.apply('status').get('production',False))
            with self.assertRaises(PermissionError):
                rt.require_executor(self.folder,'run')


class Timings(unittest.TestCase):
    def events(self, tx=1):
        plan=dict(pairs=[dict(early=dict(alpha='A'),usual=dict(alpha='B')),
                         dict(early=dict(alpha='C'),usual=dict(alpha='D'))])
        history=[]
        time=10000
        while item:=probes.next_look(plan,history):
            time=max(time,item['due'])+tx
            history.append(dict(**item,at=datetime.fromtimestamp(time,timezone.utc).isoformat(),
                                result='empty',retryAfter=1))
        return plan,history

    def test_two_windows_have_identical_late_checks_and_separate_early_visits(self):
        plan,records=self.events()
        self.assertEqual([r['alpha'] for r in records if not r['index']],['B','A','C','D'])
        self.assertEqual(len(records),16)
        for alpha in 'ABCD':
            values=[probes.seconds(r['at'])for r in records if r['alpha']==alpha]
            timing=probes.LOOKS['early' if alpha in 'AC' else 'usual']
            for offset,expected in zip(values,timing,strict=True):
                self.assertLessEqual(abs(offset-values[0]-expected),1)
        self.assertIsNone(probes.next_look(plan,records))

    def test_restart_stops_polling_completed_ids_and_observes_retry_after(self):
        plan,records=self.events()
        seen=records[:2]
        seen[-1].update(result='measured',retryAfter=225)
        item=probes.next_look(plan,seen)
        self.assertEqual(item['alpha'],'B')
        self.assertGreaterEqual(item['due'],probes.seconds(seen[-1]['at'])+225)

    def test_raw_measurement_is_not_eligibility(self):
        item=dict(alpha='X',pair=1,index=0,arm='usual',due=0)
        for status,body,result in [
            (200,'','empty'),(429,'','limited'),(200,{},'inspect'),
            (200,dict(schema=dict(name='prodCorrelation'),max=.79),'measured'),
            (200,dict(schema=dict(name='prodCorrelation'),max=None),'inspect')]:
            def request(url):
                self.assertEqual(url,'/alphas/X/correlations/prod')
                return dict(status=status,body=body,headers={'retry-after':'1.0'},path=url)
            item_result=probes.observe(item,request)
            self.assertEqual(item_result['result'],result)
            if status==429:
                self.assertGreaterEqual(item_result['retryAfter'],60)

    def example_study(self):
        plan,records=self.events()
        plan.update(endpoint='prod',slots=0,looks={k:list(v)for k,v in probes.LOOKS.items()},
                    prepared='1970-01-01T00:00:00Z',end='1970-01-02T00:00:00Z')
        for e in records:
            e.update(started=(datetime.fromisoformat(e['at'])-timedelta(seconds=1)).isoformat(),
                     response=dict(path=probes.path(e['alpha'],probes.PC),status=200,body='',
                                   headers={'retry-after':'1.0'}),status=200,value=None)
        return plan,records

    def test_final_analysis_counts_unresolved_ids_and_over_limit_values(self):
        plan,records=self.example_study()
        records=[e for e in records if e['alpha']!='A' or e['index']<2]
        measured=next(e for e in records if e['alpha']=='A' and e['index']==1)
        measured.update(value=.71,result='measured',retryAfter=0)
        measured['response'].update(headers={},body=dict(schema=dict(name='prodCorrelation'),max=.71))
        result=probes.summarize(plan,records)
        self.assertEqual(result['arms']['early'],dict(ids=2,measured=1,within90=1,belowLimit=0,
                                                     requests=7,medianMeasuredSeconds=33))
        self.assertEqual(result['arms']['usual']['measured'],0)
        self.assertEqual(result['pairs']['neither'],1)
        self.assertEqual(result['pairs']['earlyOnly'],1)
        self.assertEqual(result['orderChanges'],[])
        measured['response']['body']['max']=.69
        with self.assertRaises(ValueError):
            probes.summarize(plan,records)

    def test_ordinary_queue_uses_fast_windows_and_preserves_study_arms(self):
        from brain_v5_checks import PROD_LOOKS
        self.assertEqual(probes.LOOKS['early'],(0,32,66,165,465))
        self.assertEqual(probes.LOOKS['usual'],(0,165,465))
        self.assertEqual(PROD_LOOKS,(0,30,60,165,465))

    def test_report_rejects_truncated_or_mistimed_measurements(self):
        plan,records=self.example_study()
        with self.assertRaisesRegex(ValueError,'pending'):
            probes.summarize(plan,records[:-1])
        records[0]['response']['headers']['retry-after']='200'
        records[0]['retryAfter']=200
        with self.assertRaisesRegex(ValueError,'spacing'):
            probes.summarize(plan,records)

    def test_old_browser_close_is_not_a_receipt_for_the_current_connection(self):
        plan,records=self.example_study()
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            for name,value in [('plan',plan),('events',records),('worker',dict(slots=0,startedAt=records[-2]['at'])),
                               ('browser-cleanup',dict(closed=True,remaining=0,at=records[0]['at']))]:
                probes.write(folder/(name+'.json'),value)
            with self.assertRaisesRegex(ValueError,'cleanup'):
                probes.report(folder)
            probes.write(folder/'browser-cleanup.json',dict(closed=True,remaining=0,at=records[-1]['at']))
            self.assertEqual(probes.report(folder)['pairs']['neither'],2)

    def test_throttled_start_budget(self):
        plan,records=self.events()
        plan['pairs'].append(dict(early=dict(alpha='E'),usual=dict(alpha='F')))
        history=[]
        t=10000
        for i in range(6):
            item=probes.next_look(plan,history)
            t=max(t,item['due'])+1
            history.append(dict(**item,at=datetime.fromtimestamp(t,timezone.utc).isoformat(),
                                result='measured',retryAfter=0))
        self.assertEqual([x['alpha'] for x in history],['B','A','C','D','F','E'])
        for a,b in zip(history,history[3:]):
            self.assertGreater(probes.seconds(b['at'])-probes.seconds(a['at']),300)


if __name__=='__main__':
    unittest.main()
