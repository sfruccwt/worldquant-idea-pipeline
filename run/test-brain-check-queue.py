"""Offline scheduling, admission evidence and proposal budget checks."""
from datetime import datetime, timezone
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import brain_check_queue as queue
import brain_consultant as rules
import brain_idea_opening as opening
from brain_idea_observation import warning_records

path = Path(__file__).resolve().parents[1] / 'output/alpha-idea-multi-agent-20261204/campaign.py'
spec = spec_from_file_location('queue_campaign', path)
campaign = module_from_spec(spec)
spec.loader.exec_module(campaign)


def event(t, status=200, **verdicts):
    return dict(at=datetime.fromtimestamp(t, timezone.utc).isoformat(), status=status,
                response=dict(status=status, body={} if verdicts else ''), verdicts=verdicts,
                representative=True)


def row(key, *history, warning=None, sharpe=2, due=0):
    checks = [dict(name=k, result='PASS') for k in rules.BASIC | {'LOW_2Y_SHARPE'}]
    if warning:
        checks.append(dict(name=warning, result='WARNING', message='unit message'))
    return dict(id=key, alpha=key, family='trial', state='complete', checkDue=due,
                detail=dict(id=key, type='REGULAR', settings=dict(rules.WINDOW, instrumentType='EQUITY',
                            region='USA', delay=1, simulationMode='FULL'), **{'is': dict(checks=checks, sharpe=sharpe)}),
                admission=dict(status='pending', coexistenceChecked=True), checkHistory=list(history))


class Checks(unittest.TestCase):
    def test_validation_claim_reads_only_trial_bank_and_requires_own_state(self):
        import brain_parallel_reserve as reserve
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            opening.write(d/'slot-allocation.json', {'validationOnly': True})
            with self.assertRaises(ValueError):
                opening.opening_bank(d, d.parent/'shared.json')
            bank = opening.opening_bank(d, d/'openings.json')
            bank.mkdir()
            opening.write(bank/'submitted-current.json', {'body': {'results': []}})
            opening.write(bank/'representatives.json', [])
            with patch.object(reserve, 'BANK', d/'missing'):
                self.assertEqual(opening.research_priorities(bank)['reserveByCategory'], {})
            self.assertTrue((bank/'reserve.lock').exists())

    def test_empty_retries_use_elapsed_time(self):
        self.assertEqual(queue.delay([event(10)]), 30)
        self.assertEqual(queue.delay([event(10), event(50)]), 290)
        self.assertEqual(queue.delay([event(10), event(50), event(340)]), 900)
        self.assertEqual(queue.delay([dict(event(10), retryAfter=450)]), 450)

    def test_consecutive_detail_errors_are_local(self):
        a = row('a', event(10, SELF_CORRELATION='ERROR'), event(100, 429), event(150),
                event(500, PROD_CORRELATION='ERROR'))
        a['checkDue'] = 500 + queue.delay(a['checkHistory'])
        self.assertEqual(a['checkDue'], 4100)
        b = row('b')
        with patch.object(queue, 'similarity', return_value=.3):
            self.assertIs(queue.choose([a,b], 850), b)
        self.assertFalse(queue.health([a,b], 4000)['pauseSimulations'])

    def test_fresh_limit_and_due_empty_retry(self):
        rows = [row(str(i),event(10+i),due=100) for i in range(3)]
        new = row('new')
        self.assertIsNone(queue.choose(rows+[new], 60))
        self.assertIs(queue.choose(rows+[new], 100), rows[0])
        self.assertEqual(queue.health(rows, 312)['recentStarts'], 0)

    def test_rate_backoff_and_recovery_from_history(self):
        rows = [row('a',event(40,429),event(90,429))]
        self.assertEqual(queue.health(rows,300)['newLimit'],1)
        rows.append(row('b',event(340)))
        self.assertEqual(queue.health(rows,601)['newLimit'],2)
        rows.append(row('c',event(650)))
        self.assertEqual(queue.health(rows,910)['newLimit'],3)

    def test_warning_sample_and_unit_hold(self):
        sample, other = row('sample',warning='HT_NEW'), row('other',warning='HT_NEW',sharpe=1.8)
        unit = row('unit',warning='UNITS')
        good = row('good',due=1)
        self.assertIs(queue.choose([unit,sample,other,good],1000),good)
        self.assertIs(queue.choose([unit,sample,other],1000),sample)
        sample.update(checkDue=2000,checkHistory=[event(900)])
        self.assertIsNone(queue.choose([unit,sample,other],1000))
        self.assertEqual(warning_records([unit])['unit']['simulation'][0]['message'],'unit message')

    def test_similarity_only_changes_check_order(self):
        best = row('best',sharpe=2.1,due=100)
        similar, different = row('similar'), row('different',sharpe=1.7)
        with patch.object(queue,'similarity',side_effect=lambda a,b: .99 if a=='similar' else .2):
            self.assertIs(queue.choose([similar,best,different], 90),different)
            self.assertIs(queue.choose([similar,best], 100),best)
            best['admission']['status'] = 'rejected'
            self.assertIs(queue.choose([similar,best], 110),similar)

    def test_unrepresented_group_precedes_new_variant_of_reviewed_signal(self):
        previous = row('a')
        previous.update(prodEnded=200, admission=dict(status='prod_review', prodMax=.84))
        variant = row('b', sharpe=2.5)
        fresh = row('c', sharpe=1.8, due=300)
        with patch.object(queue, 'similarity', side_effect=lambda a,b: .99 if {a,b}=={'a','b'} else .2):
            self.assertIs(queue.choose([previous,variant,fresh], 400), fresh)
            self.assertIs(queue.choose([previous,variant], 400), variant)

    def test_three_distinct_representatives_and_terminal_recovery(self):
        jobs = [row(k,event(i,SELF_CORRELATION='ERROR',PROD_CORRELATION='PENDING'))
                for i,k in enumerate('abc',10)]
        self.assertFalse(queue.health(jobs,1809)['pauseSimulations'])
        self.assertFalse(queue.health(jobs+[jobs[0]],1809)['pauseSimulations'])
        self.assertFalse(queue.health([jobs[0]]*3,1810)['pauseSimulations'])
        self.assertTrue(queue.health(jobs,1810)['pauseSimulations'])
        with patch.object(campaign,'load',return_value={'slots':8}), patch.object(campaign.time,'time',return_value=1810), \
                patch.object(campaign.dispatch,'send') as send:
            campaign.fill_slots(jobs+[dict(id='n',family='trial',state='planned')],None,'trial',8,9999)
            send.assert_not_called()
        jobs[0]['checkHistory'].append(event(1820,PROD_CORRELATION='FAIL'))
        self.assertFalse(queue.health(jobs,1820)['pauseSimulations'])

    def test_unavailable_pauses_only_new_simulations_and_probes_slowly(self):
        a = row('a', event(10), event(40, 429), event(85))
        self.assertFalse(queue.health([a], 909)['pauseSimulations'])
        self.assertFalse(queue.health([row('b', event(10), event(40))], 910)['pauseSimulations'])
        self.assertEqual(queue.health([a], 910)['pauseReasons'], ['check_unavailable'])
        with patch.object(campaign, 'load', return_value={'slots': 8}), \
                patch.object(campaign.time, 'time', return_value=910), \
                patch.object(campaign.dispatch, 'send') as send:
            campaign.fill_slots([a, dict(id='n', family='trial', state='planned')], None, 'trial', 8, 9999)
            send.assert_not_called()
        self.assertIs(queue.choose([a], 910), a)
        a['checkHistory'].append(event(910))
        self.assertIsNone(queue.choose([a], 1209))
        self.assertIs(queue.choose([a], 1210), a)
        a['checkHistory'].append(event(1210, PROD_CORRELATION='PENDING'))
        info = queue.health([a], 1210)
        self.assertFalse(info['pauseSimulations'])
        self.assertEqual(info['unresolvedRepresentatives'], 1)

    def test_incidents_recover_independently(self):
        jobs = [row(k, event(i, PROD_CORRELATION='PENDING')) for i, k in enumerate('abc', 10)]
        jobs[0]['checkHistory'].extend([event(100), event(160), event(240, 429)])
        with patch.object(queue, 'similarity', return_value=.2):
            self.assertEqual(set(queue.health(jobs, 1810)['pauseReasons']),
                             {'check_unavailable', 'correlation_pending'})
            jobs[0]['checkHistory'].append(event(1811, SELF_CORRELATION='ERROR'))
            self.assertEqual(queue.health(jobs, 1811)['pauseReasons'], ['correlation_pending'])
            jobs[1]['checkHistory'].append(event(1900, PROD_CORRELATION='PASS'))
            self.assertFalse(queue.health(jobs, 1900)['pauseSimulations'])

    def test_old_empty_rechecks_share_one_group_even_after_leader_change(self):
        a = row('a', event(10, PROD_CORRELATION='PENDING'), sharpe=3)
        b = row('b', event(15), sharpe=2)
        c = row('c', event(17, PROD_CORRELATION='PENDING'), sharpe=1)
        jobs = [a, b, c]
        receipt = {'status': 200, 'body': {'is': {'checks': [
            dict(name='PROD_CORRELATION', result='PENDING')]}}}
        outcome = dict(status='pending', coexistenceChecked=True, fullCheck=receipt)
        with patch.object(queue, 'similarity', side_effect=lambda x,y: .95 if x == 'b' else .1), \
                patch.object(campaign.time, 'time', return_value=400), \
                patch.object(campaign.research, 'now', return_value=event(400)['at']), \
                patch.object(campaign.reserve, 'admit', return_value=outcome):
            self.assertTrue(campaign.evaluate_admission(b, None, jobs=jobs))
            self.assertEqual(b['checkHistory'][-1]['checkGroup'], 'a')
            self.assertFalse(b['checkHistory'][-1]['representative'])
            self.assertEqual(queue.health(jobs, 2000)['unresolvedRepresentatives'], 2)
            self.assertFalse(queue.health(jobs, 2000)['pauseSimulations'])
            a['admission']['status'] = 'rejected'
            self.assertEqual(queue.health(jobs, 2000)['unresolvedRepresentatives'], 2)

    def test_throttled_empty_does_not_monopolize_retries(self):
        a = row('a', event(10), event(2000, 429), due=2060)
        b = row('b', event(25))
        c = row('c')
        with patch.object(queue, 'similarity', return_value=.1):
            self.assertIs(queue.choose([a,b,c], 2300), b)
            b['checkHistory'].append(event(2300, 429))
            self.assertIs(queue.choose([a,b,c], 2600), c)
            c['checkHistory'].append(event(2600, 429))
            self.assertIs(queue.choose([a,b,c], 2900), a)
            self.assertEqual(queue.delay([dict(event(2900, 429), retryAfter=700)]), 700)

    def test_unreviewed_candidate_does_not_block_its_own_control(self):
        old = row('old', *[dict(event(t),kind='advisor') for t in (0,500,1000)])
        old['admission']['status']='advisor_deferred'
        x = dict(row('x'),thesis=dict(rejectIf='needs paired evidence',higherSharpeThan='c'))
        c = dict(id='c',state='planned',role='control')
        jobs = [old,x,c]
        self.assertFalse(queue.can_probe(x))
        self.assertTrue(queue.health(jobs,1299)['pauseSimulations'])
        self.assertFalse(queue.health(jobs,1300)['pauseSimulations'])
        self.assertFalse(queue.health(jobs,9000)['pauseSimulations'])
        self.assertEqual(campaign.dispatch_queue(jobs,None,None,1300),[c])
        # The economic review is still required, and a reviewed forecast is a real probe.
        x['completedAt']=event(1100)['at']
        x['economicReview']=dict(alpha='x',retain=True,reviewedAt=event(1299)['at'],
                                 rejectIf=x['thesis']['rejectIf'],finding='measured')
        self.assertTrue(queue.can_probe(x))
        self.assertTrue(queue.health(jobs,1300)['pauseSimulations'])
        x['economicReview']['retain']=False
        self.assertFalse(queue.can_probe(x))
        self.assertTrue(queue.health([*jobs,row('other')],1300)['pauseSimulations'])

    def test_control_wait_observes_longer_retry_after(self):
        old = row('old', *[dict(event(t),kind='advisor') for t in (0,500,1000)])
        old['checkHistory'][-1].update(status=429,retryAfter=620)
        old['admission']['status']='advisor_deferred'
        jobs=[old,dict(row('x'),thesis=dict(rejectIf='awaiting control'))]
        self.assertTrue(queue.health(jobs,1619)['pauseSimulations'])
        self.assertEqual(queue.health(jobs,1619)['nextProbeAt'],1620)
        self.assertFalse(queue.health(jobs,1620)['pauseSimulations'])

    def test_prod_lanes_survive_restart_and_release_at_deadline(self):
        import brain_prod_check as prod
        a, b, c = row('a', due=450), row('b'), row('c')
        a.update(prodStarted=100, checkHistory=[dict(event(100), kind='prod')])
        with patch.object(queue, 'similarity', return_value=.2):
            self.assertIsNone(queue.choose([a,b,c], 400, 1))
            self.assertIs(queue.choose([a,b,c], 400, 2), b)
            self.assertIs(queue.choose([a,b,c], 450, 1), a)
            self.assertIs(queue.choose([a,b,c], 450, 2), b)
            self.assertIs(queue.choose([a], 450, 2), a)
            self.assertFalse(prod.expire([a], 1599))
            self.assertTrue(prod.expire([a], 1600))
            self.assertEqual(a['admission']['status'], 'prod_timeout')
            self.assertIs(queue.choose([a,b,c], 1600, 1), b)

    def test_expired_lane_without_probes_does_not_deadlock(self):
        import brain_prod_check as prod
        a = row('a', *[dict(event(t), kind='prod') for t in (1, 61, 1401)])
        a.update(prodStarted=1)
        saved = {}
        self.assertTrue(prod.expire([a], 1501, saved.__setitem__))
        self.assertEqual(saved['admission-a.json']['status'], 'prod_timeout')
        self.assertTrue(queue.health([a], 1502)['pauseSimulations'])
        self.assertFalse(queue.health([a], 1701)['pauseSimulations'])
        b = row('b')
        self.assertIs(queue.choose([a,b], 1701, 1), b)

    def test_prod_retry_after_and_429_survive_restart(self):
        import brain_prod_check as prod
        h = dict(event(100, 429), kind='prod')
        a = row('a', h, due=160)
        a.update(prodStarted=100)
        self.assertFalse(prod.occupies(a))
        self.assertEqual(campaign.resume_check_time([a]), 160)
        h['retryAfter'] = 180
        self.assertEqual(campaign.resume_check_time([a]), 280)
        self.assertEqual(prod.next_delay(h, 100, 100), 180)
        self.assertEqual([prod.next_delay({}, 100, t) for t in (108,190,460)], [30,60,120])

    def test_prod_recovery_does_not_require_full_verdict(self):
        a = row('a', *[dict(event(i), kind='prod') for i in [0,60,120]])
        self.assertTrue(queue.health([a], 900)['pauseSimulations'])
        a['checkHistory'].append(dict(event(920), kind='prod', values={queue.PC:.78}))
        self.assertFalse(queue.health([a], 921)['pauseSimulations'])

    def test_diagnostics_do_not_count_as_verdicts(self):
        a = row('a',event(1,SELF_CORRELATION='ERROR'))
        info = queue.health([a],30)
        self.assertEqual(queue.diagnostic([a],info,30),(a,'self'))
        a['correlationProbes'] = [dict(event(40),kind='self',since=1)]
        self.assertEqual(queue.diagnostic([a],info,80),(a,'prod'))
        a['correlationProbes'].append(dict(event(80,PROD_CORRELATION='PASS'),kind='prod',since=1))
        self.assertIsNone(queue.diagnostic([a],info,100))
        self.assertEqual(queue.diagnostic([a],info,370),(a,'self'))
        a['correlationProbes'].append(dict(event(370),kind='self',since=1))
        self.assertIsNone(queue.diagnostic([a],info,800))
        self.assertEqual(queue.health([a],800)['unresolvedRepresentatives'],1)
        self.assertEqual(campaign.resume_check_time([a]),400)


class Budget(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.file = self.root/'openings.json'
        self.state = opening.empty_state()
        opening.claim(self.state,self.root,{})
        self.item = opening.begin(self.state,self.root,'trial')
        self.results = self.root/'results-state.json'

    def test_no_overshoot_with_eight_slots_or_uncertain_request(self):
        jobs = [row(str(i)) for i in range(28)]
        jobs.extend([dict(id=k,family='trial',state=k) for k in ('failed','uncertain','duplicate')])
        jobs.extend(dict(id=str(i),family='trial',state='planned') for i in range(30,38))
        opening.write(self.file,self.state)
        with patch.object(campaign,'OPENING_STATE',self.file),patch.object(campaign,'HERE',self.root), \
                patch.object(campaign,'load',return_value={'slots':8}),patch.object(campaign.dispatch,'stopped',return_value=False), \
                patch.object(campaign.dispatch,'send') as send:
            campaign.fill_slots(jobs,None,'trial',8,float('inf'))
            self.assertEqual(send.call_count,1)
        self.assertEqual(opening.budget(self.item,jobs)['remaining'],1)

    def test_review_persists_and_releases_only_second_half(self):
        jobs = [row(str(i)) for i in range(30)]
        opening.write(self.results,jobs)
        self.assertEqual(opening.budget(self.item,jobs)['remaining'],0)
        with self.assertRaises(ValueError):
            opening.review(self.state,self.root,' ')
        opening.review(self.state,self.root,'compare a separate economic prediction')
        opening.write(self.file,self.state)
        saved = opening.active_assignment(self.file,self.root)
        self.assertEqual(opening.budget(saved,jobs)['remaining'],30)
        self.assertTrue(opening.budget(saved,jobs*2)['exhausted'])

    def test_close_waits_for_local_not_cloud_check(self):
        jobs = [row('a')]
        jobs[0]['admission']['coexistenceChecked'] = False
        opening.write(self.results,jobs)
        with self.assertRaises(ValueError):
            opening.close(self.state,self.root,'waiting')
        jobs[0]['admission']['coexistenceChecked'] = True
        opening.write(self.results,jobs)
        opening.close(self.state,self.root,'complete')
        self.assertEqual(opening.claim(self.state,self.root,{})['phase'],'offered')

    def test_cap_closes_and_does_not_send_queued_work(self):
        jobs = [row(str(i)) for i in range(60)]
        jobs.append(dict(id='excess',family='trial',state='planned'))
        opening.write(self.file,self.state)
        opening.write(self.results,jobs)
        with patch.object(campaign,'OPENING_STATE',self.file),patch.object(campaign,'HERE',self.root), \
                patch.object(campaign.dispatch,'save',side_effect=lambda j:opening.write(self.results,j)):
            self.assertTrue(campaign.finish_capped(self.item,jobs))
        self.assertIsNone(opening.active_assignment(self.file,self.root))
        self.assertEqual(opening.campaign_results(self.root)[-1]['state'],'superseded')
        self.assertEqual(opening.campaign_results(self.root)[0]['admission']['status'],'pending')

    def test_enhancement_carries_budget_across_workdirs_and_restarts(self):
        jobs = [row(str(i)) for i in range(29)]
        jobs[-1]['admission'] = dict(status='rejected', alpha='28',
                                     failedChecks=['LOW_SUB_UNIVERSE_SHARPE'])
        opening.write(self.results,jobs)
        opening.close(self.state,self.root,'direct follow-up')
        other = self.root/'other'
        next_item = opening.claim(self.state,other,{})
        self.assertEqual(next_item['carried'],29)
        opening.begin(self.state,other,'follow-up')
        self.assertEqual(opening.budget(next_item,[])['remaining'],1)
        child = dict(row('child'),family='follow-up')
        opening.write(other/'results-state.json',[child])
        opening.review(self.state,other,'check the control')
        self.assertEqual(opening.budget(next_item,[child])['remaining'],30)

    def test_closed_review_does_not_block_next_claim(self):
        jobs = [row(str(i)) for i in range(30)] + [dict(id='extra',state='planned',family='trial')]
        opening.write(self.results,jobs)
        opening.close(self.state,self.root,'no incremental evidence')
        self.assertEqual(opening.claim(self.state,self.root,{})['phase'],'offered')


if __name__ == '__main__':
    unittest.main()
