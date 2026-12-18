"""Exercise V4 observations using only local receipt shapes."""
from copy import deepcopy
from datetime import datetime, timedelta
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main

from brain_consultant import WINDOW, MANDATORY
from brain_idea_observation import (SC, PC, snapshot, check_report, check_flow, observe, stages, after_three_empty,
                                    dispatch_report, curve_arrivals, empty_rechecks)
from brain_reserve_categories import CURRENT_IDEA_FILE


START = '2026-12-18T02:00:00+00:00'
DONE = '2026-12-18T02:01:20+00:00'
END = '2026-12-18T02:04:00+00:00'


def sample(name='v1', alpha='A', *, state='complete', result='admitted', code='rank(close)'):
    settings = dict(WINDOW, region='USA', delay=1, simulationMode='FULL', instrumentType='EQUITY',
                    testPeriod='P1Y')
    labels = [dict(name=k, result='PASS') for k in sorted(MANDATORY | {'LOW_2Y_SHARPE'})]
    labels.append(dict(name='MATCHES_PYRAMID', result='PASS', pyramids=[{'name': 'A'}], effective=1))
    detail = dict(type='REGULAR', settings=settings, regular={'code':code}, id=alpha, grade=None,
                  **{'is':{'checks':labels}})
    check = dict(status=200, at='2026-12-18T02:01:30+00:00', body={'is':dict(checks=labels)})
    row = dict(id=name, family='F', state=state, detail=detail, alpha=alpha,
               admission={'status':result, 'alpha':alpha,'fullCheck':check})
    if state!='duplicate':
        row.update(dispatch={'status':201,'at':START}, simulation='sim'+name,
                   progress={'body':{'status':'COMPLETE'},'at':DONE}, completedAt=DONE)
    return row


def report(jobs, *, baseline=(), current=(), submitted=(), slots=None):
    return snapshot(jobs, {'submitted':[],'reserve':list(baseline)}, {},
                    set(current),set(submitted),END,slots)


class Observation(TestCase):
    def test_cluster_uses_distinct_prior_empty_starts_and_keeps_counterexamples(self):
        def event(second, status=200, fields=None):
            at = (datetime.fromisoformat(START) + timedelta(seconds=second)).isoformat()
            entry = dict(at=at, status=status, elapsedSeconds=1, verdicts=fields or {})
            if status == 200 and not fields:
                entry['response'] = dict(status=200, body='', headers={'retry-after':'1.0'})
            return entry
        jobs = [
            dict(id='timed', checkHistory=[event(0),event(955,fields={SC:'PASS',PC:'ERROR'})]),
            dict(id='first', checkHistory=[event(800),event(850),event(980)]),
            dict(id='second', checkHistory=[event(840)]),
            dict(id='beforeThird', checkHistory=[event(870,429)]),
            dict(id='third', checkHistory=[event(880)]),
            dict(id='new', checkHistory=[event(910,429)]),
            dict(id='exception', checkHistory=[event(990,fields={SC:'PASS',PC:'FAIL'})]),
            dict(id='boundary', checkHistory=[event(1101,429)])]
        before = deepcopy(jobs)
        self.assertEqual(after_three_empty(jobs[::-1]), {
            'timedRecheck':dict(requests=1, bothFields=1),
            'noRecent200':dict(requests=2, throttled=1, bothFields=1, bothJudged=1)})
        self.assertEqual(jobs, before)

    def test_cluster_needs_real_headers_and_does_not_treat_repeat_429_as_empty(self):
        empty = dict(status=200, body='', headers={'retry-after':'1.0'})
        def call(at, status=200):
            return dict(at='2026-12-18T02:'+at+'Z', status=status, elapsedSeconds=1,
                        response=empty if status == 200 else {'status':status})
        jobs = [dict(id='a',checkHistory=[call('28:00')]),
                dict(id='b',checkHistory=[call('29:00')]),
                dict(id='c',checkHistory=[dict(call('30:00'), response=dict(status=200,body=''))]),
                dict(id='stale',checkHistory=[call('01:00'),call('31:01',429)]),
                dict(id='interrupted',checkHistory=[call('12:00'),call('14:00',429),call('31:10',429)])]
        self.assertEqual(after_three_empty(jobs), {})
        jobs[2]['checkHistory'][0] = call('30:00')
        self.assertEqual(after_three_empty(jobs), {
            'noRecent200':dict(requests=1, throttled=1),
            'other':dict(requests=1, throttled=1)})

    def test_time_after_empty_measures_request_start_and_terminal_pair(self):
        def pair(at, verdicts, status=200):
            return dict(checkHistory=[
                dict(status=200, at=START, verdicts={},
                     response=dict(status=200, body='', headers={'retry-after':'1.0'})),
                dict(status=status, at=at, elapsedSeconds=1.5, verdicts=verdicts)])
        checks = empty_rechecks([
            pair('2026-12-18T02:15:01.499Z', {}),
            pair('2026-12-18T02:15:01.500Z', {SC:'PASS',PC:'ERROR'}),
            pair('2026-12-18T02:30:01.499Z', {SC:'PASS',PC:'FAIL'}),
            pair('2026-12-18T02:30:01.500Z', {}, 429),
            pair('2026-12-18T02:31:01.500Z', {}, None)])
        self.assertEqual(checks, {
            'under15':dict(requests=1, missingFields=1),
            '15to30':dict(requests=2, unresolved=1, bothJudged=1),
            '30plus':dict(requests=2, throttled=1, unavailable=1)})

    def test_only_immediate_confirmed_empty_return_is_counted(self):
        late = dict(status=200, at='2026-12-18T02:20:00Z', elapsedSeconds=1, verdicts={SC:'PASS',PC:'PASS'})
        limited = dict(status=429, at='2026-12-18T02:16:00Z', elapsedSeconds=1, verdicts={})
        prior = dict(status=200, at=START, verdicts={})
        jobs = [dict(checkHistory=[prior, late])]
        for body,retry in [(None, '1.0'), ('',None), ('','0'), ({},'1.0'), ('','1.0')]:
            raw = dict(status=200, headers={'retry-after':retry}, body=body)
            jobs.append(dict(checkHistory=[dict(prior,response=raw), limited, late]))
        self.assertEqual(empty_rechecks(jobs), {'15to30':dict(requests=1, throttled=1)})

    def test_unstarted(self):
        summary = report([])
        self.assertIsNone(summary['admittedPer100'])
        self.assertEqual(summary['accepted']['count'], 0)
        self.assertEqual(summary['checks']['elapsedSeconds'], {'n':0})

    def test_registered_waiting_is_limited_to_available_slots(self):
        first = sample()
        first.update(registeredAt='2026-12-18T01:59:56Z', requestStartedAt='2026-12-18T01:59:59Z',
                     completedAt='2026-12-18T02:01:30Z')
        second = dict(id='b', state='running', registeredAt='2026-12-18T02:00:45Z',
                      requestStartedAt='2026-12-18T02:01:10Z', simulation='b',
                      dispatch=dict(at='2026-12-18T02:01:15Z', status=201))
        planned = dict(id='c', state='planned', registeredAt='2026-12-18T02:00:50Z')
        jobs = [first,second,planned,deepcopy(first)]
        slots = [dict(asOf=START,slots=1),dict(asOf='2026-12-18T02:01:00Z',slots=3)]
        old,new = report(jobs,slots=slots)['timing']['segments']
        self.assertEqual(old['slotSeconds']['active'],60)
        self.assertEqual(old['slotSeconds']['registeredWaiting'],0)
        self.assertEqual(new['slotSeconds'],dict(active=185,sending=5,detail=10,
            registeredWaiting=190,insufficientQueue=150,overAllocation=0))
        self.assertEqual(sum(new['slotSeconds'].values()),new['capacitySeconds'])
        self.assertEqual(new['slotSeconds']['active'],new['occupiedSeconds'])
        second.pop('requestStartedAt')
        timing = report(jobs,slots=slots)['timing']
        self.assertIn('b:',timing['capacityUnavailable'])
        self.assertEqual(timing['occupiedSeconds'],245)

    def test_cut_in_allocation_keeps_excess_in_flight(self):
        first = sample()
        first.update(registeredAt=START, requestStartedAt=START)
        slots = [dict(asOf=START,slots=1),dict(asOf='2026-12-18T02:01:00Z',slots=0)]
        timing = report([first],slots=slots)['timing']
        old,drain = timing['segments']
        self.assertEqual(timing['occupiedSeconds'],80)
        self.assertEqual(timing['allocatedOccupiedSeconds'],60)
        self.assertEqual(timing['excessInFlightSeconds'],20)
        self.assertEqual(timing['utilization'],1)
        self.assertEqual(drain['allocatedOccupiedSeconds'],0)
        self.assertIsNone(drain['utilization'])
        self.assertEqual(drain['slotSeconds']['overAllocation'],20)
        self.assertEqual(drain['slotSeconds']['active'],20)
        self.assertEqual(drain['slotSeconds']['registeredWaiting'],0)
        self.assertEqual(drain['slotSeconds']['insufficientQueue'],0)
        fixed = report([first],slots=1)['timing']['slotSeconds']
        self.assertEqual(fixed['active'],80)
        self.assertEqual(fixed['insufficientQueue'],160)

    def test_lower_allocation_limits_utilization_only_while_actual_concurrency_exceeds_it(self):
        a,b = sample('a'),sample('b')
        b['progress']['at'] = END
        plan = [dict(asOf=START,slots=2),dict(asOf='2026-12-18T02:01:00Z',slots=1)]
        t = report([a,b],slots=plan)['timing']
        old,new = t['segments']
        self.assertEqual(new['occupiedSeconds'],200)
        self.assertEqual(new['allocatedOccupiedSeconds'],180)
        self.assertEqual(new['excessInFlightSeconds'],20)
        self.assertEqual(new['utilization'],1)
        self.assertEqual(t['occupiedSeconds'],320)
        self.assertEqual(t['allocatedOccupiedSeconds'],300)
        self.assertEqual(t['excessInFlightSeconds'],20)
        self.assertEqual(t['utilization'],1)

    def test_queue_overlap_with_daily_pnl_and_checks_respects_real_slots(self):
        job = sample()
        job.update(registeredAt=START, requestStartedAt=START)
        job['admission']['fullCheck']['elapsedSeconds'] = 2
        jobs = [job, dict(id='b',state='planned',registeredAt=DONE),
                dict(id='c',state='planned',registeredAt=DONE)]
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            bank = directory/'bank'
            (bank/'daily-pnl').mkdir(parents=True)
            file = bank/'daily-pnl'/'A.json'
            receipt = dict(at='2026-12-18T02:01:40Z', status=200, path='/alphas/A/recordsets/daily-pnl')
            for bad in [dict(at=START),dict(status=429),dict(path='/alphas/B/recordsets/daily-pnl')]:
                file.write_text(json.dumps({**receipt,**bad}), encoding='utf-8')
                self.assertFalse(curve_arrivals(jobs,directory,bank,END))
            file.write_text(json.dumps(receipt), encoding='utf-8')
            self.assertFalse(curve_arrivals(jobs,directory,bank,DONE))
            arrivals = curve_arrivals(jobs,directory,bank,END)
        self.assertEqual(arrivals[0]['seconds'],20)
        plan = [dict(asOf=START,slots=1),dict(asOf='2026-12-18T02:01:25Z',slots=2)]
        data = snapshot(jobs,dict(submitted=[],reserve=[]),{},set(),set(),END,plan,arrivals=arrivals)
        old,new = data['timing']['segments']
        self.assertEqual(old['registeredOverlap']['toDailyPnl'],5)
        self.assertEqual(new['registeredOverlap']['toDailyPnl'],30)
        self.assertEqual(new['registeredOverlap']['fullCheck'],4)
        self.assertEqual(new['slotSeconds']['registeredWaiting'],310)

    def test_accepted_including_failure_and_excluding_other_traffic(self):
        first = sample()
        jobs = [first, deepcopy(first),
                dict(id='fail',state='failed',dispatch={'status':201},simulation='s'),
                dict(id='reject',state='rejected',dispatch={'status':400}),
                dict(id='throttle',state='throttled',dispatch={'status':429}),
                dict(id='pending',state='running',dispatch={'status':201},simulation='p'),
                dict(id='old',state='duplicate')]
        summary = report(jobs,current=['A'])
        self.assertEqual(summary['accepted']['count'],3)
        self.assertEqual(summary['accepted']['outcomes'],{'failed':1,'running':1,'admitted':1})
        self.assertEqual(summary['admitted'],1)
        self.assertAlmostEqual(summary['admittedPer100'],100/3)
        self.assertEqual(summary['newlyMeasured']['regular'], {'passed':1})

    def test_roll_forward_and_deduplication(self):
        alias = sample('alias','B',state='duplicate',code='rank( close )')
        alias['detail']['settings']['testPeriod']='P1Y0M0D'
        jobs=[sample(), alias, sample('id','A',state='duplicate',code='rank(open)'),
              sample('prior','C',state='duplicate',code='rank(volume)'),
              sample('old','D',state='duplicate',code='rank(vwap)'),
              sample('used','E',state='platform_reused',code='rank(low)')]
        s=report(jobs,baseline=['C'],current=['C','D'],submitted=['A'])
        self.assertEqual([i['alpha'] for i in s['products']], ['A','D','E'])
        self.assertEqual([i['location'] for i in s['products']],['submitted','current','outside'])
        self.assertEqual(s['accepted']['count'],2)
        self.assertEqual(s['admittedPer100'],150)
        self.assertEqual(s['retainedPer100'],100)
        self.assertEqual(s['freshAdmittedPer100'],50)
        self.assertEqual(s['countable'],3)

    def test_pending_is_not_a_terminal_rejection(self):
        pending=sample(result='deferred')
        pending['checkHistory']=[
            dict(at='2026-12-18T02:01:23+00:00',status=200,elapsedSeconds=1.5,
                 verdicts={SC:'ERROR',PC:'PENDING'}),
            dict(at='2026-12-18T02:02:00+00:00',status=429,elapsedSeconds=.25,verdicts={})]
        q=report([pending],slots=3)
        self.assertEqual(q['checks']['requests'],2)
        self.assertEqual(q['checks']['errorResponses'],1)
        self.assertEqual(q['checks']['elapsedSeconds']['total'],1.75)
        self.assertEqual(q['checks']['lastByVersion'][SC], {'HTTP_429':1})
        self.assertEqual(q['checks']['openSeconds']['max'],160)
        self.assertEqual(q['checks']['toFinalReceipt']['n'],0)
        self.assertEqual(q['checks']['toFirstReceipt']['median'],3)
        self.assertEqual(q['accepted']['outcomes'],{'deferred':1})
        self.assertEqual(q['admitted'],0)
        self.assertEqual(q['timing']['byConcurrencySeconds'][0],160)

    def test_single_receipt_and_history_are_not_counted_twice(self):
        job=sample()
        check=check_report([job],END)
        self.assertEqual(check['requests'],1)
        self.assertEqual(check['elapsedSeconds'],{'n':0})
        self.assertEqual(check['toFinalReceipt']['max'],10)
        job['checkHistory']=[dict(at=job['admission']['fullCheck']['at'],status=200,
                                  elapsedSeconds=2,verdicts={SC:'PASS',PC:'PASS'})]
        history=check_report([job],END)
        self.assertEqual(history['requests'],1)
        self.assertEqual(history['elapsedSeconds']['total'],2)
        self.assertEqual(history['responses'][PC],{'PASS':1})

    def test_where_versions_are_waiting_and_when_both_correlations_arrive(self):
        jobs = [sample(k, k, result='pending') for k in ('local','queue','waiting','unknown','done')]
        local, queued, asked, unknown, done = jobs
        local['admission'] = dict(status='pending', reason='等待成品日盈亏')
        queued['admission'] = dict(status='pending', coexistenceChecked=True)
        asked['admission'] = dict(status='deferred', coexistenceChecked=True)
        asked['checkHistory'] = [
            dict(at=DONE, status=200, verdicts={}),
            dict(at=DONE, status=429, verdicts={}),
            dict(at=DONE, status=200, verdicts={SC:'PASS'}),
            dict(at=DONE, status=200, verdicts={PC:'PASS',SC:'ERROR'})]
        unknown['checkHistory'] = [
            dict(at=DONE, status=200, verdicts={PC:'PENDING',SC:'PASS'}),
            dict(at='2026-12-18T02:03:00+00:00', status=200, verdicts={PC:'PASS',SC:'PASS'})]
        done['admission']['status'] = 'rejected'
        done['checkHistory'] = [dict(at=END,status=200,verdicts={PC:'FAIL',SC:'PASS'})]
        report = check_report(jobs, END)
        self.assertEqual(report['withoutCorrelation200'], 1)
        self.assertEqual(report['errorResponses'], 1)
        self.assertEqual(report['status'], {'200':6,'429':1})
        self.assertEqual({k:q['versions'] for k,q in report['waiting'].items()},
                         dict(local=['local'], firstCheck=['queue'], correlations=['waiting'],
                              afterCorrelations=['unknown']))
        self.assertEqual(report['waiting']['firstCheck']['openSeconds']['max'], 160)
        self.assertEqual(report['toBothCorrelations']['n'], 2)
        self.assertEqual(report['toBothCorrelations']['min'], 100)
        self.assertEqual(report['toFinalReceipt']['n'], 1)
        self.assertEqual(report['toFinalReceipt']['min'], 160)

    def test_competing_checks_count_request_starts_after_due_and_only_for_eligible_versions(self):
        queue, retry, local, delayed, other = [sample(k,k,result='pending') for k in 'abcde']
        due = datetime.fromisoformat(DONE).timestamp()
        for row in (queue, retry, local, delayed):
            row['checkDue'] = due
            row['admission'] = dict(status='pending',coexistenceChecked=True)
        local['admission'].pop('coexistenceChecked')
        delayed['checkDue'] += 180
        retry['checkHistory'] = [dict(at=START,status=429,elapsedSeconds=1,verdicts={})]
        other['checkHistory'] = [
            dict(at='2026-12-18T01:47:00Z',status=200,elapsedSeconds=1,verdicts={}),
            dict(at='2026-12-18T02:01:21Z',status=200,elapsedSeconds=2,verdicts={}),
            dict(at='2026-12-18T02:02:00Z',status=429,elapsedSeconds=1,verdicts={}),
            dict(at='2026-12-18T02:03:00Z',status=200,verdicts={}),
            dict(at=END,status=200,elapsedSeconds=1,verdicts={})]
        info = check_report([queue,retry,local,delayed,other],END)['contention']
        self.assertEqual(info['last15Minutes'],dict(attempts=4,versions=2,first=1,fifthOrLater=1))
        self.assertEqual((info['recentIntervals'],info['medianIntervalSeconds']), (4,60))
        self.assertEqual(info['overdue'],[
            dict(version=k,nextAttempt=n,pastDue=160,attempts=2,versions=1,first=0,fifthOrLater=1,
                 position=n,alternateTurnEstimate=5+2*n,spacingSeconds=n*30,estimatedSeconds=n*60)
            for n,k in enumerate('ab',1)])

    def test_alternate_turn_estimate_uses_persisted_calls_including_throttles_and_excludes_future_rows(self):
        jobs = [sample(k,k) for k in ('z','a','b')]
        for j in jobs:
            j.update(checkDue=datetime.fromisoformat(DONE).timestamp(),
                     admission=dict(status='pending', coexistenceChecked=True))
        old = sample('old','old')
        def bounds():
            r = check_report(jobs+[old],END)['contention']
            return r['recordedRequests'],[(e['version'],e['alternateTurnEstimate']) for e in r['overdue']]
        # The admission-only fallback supplies evidence but no checkHistory position.
        self.assertEqual(bounds(), (0,[('z',1),('a',3),('b',5)]))
        old['checkHistory'] = [dict(at=DONE,status=429),
                               dict(at='2026-12-18T02:04:01Z',status=200)]
        self.assertEqual(bounds(), (1,[('z',3),('a',5),('b',7)]))
        old['checkHistory'].insert(1,dict(at=END,status=200))
        self.assertEqual(bounds(), (2,[('z',3),('a',5),('b',7)]))

    def test_queue_positions_preserve_due_ties_and_defer_to_cross_version_retry(self):
        jobs = [sample(k,k) for k in ('z','a','b')]
        for row in jobs:
            row['admission'] = dict(status='pending',coexistenceChecked=True)
            row['checkDue'] = datetime.fromisoformat(DONE).timestamp()
        jobs[-1]['checkDue'] -= 1
        jobs[0]['admission']['status'] = 'deferred'
        limited = sample('recent','limited')
        limited['checkHistory'] = [dict(at='2026-12-18T02:03:40Z', status=429, retryAfter='100.0')]
        limited['admission'].pop('fullCheck')
        report = check_report(jobs+[limited],END)['contention']
        self.assertIsNone(report['medianIntervalSeconds'])
        self.assertEqual([(r['version'],r['spacingSeconds'],r['estimatedSeconds']) for r in report['overdue']],
                         [('b',80,None),('z',110,None),('a',140,None)])
        limited['checkHistory'].insert(0,dict(at='2026-12-18T02:03:00Z',status=200))
        report = check_report(jobs+[limited],END)['contention']
        self.assertEqual([r['estimatedSeconds'] for r in report['overdue']], [80,120,160])

    def test_retries_distinguish_errors_lost_evidence_and_changed_verdicts(self):
        first, second, third = [sample(k, k, result='pending') for k in ('a', 'b', 'c')]
        first['checkHistory'] = [
            dict(at=DONE, status=200, verdicts={SC:'PASS',PC:'ERROR'}),
            dict(at=END, status=200, verdicts={SC:'ERROR',PC:'PASS'})]
        second['checkHistory'] = [
            dict(at=DONE, status=200, verdicts={SC:'ERROR'}),
            dict(at=DONE, status=200, verdicts={SC:'PASS'}),
            dict(at=DONE, status=200, verdicts={SC:'FAIL',PC:'PASS'}),
            dict(at=END, status=429, verdicts={})]
        third['checkHistory'] = [
            dict(at=DONE, status=200, verdicts={SC:'PASS'}),
            dict(at=END, status=200, verdicts={})]
        report = check_report([first,second,third], END)
        paths = report['paths']
        self.assertEqual(paths[SC], dict(judged=['a','b','c'], unavailableOnLatest=['a','b','c'],
                                        errorAfterJudgment=['a'], judgedAfterError=['b'],
                                        changedJudgment=['b']))
        self.assertEqual(paths[PC], dict(judged=['a','b'], unavailableOnLatest=['b'],
                                        errorAfterJudgment=[], judgedAfterError=['a'],
                                        changedJudgment=[]))
        self.assertEqual(paths['differentReceiptsOnly'], ['a'])
        self.assertEqual(report['toBothCorrelations']['n'], 1)
        self.assertEqual(report['waiting']['correlations']['versions'], ['a','c'])

    def test_numeric_history_uses_only_observed_values_including_zero(self):
        job = sample(result='pending')
        job['checkHistory'] = [dict(status=200,at=DONE,verdicts={SC:'PASS'},values={SC:0.0}),
                               dict(status=200,at=END,verdicts={SC:'PASS',PC:'ERROR'})]
        job['admission']['fullCheck'] = dict(status=200, at=END, body={'is':{'checks':[
            dict(name=SC,result='PASS',value=0.62),dict(name=PC,result='ERROR',limit=0.7)]}})
        original = deepcopy(job)
        summary = check_report([job], END)
        self.assertEqual(job, original)
        self.assertEqual(summary['versionsWithValue'], {SC:1,PC:0})
        self.assertEqual(summary['rows'][0]['numericHistory'],
                         [dict(at=DONE,attempt=1,values={SC:0.0}),
                          dict(at=END,attempt=2,values={SC:0.62})])
        job['admission']['fullCheck'] = dict(status=200, at=END, body=None)
        self.assertEqual(len(check_report([job], END)['rows'][0]['numericHistory']),1)

    def test_open_evidence_keeps_prior_verdict_distinct_from_latest_body(self):
        def pending(name, attempts, body=None):
            job = sample(name, result='pending')
            job['admission'] = dict(status='pending', coexistenceChecked=True)
            job['checkHistory'] = [dict(status=code, at=DONE, verdicts=verdicts)
                                   for code, verdicts in attempts]
            if attempts:
                job['admission']['fullCheck'] = dict(status=attempts[-1][0], at=DONE, body=body)
            return job
        first = (200, {SC:'PASS', PC:'ERROR'})
        other = (200, {SC:'ERROR', PC:'PASS'})
        jobs = [pending('a', [first, (429, {})]), pending('b', [(429, {})]),
                pending('c', [first, (200, {})], ''), pending('d', [(200, {})], None),
                pending('e', [first, other]), pending('f', [(200, {SC:'ERROR', PC:'PENDING'})]),
                pending('g', []), pending('h', [(200, {SC:'PASS', PC:'PASS'})])]
        local = pending('local', [])
        local['admission'].pop('coexistenceChecked')
        result = check_report(jobs + [local, sample('done')], END)
        self.assertEqual(result['openEvidence'], {
            'http429': {'selfOnly':['a'], 'throttledOnly':['b']},
            'emptyString': {'selfOnly':['c']}, 'noDetails': {'noCorrelation':['d']},
            'checks': {'separateOnly':['e'], 'unresolved':['f'], 'paired':['h']},
            'unrequested': {'unrequested':['g']}})
        self.assertEqual(result['paths']['differentReceiptsOnly'], ['e'])
        self.assertNotIn('toBothCorrelations', result['rows'][4])

    def test_check_throttle_waits_distinguish_200_same_version_and_both_verdicts(self):
        earlier = sample('older', result='deferred')
        later = sample('another', result='pending')
        earlier['admission']['fullCheck'] = dict(status=200,headers={'retry-after':'1'})
        earlier['checkHistory'] = [
            dict(at=DONE,status=429,retryAfter=30),
            dict(at='2026-12-18T02:03:20Z',status=200,verdicts={SC:'ERROR',PC:'PENDING'})]
        later['checkHistory'] = [
            dict(at='2026-12-18T02:02:00Z',status=200,verdicts={}),
            dict(at=END,status=200,verdicts={SC:'PASS',PC:'FAIL'})]
        q=check_report([later,earlier],END)
        self.assertEqual(q['withoutCorrelation200'],1)
        self.assertEqual(q['errorResponses'],1)
        self.assertEqual(q['throttled'],[dict(version='older',attempt=1,at=DONE,retryAfter=30,
            toNextReceipt=40, toNext200=40, toSameVersion=120, toNextBoth=160,
            toSame200=120, toSameBoth=None)])
        last = sample('only',result='pending')
        last['admission']['fullCheck'] = dict(at=DONE,status=429,headers={'retry-after':'90'})
        only = check_report([last],END)['throttled'][0]
        self.assertEqual(only['retryAfter'],'90')
        self.assertIsNone(only['toNext200'])
        self.assertIsNone(only['toNextBoth'])

    def test_due_times_and_first_valid_response_per_correlation(self):
        queued, limited, waiting = [sample(k, result='pending') for k in ('new','limited','checked')]
        now = datetime.fromisoformat(END).timestamp()
        for job, age in ((queued,0), (limited,31), (waiting,-45)):
            job['checkDue'] = now - age
            job['admission'] = dict(status='pending', coexistenceChecked=True)
        limited['checkHistory'] = [dict(at=DONE, status=429)]
        waiting['checkHistory'] = [
            dict(at=DONE,status=429),
            dict(at='2026-12-18T02:02:00Z',status=429),
            dict(at='2026-12-18T02:02:35Z',status=200,verdicts={SC:'PASS',PC:'ERROR'}),
            dict(at='2026-12-18T02:03:20Z',status=200,verdicts={SC:'ERROR',PC:'FAIL'})]
        q = check_report([queued,limited,waiting],END)
        self.assertEqual(q['toFirst200']['n'],1)
        self.assertEqual(q['toFirstSC']['min'],75)
        self.assertEqual(q['toFirstPC']['min'],120)
        self.assertEqual(q['toBothCorrelations']['n'],0)
        self.assertEqual(q['waiting']['first200']['pastDue']['max'],31)
        self.assertEqual(q['waiting']['firstCheck']['pastDue']['min'],0)
        self.assertEqual(q['waiting']['correlations']['untilDue']['max'],45)
        first, = [r for r in q['throttled'] if r['version']=='checked' and r['attempt']==1]
        self.assertEqual(first['toSameVersion'],40)
        self.assertEqual(first['toSame200'],75)
        self.assertIsNone(first['toSameBoth'])
        waiting['checkHistory'].append(dict(at=END,status=200,verdicts={SC:'PASS',PC:'FAIL'}))
        self.assertEqual(check_report([waiting],END)['throttled'][0]['toSameBoth'],160)

    def test_disjoint_rejections_and_overlapping_causes(self):
        soft=sample(result='rejected')
        soft['admission'].pop('fullCheck')
        soft['detail']['is']['checks'].extend([dict(name=k,result='FAIL')
            for k in ['LOW_SHARPE','LOW_FITNESS','REGULAR_SUBMISSION']])
        local=sample(result='rejected')
        local['admission']={'status':'rejected','pairs':[{'allowed':False}]}
        full=sample(result='rejected')
        full['admission']['failedChecks']=[dict(name=PC,result='FAIL')]
        s=stages([soft,local,full])
        self.assertEqual(s['outcomes'],dict(simulationRejected=1,correlationConflict=1,fullRejected=1))
        self.assertEqual(s['failures'],{PC:1,'LOW_SHARPE':1,'LOW_FITNESS':1})

    def test_empty_exposures_are_kept_in_the_simulation_denominator(self):
        absent, empty, held = [sample(k, result='rejected') for k in ('absent','empty','held')]
        for row in (absent,empty,held):
            row['admission'].pop('fullCheck')
            row['detail']['is']['checks'].append(dict(name='LOW_TURNOVER',result='FAIL'))
        empty['detail']['is'].update(longCount=0,shortCount=0,turnover=0)
        held['detail']['is'].update(longCount=1,shortCount=0,turnover=0)
        metrics = stages([absent,empty,held])
        self.assertEqual(metrics['noPositions'],['empty'])
        self.assertEqual(metrics['outcomes'],dict(simulationRejected=3))

    def test_fixed_windows_count_open_versions_and_exclude_early_successes_without_followup(self):
        pending, blocked, done, recent, local = [sample(k) for k in ('pending','blocked','done','recent','local')]
        for row in (pending, blocked, local):
            row['admission'] = dict(status='pending', coexistenceChecked=row is not local)
        recent['completedAt'] = '2026-12-18T02:14:00Z'
        recent['admission']['fullCheck']['at'] = '2026-12-18T02:14:30Z'
        pending['checkHistory'] = [
            dict(at='2026-12-18T02:02:30Z', status=429),
            dict(at='2026-12-18T02:03:30Z', status=429),
            dict(at='2026-12-18T02:06:20Z', status=200, verdicts={SC:'PASS',PC:'ERROR'}),
            dict(at='2026-12-18T02:07:00Z', status=200, verdicts={PC:'PASS',SC:'ERROR'})]
        done['checkHistory'] = [dict(at=END,status=200,verdicts={SC:'PASS',PC:'PASS'})]
        rows = check_report([pending,blocked,done,recent,local],'2026-12-18T02:16:20Z')['windows']
        self.assertEqual(rows[0], dict(minutes=5, versions=3, attempted=2, http200=2, sc=2, pc=1,
                                       both=1, errors=1, throttled=1))
        self.assertEqual(rows[1], dict(rows[0],minutes=15,pc=2))
        self.assertEqual([r['versions'] for r in rows[2:]],[0,0])

    def test_check_flow_counts_demand_and_first_judgments_once_at_window_edges(self):
        old, new, late, closed, local = [sample(k) for k in ('old','new','late','done','local')]
        for row in (old, new, late, local):
            row['admission'] = dict(status='pending', coexistenceChecked=row is not local)
        old['checkHistory'] = [
            dict(at='2026-12-18T02:03:00Z', status=429),
            dict(at='2026-12-18T02:05:00Z', status=200, verdicts={SC:'PASS', PC:'ERROR'}),
            dict(at='2026-12-18T02:06:00Z', status=200, verdicts={SC:'PASS', PC:'ERROR'}),
            dict(at='2026-12-18T02:07:00Z', status=429),
            dict(at='2026-12-18T02:20:00Z', status=200, verdicts={SC:'PASS', PC:'PASS'})]
        new['completedAt'] = '2026-12-18T02:18:00Z'
        late['completedAt'] = '2026-12-18T02:20:00Z'
        late['checkHistory'] = [dict(at='2026-12-18T02:21:00Z', status=200)]
        closed['checkHistory'] = [dict(at='2026-12-18T02:15:00Z', status=200, verdicts={PC:'FAIL'})]
        result = check_flow([old,new,late,closed,local], '2026-12-18T02:20:00Z', 15)
        self.assertEqual(result['before'], dict(open=2,noAttempt=1,no200=1,noSC=1,noPC=2))
        self.assertEqual(result['after'], dict(open=3,noAttempt=2,no200=2,noSC=2,noPC=2))
        self.assertEqual((result['entered'],result['closed']), (2,1))
        self.assertEqual((result['first'],result['secondToFourth'],result['fifthOrLater']), (1,2,1))
        self.assertEqual((result['first200'],result['firstSC'],result['firstPC']), (1,0,2))
        self.assertEqual((result['attempts'],result['throttled'],result['errors'],result['http200']), (4,1,1,3))
        self.assertFalse(result['excluded'])

    def test_check_flow_keeps_undated_reuse_outside_the_queue(self):
        reuse, missing, earlier = sample('reuse',state='duplicate'), sample('missing'), sample('earlier')
        missing['checkHistory'] = [dict(status=429)]
        earlier['completedAt'] = END
        result = check_flow([reuse,missing,earlier], END, 15)
        self.assertEqual(result['excluded'], ['reuse','missing','earlier'])
        self.assertEqual(result['after']['open'], 0)
        self.assertEqual(result['attempts'], 0)

    def test_unclassified_warnings_preserve_pending_and_any_failure(self):
        job=sample(result='pending')
        rows=job['detail']['is']['checks']
        rows.extend([dict(name='HT_AFTER_COST_SHARPE',result='WARNING'),
                     dict(name='POOL_ORTHOGONAL',result='WARNING')])
        r=report([job])
        self.assertEqual(r['accepted']['regular'],{'pending':1})
        self.assertEqual(r['accepted']['requiredSimulation'],{'passed':1})
        self.assertEqual(r['accepted']['unclassifiedWarnings'],{'HT_AFTER_COST_SHARPE':1})
        self.assertEqual(r['accepted']['pendingOnlyWarnings'],['v1'])
        self.assertEqual(r['checks']['pendingOnlyWarnings'],{'v1':['HT_AFTER_COST_SHARPE']})
        self.assertEqual(r['admitted'],0)
        next(c for c in rows if c['name']==SC)['result']='ERROR'
        self.assertFalse(report([job])['checks']['pendingOnlyWarnings'])
        basic=next(c for c in rows if c['name']=='LOW_FITNESS')
        basic['result']='WARNING'
        self.assertFalse(stages([job])['pendingOnlyWarnings'])
        self.assertEqual(stages([job])['requiredSimulation'],{'pending':1})
        basic['result']='FAIL'
        self.assertEqual(stages([job])['regular'],{'rejected':1})
        self.assertEqual(stages([job])['requiredSimulation'],{'rejected':1})
        self.assertFalse(stages([job])['pendingOnlyWarnings'])

    def test_unknown_warnings_in_last_detailed_response_still_visible_after_throttle(self):
        job = sample('waiting', result='deferred')
        detail = job['admission']['fullCheck']
        rows = detail['body']['is']['checks']
        status = {SC:'PASS', PC:'ERROR'}
        for item in rows:
            if item['name'] in status:
                item['result'] = status[item['name']]
        rows += [dict(name=name, result='WARNING') for name in ('HT_TURNOVER','HT_AFTER_COST_SHARPE','UNITS')]
        job['admission']['fullCheck'] = dict(at=END, status=429, body={'detail':'THROTTLED'})
        job['checkHistory'] = [dict(at=DONE, status=200, verdicts=status, response=detail),
                               dict(at=END, status=429, verdicts={})]
        original = deepcopy(job)
        result = check_report([job], END)
        self.assertEqual(result['warningsIfCorrelationsPass'], {'waiting': dict(
            at=DONE, attempt=1, correlations=status, warnings=['HT_AFTER_COST_SHARPE','UNITS'])})
        self.assertEqual(result['pendingOnlyWarnings'], {})
        self.assertEqual(result['openEvidence'], {'http429': {'selfOnly':['waiting']}})
        self.assertEqual(job, original)
        # A more recent verdict with no archived detail cannot inherit earlier warnings.
        job['checkHistory'].insert(1, dict(at=DONE, status=200, verdicts=status))
        self.assertEqual(check_report([job], END)['warningsIfCorrelationsPass'], {})
        job['checkHistory'].pop(1)
        next(r for r in rows if r['name']=='DATA_DIVERSITY')['result'] = 'PENDING'
        self.assertEqual(check_report([job], END)['warningsIfCorrelationsPass'], {})

    def test_known_labels_leave_only_correlations_unresolved_without_clearing_admission(self):
        job = sample('waiting', result='pending')
        detail = job['admission']['fullCheck']
        rows = detail['body']['is']['checks']
        states = {SC:'ERROR', PC:'PENDING'}
        for row in rows:
            if row['name'] in states:
                row['result'] = states[row['name']]
        rows += [dict(name=k, result='WARNING') for k in
                 ('CLUSTER_TEST','HT_TURNOVER','MATCHES_THEMES','OSMOSIS_ALLOCATION','POOL_ORTHOGONAL')]
        job['checkHistory'] = [dict(at=DONE, status=200, verdicts=states, response=detail),
                               dict(at=END, status=200, verdicts={}, response=dict(status=200, body=''))]
        job['admission']['fullCheck'] = job['checkHistory'][-1]['response']
        saved = deepcopy(job)
        result = report([job])
        checks = result['checks']
        self.assertEqual(checks['pendingOnlyCorrelations'], {'waiting': dict(
            at=DONE, attempt=1, correlations=states)})
        self.assertFalse(checks['warningsIfCorrelationsPass'])
        self.assertFalse(checks['pendingOnlyWarnings'])
        self.assertEqual(checks['openEvidence'], {'emptyString': {'unresolved':['waiting']}})
        self.assertEqual(result['admitted'], 0)
        self.assertEqual(job, saved)
        # Neither an explicit failure nor an absent field can be treated as an unresolved result.
        next(r for r in rows if r['name']==PC)['result'] = 'FAIL'
        self.assertFalse(check_report([job], END)['pendingOnlyCorrelations'])
        rows.remove(next(r for r in rows if r['name']==PC))
        self.assertFalse(check_report([job], END)['pendingOnlyCorrelations'])

    def test_only_warnings_survive_throttle_but_do_not_cross_a_new_detailed_response(self):
        job = sample('waiting', result='deferred')
        detail = job['admission']['fullCheck']
        detail['body']['is']['checks'].append(dict(name='UNITS', result='WARNING'))
        latest = dict(status=429, body={'detail':'THROTTLED'})
        job['admission']['fullCheck'] = latest
        job['checkHistory'] = [dict(at=DONE, status=200, response=detail, verdicts={SC:'PASS',PC:'PASS'}),
                               dict(at=END, status=429, response=latest, verdicts={})]
        checks = check_report([job], END)
        self.assertEqual(checks['pendingOnlyWarnings'], {'waiting':['UNITS']})
        self.assertFalse(checks['pendingOnlyCorrelations'])
        self.assertFalse(checks['warningsIfCorrelationsPass'])
        job['checkHistory'].insert(1, dict(at=DONE, status=200, verdicts={SC:'ERROR',PC:'PENDING'}))
        self.assertFalse(check_report([job], END)['pendingOnlyWarnings'])

    def test_never_infer_http_from_local_wait(self):
        job=sample(result='pending')
        job['admission'].pop('fullCheck')
        checks=check_report([job],END)
        self.assertEqual(checks['requests'],0)
        self.assertEqual(checks['openSeconds']['min'],160)
        self.assertNotIn('toFirstReceipt',checks['rows'][0])

    def test_timeout_is_neither_a_response_nor_a_correlation_error(self):
        job=sample(result='pending')
        job['checkHistory']=[dict(at='2026-12-18T02:01:45Z',status=None,
                                  transportError='fetchFailed',elapsedSeconds=21)]
        checks=check_report([job],END)
        self.assertEqual(checks['requests'],1)
        self.assertEqual(checks['received'],0)
        self.assertEqual(checks['transportErrors'],{'fetchFailed':1})
        self.assertEqual(checks['unavailableSeconds']['total'],21)
        self.assertEqual(checks['errorResponses'],0)
        self.assertEqual(checks['responses'][SC],{})
        self.assertEqual(checks['toFirstReceipt']['n'],0)
        job['checkHistory'].append(dict(at='2026-12-18T02:02:11Z',status=200,
                                       verdicts={SC:'PASS',PC:'PENDING'},elapsedSeconds=2))
        checks=check_report([job],END)
        self.assertEqual(checks['requests'],2)
        self.assertEqual(checks['received'],1)
        self.assertEqual(checks['toFirstReceipt']['median'],51)
        self.assertEqual(checks['elapsedSeconds']['total'],2)

    def test_capacity_split_mid_flight_with_open_right_tail(self):
        a,b,c=sample(),sample('b'),sample('c')
        a['registeredAt']=START
        change='2026-12-18T02:01:00Z'
        b['dispatch']['at']=change
        b['registeredAt']='2026-12-18T02:00:58Z'
        c['dispatch']['at']='2026-12-18T02:01:10Z'
        c['state']='running'
        for k in ('admission','progress','detail','completedAt'):
            c.pop(k)
        slots=[dict(asOf=START,slots=1),dict(asOf=change,slots=3)]
        t=report([c,b,a,a],slots=slots)['timing']
        old,new=t['segments']
        self.assertEqual(old['occupiedSeconds'],60)
        self.assertEqual(old['acceptedToProgress']['total'],80)
        self.assertEqual(new['byConcurrencySeconds'],{1:160,2:10,3:10})
        self.assertEqual(new['waitForAcceptance']['total'],2)
        self.assertEqual(new['accepted'],2)
        self.assertEqual(new['unfinished'],1)
        self.assertEqual(t['capacitySeconds'],600)
        self.assertEqual(t['occupiedSeconds'],270)
        self.assertAlmostEqual(t['utilization'],.45)
        self.assertIsNone(new['firstFillSeconds'])

    def test_paused_interval_is_not_idle_allocated_time(self):
        a,b = sample('a'),sample('b')
        b['dispatch']['at'] = '2026-12-18T02:03:15Z'
        b['progress']['at'] = END
        plan = [dict(asOf=START,slots=3),dict(asOf='2026-12-18T02:01:30Z',slots=0),
                dict(asOf='2026-12-18T02:03:00Z',slots=8)]
        timing = report([a,b],slots=plan)['timing']
        self.assertEqual(timing['seconds'],240)
        self.assertEqual(timing['unallocatedSeconds'],90)
        self.assertEqual(timing['allocatedSeconds'],150)
        self.assertEqual(timing['allocatedEmptySeconds'],25)
        self.assertEqual(timing['gapSeconds'],{'sameFamily':115})
        self.assertEqual(timing['allocatedGapSeconds'],{'sameFamily':25})
        self.assertEqual(timing['capacitySeconds'],750)
        self.assertIsNone(timing['segments'][1]['utilization'])
        self.assertAlmostEqual(timing['utilization'],125/750)

    def test_empty_time_and_distinct_cohorts(self):
        a,b,c=sample(),sample('b'),sample('c')
        b['family']=c['family']='other'
        b['dispatch']['at']='2026-12-18T02:02:00Z'
        c['dispatch']['at']='2026-12-18T02:02:02Z'
        b['progress']['at']=c['progress']['at']=END
        slots=[dict(asOf=START,slots=1),dict(asOf='2026-12-18T02:01:50Z',slots=2)]
        old,new=report([a,c,b],slots=slots)['timing']['segments']
        self.assertEqual(old['gapSeconds'],{'changeFamily':30})
        self.assertEqual(new['gapSeconds'],{'changeFamily':10})
        self.assertEqual(new['firstFillSeconds'],2)
        self.assertEqual(new['byConcurrencySeconds'],{0:10,1:2,2:118})
        self.assertIn('timingUnavailable',report([a,c,b],slots=slots[1:]))

    def test_overwritten_429_is_visible_only_in_post_receipts(self):
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            records=[dict(status=429,at=START,headers={'retry-after':'60'}),
                     dict(status=201,at=DONE),dict(status=429,at=DONE,localPreflight=True),
                     dict(status=429,at=DONE,path='/alphas/check'),
                     dict(status=429,at=END)]
            for i,r in enumerate(records):
                (folder/f'dispatch-{i}.json').write_text(json.dumps({'path':'/simulations',**r}),encoding='utf-8')
            parts=[dict(start=START),dict(start=DONE)]
            post=dispatch_report(folder,DONE,parts)
            self.assertEqual(post['httpStatuses'],{'429':1,'201':1})
            self.assertEqual(post['throttled'],[dict(at=START,retryAfter='60',toNextReceipt=80)])
            self.assertEqual([s['postStatus'] for s in parts],[{'429':1},{'201':1}])

    def test_poll_throttle_is_counted_in_the_period_received(self):
        job=sample()
        job['pollReceipts']=[
            dict(at='2026-12-18T02:00:40Z',status=429,headers={'retry-after':'30'}),
            {**job['progress'],'status':200}]
        job['progress']=job['pollReceipts'][-1]
        slots=[dict(asOf=START,slots=1),dict(asOf='2026-12-18T02:01:00Z',slots=8)]
        stats=report([job],slots=slots)
        self.assertEqual(stats['polls']['httpStatuses'],{'429':1,'200':1})
        self.assertEqual(stats['polls']['throttled'][0]['retryAfter'],'30')
        self.assertEqual(stats['polls']['toFirstPoll']['total'],40)
        self.assertEqual([s['pollStatus'] for s in stats['timing']['segments']],[{'429':1},{'200':1}])
        self.assertEqual(stats['accepted']['count'],1)
        self.assertEqual(stats['checks']['status'],{'200':1})

    def test_paused_snapshot_matches_current_files_without_creating_locks(self):
        with TemporaryDirectory() as tmp:
            directory=Path(tmp)
            bank=directory/'bank'
            (bank/'分类').mkdir(parents=True)
            data={directory/'results-state.json':[sample()],
                  directory/'baseline.json':dict(reserve=[],submitted=[]),
                  directory/'checkpoint.json':dict(admitted={},phase='paused',at=END),
                  bank/'分类'/CURRENT_IDEA_FILE:[dict(alpha='A')],
                  bank/'submitted-current.json':dict(body=dict(results=[]))}
            for file, body in data.items():
                file.write_text(json.dumps(body), encoding='utf-8')
            summary=observe(directory,bank,3)
            self.assertEqual(summary['asOf'],END)
            self.assertEqual(summary['retainedPer100'],100)
            self.assertEqual(summary['receiptsOnly'],['A'])
            self.assertEqual(summary['timing']['seconds'],240)
            self.assertEqual(set(data),{p for p in directory.rglob('*') if p.is_file()})
            for file,body in data.items():
                self.assertEqual(json.loads(file.read_text(encoding='utf-8')),body)


if __name__=='__main__':
    main()
