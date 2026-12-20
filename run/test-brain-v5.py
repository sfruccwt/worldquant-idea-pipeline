"""Offline cases for admission-preserving, cross-family proposal selection."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import brain_v5_research as research


def parent(name, *, r=.82, family=None):
    return dict(id=name, family=family or name, source='study', title='spread',
                prediction='Higher demand predicts a premium', test='contrast',
                designReview='review', formulaReview='review',
                formula='x=rank(close);x', state='complete',
                settings={'decay': 4, 'neutralization': 'INDUSTRY', 'truncation': .02},
                detail={'is': {'sharpe': 2.1, 'fitness': 1.5}},
                admission={'status': 'rejected', 'issues': ['conflict'], 'pairs': [{'r': r}]})


CONTEXT = dict(name='participation', formula='rank(volume)', prediction='Higher in active names',
               review='compare both groups', formulaReview='same cutoff')


class Research(unittest.TestCase):
    def test_ten_percent_uses_decimal_sharpes_in_the_reserve_and_selection(self):
        from brain_correlation import correlation_allowed
        from brain_parallel_reserve import policy
        import math
        self.assertTrue(correlation_allowed(.7,1.76,1.6,True))
        self.assertFalse(correlation_allowed(.7,math.nextafter(1.76,0),1.6,True))
        self.assertFalse(correlation_allowed(.7,1.76,1.6,False))
        self.assertFalse(correlation_allowed(.7,1.76,0,True))
        self.assertFalse(correlation_allowed(.7,1.76,float('nan'),True))
        self.assertFalse(correlation_allowed(.7,float('inf'),1.6,True))
        self.assertTrue(correlation_allowed(.699999))
        a,b=[{'detail':{'is':{'sharpe':n}}} for n in (1.76,1.60)]
        rules=policy()
        with patch.object(rules.brain,'comparable_sharpe',return_value=True):
            ab=rules.exception(a,b,dict(r=.7404))
            self.assertTrue(ab['allowed'])
            self.assertEqual(ab['requiredSharpe'],1.76)
            self.assertFalse(rules.exception(b,a,dict(r=.7404))['allowed'])

    def test_ten_percent_order_is_reversible_only_for_reserves(self):
        from brain_v5_panel import compare
        import pandas as pd
        x=pd.Series(range(900),dtype=float,index=pd.date_range('2021-01-01',periods=900))
        pair=dict(candidateSharpe=1.60,counterpartSharpe=1.76,days=900,
                  r=1.,group='reserve',comparable=True)
        self.assertAlmostEqual(compare(x,x,pair),1.)
        with self.assertRaisesRegex(ValueError,'No comparable Sharpe exception'):
            compare(x,x,dict(pair,group='submitted'))
        with self.assertRaisesRegex(ValueError,'No comparable Sharpe exception'):
            compare(x,x,dict(pair,comparable=False))

    def test_daily_handoff_keeps_the_latest_account_deadline(self):
        import json
        from brain_v5_checks import daily_resume_after
        from brain_check_queue import seconds
        from brain_v5_session import worker
        with TemporaryDirectory() as directory:
            root = Path(directory)
            retry = worker(root).dispatch.retry
            self.assertEqual(daily_resume_after(root,retry),0)
            day = root/'brain-daily-submission'/'2026-03-01'
            day.mkdir(parents=True)
            def write(folder, at, status=200, delay=None):
                r = dict(at=at,status=status,headers={'retry-after':delay})
                (folder/'results-state.json').write_text(json.dumps([{},dict(fullCheck=r)]),encoding='utf8')
            at = '2026-03-01T23:59:50Z'
            write(day,at)
            self.assertEqual(daily_resume_after(root,retry),seconds(at)+30)
            write(day,at,429)
            self.assertEqual(daily_resume_after(root,retry),seconds(at)+60)
            tomorrow = day.parent/'2026-03-02'
            tomorrow.mkdir()
            write(tomorrow,'2026-03-02T00:00:05Z')
            self.assertEqual(daily_resume_after(root,retry),seconds(at)+60)
            write(day,at,429,'125.5')
            self.assertEqual(daily_resume_after(root,retry),seconds(at)+125.5)

    def test_independent_check_handoff(self):
        from brain_v5_checks import daily_resume_after, theme_resume_after
        from brain_check_queue import seconds
        import json
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertEqual(theme_resume_after(root), 0)
            theme = root/'theme-improvement-runtime'
            theme.mkdir()
            note = theme/'pc-next.json'
            note.write_text(json.dumps({'after':131.5}),encoding='utf8')
            self.assertEqual(theme_resume_after(root),131.5)
            note.write_text(json.dumps({'after':272}),encoding='utf8')
            self.assertEqual(theme_resume_after(root),272)
            day = root/'brain-daily-submission'/'2026-03-01'
            day.mkdir(parents=True)
            when = '2026-03-01T11:02:20Z'
            job = dict(fullCheck=dict(at='2026-03-01T11:01:00Z',status=200),
                       lastCheckResponse=dict(at=when,status=429))
            (day/'results-state.json').write_text(json.dumps([job]),encoding='utf8')
            self.assertEqual(daily_resume_after(root,lambda r:1),seconds(when)+60)
            self.assertEqual(daily_resume_after(root,lambda r:145),seconds(when)+145)

    def test_controls(self):
        p = parent('P')
        a, b = [research.condition(p, CONTEXT, version=k, mode=k) for k in ('event', 'complement')]
        self.assertEqual(a['settings'], p['settings'])
        self.assertEqual(a['family'], b['family'])
        self.assertEqual(a['parent'], 'P')
        self.assertIn('cx>0.65', a['formula'])
        self.assertEqual(a['formula'].replace('cx>', 'cx<='), b['formula'])
        self.assertEqual(b['role'], 'control')
        self.assertNotIn('cx', p['formula'])

    def test_outcomes(self):
        a = parent('A')
        self.assertEqual(research.outcome(a), 'conflict')
        a['admission'] = {'status': 'pending', 'coexistenceChecked': True}
        self.assertEqual(research.outcome(a), 'waiting_prod')
        a['admission'] = {}
        self.assertEqual(research.outcome(a), 'waiting_local')

    def test_new_arrival_reopens_only_conflicts(self):
        rows = [dict(parent(k), alpha=k, checkDue=20,
                     admission=dict(status='pending', coexistenceChecked=True)) for k in 'abcde']
        rows[3]['prodStarted'] = 1
        rows[4]['checkHistory'] = [{'status':429}]
        cases = [({'allowed': False, 'r': .72}, False), ({'allowed': False, 'r': .86}, True),
                 ({'allowed': True, 'r': .52}, False)]
        with patch('brain_parallel_reserve.coexistence_pair', side_effect=cases):
            self.assertEqual(research.revisit_waiting(rows, {'alpha': 'X'}), ['a'])
        self.assertEqual([research.outcome(r) for r in rows], ['waiting_local'] + ['waiting_prod']*4)
        self.assertEqual([r['checkDue'] for r in rows], [0, 20, 20, 20, 20])

    def test_next(self):
        a, b, c = parent('A'), parent('B', r=.72), parent('C', r=.73, family='B')
        d = dict(parent('D'), admission=dict(status='prod_review', prodMax=.74))
        chosen = research.choose_parents([a, b, c, d], limit=2)
        self.assertEqual([r['id'] for r in chosen], ['B', 'D'])
        self.assertFalse(research.choose_parents([dict(a, context='x')], limit=1))
        self.assertFalse(research.choose_parents([dict(a, admission={'status': 'research_review'})], limit=1))

    def test_pending_or_admitted_family_waits(self):
        a, b = parent('A'), parent('B', family='A')
        for state in ('admitted', 'pending'):
            b['admission'] = dict(status=state)
            self.assertFalse(research.choose_parents([a, b], limit=3))
        b['state'] = 'running'
        self.assertFalse(research.choose_parents([a, b], limit=3))

    def test_duplicate_and_budget(self):
        a, b = parent('A'), parent('B')
        with patch.object(research, 'inspect_request', return_value={'errors': []}):
            with self.assertRaisesRegex(ValueError, 'Repeated'):
                research.precheck([a, b], [], {})
            with self.assertRaisesRegex(ValueError, 'Repeated'):
                research.precheck([a], [dict(b, state='queued')], {})
            research.precheck([a], [dict(b, settings={'decay': 7})], {})
            with self.assertRaisesRegex(ValueError, 'Existing'):
                research.precheck([a], [a], {})
            with self.assertRaisesRegex(ValueError, 'Review'):
                research.precheck([a], [dict(b, family='A', id=str(i)) for i in range(30)], {})

    def test_guardrails(self):
        a = parent('A')
        with self.assertRaisesRegex(ValueError, 'controls'):
            research.precheck([dict(a, settings={'delay': 0})], [], {})
        with self.assertRaisesRegex(ValueError, 'Missing measured'):
            research.precheck([dict(a, parent='X')], [parent('X')], {})
        with self.assertRaisesRegex(ValueError, 'missing prediction'):
            research.precheck([dict(a, prediction=' ')], [], {})

    def test_exclusive_directory(self):
        with TemporaryDirectory() as temp:
            from brain_v5_session import run
            with self.assertRaisesRegex(ValueError, 'dedicated V5'):
                run(Path(temp), None)



class Reconnect(unittest.TestCase):
    def test_reconnect_uses_saved_state(self):
        from unittest.mock import Mock
        from brain_v5_session import supervise
        with TemporaryDirectory() as folder:
            mod = Mock()
            mod.load.side_effect = [{}, dict(closed=True, remaining=0)]
            path = Path(folder)
            with patch('brain_v5_session.connected', side_effect=[RuntimeError('MCP request timeout'), None]) as start, \
                    patch('brain_v5_session.worker') as new, patch('builtins.print'):
                supervise(path, mod)
                self.assertEqual(start.call_count, 2)
                start.assert_called_with(path, new.return_value)
                new.assert_called_once_with(path)

    def test_lost_transport_before_first_account_check(self):
        from unittest.mock import Mock
        from brain_v5_session import supervise
        failure=RuntimeError('SHARED_TOOL_FAILED: inspect this task page before retrying; no command was replayed.')
        for exists in ('','baseline.json','results-state.json','STOP'):
            with TemporaryDirectory() as tmp, patch('brain_v5_session.worker') as fresh, \
                    patch('brain_v5_session.connected',side_effect=[failure,None]) as connect, patch('builtins.print'):
                root=Path(tmp)
                if exists:
                    (root/exists).touch()
                mod=Mock()
                mod.load.side_effect=[{},dict(closed=True,remaining=0)]
                if exists:
                    with self.assertRaises(RuntimeError):
                        supervise(root,mod)
                    fresh.assert_not_called()
                else:
                    supervise(root,mod)
                    fresh.assert_called_once_with(root)
                    self.assertEqual(connect.call_count,2)

    def test_lost_transport_must_release_the_old_page_before_reconnecting(self):
        from unittest.mock import Mock
        from brain_v5_session import supervise
        failure=RuntimeError('SHARED_TOOL_FAILED: no command was replayed.')
        with TemporaryDirectory() as tmp, patch('brain_v5_session.connected',side_effect=failure) as start, \
                patch('brain_v5_session.released',return_value=False) as released:
            with self.assertRaises(RuntimeError):
                supervise(Path(tmp),Mock())
            released.assert_called_once()
            start.assert_called_once()

    def test_no_reconnect_with_live_pages(self):
        from unittest.mock import Mock
        from brain_v5_session import supervise
        with TemporaryDirectory() as folder, patch('brain_v5_session.released', return_value=False), \
                patch('brain_v5_session.connected', side_effect=RuntimeError('MCP request timeout')) as start:
            with self.assertRaises(RuntimeError):
                supervise(Path(folder), Mock())
            start.assert_called_once()

    def test_no_retry_of_account_error(self):
        from unittest.mock import Mock
        from brain_v5_session import supervise
        with TemporaryDirectory() as folder, \
                patch('brain_v5_session.connected', side_effect=RuntimeError('account differs')) as start:
            with self.assertRaises(RuntimeError):
                supervise(Path(folder), Mock())
            start.assert_called_once()


class ProductionCadence(unittest.TestCase):
    @staticmethod
    def row(start, end=None, status=200):
        from datetime import datetime, timezone
        at = datetime.fromtimestamp(end or start, timezone.utc).isoformat()
        val = {'PROD_CORRELATION': .5} if end else {}
        return dict(prodStarted=start, prodEnded=end, checkHistory=[
            dict(at=at, status=status, response={'body': ''}, values=val, kind='prod')])

    def test_first_empty_learns_from_recent_responses(self):
        from brain_v5_checks import followup
        item = self.row(4000)
        earlier = [self.row(1600,2100), self.row(2700,2900), self.row(3200,3500)]
        self.assertEqual(followup([], item), 72)
        self.assertEqual(followup(earlier, item), 200)
        self.assertEqual(followup([self.row(2500,3900), self.row(2600,3800)], item), 420)
        self.assertEqual(followup(earlier, self.row(4000, status=429)), 0)
        item.update(prodStarted=3800)
        self.assertEqual(followup(earlier, item), 120)

    def test_three_rolling_starts_even_with_spare_lanes(self):
        from brain_check_queue import choose, health
        jobs = []
        for i in (0, 33, 66):
            a = self.row(1000+i)
            a.update(alpha=str(i), id=str(i), checkDue=2000,
                     admission=dict(status='pending', coexistenceChecked=True))
            jobs.append(a)
        jobs.append(dict(alpha='x', id='x', admission=dict(status='pending', coexistenceChecked=True)))
        self.assertEqual(health(jobs, 1100)['recentStarts'], 3)
        self.assertIsNone(choose(jobs, 1100, 6))
        with patch('brain_check_queue.similarity', return_value=.1):
            self.assertEqual(choose(jobs, 1300, 6)['id'], 'x')

    def test_expanded_tracking_is_v5_only(self):
        import json
        from brain_v5_session import worker
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            path = folder/'slot-allocation.json'
            path.write_text(json.dumps(dict(pipeline='V4', prodLanes=6)), encoding='utf8')
            with self.assertRaises(ValueError):
                worker(folder)
            path.write_text(json.dumps(dict(pipeline='V5', prodLanes=6)), encoding='utf8')
            self.assertEqual(worker(folder).PROD_LANES, 6)


class RecoveryPass(unittest.TestCase):
    def observations(self):
        import brain_prod_check as prod
        empty = {'status':200, 'body':'', 'path':prod.endpoint('A')}
        number = {'status':200, 'body':{'max':.75,'schema':{'name':'prodCorrelation'}},
                  'path':prod.endpoint('B')}
        a = dict(id='sample', alpha='A', state='complete', prodStarted=1, prodEnded=1502, checkDue=1610,
                 admission=dict(status='prod_timeout'), checkHistory=[dict(response=empty)])
        b = dict(id='another', alpha='B', state='complete', prodStarted=1506, prodEnded=1572,
                 admission=dict(status='prod_review'), checkHistory=[dict(response=number)])
        return a,b

    def test_evidence_and_delay_survive_recovery(self):
        from brain_v5_session import recovered_queue
        a,b = self.observations()
        self.assertEqual(recovered_queue([a,b]), ['sample'])
        self.assertEqual((a['checkDue'], len(a['checkHistory'])), (1610, 1))
        self.assertEqual(a['expiredProduction']['admission']['status'], 'prod_timeout')
        self.assertEqual(research.outcome(a), 'waiting_local')
        self.assertNotIn('prodStarted', a)
        self.assertEqual(research.outcome(b), 'prod_review')
        a.update(prodEnded=1850, admission=dict(status='prod_timeout'))
        b.update(prodEnded=1920)
        self.assertEqual(recovered_queue([a,b]), [])

    def test_no_polling_until_recovered_and_settled(self):
        from brain_v5_session import recovered_queue
        a,b = self.observations()
        self.assertEqual(recovered_queue([a]), [])
        with self.assertRaises(ValueError):
            recovered_queue([a,b,dict(state='running')])
        b.update(prodEnded=1490)
        self.assertEqual(recovered_queue([a,b]), [])


class Pairs(unittest.TestCase):
    def test_matched(self):
        from brain_v5_pairs import matched
        spec = dict(parent('A'), variant='A1', legs=['x','y'], weight=.5, context='g', mode='concentrate')
        data = dict(signals={'x': {'formula':'rank(close)'}, 'y': {'formula':'q=rank(open);q'}},
                    contexts={'g': CONTEXT})
        a, b, d, c = matched([spec, dict(spec, id='C', family='C', variant='C1')], data)
        self.assertEqual([a['id'], b['id'], d['id'], c['id']], ['A','A1','C1','C'])
        self.assertEqual(b['pairedWith'], a['id'])
        self.assertNotIn('parent', b)
        self.assertEqual(b['settings'], a['settings'])
        self.assertEqual(b['formula'].split('cx=')[0], a['formula'].rsplit(';', 1)[0]+';')
        self.assertTrue(b['formula'].endswith('outv*(0.12+cx*cx*cx)'))
        self.assertEqual(b['formula'].split('outv=')[1].split(';')[0], a['formula'].rsplit(';',1)[1])

    def test_third_leg(self):
        from brain_v5_pairs import matched
        spec = dict(parent('A'), variant='A1', legs=['x','y'], weight=.5,
                    confirm=dict(CONTEXT, key='z', weight=.4))
        data = dict(signals={'x': {'formula':'rank(close)'}, 'y': {'formula':'q=rank(open);q'},
                             'z': {'title':'test', 'formula':'vol=rank(volume);vol'}})
        a, b = matched([spec], data)
        self.assertEqual(b['arm'], 'confirmation')
        self.assertEqual(a['legs'], ['x','y'])
        self.assertEqual(b['legs'], ['x','y','z'])
        self.assertEqual(b['settings'], a['settings'])
        self.assertIn('outv=' + a['formula'].rsplit(';',1)[1] + ';', b['formula'])
        self.assertIn('0.4*zscore(legz)', b['formula'])
        with self.assertRaisesRegex(ValueError, 'collision'):
            data['signals']['z']['formula'] = 'q=rank(volume);q'
            matched([spec], data)

    def test_names(self):
        from brain_v5_pairs import build
        with self.assertRaisesRegex(ValueError, 'collision'):
            build({'legs': ['x','y'], 'id': 'T'}, {'x': {'formula':'d=close;d'},'y':{'formula':'d=open;d'}})


class PairedResults(unittest.TestCase):
    def measured(self):
        import brain_consultant as rules
        m = dict(sharpe=2., fitness=1.2, checks=[dict(name=k, result='PASS')
                                                for k in rules.BASIC | {'LOW_2Y_SHARPE'}])
        a = dict(id='a', alpha='X', state='complete', family='idea', arm='base', pairedWith='b',
                 detail={'is': m}, request={'settings': {'decay': 8}},
                 admission=dict(status='rejected', pairs=[dict(against='Y', allowed=False)]))
        b = dict(a, id='b', alpha='Y', pairedWith='a', arm='conditional',
                 admission=dict(status='pending', coexistenceChecked=True))
        return a, b

    def test_pending_local(self):
        from brain_v5_pairs import evaluate
        a, b = self.measured()
        b['admission']['coexistenceChecked'] = False
        self.assertEqual(evaluate([a, b])['waiting'], ['a'])

    def test_pending_production(self):
        from brain_v5_pairs import evaluate
        s = evaluate(self.measured())['summary']
        self.assertEqual(s['localTransitions'], {'conditionalOnly': 1})
        self.assertEqual(s['base']['blockedByPartner'], 1)
        self.assertEqual(s['conditional']['simulation'], 1)
        self.assertEqual(s['conditional']['admitted'], 0)

    def test_confirmation_counts(self):
        from brain_v5_pairs import evaluate
        a, b = self.measured()
        b.update(arm='confirmation', admission=dict(status='admitted'))
        s = evaluate([b, a], 'confirmation')['summary']
        self.assertEqual(s['localTransitions'], {'confirmationOnly': 1})
        self.assertEqual(s['confirmation']['admitted'], 1)

    def test_settings_must_match(self):
        from brain_v5_pairs import evaluate
        a, b = self.measured()
        b['request'] = {'settings': {'decay': 4}}
        with self.assertRaises(ValueError):
            evaluate([a,b])


class Overlap(unittest.TestCase):
    def test_formula_recognition(self):
        from brain_v5_overlap import weights
        signals = {'a': {'formula':'close'}, 'b': {'formula':'q=abs(open);q'}}
        row = dict(legs=['a','b'], formula='legx=close;q=abs(open);legy=q;'
                   'add(0.4*zscore(legx),0.6*zscore(legy),filter=true)')
        self.assertEqual(weights(row, signals), {'a': .4, 'b': .6})
        self.assertIsNone(weights(dict(row, formula=row['formula']+'*rank(volume)'), signals))
        signals['a']['formula'] = 'open'
        self.assertIsNone(weights(row, signals))

    def test_holdout_excludes_sibling_weights(self):
        import pandas as pd
        from brain_v5_overlap import Model
        pnl = pd.Series([1., -1., 2.])
        model = Model([('one', {'a': .3, 'b': .7}, pnl), ('two', {'b': .6,'a': .4}, pnl)])
        self.assertEqual(model.counts['a'], 1)
        self.assertEqual(model.validate([]), [])
        self.assertEqual(model.forecast([dict(id='idea', legs=['a','c'], weight=.4)], []),
                         [dict(id='idea', minN=0)])

    def test_use_common_days(self):
        import pandas as pd
        import numpy as np
        from brain_v5_overlap import references, nearest
        days = pd.date_range('2017-01-01', '2023-12-31')
        y = pd.Series(np.sin(np.arange(len(days))), index=days)
        series = {'X': y.where(days.year >= 2020, -y), 'Y': -y.loc['2021':]}
        masks = references(days, ['X'], ['Y'], series.get)
        score = nearest(y.values[None, :], masks)[0]
        self.assertAlmostEqual(score['max'], 1.)
        self.assertAlmostEqual(score['reserve']['r'], -1.)


class Selection(unittest.TestCase):
    def idea(self):
        return dict(parent('A'), role='candidate',
                    thesis=dict(actor='closing auction traders', mechanism='price pressure fades',
                                horizon='five days', comparison='low closing activity',
                                rejectIf='no stronger reversal with high activity',
                                observations=[dict(fields=['close'], meaning='closing price')]))

    def test_worker_requires_forecast_for_custom_version_names(self):
        from brain_v5_session import worker
        with TemporaryDirectory() as tmp:
            api = worker(Path(tmp)/'alpha-idea-v5-custom')
            api.save('batch-first.json', [dict(parent('sample'),role='candidate')])
            with self.assertRaisesRegex(ValueError,'missing economic premise'):
                api.register([], {}, [api.HERE/'batch-first.json'])
            api.save('batch-first.json', [self.idea()])
            with self.assertRaisesRegex(ValueError,'Stage the research plan'):
                api.register([], {}, [api.HERE/'batch-first.json'])

    def test_missing_premise(self):
        from brain_v5_selection import register
        item = self.idea()
        del item['thesis']['rejectIf']
        with self.assertRaisesRegex(ValueError, 'rejectIf'):
            register([item])

    def test_unexplained_field(self):
        from brain_v5_selection import validate
        item = dict(self.idea(), formula='rank(close / vwap)')
        with self.assertRaisesRegex(ValueError, 'vwap'):
            validate(item)

    def test_order(self):
        from brain_v5_selection import validate, register
        item = register([self.idea()])[0]
        item['registeredAt'] = item['thesis']['plannedAt']
        validate(item)
        item['requestStartedAt'] = '2001-01-01T00:00:00Z'
        with self.assertRaisesRegex(ValueError, 'precede'):
            validate(item)


    def measured(self):
        import brain_v5_selection as selection
        a = self.idea()
        a['thesis']['higherSharpeThan'] = 'C'
        c = dict(self.idea(), id='C', role='control', formula='-rank(close)')
        selection.register([a,c])
        for j in (a,c):
            at = '2026-01-01T00:00:00Z'
            j['thesis']['plannedAt'] = at
            from brain_consultant import WINDOW
            settings = dict(j['settings'], **WINDOW, instrumentType='EQUITY',region='USA',
                            delay=1,simulationMode='FULL')
            j.update(alpha=j['id']+'1', simulation='run',
                     request=dict(settings=settings, type='REGULAR', regular=j['formula']),
                     registeredAt=at, requestStartedAt=at, dispatch={'status':201},
                     completedAt='2026-01-01T00:0'+('2' if j is a else '3')+':00Z',
                     admission={'status':'pending' if j is a else 'control','coexistenceChecked':True})
            j['detail'].update(id=j['alpha'], type='REGULAR', author='same',
                               settings=settings, regular={'code':j['formula']})
            j['detail']['is'].update(sharpe=2 if j is a else 1.8,
                checks=[dict(name='LOW_SUB_UNIVERSE_SHARPE',value=1.3 if j is a else 1.1)])
        review = dict(alpha=a['alpha'], retain=True, reviewedAt=c['completedAt'],
                      rejectIf=a['thesis']['rejectIf'], finding='Both higher and timing supported')
        return a,c,review

    def return_pair(self):
        a,c,review=self.measured()
        plan=a['thesis']
        plan['higherReturnThan']=plan.pop('higherSharpeThan')
        a['detail']['is'].update(bookSize=200,returns=.101,sharpe=1.65)
        c['detail']['is'].update(bookSize=200,returns=.1)
        return a,c,dict(review,finding='Difference has the forecast sign')

    def test_return_comparison_requires_matched_preregistration(self):
        from brain_v5_selection import register
        a,c,_=self.return_pair()
        with self.assertRaisesRegex(ValueError,'same-wave'):
            register([a])
        a['thesis']['higherSharpeThan']='C'
        with self.assertRaisesRegex(ValueError,'one explicit'):
            register([a,c])

    def test_return_contrast_checks_the_named_outcome_without_auto_approval(self):
        from brain_v5_selection import apply_reviews,contrast
        a,c,review=self.return_pair()
        self.assertTrue(contrast(a,{'C':c})['higher'])
        self.assertEqual(apply_reviews([a,c],{},None),[])
        self.assertEqual(apply_reviews([a,c],{'A':review},None),['A'])

    def test_return_contrast_excludes_ties_and_unverified_books(self):
        from brain_v5_selection import require_contrast,rejection
        for x in (.101,.102):
            a,c,review=self.return_pair()
            c['detail']['is']['returns']=x
            self.assertFalse(rejection(a,{'C':c})['retain'])
            with self.assertRaisesRegex(ValueError,'Unconfirmed'):
                require_contrast(a,{'C':c},review)
        for change in (dict(bookSize=None),dict(bookSize=100),dict(returns=None)):
            a,c,review=self.return_pair()
            c['detail']['is'].update(change)
            self.assertIsNone(rejection(a,{'C':c}))
            with self.assertRaisesRegex(ValueError,'Unconfirmed'):
                require_contrast(a,{'C':c},review)

    def test_pair_must_be_registered_together(self):
        from brain_v5_selection import register
        a,c,_ = self.measured()
        for batch in ([a], [a,dict(c,role='candidate')], [a,dict(c,settings={'decay':1})],
                      [a,dict(c,family='other')]):
            with self.assertRaisesRegex(ValueError,'same-wave'):
                register(batch)

    def test_pair_does_not_promote_a_winner(self):
        from brain_v5_selection import apply_reviews, reviewed
        a,c,review = self.measured()
        self.assertEqual(apply_reviews([a,c],{},None),[])
        self.assertFalse(reviewed(a))
        self.assertEqual(apply_reviews([a,c],{'A':review},None),['A'])
        self.assertTrue(reviewed(a))
        self.assertNotIn('economicReview',c)

    def test_pair_excludes_a_tie_or_defeat(self):
        from brain_v5_selection import apply_reviews
        for full,sub in [(2,1.1),(1.9,1.3),(2.2,1.1),(1.2,1.4)]:
            a,c,_ = self.measured()
            c['detail']['is']['sharpe'] = full
            c['detail']['is']['checks'][0]['value'] = sub
            written = {}
            self.assertEqual(apply_reviews([a,c],{},written.__setitem__),['A'])
            self.assertEqual(written['admission-A1.json']['status'],'economic_rejected')
            self.assertIn('C1',a['economicReview']['finding'])
            self.assertFalse(a['economicReview']['retain'])
            self.assertEqual(apply_reviews([a,c],{},None),[])

    def test_pair_incomplete_measurements(self):
        from brain_v5_selection import apply_reviews, require_contrast
        a,c,review = self.measured()
        for waiting in (dict(c,state='active'),dict(c,simulation=None),dict(c,dispatch={'status':429}),
                        dict(c,detail=dict(c['detail'],**{'is':{'sharpe':3,'checks':[]}}))):
            self.assertEqual(apply_reviews([a,waiting],{},None),[])
            with self.assertRaisesRegex(ValueError,'Unconfirmed'):
                require_contrast(a,{'C':waiting},review)
        self.assertNotIn('economicReview',a)

    def test_pair_rejects_early_or_contradictory_keep(self):
        from brain_v5_selection import apply_reviews
        a,c,review = self.measured()
        with self.assertRaisesRegex(ValueError,'Unconfirmed'):
            apply_reviews([a,c],{'A':dict(review,reviewedAt=a['completedAt'])},None)
        c['detail']['is']['sharpe'] = 2.1
        with self.assertRaisesRegex(ValueError,'Unconfirmed'):
            apply_reviews([a,c],{'A':review},None)

    def test_pair_rechecks_recorded_control(self):
        from brain_v5_selection import require_contrast
        a,c,review = self.measured()
        for other in (dict(c,role='candidate'),dict(c,request={'settings':{'decay':3}}),
                      dict(c,detail=dict(c['detail'],author='other')),
                      dict(c,detail=dict(c['detail'],regular={'code':'another formula'})),
                      dict(c,thesis=dict(c['thesis'],plannedAt='2025-01-01T00:00:00Z'))):
            with self.assertRaisesRegex(ValueError,'Mismatched'):
                require_contrast(a,{'C':other},review)


class Panel(unittest.TestCase):
    def test_paired_windows_align_before_counting_and_exclude_other_periods(self):
        import pandas as pd
        from brain_v5_panel import paired_windows
        days = pd.bdate_range('2013-01-01','2024-12-31')
        x = pd.Series(range(len(days)),index=days,dtype=float)
        y = x.copy()
        y.loc['2014-01-01'] = float('nan')
        y.loc['2019':] -= 1
        w = paired_windows(x.drop(index=days[300]),y)
        self.assertEqual(w['early']['days'],len(x.loc['2014':'2018'])-2)
        self.assertEqual(w['early']['equalDays'],w['early']['days'])
        self.assertEqual(w['late']['days'],len(x.loc['2019':'2023']))
        self.assertEqual(w['late']['equalDays'],0)
        self.assertAlmostEqual(w['late']['meanPnl'][0]-w['late']['meanPnl'][1],1)
        self.assertEqual((w['yearsAhead'],w['yearsObserved']),(5,10))
        s = paired_windows(x.loc['2019':].head(499),y)
        self.assertNotIn('annualized',s['late'])
        self.assertEqual(s['early']['days'],0)

    def test_curve_rejects_wrong_id_and_duplicate_observations(self):
        import tempfile
        from pathlib import Path
        import json
        from brain_v5_panel import curve
        with tempfile.TemporaryDirectory() as tmp:
            file=Path(tmp)/'curve.json'
            self.assertIsNone(curve(file,'X'))
            raw=dict(status=200,path='/alphas/X/recordsets/daily-pnl',
                     body=dict(schema=dict(name='daily-pnl'),records=[['2022-01-03',2]]))
            file.write_text(json.dumps(raw),encoding='utf-8')
            self.assertEqual(curve(file,'X').sum(),2)
            with self.assertRaises(ValueError):
                curve(file,'Y')
            raw['body']['records']*=2
            file.write_text(json.dumps(raw),encoding='utf-8')
            with self.assertRaises(ValueError):
                curve(file,'X')

    def test_different_windows(self):
        import pandas as pd
        from brain_v5_panel import compare
        days = pd.bdate_range('2018-01-01','2023-12-31')
        x = pd.Series(range(len(days)), index=days, dtype=float)
        y = -x.copy()
        y.loc[:'2019'] += 1000
        recent = dict(group='submitted', days=len(x.loc['2020':]), r=-1)
        self.assertAlmostEqual(compare(x, y, recent), -1)
        self.assertAlmostEqual(compare(x, y, dict(group='reserve', days=len(x), r=x.corr(y))), x.corr(y))
        with self.assertRaises(ValueError):
            compare(x, y, dict(recent, r=.42))

    def test_direction(self):
        import pandas as pd
        from brain_v5_panel import compare
        days = pd.bdate_range('2022-01-01','2023-12-31')
        x = pd.Series(range(len(days)), index=days, dtype=float)
        p = dict(group='reserve', comparable=True, candidateSharpe=2., counterpartSharpe=2.3, days=len(x), r=1.)
        self.assertAlmostEqual(compare(x, x, p), 1)
        with self.assertRaises(ValueError):
            compare(x, x, dict(p, group='submitted'))
        with self.assertRaises(ValueError):
            compare(x, x, dict(p, comparable=False))


    def test_short_window(self):
        import numpy as np
        import pandas as pd
        from brain_v5_panel import recent_comparison
        x = pd.Series(np.arange(1500.), index=pd.bdate_range(end='2023-12-29', periods=1500))
        y = x.copy()
        y.loc[:'2019'] *= -1
        w = {'days':len(x.loc['2020':]), 'r':1.}
        self.assertAlmostEqual(recent_comparison(x,y,{'recentFourYears':w}), 1.)
        with self.assertRaises(ValueError):
            recent_comparison(x,y,{'recentFourYears':dict(w,r=.8)})

    def test_orders_are_directional(self):
        from brain_v5_panel import order_constraints
        pairs = [('new',dict(against=key,recentFourYears=dict(
            ifCandidateSecond=a,ifReferenceSecond=b,r=r))) for key,a,b,r in
            [('a',True,False,.76),('b',False,True,.86),('c',False,False,.8),('d',True,True,.65)]]
        x = order_constraints(pairs)
        self.assertEqual(x['comparisons'], 4)
        self.assertEqual(x['conflicts'], [dict(pair=['c','new'],r=.8)])
        self.assertEqual(x['precedence'], [dict(first='a',second='new',r=.76),
                                           dict(first='new',second='b',r=.86)])


class HistoricalComparisons(unittest.TestCase):
    def test_parallel_research_topics_keep_both_forecasts_without_registering(self):
        from brain_v5_catalog import topics
        with TemporaryDirectory() as tmp:
            d=Path(tmp)
            for name in ('desk-A','desk-B','trial'):
                (d/name).mkdir()
            t=d/'trial'
            topics(t,d,9,'A','X','Earnings timing')
            board=topics(t,d,9,'B','X','Liquidity shock')
            self.assertEqual([x['reference'] for x in board['questions']],['X','X'])
            self.assertEqual({x['question'] for x in board['questions']},{'Earnings timing','Liquidity shock'})
            self.assertFalse(topics(t,d,10)['questions'])
            self.assertFalse(list(t.iterdir()))
            with self.assertRaises(ValueError):
                topics(t,d,9,'B','X')
            self.assertEqual(topics(t,d,9),board)

    def test_precedents_present_refutations_as_well_as_support(self):
        from brain_v5_catalog import precedents
        a=dict(alpha='A',referenceId='P',rejectIf='opposite',retain=False,review='disproved')
        rows=[a,dict(a,alpha='B',referenceId='A',retain=True,review='supported'),
              dict(a,alpha='C'),dict(a,alpha='D',referenceId='Q'),
              dict(alpha='E',referenceId='A')]
        reports=list(precedents(rows,'A'))
        self.assertEqual([(r['relation'],r['alpha'],r['retain']) for r in reports],
                         [('基准','A',False),('直接对照','B',True),('同源','C',False)])
        self.assertEqual(reports[0]['rejectIf'],'opposite')
        self.assertEqual(reports[0]['review'],'disproved')
        self.assertEqual([r['alpha'] for r in precedents(rows,'P')],['A','C'])

    def test_topics_distinguish_drafts_and_unreviewed_measurements(self):
        from brain_v5_catalog import topics
        import json
        with TemporaryDirectory() as tmp:
            d=Path(tmp)
            t=d/'trial'
            t.mkdir()
            home=d/'desk-D'
            home.mkdir()
            def write(p,r):
                p.write_text(json.dumps(r),encoding='utf8')
            a=dict(role='candidate',title='Price reaction',id='A',family='a',referenceId='R')
            control=dict(id='K',role='control',family='a')
            b=dict(a,id='B',family='b')
            write(home/'draft-09-01.json',[a,control,b])
            write(t/'batch-01.json',[a,control])
            measured=dict(a,state='complete',admission=dict(status='pending'))
            write(t/'results-state.json',[measured,dict(measured,id='B',economicReview={'retain':True}),
                    dict(measured,id='C',admission={'status':'rejected'}),dict(measured,id='D')])
            write(t/'economic-reviews.json',dict(D={'retain':False}))
            board=topics(t,d,9)
            self.assertEqual(board['unreviewed'],['A'])
            self.assertEqual([(r['id'],r['controls'],r['registered']) for r in board['drafts']],
                             [('A',['K'],True),('B',[],False)])


    def test_review_bundle_keeps_contrasts_and_does_not_register(self):
        from brain_v5_catalog import incoming
        import json
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            home, trial = d/'desk-A', d/'trial'
            home.mkdir()
            trial.mkdir()
            a = dict(Selection().idea(),referenceId='R')
            k = dict(a,id='K',role='control',formula='x=rank(close);-x')
            def write(path,rows):
                path.write_text(json.dumps(rows),encoding='utf8')
                return path
            reference = dict(alpha='R',formula=k['formula'],settings=k['settings'],comparedBy=['prior'],
                             historicalProduction=dict(value=.8),review='opposite direction')
            write(d/'controls.json',[reference])
            first = write(home/'draft-11-a.json',[a,k])
            second = write(home/'draft-11-b.json',[dict(a,id='B')])
            write(home/'draft-12-c.json',[dict(a,id='C')])
            rows = list(incoming(trial,d,11))
            self.assertEqual([r['id'] for r in rows[0]['rows']],['A','K'])
            report, contrast = rows[0]['rows']
            self.assertEqual(report['formula'],a['formula'])
            self.assertEqual(report['changes'],['- -x','+ x'])
            self.assertEqual(report['reference']['comparedBy'],['prior'])
            self.assertEqual(report['reference']['historicalProduction'],dict(value=.8))
            self.assertFalse(report['issues'])
            self.assertTrue(contrast['issues'])
            self.assertEqual(report['thesis'],a['thesis'])
            self.assertFalse(list(trial.iterdir()))
            self.assertEqual(research.read_wave([first]),[a,k])
            self.assertEqual(research.read_wave([second,first]),[dict(a,id='B'),a,k])
            write(trial/'batch-01.json',[a])
            remaining = list(incoming(trial,d,11))
            self.assertEqual(remaining[0]['registered'],['A'])
            write(trial/'batch-02.json',[k])
            self.assertEqual([r['rows'][0]['id'] for r in incoming(trial,d,11)],['B'])

    def test_review_points_out_sums_in_nan_masks_without_assuming_a_unit_mismatch(self):
        from brain_v5_catalog import inspect_draft
        a = Selection().idea()
        code = 'm=is_nan(add(x,vwap,close,filter=false)); n=!is_nan(ap + ad); is_nan(volume)'
        view = inspect_draft(dict(a,formula=code),{})
        self.assertEqual(view['verifySameUnits'],[v.strip() for v in code.split(';')[:2]])
        separate = 'is_nan(close) || is_nan(volume)'
        self.assertNotIn('verifySameUnits',inspect_draft(dict(a,formula=separate),{}))

    def test_review_bundle_exposes_unknown_reference_and_forecast_errors(self):
        from brain_v5_catalog import inspect_draft
        a = dict(Selection().idea(), referenceId='unknown',formula='x=rank(volume);x')
        preview = inspect_draft(a,{})
        self.assertEqual(preview['formula'],a['formula'])
        self.assertIn('Reference not in this catalog',str(preview['issues']))
        self.assertIn('economic field mapping',str(preview['issues']))
        self.assertGreater(preview['operatorCount'],0)
        self.assertNotIn('plannedAt',a['thesis'])

    def test_combined_files_still_reject_duplicate_versions(self):
        import json
        with TemporaryDirectory() as tmp:
            paths = [Path(tmp)/name for name in ('a.json','b.json')]
            for path in paths:
                path.write_text(json.dumps([Selection().idea()]),encoding='utf8')
            with self.assertRaisesRegex(ValueError,'Existing version'):
                research.precheck(research.read_wave(paths),[],{})

    def test_earlier_production_reads_are_scoped_to_the_measured_id(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        import brain_v5_catalog as cat
        import json
        def probe(alpha, at, value):
            return dict(at=at, status=200, path='/alphas/'+alpha+'/correlations/prod',
                        body={'schema':{'name':'prodCorrelation'}, 'max':value})
        with TemporaryDirectory() as tmp, patch.object(cat,'OUTPUT',Path(tmp)):
            pilot=Path(tmp)/'v42-prod-pilot-20261219'
            daily=Path(tmp)/'brain-daily-submission/2026-02-01'
            pilot.mkdir()
            daily.mkdir(parents=True)
            old=probe('X','2026-02-01T03:00:00Z',.79)
            (pilot/'pc-1.json').write_text(json.dumps(old),encoding='utf8')
            (pilot/'pc-2.json').write_text('{"finished":true}',encoding='utf8')
            good=dict(path='/alphas/X/check',at='2026-02-01T04:00:00Z',status=200,
                      body={'is':{'checks':[dict(name='PROD_CORRELATION',value=.68,result='PASS')]}})
            (daily/'results-state.json').write_text(json.dumps([
                dict(alpha='Y',fullCheck=good),dict(alpha='X',fullCheck=good)]),encoding='utf8')
            notes={}
            cat.prior_observations(notes)
            self.assertEqual(set(notes),{'X'})
            self.assertEqual(notes['X']['value'],.68)

    def test_declared_control_only_after_matched_measurement_and_local_review(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from brain_v5_late import read_reference_curve
        import brain_v5_catalog as cat
        detail=dict(id='X',author='owner',type='REGULAR',settings=dict(decay=3),
                    **{'is':dict(bookSize=200,returns=.06)})
        job=dict(alpha='X',referenceId='Y',detail=detail,role='candidate',state='complete',
                 thesis=dict(actor='a'),dispatch=dict(status=201),admission=dict(status='pending',coexistenceChecked=True))
        ref=dict(detail,id='Y')
        url='/alphas/Y/recordsets/daily-pnl'
        reply=dict(path=url,status=200,body=dict(schema=dict(name='daily-pnl'),records=[['2020-01-02',6.1]]))
        import json
        research=SimpleNamespace(get=Mock(return_value=reply),
                                 write=lambda f,v:f.write_text(json.dumps(v),encoding='utf8'))
        tools=SimpleNamespace(evidence=SimpleNamespace(_curves={}))
        tools.curve=lambda k:k=='X' or k in tools.evidence._curves
        with TemporaryDirectory() as temp, patch.object(cat,'OUTPUT',Path(temp)), patch(
                'brain_parallel_reserve.policy',return_value=SimpleNamespace(tools=tools)):
            d=Path(temp)/'alpha-idea-v5-trial'
            d.mkdir()
            for delta in (dict(author='other'),dict(id='Z'),dict(settings=dict(decay=1)),
                          {'is':dict(bookSize=100)}):
                read_reference_curve(d,job,{'Y':dict(ref,**delta)},research)
            for delta in (dict(role='control'),dict(admission=dict(status='rejected')),
                          dict(referenceId='Z'),dict(checkHistory=[{}]),dict(state='planned')):
                read_reference_curve(d,dict(job,**delta),{'Y':ref},research)
            research.get.assert_not_called()
            read_reference_curve(d,dict(job),{'Y':ref},research)
            read_reference_curve(d,dict(job),{'Y':ref},research)
            self.assertEqual(json.loads((d/'late/curve-Y.json').read_text()),reply)
            research.get.assert_called_once_with(url,attempts=1)
            self.assertFalse((d/'late/curve-X.json').exists())
            job['referenceId']='Q'
            read_reference_curve(d,job,{'Q':dict(ref,id='Q')},research)
            self.assertEqual(job['referenceCurve'],'missing')
            self.assertFalse((d/'late/curve-Q.json').exists())

    def test_control_pnl_path_must_match_its_filename(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from types import SimpleNamespace
        import brain_v5_catalog as cat
        import json
        with TemporaryDirectory() as tmp, patch.object(cat,'OUTPUT',Path(tmp)):
            bank=Path(tmp)/'v42-research-pilot-20261219/validation-bank/daily-pnl'
            bank.mkdir(parents=True)
            row=dict(path='/alphas/X/recordsets/daily-pnl',status=200,body=dict(schema=dict(name='daily-pnl')))
            for k in ('X','Y'):
                (bank/(k+'.json')).write_text(json.dumps(row),encoding='utf8')
            tools=SimpleNamespace(curve=lambda k:None,evidence=SimpleNamespace(_curves={}))
            cat.local_pnl(tools,{'X','Y'})
            self.assertEqual(tools.evidence._curves,{'X':bank/'X.json'})

    def test_reference_panel_keeps_view_and_book_distinct(self):
        from brain_v5_panel import book_comparison
        x=dict(bookSize=200,returns=.06,margin=.001,
               riskNeutralized=dict(bookSize=200,returns=.02),
               investabilityConstrained=dict(bookSize=200,returns=.03))
        y=dict(bookSize=200,returns=.05,riskNeutralized=dict(bookSize=200,returns=.04))
        report=book_comparison({'is':x},{'is':y})
        self.assertEqual(report['original'],dict(returns=[.06,.05]))
        self.assertEqual(report['riskNeutralized']['returns'],[.02,.04])
        self.assertNotIn('investabilityConstrained',report)
        self.assertIsNone(book_comparison({'is':x},{'is':dict(y,bookSize=100)}))

    def test_reference_panel_checks_the_named_same_account_and_settings(self):
        import brain_v5_panel as panel
        import brain_consultant_daily as daily
        from pathlib import Path
        from types import SimpleNamespace
        config=dict(universe='TOP3000')
        detail=dict(id='X',type='REGULAR',author='me',settings=config,
                    **{'is':dict(bookSize=100,returns=.055)})
        source=dict(detail,id='B')
        job=dict(role='candidate',id='rule',alpha='X',state='complete',dispatch=dict(status=201),
                 formula='close',request=dict(regular='close'),referenceId='B',detail=detail)
        archive=dict(account='me',rows=[source])
        def load(path,*args):
            return archive if path.name=='consultant-history.json' else [job]
        with patch.object(panel,'read',side_effect=load), patch.object(daily,'matches',return_value=True), \
             patch('brain_v5_catalog.local_pnl'), patch.object(panel,'policy',return_value=SimpleNamespace(
                 tools=SimpleNamespace(curve=lambda k:None))):
            entry=panel.references(Path('test'))[0]
            self.assertEqual(entry['metrics']['original']['returns'],[.055,.055])
            self.assertEqual(entry['missing'],'dailyPnl')
            self.assertEqual(panel.references(Path('test'),['unrelated']),[])
            source['settings']=dict(universe='TOP1000')
            self.assertEqual(panel.references(Path('test'))[0]['missing'],'sameSettings')
            source['author']='other'
            with self.assertRaises(ValueError):
                panel.references(Path('test'))

    def test_waiting_studies_follow_late_verdicts_and_withdrawals(self):
        import json
        from brain_v5_catalog import pending_studies
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            old,trial=root/'old',root/'trial'
            (old/'late').mkdir(parents=True)
            trial.mkdir()
            def save(p,x):
                p.write_text(json.dumps(x),encoding='utf8')
            def sample(k):
                return dict(id=k,alpha=k,role='candidate',economicReview=dict(retain=True),
                            admission=dict(status='advisor_deferred'))
            save(trial/'slot-allocation.json',dict(recoverTrials=['old']))
            save(old/'results-state.json',[sample(k) for k in 'ABCD'])
            save(old/'late'/'reviews.json',{'A':dict(sample('A'),admission=dict(status='admitted')),
                    'D':dict(sample('D'),admission=dict(status='rejected'))})
            save(old/'late'/'withdrawals.json',{'B':dict(alpha='B')})
            save(trial/'results-state.json',[dict(sample('E'),role='control'),
                 dict(sample('F'),economicReview=dict(retain=False)),
                 dict(sample('G'),admission=dict(status='window_pending'))])
            self.assertEqual(set(pending_studies(trial)),{'C','G'})

    def test_pending_similarity_never_substitutes_for_measured_checks(self):
        from brain_v5_catalog import precedents,inspect_draft
        peer=dict(peer='other',r=.96,days=1200,peerObservation=dict(id='waiting'))
        reference=dict(alpha='R',formula='-close',pendingNeighbor=peer,awaiting=True)
        report=list(precedents([reference],'R'))
        self.assertEqual(report[0]['pendingNeighbor'],peer)
        review=inspect_draft(dict(Selection().idea(),referenceId='R'),{'R':reference})
        self.assertEqual(review['reference']['pendingNeighbor'],peer)
        self.assertNotIn('historicalProduction',review['reference'])
        self.assertNotIn('productionNeighbor',review['reference'])
        self.assertFalse(review['issues'])

    def test_comparison_neighbors_preserve_distinct_evidence(self):
        import numpy as np
        import pandas as pd
        from brain_v5_catalog import comparison_neighbors
        data = np.arange(751, dtype=float)
        pnl = pd.DataFrame(dict(A=data, B=data*2, C=-data, D=data, E=data),
                           index=pd.bdate_range('2016-01-01',periods=len(data)))
        pnl.loc[pnl.index[:251],'D'] = np.nan
        pnl.loc[pnl.index[:252],'E'] = np.nan
        notes = {'B':dict(value=.79), 'unseen':dict(value=.71)}
        result = comparison_neighbors(pnl, list(pnl), notes)
        self.assertEqual(set(result),{'A','D'})
        self.assertEqual(result['A']['peer'],'B')
        self.assertEqual(result['A']['peerObservation'],notes['B'])
        self.assertEqual(result['D']['days'],500)
        self.assertEqual(result['D']['first'],pnl.index[251].date().isoformat())
        self.assertEqual(result['A']['last'],pnl.index[-1].date().isoformat())
        self.assertEqual(comparison_neighbors(pnl,['A'],{}),{})

    def test_prior_challenges_keep_their_own_id(self):
        from brain_v5_catalog import link_comparisons
        records = [dict(alpha='X',referenceId='B'),dict(alpha='B'),
                   dict(alpha='Y',referenceId='B'),dict(alpha='U',referenceId='unknown'),
                   dict(alpha='Z',referenceId='Z')]
        link_comparisons(records)
        self.assertEqual(records[1]['comparedBy'],['X','Y'])
        self.assertTrue(all('comparedBy' not in r for r in records if r['alpha']!='B'))

    def test_reported_scenarios_require_comparable_books(self):
        from brain_v5_catalog import scenarios
        report = dict(bookSize=200,returns=.08,sharpe=1.5)
        base = dict(bookSize=200,investabilityConstrained=dict(report,margin=None),
                    riskNeutralized=dict(report,bookSize=150))
        self.assertEqual(scenarios(base),{'investabilityConstrained':dict(returns=.08,sharpe=1.5)})
        self.assertEqual(scenarios(dict(base,bookSize=None)),{})
        same = scenarios(dict(base,riskNeutralized=dict(report,turnover=.1)))
        self.assertEqual(same['riskNeutralized']['turnover'],.1)
        self.assertNotIn('margin',same['investabilityConstrained'])

    def test_sources_keep_the_actual_settings_and_counterevidence(self):
        import brain_consultant as rules
        from brain_v5_catalog import observations
        config = dict(instrumentType='EQUITY',region='USA',delay=1,universe='TOP3000',
                      simulationMode='FULL',decay=2,**rules.WINDOW)
        checks = [dict(name=n,result='PASS') for n in rules.BASIC|{'LOW_2Y_SHARPE'}]
        sample = dict(type='REGULAR',author='one',id='A',settings=config,
                      regular={'code':'close'},**{'is':dict(checks=checks)})
        rows = [sample, sample, dict(sample,id='B',settings=dict(config,decay=3)),
                dict(sample,id='C',author='another'),
                dict(sample,id='D',settings=dict(config,universe='TOP1000')),
                dict(sample,id='F',**{'is':dict(checks=[dict(name='LOW_SHARPE',result='FAIL')])})]
        past = dict(id='past',economicReview=dict(finding='unchanged'))
        result = list(observations(rows,'one',config,{'F':('prior',past)},{'A':'old'},{},
                                   {'old'},{'old'},{'old','B'}))
        self.assertEqual([x['alpha'] for x in result],['A','B','F'])
        self.assertTrue(result[0]['active'] and result[0]['submitted'])
        self.assertTrue(result[1]['existing'] and not result[1]['active'])
        self.assertEqual(result[1]['settings'],{'decay':3})
        self.assertFalse(result[2]['simPass'])
        self.assertEqual(result[2]['review'],'unchanged')

    def test_measured_overlap_is_bound_to_the_original_alpha(self):
        from brain_v5_catalog import note_production
        notes = {}
        direct = dict(at='2026-02-01T00:03:00Z',status=200,path='/alphas/X/correlations/prod',
                      body={'schema':{'name':'prodCorrelation'},'max':.72})
        note_production(notes,'Y',direct)
        note_production(notes,'X',direct)
        note_production(notes,'X',dict(direct,at='2026-02-01T00:04:00Z',body=''))
        self.assertEqual(set(notes),{'X'})
        self.assertEqual(notes['X']['value'],.72)
        check = dict(at='2026-02-01T00:05:00Z',status=200,path='/alphas/X/check',
                     body={'is':{'checks':[dict(name='PROD_CORRELATION',value=.69,result='PASS')]}})
        note_production(notes,'X',check)
        note_production(notes,'X',direct)
        self.assertEqual(notes['X']['verdict'],'PASS')
        self.assertEqual(notes['X']['value'],.69)

    def test_live_reference_window_and_unknown_coverage(self):
        import pandas as pd
        import numpy as np
        import brain_v5_catalog as cat
        dates = pd.bdate_range('2018-01-01','2023-12-31')
        x=np.arange(len(dates))%7
        curves = pd.DataFrame(dict(X=x,Y=x,Z=x.astype(float)),index=dates)
        curves.loc[:'2019-12-31','Y'] *= -1
        curves.loc[:'2023-11-30','Z'] = np.nan
        def compare(job,other,group):
            tmp = curves.loc['2020-01-01':] if group=='submitted' else curves
            return dict(r=tmp.X.corr(tmp.Y),allowed=False,days=len(tmp)),group=='reserve'
        def measure(group):
            return cat.compare_curves(curves,{'X':{}},{'Y':{},'Z':{}},group,'2023-12-31')['X']
        with patch.object(cat.reserve,'coexistence_pair',side_effect=compare):
            submitted=measure('submitted')
            pending=measure('reserve')
        self.assertEqual(submitted['conflicts'],['Y'])
        self.assertEqual(pending['conflicts'],[])
        self.assertEqual(submitted['exceptions'],[])
        self.assertGreater(pending['days'],submitted['days'])
        self.assertEqual((pending['comparable'],pending['scope']),(1,2))
        self.assertLess(pending['r'],submitted['r'])

    def test_reserve_accepted_only_by_reverse_exception(self):
        import pandas as pd
        import brain_v5_catalog as cat
        data = pd.DataFrame(dict(X=range(500),Y=range(500)),index=pd.bdate_range('2018-01-01',periods=500))
        pair = dict(r=1.,days=500,allowed=False,candidateSharpe=1.79,counterpartSharpe=2.08)
        with patch.object(cat.reserve,'coexistence_pair',return_value=(pair,True)):
            info=cat.compare_curves(data,{'X':{}},{'Y':{}},'reserve','2023-12-31')['X']
        self.assertEqual(info['conflicts'],[])
        self.assertEqual(info['exceptions'],[dict(against='Y',r=1.,candidateSharpe=1.79,
                                                otherSharpe=2.08,forward=False,reverse=True)])


class Advisor(unittest.TestCase):
    def full(self, **changes):
        import brain_consultant as rules
        keys = rules.MANDATORY | {'LOW_2Y_SHARPE'}
        rows = [dict(name=k, result=changes.get(k, 'PASS')) for k in keys]
        return dict(status=200, path='/alphas/X/check', at='2026-03-01T00:00:00Z', body={'is':{'checks':rows}})

    def single(self, kind='self', n=.61):
        return dict(status=200, path='/alphas/X/correlations/'+kind, at='2026-03-01T00:05:00Z',
                    body={'schema':{'name':kind+'Correlation'},'max':n})

    def test_last_self_read_gets_one_slot_before_the_cutoff(self):
        from datetime import datetime, timezone
        from brain_check_queue import seconds
        import brain_v5_advisor as a
        t = seconds(self.full()['at'])
        def event(raw, offset):
            at = datetime.fromtimestamp(t+offset,timezone.utc).isoformat()
            return dict(at=at,response=dict(raw,at=at),status=200,kind='advisor')
        hist = [event(self.full(SELF_CORRELATION='ERROR',PROD_CORRELATION='PENDING'),300),
                event(dict(self.single(),body=''),971),
                event(dict(self.single(),body=''),1197.5),
                event(self.single('prod',.6486),1407)]
        row = dict(id='X',alpha='X',advisorStarted=t,checkHistory=hist,checkDue=t+1437,
                   admission=dict(status='pending',coexistenceChecked=True))
        self.assertFalse(a.route_options(row,t+1439))
        self.assertEqual(a.route_options(row,t+1440),[(0,t+1440,a.path('X',a.SC))])
        self.assertIs(a.due_choice([row],t+1440),row)
        self.assertEqual(row['advisorSchedule']['priority'],-2)
        hist[2]['retryAfter'] = 290
        self.assertFalse(a.route_options(row,t+1487))
        self.assertTrue(a.route_options(row,t+1488))
        hist[2] = event(dict(self.single(),body=''),1317)
        self.assertFalse(a.route_options(row,t+1481))
        self.assertTrue(a.route_options(row,t+1482))
        hist.pop()
        self.assertNotIn(a.path('X',a.SC),[url for _,_,url in a.route_options(row,t+1482)])
        self.assertEqual(a.expire_checks([row],t+1500),[row])

    def test_must_have_diversity(self):
        import brain_v5_advisor as a
        for status in ('PENDING','ERROR','FAIL','WARNING'):
            proof = a.assess('X',[self.full(DATA_DIVERSITY=status), self.single(), self.single('prod')])
            self.assertFalse(a.verified('X',proof))

    def test_acceptance_and_pyramid_are_independent(self):
        import brain_v5_advisor as a
        c = self.full(REGULAR_SUBMISSION='PENDING')
        c['body']['is']['checks'].append(dict(name='MATCHES_PYRAMID',effective=0,result='PASS'))
        p = a.assess('X', [c])
        self.assertTrue(a.verified('X',p))
        self.assertFalse(a.verified('Y',p))
        self.assertEqual(p['source'],'full')
        self.assertEqual(a.assess('X', [dict(c,body='')])['state'],'pending')

    def test_separate_receipts_no_false_pass(self):
        import brain_v5_advisor as a
        c = self.full(SELF_CORRELATION='ERROR',PROD_CORRELATION='PENDING')
        sc, pc = self.single(), self.single('prod')
        p = a.assess('X',[pc,c,sc])
        self.assertTrue(a.verified('X',p))
        self.assertEqual(p['source'],'same_id')
        self.assertEqual(a.assess('X',[c])['next'],sc['path'])
        self.assertEqual(a.assess('X',[c,sc])['next'],pc['path'])
        for wrong in [self.single(n=.70), dict(sc,at='2026-02-27'),dict(sc,status=429),
                      dict(sc,path='/alphas/Y/correlations/self'),dict(sc,body=pc['body'])]:
            self.assertEqual(a.assess('X',[c,wrong,pc])['state'],'pending')
        self.assertEqual(a.assess('X',[self.full(SELF_CORRELATION='FAIL'),sc,pc])['state'],'rejected')
        self.assertEqual(a.assess('X',[self.full(LOW_SHARPE='ERROR'),sc,pc])['state'],'pending')
        self.assertEqual(a.assess('X',[self.full(LOW_SHARPE='FAIL'),self.full()])['state'],'rejected')

    def test_unknown_warning_and_empty_response(self):
        import brain_v5_advisor as a
        c = self.full(SELF_CORRELATION='PENDING')
        c['body']['is']['checks'].append(dict(name='UNITS',result='WARNING'))
        self.assertFalse(a.verified('X',a.assess('X',[c,self.single()])))
        self.assertFalse(a.verified('X',a.assess('X',[dict(c,status=403)])))

    def test_local_evidence_required(self):
        import brain_v5_advisor as a
        p = a.assess('X',[self.full()])
        pair = dict(group='submitted',allowed=True,r=.23,days=501)
        self.assertTrue(a.record('X',p,[pair])['submissionVerified'])
        for pairs in ([],[dict(pair,allowed=False)],[dict(pair,days=499)]):
            with self.assertRaises(ValueError):
                a.record('X',p,pairs)


    def test_long_check_can_be_used_to_obtain_prod_evidence(self):
        from datetime import datetime
        import brain_v5_advisor as a
        row = dict(id='case', alpha='X', admission={'coexistenceChecked':True,'status':'pending'},
                   checkHistory=[])
        def append(x):
            row['checkHistory'].append(dict(status=x['status'],at=x['at'],response=x,kind='advisor'))
        first = self.full(SELF_CORRELATION='ERROR',PROD_CORRELATION='PENDING')
        t = datetime.fromisoformat(first['at']).timestamp()
        recent = dict(self.full(),path=a.path('Y'))
        prior = dict(alpha='Y',checkHistory=[dict(at=recent['at'],status=200,response=recent)])
        self.assertIs(a.due_choice([row],t,[prior]),row)
        self.assertEqual(row['advisorPath'],first['path'])
        append(dict(first,body=''))
        a.due_choice([row],t+60)
        self.assertEqual(row['advisorPath'],self.single('prod')['path'])
        append(self.single('prod'))
        self.assertIsNone(a.due_choice([row],t+305))
        a.due_choice([row],t+333)
        self.assertEqual(row['advisorPath'],first['path'])
        append(dict(first,at='2026-03-01T00:05:33Z'))
        a.due_choice([row],t+375)
        self.assertEqual(row['advisorPath'],self.single()['path'])
        result,resp = a.next_review(row,lambda path: dict(self.single(),at='2026-03-01T00:06:15Z'))
        self.assertEqual(result['state'],'passed')
        self.assertTrue(a.verified('X',result))

    def test_empty_full_check_keeps_the_next_cooldown_slot(self):
        import brain_v5_advisor as a
        from brain_check_queue import seconds
        def blank(raw,at):
            return dict(at=at,status=200,response=dict(raw,at=at,body=''),kind='advisor',retryAfter=1)
        last=blank(self.full(),'2026-03-01T00:15:00Z')
        row = dict(id='trial',alpha='X',admission=dict(status='pending',coexistenceChecked=True),
                   checkHistory=[blank(self.single('prod'),'2026-03-01T00:00:00Z'),
                                 blank(self.single('prod'),'2026-03-01T00:10:00Z'),last])
        t = seconds(last['at'])
        self.assertIsNone(a.due_choice([row],t+299))
        self.assertIsNone(a.due_choice([row],t+302))
        self.assertIs(a.due_choice([row],t+311),row)
        self.assertEqual(row['advisorPath'],a.path('X'))
        last['retryAfter']=700
        row['checkDue']=t+700
        self.assertIsNone(a.due_choice([row],t+311))
        self.assertIs(a.due_choice([row],t+700),row)
        self.assertEqual(row['advisorPath'],a.path('X'))

    def test_advisor_honors_rate_limit_and_separate_endpoint_clocks(self):
        from datetime import datetime
        import brain_v5_advisor as a
        x = dict(self.full(),body='',status=429)
        t = datetime.fromisoformat(x['at']).timestamp()
        history = [dict(response=x,status=429,at=x['at'],retryAfter=470,kind='advisor')]
        row = dict(id='case',alpha='X',checkHistory=history,
                   admission={'status':'pending','coexistenceChecked':True})
        self.assertIsNone(a.due_choice([row],t+469))
        self.assertIs(a.due_choice([row],t+471),row)
        self.assertEqual(row['advisorPath'],x['path'])
        one = dict(self.full(),body='')
        other = dict(self.single('prod'),body='')
        row['checkHistory'] = [dict(response=e,status=e['status'],at=e['at']) for e in (one,other)]
        routes,waiting = a.active_routes([row],t+305)
        self.assertEqual(dict(routes),{'check':1,'prod':1})
        self.assertEqual(waiting,{'X'})

    def test_previous_diversity_only_has_no_further_correlation_calls(self):
        from brain_v5_backlog import Backlog
        b = Backlog.__new__(Backlog)
        b.reviewed = {}
        b.jobs = {'X':{'id':'case'}}
        resp = self.full(SELF_CORRELATION='PENDING')
        row = dict(id='case',alpha='X',checkHistory=[dict(response=resp,status=200,at=resp['at'])])
        b.refresh(row)
        self.assertEqual(row['state'],'diversity_only')
        self.assertTrue(row['haveDiversity'])
        b.reviewed['case']='previously assessed'
        b.refresh(row)
        self.assertEqual(row['state'],'pending')
        self.assertEqual(row['next'],self.single()['path'])


    def test_resume_only_after_same_service_recovers_for_another_id(self):
        import brain_v5_advisor as a
        def entry(raw):
            return dict(response=raw, at=raw['at'],status=raw['status'])
        self_url = self.single()['path']
        timeout = dict(status='advisor_deferred',next=self_url)
        row = dict(id='current',alpha='X',admission=timeout,advisorStarted=200,
                   checkHistory=[entry(dict(self.single(),body=''))])
        def other(raw):
            return dict(alpha='Y',checkHistory=[entry(dict(raw,path=raw['path'].replace('/X/','/Y/')))])
        after = '2026-03-01T01:00:00Z'
        for raw in (self.single(),dict(self.single(),body='',at=after),dict(self.single('prod'),at=after)):
            self.assertFalse(a.resume_after_recovery([row],[other(raw)]))
        evidence = other(dict(self.single(),at=after))
        self.assertEqual(a.resume_after_recovery([row],[evidence]),['current'])
        self.assertNotIn('advisorStarted',row)
        self.assertEqual(row['admission']['status'],'pending')
        self.assertFalse(row['admission'].get('coexistenceChecked'))
        row['admission']=timeout
        self.assertFalse(a.resume_after_recovery([row],[evidence]))

    def test_short_window_continuation_preserves_the_earlier_deadline(self):
        from brain_check_queue import seconds
        from brain_v5_late import still_open
        row=self.final_sample()
        start=row['advisorStarted']=seconds(self.full()['at'])
        row['admission']['expiredAt']=start+315
        self.assertFalse(still_open(row,start+314))
        self.assertTrue(still_open(row,start+1499))
        self.assertFalse(still_open(row,start+1500))
        for key in ('advisorTimeout','finalRecovery','delayedRead','continuedAt'):
            self.assertFalse(still_open(dict(row,**{key:start+320}),start+340))
        row['checkHistory'][-1]['response']=self.single('prod',.74)
        self.assertFalse(still_open(row,start+350))

    def test_only_reviewed_candidates_can_receive_a_first_check_after_close(self):
        import json
        from types import SimpleNamespace
        from brain_v5_late import LateReviews, waiting_for_first
        from brain_check_queue import seconds
        from brain_v5_advisor import due_choice
        from copy import deepcopy
        sample=self.final_sample()
        t=seconds(sample['completedAt'])+60
        del sample['checkHistory'],sample['advisorStarted']
        sample.update(admission=dict(status='window_pending',coexistenceChecked=True,expiredAt=t))
        self.assertTrue(waiting_for_first(sample))
        for changes in (dict(economicReview={}),dict(checkHistory=[{}]),dict(role='control'),
                        dict(economicReview=dict(sample['economicReview'],retain=False)),dict(advisorStarted=t),
                        dict(admission=dict(status='window_pending',expiredAt=t))):
            self.assertFalse(waiting_for_first(dict(sample,**changes)))
        def write(p,r):
            p.write_text(json.dumps(r),encoding='utf8')
        port=SimpleNamespace(research=SimpleNamespace(write=write))
        with TemporaryDirectory() as temp,patch('brain_v5_advisor.validate_new',return_value=True):
            folder=Path(temp)
            write(folder/'checkpoint.json',dict(phase='paused',inflight=[],pendingAdmissions=[]))
            write(folder/'trial-end.json',dict(endedAt='2026-03-01T00:06:00Z'))
            write(folder/'results-state.json',[sample])
            q=LateReviews([folder],port)
            q.resume_window(t-1)
            self.assertFalse(q.pending())
            q.resume_window(t+12)
            q=LateReviews([folder],port)
            winner,=q.pending()
            self.assertEqual(winner['firstQueueAt'],t+12)
            self.assertNotIn('advisorStarted',winner)
            self.assertIsNone(due_choice(q.rows,t+100))
            self.assertIs(q.local_due(t+100),winner)
            winner['admission']['coexistenceChecked']=True
            self.assertIs(due_choice(q.rows,t+100),winner)
            readback=research.read(folder/'results-state.json')
            self.assertEqual(readback,[sample])
            changed=deepcopy(readback[0])
            changed['economicReview']['retain']=False
            write(folder/'results-state.json',[changed])
            with self.assertRaisesRegex(ValueError,'Unmatched first check'):
                LateReviews([folder],port)

    def test_portfolio_gap_uses_one_oldest_trial_without_a_cloud_check(self):
        from brain_v5_late import LateReviews
        from brain_check_queue import seconds
        from types import SimpleNamespace
        from unittest.mock import Mock
        from copy import deepcopy
        t=seconds(self.full()['at'])
        def sample(k,start):
            row=deepcopy(self.final_sample())
            row.update(id=k,alpha=k,advisorStarted=start,admission=dict(status='pending'))
            return row
        later=sample('A',t+300)
        early=sample('B',t+20)
        backoff=sample('C',t)
        backoff['checkDue']=t+900
        ready=sample('R',t+10)
        ready['admission']['coexistenceChecked']=True
        new=sample('Z',t)
        del new['advisorStarted']
        pending=[new,later,early,backoff,ready]
        q=LateReviews([],SimpleNamespace(research=None))
        q.rows=pending
        q.owners={j['alpha']:Path('closed') for j in pending}
        q.save=Mock()
        get=Mock()
        def refresh(row,get,port,allow):
            self.assertFalse(allow)
            row['admission']['coexistenceChecked']=True
            return True
        with patch('brain_v5_advisor.evaluate',side_effect=refresh) as check:
            q.refresh_portfolio(get,t+600)
            self.assertEqual(check.call_count,1)
            self.assertIs(check.call_args.args[0],early)
            self.assertGreater(early['portfolioCheckedAt'],0)
            self.assertEqual(early['advisorStarted'],t+20)
            q.save.assert_called_once()
            q.refresh_portfolio(get,t+610)
            self.assertIs(check.call_args.args[0],later)
            self.assertEqual(check.call_count,2)
            q.refresh_portfolio(get,t+620)
            self.assertIs(check.call_args.args[0],new)
            q.refresh_portfolio(get,t+630)
            self.assertEqual(check.call_count,3)
            q.refresh_portfolio(get,t+900)
            self.assertIs(check.call_args.args[0],backoff)
            get.assert_not_called()

    def test_current_due_check_has_priority_over_unchecked_older_portfolio(self):
        from brain_v5_late import LateReviews
        from unittest.mock import Mock
        q=LateReviews([],None)
        older=self.final_sample()
        older['admission']=dict(status='pending')
        q.rows=[older]
        current=dict(id='fresh',alpha='Y',admission=dict(status='pending',coexistenceChecked=True))
        q.evaluate=Mock()
        q.step(None,[],1,current=[current])
        q.evaluate.assert_not_called()
        q.refresh_portfolio(None,2)
        q.evaluate.assert_called_once_with(older,None,False)

    def test_window_recheck_in_a_gap_preserves_first_measurement_and_eligibility(self):
        from brain_v5_late import LateReviews
        from brain_check_queue import seconds
        from unittest.mock import Mock
        from copy import deepcopy
        row=self.final_sample()
        t=seconds(self.full()['at'])
        row['advisorStarted']=t
        row['admission'].update(expiredAt=t+310,coexistenceChecked=True)
        raw=deepcopy(row['checkHistory'])
        q=LateReviews([],None)
        q.rows=[row]
        q.owners={'X':Path('closed')}
        q.save=Mock()
        q.evaluate=Mock()
        q.refresh_portfolio(None,t+320)
        q.evaluate.assert_called_once_with(row,None,False)
        self.assertNotIn('coexistenceChecked',row['admission'])
        self.assertEqual(row['advisorStarted'],t)
        self.assertEqual(row['continuedAt'],t+320)
        self.assertEqual(row['checkHistory'],raw)
        q.save.assert_called_once()
        row['admission']['status']='rejected'
        q.refresh_portfolio(None,t+330)
        q.evaluate.assert_called_once()

    def test_finished_budget_keeps_account_cooldown_and_releases_stale_endpoint(self):
        import brain_v5_advisor as a
        from brain_check_queue import seconds
        prod=dict(self.single('prod'),body='')
        at=seconds(prod['at'])
        event=dict(at=prod['at'],status=200,response=prod)
        job=dict(id='X',alpha='X',advisorStarted=at-1200,admission=dict(status='advisor_deferred'),
                 checkHistory=[event])
        def usage(age):
            return a.active_routes([job],at+age)[0]['prod']
        self.assertEqual(usage(299),1)
        self.assertEqual(usage(300),0)
        event['retryAfter']=650
        self.assertEqual(usage(625),1)
        self.assertEqual(usage(650),0)
        event.pop('retryAfter')
        job['advisorStarted']=at-1100
        self.assertEqual(usage(399),1)
        self.assertEqual(usage(400),0)
        job['admission']['status']='pending'
        self.assertEqual(usage(550),1)
        self.assertEqual(usage(600),0)
        self.assertEqual(a.active_routes([job],at+120)[1],{'X'})

    def test_distinct_pending_ids_follow_latest_response_per_service(self):
        import brain_v5_advisor as a
        from brain_check_queue import seconds
        def event(raw):
            return dict(at=raw['at'],status=raw['status'],response=raw,kind='advisor')
        empty=dict(self.single(),body='')
        other=dict(self.single('prod'),body='')
        t=seconds(empty['at'])
        row=dict(alpha='X',checkHistory=[event(empty),event(empty),event(other)])
        self.assertEqual(a.active_routes([row],t+164)[1],{'X'})
        self.assertFalse(a.active_routes([row],t+165)[1])
        row['checkHistory'].append(event(self.single()))
        self.assertEqual(a.active_routes([row],t+30)[1],{'X'})
        row['checkHistory'].append(event(self.single('prod')))
        self.assertFalse(a.active_routes([row],t+60)[1])

    def test_new_id_waits_for_two_other_pending_checks_including_earlier_trials(self):
        import brain_v5_advisor as a
        from brain_check_queue import seconds
        def blank(alpha):
            raw=dict(self.single('prod'),path=a.path(alpha,a.PC),body='')
            return dict(alpha=alpha,checkHistory=[dict(at=raw['at'],status=200,response=raw)])
        x=dict(id='X',alpha='X',admission=dict(status='pending',coexistenceChecked=True),
               economicReview=dict(reviewedAt='2026-03-01T00:04:00Z'))
        first,second=blank('A'),blank('B')
        clock=seconds(first['checkHistory'][0]['at'])
        self.assertIsNone(a.due_choice([x],clock+90,[first,second]))
        self.assertIs(a.due_choice([x],clock+165,[first,second]),x)
        self.assertEqual(x['advisorSchedule']['waitingIds'],0)
        self.assertIs(a.due_choice([x],clock+60,[first]),x)
        self.assertEqual(x['advisorSchedule']['waitingIds'],1)
        x['economicReview']['reviewedAt']='2026-02-28T23:56:00Z'
        self.assertIs(a.due_choice([x],clock+60,[first,second]),x)
        self.assertEqual(x['advisorSchedule']['waitingIds'],2)

    def test_outstanding_ids_keep_scheduled_retries_and_last_measurements(self):
        import brain_v5_advisor as a
        from brain_check_queue import seconds
        def event(raw):
            return dict(at=raw['at'],status=200,response=raw,kind='advisor')
        t=seconds(self.single()['at'])
        occupied=[dict(alpha=k,checkHistory=[event(dict(self.single(),body='',path=a.path(k,a.SC)))])
                  for k in 'AB']
        row=dict(id='X',alpha='X',admission=dict(status='pending',coexistenceChecked=True),
                 checkHistory=[event(self.full(PROD_CORRELATION='ERROR'))])
        self.assertIs(a.due_choice([row],t+40,occupied),row)
        self.assertEqual(row['advisorPath'],a.path('X',a.PC))
        row['checkHistory']=[event(dict(self.full(),body=''))]
        self.assertIs(a.due_choice([row],t+40,occupied),row)
        self.assertEqual(row['advisorPath'],a.path('X'))
        row['checkHistory']=[event(dict(self.single('prod'),body=''))]
        self.assertIs(a.due_choice([row],t+30,occupied),row)
        self.assertEqual(row['advisorPath'],a.path('X',a.PC))
        self.assertIs(a.due_choice([row],t+90,occupied),row)
        self.assertEqual(row['advisorPath'],a.path('X'))

    def test_opening_a_missing_route_has_a_ten_minute_wait_bound(self):
        import brain_v5_advisor as a
        from brain_check_queue import seconds
        receipt=self.full(SELF_CORRELATION='ERROR',PROD_CORRELATION='PENDING')
        t=seconds(receipt['at'])
        row=dict(id='X',alpha='X',admission=dict(status='pending',coexistenceChecked=True),
                 checkHistory=[dict(response=receipt,at=receipt['at'],status=200)])
        self.assertTrue(a.wait_to_start(row,t+599,{'A','B'}))
        self.assertFalse(a.wait_to_start(row,t+600,{'A','B'}))
        self.assertFalse(a.wait_to_start(row,t+330,{'A','B','X'}))

    def bad_sequence(self):
        import brain_v5_advisor as a
        from brain_check_queue import seconds
        from datetime import datetime,timezone
        t=seconds(self.full()['at'])
        def sample(key,offset,form):
            at=datetime.fromtimestamp(t+offset,timezone.utc).isoformat()
            if form:
                raw=dict(self.full(SELF_CORRELATION='ERROR',PROD_CORRELATION='PENDING'),
                         at=at,path=a.path(key))
            else:
                raw=dict(self.single('prod'),at=at,path=a.path(key,a.PC),body='')
            return dict(response=raw,at=at,status=200,kind='advisor')
        rows=[dict(id=k,alpha=k,checkHistory=[sample(k,offset,True),sample(k,offset+120,False)])
              for k,offset in zip('ABC',(0,260,520))]
        rows.append(dict(id='D',alpha='D',checkHistory=[sample('D',900,True)]))
        return t+900, rows, sample

    def test_tables_without_either_correlation_do_not_reset_the_pause(self):
        import brain_v5_advisor as a
        t,prior,sample=self.bad_sequence()
        self.assertEqual(a.correlation_pause(prior,t+35),t+300)
        self.assertEqual(a.correlation_pause(prior,t+300),t+300)
        self.assertFalse(a.correlation_pause(prior[:-1],t+60))
        self.assertFalse(a.correlation_pause([prior[0],prior[0],prior[0],prior[-1]],t+60))
        prior[-1]['checkHistory'].append(sample('D',1200,False))
        self.assertFalse(a.correlation_pause(prior,t+1201))

    def test_collecting_an_earlier_partial_report_preserves_the_quiet_interval(self):
        import brain_v5_advisor as a
        t,prior,sample=self.bad_sequence()
        current=sample('Y',800,True)
        current['response']['body']=''
        final=sample('Y',1112,True)
        prior.append(dict(id='Y',alpha='Y',checkHistory=[current,final]))
        self.assertEqual(a.correlation_pause(prior,t+215),t+300)
        self.assertEqual(a.correlation_pause(prior,t+300),t+300)
        resumed=dict(id='E',alpha='E',checkHistory=[sample('E',1201,False)])
        self.assertFalse(a.correlation_pause([*prior,resumed],t+302))
        final['retryAfter']=90
        self.assertEqual(a.correlation_pause(prior,t+300),t+512)
        final.pop('retryAfter')
        prior[-1]['checkHistory'].append(sample('Y',1170,True))
        self.assertEqual(a.correlation_pause(prior,t+300),t+570)

    def test_a_direct_or_official_decision_ends_the_pause(self):
        import brain_v5_advisor as a
        t,prior,sample=self.bad_sequence()
        for receipt in (self.single(),self.single('prod'),self.full(PROD_CORRELATION='FAIL'),
                        self.full(PROD_CORRELATION='PENDING')):
            event=sample('X',931,False)
            event['response']=dict(receipt,at=event['at'])
            ready=dict(id='X',alpha='X',checkHistory=[event])
            self.assertFalse(a.correlation_pause([*prior,ready],t+40))
        wrong=sample('X',931,False)
        wrong['response']=dict(self.single('prod'),at=wrong['at'],path=a.path('Q',a.PC))
        self.assertTrue(a.correlation_pause([*prior,dict(alpha='X',checkHistory=[wrong])],t+40))

    def test_pause_lets_an_outstanding_full_report_and_last_item_finish(self):
        import brain_v5_advisor as a
        t,prior,sample=self.bad_sequence()
        fresh=dict(id='X',alpha='X',admission=dict(status='pending',coexistenceChecked=True))
        self.assertIsNone(a.due_choice([fresh],t+299,prior))
        self.assertIs(a.due_choice([fresh],t+300,prior),fresh)
        self.assertEqual(fresh['advisorPath'],a.path('X',a.PC))
        self.assertEqual(fresh['advisorSchedule']['pauseUntil'],t+300)
        full=sample('X',640,True)
        full['response']['body']=''
        active=dict(fresh,checkHistory=[full])
        self.assertIs(a.due_choice([active],t+51,prior),active)
        self.assertEqual(active['advisorPath'],a.path('X'))
        c=sample('X',0,True)
        c['response']['body']=self.full(SELF_CORRELATION='ERROR')['body']
        current=dict(fresh,checkHistory=[c])
        self.assertIs(a.due_choice([current],t+50,prior),current)
        self.assertEqual(current['advisorPath'],a.path('X',a.SC))

    def test_preserve_only_due_single_lookups_while_cooling(self):
        import brain_v5_advisor as a
        t,prior,sample=self.bad_sequence()
        pc=a.path('X',a.PC)
        history=[]
        self.assertFalse(a.keep_poll(history,pc))
        for offset in (0,30,60,165,465):
            history.append(sample('X',offset,False))
            self.assertEqual(a.keep_poll(history,pc),offset<465)
        history.append(sample('X',2465,False))
        self.assertTrue(a.keep_poll(history,pc))
        single=sample('X',0,False)
        single['response']['path']=a.path('X',a.SC)
        self.assertTrue(a.keep_poll([single],a.path('X',a.SC)))
        evt=sample('X',165,False)
        evt['response']['path']=a.path('X',a.SC)
        self.assertFalse(a.keep_poll([single,evt],a.path('X',a.SC)))

    def test_stalled_services_keep_the_same_production_retry_deadline(self):
        import brain_v5_advisor as a
        t,prior,sample=self.bad_sequence()
        active=dict(id='X',alpha='X',admission=dict(status='pending',coexistenceChecked=True),
                    checkHistory=[sample('X',900,False)])
        self.assertIsNone(a.due_choice([active],t+29,prior))
        self.assertIs(a.due_choice([active],t+30,prior),active)
        self.assertEqual(active['advisorPath'],a.path('X',a.PC))
        active['checkHistory'][0]['retryAfter']=170
        self.assertIsNone(a.due_choice([active],t+168,prior))

    def test_due_first_self_precedes_only_early_full_retries(self):
        import brain_v5_advisor as a
        from brain_check_queue import seconds
        def event(raw,**more):
            return dict(at=raw['at'],status=200,response=raw,kind='advisor',**more)
        raw=self.full(SELF_CORRELATION='ERROR',PROD_CORRELATION='PENDING')
        t=seconds(raw['at'])
        base=dict(status='pending',coexistenceChecked=True)
        pc=[event(dict(self.single('prod'),at=d,body='')) for d in (
             '2026-02-28T23:59:25Z','2026-03-01T00:00:30Z','2026-03-01T00:01:01Z')]
        delayed=dict(id='X',alpha='X',admission=base,checkDue=t+91,checkHistory=[pc[0],event(raw),*pc[1:]])
        empty=dict(self.full(),path=a.path('Y'),body='')
        early=dict(id='Y',alpha='Y',admission=base,checkHistory=[event(empty)])
        evidence=dict(self.full(),path=a.path('Z'))
        prior=[dict(alpha='Z',checkHistory=[event(evidence,values={a.PC:.3})])]
        self.assertIs(a.due_choice([early],t+95,prior),early)
        self.assertEqual(early['advisorPath'],a.path('Y'))
        self.assertIs(a.due_choice([early,delayed],t+95,prior),delayed)
        self.assertEqual(delayed['advisorPath'],a.path('X',a.SC))
        self.assertEqual(delayed['advisorSchedule']['due'],t+91)
        self.assertIs(a.due_choice([early,delayed],t+310,prior),early)
        self.assertEqual(early['advisorSchedule']['priority'],-1)
        delayed['checkDue']=t+140
        self.assertIs(a.due_choice([delayed,early],t+95,prior),early)

    def test_advisor_clock_is_separate_from_platform_receipt(self):
        import brain_v5_advisor as a
        from brain_check_queue import seconds
        from unittest.mock import Mock
        from types import SimpleNamespace
        raw=self.full(SELF_CORRELATION='ERROR')
        t=seconds(raw['at'])
        job=self.final_sample()
        job.update(state='complete',advisorStarted=t,simulation='s',dispatch={'status':201},
                   admission=dict(status='pending',coexistenceChecked=True),
                   checkDue=t+30,checkHistory=[dict(at=raw['at'],status=200,response=raw)])
        self.assertIs(a.due_choice([job],t+42),job)
        at='2026-03-01T00:00:45Z'
        empty=dict(self.single(),body='',at=at)
        get=Mock(return_value=empty,checkAfter=t+38)
        port=SimpleNamespace(research=SimpleNamespace(now=lambda:at),save=Mock(),
                    dispatch=SimpleNamespace(retry=lambda _:1),
                    check_attempt=lambda r,when:dict(at=when,status=200,response=r,verdicts={},values={}))
        with patch('time.time',return_value=t+43):
            self.assertTrue(a.evaluate(job,get,port,True))
        last=job['checkHistory'][-1]
        self.assertEqual(last['schedule']['accountAfter'],t+38)
        self.assertEqual(last['schedule']['selected'],t+42)
        self.assertEqual(seconds(last['selectedAt']),t+43)
        self.assertIs(last['response'],empty)
        self.assertNotIn('schedule',empty)
        self.assertNotIn('advisorSchedule',job)

    def test_continuation_rechecks_the_live_portfolio_before_any_network_poll(self):
        import json
        from types import SimpleNamespace
        from brain_check_queue import seconds
        from brain_v5_late import LateReviews, recovered
        import brain_v5_advisor as a
        row=self.final_sample()
        start=row['advisorStarted']=seconds(self.full()['at'])
        row['admission'].update(expiredAt=start+310,coexistenceChecked=True)
        row['checkDue']=start+340
        row['checkHistory'][-1]['retryAfter']=160
        def write(p,r):
            p.write_text(json.dumps(r),encoding='utf8')
        port=SimpleNamespace(research=SimpleNamespace(write=write))
        with TemporaryDirectory() as temp,patch('brain_v5_advisor.validate_new',return_value=True):
            d=Path(temp)
            write(d/'results-state.json',[row])
            write(d/'checkpoint.json',dict(phase='paused',inflight=[],pendingAdmissions=[]))
            write(d/'trial-end.json',dict(endedAt='2026-03-01T00:05:10Z'))
            q=LateReviews([d],port)
            with patch('brain_v5_advisor.evaluate',return_value=True) as evaluate:
                q.step(None,[],start+320)
                self.assertFalse(evaluate.called)
                q.step(None,[],start+340)
                evaluate.assert_called_once()
                self.assertNotIn('coexistenceChecked',evaluate.call_args.args[0]['admission'])
            q=LateReviews([d],port)
            item,=q.pending()
            self.assertEqual(item['advisorStarted'],start)
            self.assertEqual(item['continuedAt'],start+320)
            self.assertFalse(item.get('advisorTimeout'))
            item['admission']['coexistenceChecked']=True
            self.assertIsNone(a.due_choice(q.rows,start+459))
            self.assertIs(a.due_choice(q.rows,start+460),item)
            self.assertEqual(item.pop('advisorPath'),self.single('prod')['path'])
            q.expire(start+1500)
            self.assertFalse(q.pending())
            renewed=recovered(d,[row])['X']
            self.assertEqual(renewed['admission']['expiredAt'],start+1500)
            self.assertEqual(renewed['checkHistory'],row['checkHistory'])
            self.assertEqual(research.read(d/'results-state.json'),[row])
            renewed['advisorStarted']+=1
            write(d/'late/reviews.json',{'X':renewed})
            with self.assertRaisesRegex(ValueError,'Changed advisor window'):
                recovered(d,[row])

    def test_carried_read_preserves_evidence_for_a_later_final_observation(self):
        from brain_check_queue import seconds
        from brain_v5_late import recovered
        from copy import deepcopy
        row=self.final_sample()
        start=row['advisorStarted']=seconds(self.full()['at'])
        row['admission']['expiredAt']=start+312
        trial=dict(deepcopy(row),continuedAt=start+328)
        trial['checkHistory'].append(dict(trial['checkHistory'][-1],at='2026-03-01T00:07:45Z'))
        receipt=dict(self.single('prod'),at='2026-03-01T01:40:00Z')
        trial['delayedRead']=dict(index=3,at=receipt['at'],path=receipt['path'])
        trial['checkHistory'].append(dict(at=receipt['at'],response=receipt,status=200))
        with patch('brain_v5_late.read',return_value={'X':trial}),patch('brain_v5_advisor.validate_new',return_value=True):
            self.assertEqual(recovered(Path('work'),[row]),{'X':trial})
            trial['delayedRead']['path']=self.single()['path']
            with self.assertRaisesRegex(ValueError,'Inconsistent delayed'):
                recovered(Path('work'),[row])

    def test_separate_two_measurements_before_a_likely_partial_report(self):
        from datetime import datetime, timezone
        from brain_check_queue import seconds
        import brain_v5_advisor as a
        t=seconds(self.full()['at'])
        def event(raw,offset):
            at=datetime.fromtimestamp(t+offset,timezone.utc).isoformat()
            return dict(response=dict(raw,at=at),kind='advisor',at=at,status=200)
        def prior(alpha):
            report=self.full(SELF_CORRELATION='ERROR',PROD_CORRELATION='PENDING')
            return dict(alpha=alpha,checkHistory=[event(dict(report,path=a.path(alpha)),-760)])
        old=[prior('Y'),prior('Z')]
        h=[]
        item=dict(id='X',alpha='X',admission=dict(status='pending',coexistenceChecked=True),checkHistory=h)
        for when,kind in ((0,'prod'),(33,'prod'),(66,'prod'),(99,'self'),(165,'prod'),(198,'check')):
            self.assertIs(a.due_choice([item],t+when,old),item)
            self.assertEqual(item['advisorPath'].split('/')[-1],kind)
            raw=self.full() if kind=='check' else self.single(kind)
            h.append(event(dict(raw,body=''),when))
            if when==99:
                self.assertFalse(a.due_choice([item],t+130,old))
        self.assertEqual(a.assess('X',[e['response'] for e in h])['state'],'pending')
        self.assertEqual(a.route_options(item,t+465,separate=True)[0][2],a.path('X',a.PC))

    def test_separate_self_only_for_low_or_pending_production(self):
        import brain_v5_advisor as a
        from brain_check_queue import seconds
        v=self.single('prod')
        t=seconds(v['at'])
        event=dict(response=v,at=v['at'],status=200)
        row=dict(alpha='X',checkHistory=[event])
        def service(s=30,r=row):
            return [x[2] for x in a.route_options(r,t+s,separate=True)]
        self.assertEqual(service(29),[])
        self.assertEqual(service(),[a.path('X',a.SC)])
        self.assertEqual(service(300),[a.path('X')])
        self.assertEqual(service(r=dict(row,advisorTimeout={'service':'check'})),[a.path('X')])
        event['response']=self.single('prod',.70)
        self.assertEqual(service(),[a.path('X')])
        event['response']=dict(v,body='')
        self.assertEqual(service(120),[a.path('X',a.PC)])
        row['checkHistory'].append(dict(event,at='2026-03-01T00:05:33Z'))
        self.assertEqual(service(120),[a.path('X',a.SC)])
        self.assertEqual(service(135),[])
        self.assertEqual(service(165),[a.path('X',a.PC)])
        self.assertEqual(service(300),[a.path('X')])
        row['checkHistory'].pop()
        event['retryAfter']=350
        self.assertFalse(service(299))
        self.assertEqual(service(350),[a.path('X')])

    def test_idle_self_start_during_prolonged_blank_production(self):
        import brain_v5_advisor as a
        from brain_check_queue import seconds
        from datetime import datetime,timezone
        t=seconds(self.full()['at'])
        def blank(raw, delta):
            at=datetime.fromtimestamp(t+delta,timezone.utc).isoformat()
            return dict(response=dict(raw,at=at,body=''),status=200,at=at,kind='advisor')
        h=[blank(self.single('prod'),d) for d in (0,33,66)]
        h.append(blank(self.full(),99))
        item=dict(alpha='X',id='X',advisorStarted=t,checkHistory=h,
                  admission=dict(status='pending',coexistenceChecked=True))
        self.assertFalse(a.start_self_while_waiting(item,t+130,set()))
        self.assertFalse(a.start_self_while_waiting(item,t+165,set()))
        h.append(blank(self.single('prod'),175))
        self.assertFalse(a.start_self_while_waiting(item,t+204,set()))
        self.assertTrue(a.start_self_while_waiting(item,t+205,set()))
        self.assertFalse(a.start_self_while_waiting(item,t+379,set()))
        self.assertFalse(a.start_self_while_waiting(item,t+250,{'check'}))
        self.assertIs(a.due_choice([item],t+205),item)
        self.assertEqual(item['advisorPath'],a.path('X',a.SC))
        other=dict(alpha='Y',id='Y',admission=dict(status='pending',coexistenceChecked=True))
        self.assertIs(a.due_choice([item,other],t+205),other)
        h.append(blank(self.single('self'),205))
        self.assertFalse(a.start_self_while_waiting(item,t+255,set()))
        self.assertIsNone(a.due_choice([item],t+255))
        self.assertIs(a.due_choice([item],t+409),item)
        self.assertEqual(item['advisorPath'],a.path('X'))

    def test_idle_look_never_displaces_regular_production(self):
        import brain_v5_advisor as a
        from brain_check_queue import seconds
        from datetime import datetime,timezone
        t=seconds(self.full()['at'])
        def blank(raw, delta):
            at=datetime.fromtimestamp(t+delta,timezone.utc).isoformat()
            return dict(response=dict(raw,at=at,body=''),status=200,at=at,kind='advisor')
        h=[blank(self.single('prod'),d) for d in (0,35,182)]
        h.append(blank(self.full(),310))
        row=dict(id='X',alpha='X',advisorStarted=t,checkHistory=h,
                 admission=dict(status='pending',coexistenceChecked=True))
        self.assertTrue(a.start_self_while_waiting(row,t+425,set()))
        self.assertFalse(a.start_self_while_waiting(row,t+435,set()))
        self.assertIs(a.due_choice([row],t+465),row)
        self.assertEqual(row['advisorPath'],a.path('X',a.PC))
        h[-1]['retryAfter']=90
        self.assertFalse(a.start_self_while_waiting(row,t+399,set()))

    def test_early_self_uses_only_an_idle_gap_with_low_direct_production(self):
        import brain_v5_advisor as a
        from brain_check_queue import seconds
        def event(raw):
            return dict(at=raw['at'],status=200,response=raw,kind='advisor')
        pc=event(dict(self.single('prod'),at='2026-02-28T23:59:00Z'))
        full=event(dict(self.full(),body=''))
        start=seconds(full['at'])
        active=dict(id='X',alpha='X',admission=dict(status='pending',coexistenceChecked=True),
                    checkHistory=[pc,full])
        other=dict(id='Y',alpha='Y',admission=dict(active['admission']))
        self.assertIs(a.due_choice([active,other],start+60),other)
        self.assertIsNone(a.due_choice([active],start+29))
        self.assertIs(a.due_choice([active],start+30),active)
        self.assertEqual(active.pop('advisorPath'),a.path('X',a.SC))
        self.assertIsNone(a.due_choice([active],start+280))
        self.assertIs(a.due_choice([active],start+310),active)
        self.assertEqual(active.pop('advisorPath'),a.path('X'))
        self.assertEqual(a.due_choice([dict(active,checkHistory=[full])],start+60)['advisorPath'],a.path('X',a.PC))
        self.assertFalse(a.start_self_while_waiting(active,start+60,{'check'}))
        self.assertFalse(a.start_self_while_waiting(dict(active,advisorTimeout={'service':'check'}),start+60,set()))
        full['retryAfter']=120
        self.assertIsNone(a.due_choice([active],start+110))
        self.assertIs(a.due_choice([active],start+120),active)
        self.assertEqual(active.pop('advisorPath'),a.path('X',a.SC))
        pc['response']=self.single('prod',.76)
        self.assertFalse(a.start_self_while_waiting(active,start+122,set()))

    def test_early_self_waits_for_diversity_and_rechecks_after_error(self):
        from brain_check_queue import seconds
        import brain_v5_advisor as a
        def event(raw):
            return dict(at=raw['at'],status=200,response=raw,kind='advisor')
        pc=dict(self.single('prod'),at='2026-02-28T23:59:00Z')
        full=dict(self.full(),body='')
        start=seconds(full['at'])
        row=dict(id='X',alpha='X',admission=dict(status='pending',coexistenceChecked=True),
                 checkHistory=[event(pc),event(full)])
        self.assertIs(a.due_choice([row],start+40),row)
        raw=dict(self.single(),at='2026-03-01T00:00:42Z',body='')
        proof,receipt=a.next_review(row,lambda _:raw)
        self.assertEqual(proof['state'],'pending')
        row['checkHistory'].append(event(receipt))
        self.assertIsNone(a.due_choice([row],start+220))
        self.assertIs(a.due_choice([row],start+311),row)
        self.assertEqual(row['advisorPath'],a.path('X'))
        report=dict(self.full(SELF_CORRELATION='ERROR',PROD_CORRELATION='PENDING'),
                    at='2026-03-01T00:05:14Z')
        proof,receipt=a.next_review(row,lambda _:report)
        self.assertEqual(proof['next'],a.path('X',a.SC))
        row['checkHistory'].append(event(receipt))
        self.assertIs(a.due_choice([row],start+345),row)
        self.assertEqual(row['advisorPath'],a.path('X',a.SC))
        self.assertFalse(a.verified('X',a.assess('X',[pc,self.single(),report])))
        recent=dict(self.single(),at='2026-03-01T00:05:50Z')
        self.assertFalse(a.verified('X',a.assess('X',[pc,recent])))
        self.assertTrue(a.verified('X',a.assess('X',[pc,report,recent])))

    def test_direct_high_still_requests_a_platform_decision(self):
        import brain_v5_advisor as a
        from brain_check_queue import seconds
        from types import SimpleNamespace
        from unittest.mock import Mock
        start=seconds(self.single()['at'])
        when='2026-03-01T00:05:33Z'
        for state,expected in [('blank','pending'),('PENDING','correlation_review'),('FAIL','rejected')]:
            row=self.final_sample()
            row.update(advisorStarted=start,state='complete',simulation='s',dispatch={'status':201},
                       admission=dict(status='pending',coexistenceChecked=True))
            row['checkHistory']=row['checkHistory'][1:]
            row['checkHistory'][0]['response']=self.single('prod',.7063)
            self.assertIs(a.due_choice([row],start+31),row)
            self.assertEqual(row['advisorPath'],a.path('X'))
            response=dict(self.full(PROD_CORRELATION=state),at=when)
            if state=='blank':response['body']=''
            get=Mock(return_value=response)
            port=SimpleNamespace(research=SimpleNamespace(now=lambda:when),save=Mock(),
                    dispatch=SimpleNamespace(retry=lambda _:1),
                    check_attempt=lambda r,t:dict(at=t,status=r['status'],response=r,verdicts={},values={}))
            with patch('time.time',return_value=start+33):
                a.evaluate(row,get,port,True)
            get.assert_called_once_with(a.path('X'))
            self.assertEqual(row['admission']['status'],expected)
            self.assertFalse(row.get('advisorEvidence'))

    def test_direct_high_needs_explicit_pass_even_on_exception(self):
        import brain_v5_advisor as a
        high=self.single('prod',.7063)
        report=self.full()
        raw=next(t for t in report['body']['is']['checks'] if t['name']==a.PC)
        raw.update(limit=.70,value=.7063)
        self.assertTrue(a.verified('X',a.assess('X',[high,report])))
        for state in ('FAIL','ERROR','PENDING'):
            raw['result']=state
            self.assertFalse(a.verified('X',a.assess('X',[high,report])))
        self.assertFalse(a.verified('X',a.assess('X',[high])))

    def test_screen_without_report_uses_one_independent_recovery(self):
        import brain_v5_advisor as a
        from brain_check_queue import seconds
        from brain_v5_late import eligible
        row=self.final_sample()
        row['checkHistory']=row['checkHistory'][1:]
        row['checkHistory'][0]['response']=self.single('prod',.72)
        row['admission']=dict(status='correlation_review')
        with patch('brain_v5_advisor.validate_new',return_value=True):
            self.assertTrue(eligible(row))
        self.assertFalse(a.resume_after_recovery([row]))
        def external(raw):
            return dict(alpha='Y',id='other',checkHistory=[dict(
                response=raw,at='2026-03-01T00:25:00Z',status=200)])
        observed=external(dict(self.single(),path=a.path('Y',a.SC)))
        self.assertFalse(a.resume_after_recovery([row],[observed]))
        report=external(dict(self.full(),path=a.path('Y')))
        self.assertEqual(a.resume_after_recovery([row],[report]),['trial'])
        self.assertFalse(row['admission'].get('coexistenceChecked'))
        self.assertEqual(row['advisorTimeout']['service'],'check')
        row['admission']['coexistenceChecked']=True
        self.assertIs(a.due_choice([row],seconds(report['checkHistory'][0]['at'])+40),row)
        self.assertEqual(row['advisorPath'],a.path('X'))
        row['admission']['status']='correlation_review'
        self.assertFalse(a.resume_after_recovery([row],[report]))

    def test_advisor_expiry_keeps_the_full_history_without_a_final_poll(self):
        import brain_v5_advisor as a
        import brain_check_queue as checks
        raw=self.full(SELF_CORRELATION='ERROR',PROD_CORRELATION='PENDING')
        started=checks.seconds(raw['at'])
        action=dict(at=raw['at'],response=raw,status=200)
        r=dict(id='first',alpha='X',admission=dict(status='pending',coexistenceChecked=True),
               advisorStarted=started,checkDue=started+2500,checkHistory=[action])
        self.assertFalse(a.expire_checks([r],started+1499))
        self.assertEqual(a.expire_checks([r],started+1500),[r])
        self.assertEqual(r['admission']['status'],'advisor_deferred')
        self.assertEqual(r['admission']['next'],self.single()['path'])
        self.assertEqual(r['checkHistory'],[action])
        self.assertFalse(a.expire_checks([r],started+1800))
        def other(at):
            s=dict(self.single(),path='/alphas/Y/correlations/self',at=at)
            return dict(alpha='Y',checkHistory=[dict(response=s,at=at,status=200)])
        self.assertFalse(a.resume_after_recovery([r],[other('2026-03-01T00:24:59Z')]))
        self.assertTrue(a.resume_after_recovery([r],[other('2026-03-01T00:25:01Z')]))
        passed=dict(r,advisorStarted=started,checkHistory=[dict(action,response=self.full())])
        self.assertFalse(a.expire_checks([passed],started+1800))

    def test_last_valid_correlation_first_across_two_trials(self):
        import brain_v5_advisor as a
        from brain_check_queue import seconds
        from brain_v5_late import LateReviews
        from types import SimpleNamespace
        import copy
        now = seconds(self.single()['at']) + 240
        def job(alpha, **changes):
            receipt=self.full(**changes)
            receipt['path']=a.path(alpha)
            event=dict(at=receipt['at'],status=200,response=receipt)
            return dict(alpha=alpha,id=alpha,checkHistory=[event],
                        admission=dict(status='pending',coexistenceChecked=True))
        waiting=job('A',SELF_CORRELATION='ERROR',PROD_CORRELATION='PENDING')
        last=job('X',PROD_CORRELATION='ERROR')
        self.assertIsNone(a.remaining_correlation(waiting))
        self.assertEqual(a.remaining_correlation(last),a.path('X',a.PC))
        self.assertIs(a.due_choice([waiting,last],now),last)
        old=copy.deepcopy(last)
        old['checkDue']=now+400
        self.assertIs(a.due_choice([waiting,old],now),waiting)
        complete_pc=job('X',SELF_CORRELATION='ERROR',PROD_CORRELATION='PENDING')
        e=self.single('prod')
        complete_pc['checkHistory'].append(dict(response=e,status=200,at=e['at']))
        self.assertEqual(a.remaining_correlation(complete_pc),a.path('X',a.SC))
        complete_pc['checkHistory'][-1]['response']=self.single('prod',n=.74)
        self.assertIsNone(a.remaining_correlation(complete_pc))
        late=LateReviews([],SimpleNamespace(research=None))
        late.rows=[last]
        late.owners={'X':Path('closed')}
        with patch('brain_v5_advisor.evaluate',return_value=False) as call:
            late.step(None,[],now,current=[waiting])
            self.assertIs(call.call_args.args[0],last)
            call.reset_mock()
            local = dict(id='local', alpha='T', admission=dict(status='pending'))
            late.rows.insert(0, local)
            late.owners['T']=Path('closed')
            late.step(None, [], now, current=[waiting])
            self.assertIs(call.call_args.args[0], last)
            late.rows.remove(local)
            call.reset_mock()
            last['checkDue']=now+400
            late.step(None,[],now,current=[waiting])
            call.assert_not_called()

    def test_control_panel_at_completion_never_runs_another_simulation(self):
        import brain_v5_advisor as a
        from types import SimpleNamespace
        from unittest.mock import Mock
        with TemporaryDirectory() as temp:
            d=Path(temp)
            (d/'control-pnl.json').write_text('["T","OTHER"]',encoding='utf8')
            port=SimpleNamespace(HERE=d,save=Mock(),research=Mock())
            job=dict(id='T',alpha='A',detail=dict(id='A'),state='complete',role='control',
                     dispatch=dict(status=201))
            port.research.get.return_value=dict(path='/alphas/A/recordsets/daily-pnl',status=200,
                body=dict(schema=dict(name='daily-pnl'),records=[['2018-01-02',42]]))
            forbidden=Mock(side_effect=AssertionError('No admission request for controls'))
            self.assertTrue(a.evaluate(dict(job,id='B'),forbidden,port,True))
            port.research.get.assert_not_called()
            self.assertTrue(a.evaluate(job,forbidden,port,True))
            self.assertEqual(job['admission']['status'],'control')
            port.research.get.assert_called_once_with('/alphas/A/recordsets/daily-pnl')
            self.assertEqual(port.research.write.call_args.args[0],d/'late/curve-A.json')

    def test_delayed_control_curves_requested_once_in_the_trial(self):
        import json
        from types import SimpleNamespace
        from unittest.mock import Mock
        from brain_v5_late import read_control_curves
        with TemporaryDirectory() as temp:
            folder=Path(temp)
            (folder/'control-pnl.json').write_text('["V5-TEST"]',encoding='utf8')
            source=dict(id='V5-TEST',role='control',state='complete',alpha='P',detail=dict(id='P'),
                        dispatch=dict(status=201),admission=dict(status='control'))
            port=SimpleNamespace(get=Mock(),write=lambda p,d:p.write_text(json.dumps(d),encoding='utf8'))
            with self.assertRaises(ValueError):
                read_control_curves(folder,[dict(source,role='candidate')],port)
            port.get.assert_not_called()
            path='/alphas/P/recordsets/daily-pnl'
            response=dict(status=200,path=path,body=dict(schema=dict(name='daily-pnl'),records=[['2019-07-18',21]]))
            port.get.return_value=dict(response,path='/alphas/Q/recordsets/daily-pnl')
            with self.assertRaises(ValueError):
                read_control_curves(folder,[source],port)
            port.get.reset_mock()
            port.get.return_value=response
            read_control_curves(folder,[source],port)
            read_control_curves(folder,[source],port)
            port.get.assert_called_once_with(path)
            self.assertEqual(research.read(folder/'late/curve-P.json'),response)

    def test_previous_self_check_requires_fresh_read_after_new_submission(self):
        import brain_v5_advisor as a
        from unittest.mock import Mock
        cut = '2026-03-01T00:06:00Z'
        self.assertEqual(a.latest_submission([{'dateSubmitted':cut},
            {'dateSubmitted':'2026-03-01T01:00:00+01:00'}]),cut)
        full = self.full(SELF_CORRELATION='ERROR',PROD_CORRELATION='PENDING')
        raw = [full,self.single(),dict(self.single('prod'), at='2026-03-01T00:10:00Z')]
        old = a.assess('X',raw)
        self.assertEqual(old['state'],'passed')
        self.assertEqual(a.for_portfolio(old,cut)['next'], self.single()['path'])
        job = dict(alpha='X',selfAfter=cut,checkHistory=[dict(response=x) for x in raw])
        get = Mock(return_value=dict(self.single(),body=''))
        self.assertEqual(a.next_review(job,get)[0]['state'],'pending')
        get.assert_called_once_with(self.single()['path'])
        recent = dict(self.single(n=.55),at='2026-03-01T00:10:05Z')
        proof,_ = a.next_review(job,lambda _:recent)
        self.assertTrue(a.verified('X',proof))
        self.assertEqual(proof['direct'][a.SC],recent)
        self.assertEqual(proof['direct'][a.PC],raw[2])
        self.assertEqual(a.for_portfolio(a.assess('X',[self.full()]),cut)['next'],full['path'])
        self.assertIs(a.for_portfolio(proof,None),proof)

    def final_sample(self, more=None):
        def event(r):
            return dict(at=r['at'],response=r,status=200,kind='advisor',retryAfter=1,values={})
        failed = dict(self.single('prod'),body='')
        full = self.full(PROD_CORRELATION='PENDING', **(more or {}))
        return dict(id='trial',alpha='X',role='candidate',thesis=dict(rejectIf='reversal'),
                    completedAt=failed['at'], economicReview=dict(alpha='X',retain=True,
                    finding='kept',reviewedAt=failed['at'],rejectIf='reversal'),
                    checkHistory=[event(full),event(failed)],advisorStarted=1,
                    admission=dict(status='advisor_deferred',next=failed['path']))

    def test_full_check_start_waits_for_a_due_result_but_not_newer_empty_repeats(self):
        from brain_v5_advisor import due_choice
        from brain_check_queue import seconds
        base = dict(status='pending',coexistenceChecked=True)
        def item(key, at, *, ready='2026-03-01T00:01:00Z'):
            def event(receipt):
                return dict(at=receipt['at'],status=200,response=receipt)
            history=[]
            if at:
                begin=dict(self.full(SELF_CORRELATION='ERROR',PROD_CORRELATION='PENDING'),
                           path='/alphas/'+key+'/check')
                h=dict(self.single('prod'),at=at,body='',path='/alphas/'+key+'/correlations/prod')
                history=[event(begin),event(h)]
            return dict(id=key,alpha=key,admission=base,checkHistory=history,
                        economicReview={'reviewedAt':ready},checkDue=seconds(ready))
        now=seconds('2026-03-01T00:12:00Z')
        fresh=item('F',None)
        slow=item('A','2026-03-01T00:06:00Z')
        busy=item('B','2026-03-01T00:06:30Z')
        self.assertIs(due_choice([slow,busy,fresh],now),fresh)
        self.assertEqual(fresh['advisorPath'],'/alphas/F/check')
        ready=item('R',None)
        full=dict(self.full(),at='2026-03-01T00:05:00Z',path='/alphas/R/check',body='')
        ready['checkHistory']=[dict(at=full['at'],status=200,response=full)]
        self.assertIs(due_choice([slow,busy,ready,fresh],now),ready)
        late=item('L',None,ready='2026-03-01T00:11:59Z')
        self.assertIs(due_choice([slow,busy,late],now),slow)
        slow['checkHistory'][0]['response']['body']=self.full(PROD_CORRELATION='PENDING')['body']
        self.assertIs(due_choice([slow,busy,fresh,ready],now),slow)

    def test_new_admission_invalidates_cross_trial_conflicts_without_clearing_receipts(self):
        from brain_v5_late import LateReviews
        from unittest.mock import Mock
        def pending(alpha):
            return dict(parent(alpha),alpha=alpha,advisorStarted=100,checkHistory=[dict(at='kept')],
                        admission=dict(status='pending',coexistenceChecked=True))
        late=LateReviews([],Mock())
        old,other,current=map(pending,'ABC')
        late.rows=[old,other]
        late.owners={'A':Path('first'),'B':Path('second')}
        late.save=Mock()
        conflict=({'allowed':False,'r':.89},False)
        reverse=({'allowed':False,'r':.89},True)
        with patch('brain_parallel_reserve.coexistence_pair',side_effect=[conflict,reverse,conflict]):
            late.revisit_after({'alpha':'Z'},[current])
        for r in (old,current):
            self.assertEqual(research.outcome(r),'waiting_local')
            self.assertEqual(r['advisorStarted'],100)
            self.assertEqual(r['checkHistory'],[dict(at='kept')])
        self.assertEqual(research.outcome(other),'waiting_prod')
        late.save.assert_called_once_with(Path('first'))
        late.port.dispatch.save.assert_called_once_with([current])

    def test_local_veto_frees_only_an_unspent_recovery(self):
        import brain_v5_advisor as a
        from brain_check_queue import seconds
        raw=dict(self.single('prod'),path=a.path('Y',a.PC),at='2026-03-01T02:00:00Z')
        t=seconds(raw['at'])
        witness=dict(alpha='Y',checkHistory=[dict(at=raw['at'],response=raw,status=200)])
        for queried in (False,True):
            rejected=dict(alpha='Z',id='Z',admission=dict(status='rejected',issues=['conflict']),
                          advisorTimeout=dict(service='prod',recoveredAt=t),checkHistory=[])
            if queried:
                blank=dict(self.single('prod'),body='',path=a.path('Z',a.PC),at='2026-03-01T02:00:45Z')
                rejected['checkHistory']=[dict(at=blank['at'],response=blank,status=200)]
            job=self.final_sample()
            self.assertEqual(a.resume_after_recovery([job,rejected],[witness]),[] if queried else ['trial'])
            self.assertFalse(a.resume_after_recovery([self.final_sample()],[job,rejected,witness]))

    def test_recovery_uses_one_priority_across_open_and_closed_trials(self):
        from brain_v5_late import LateReviews
        from brain_check_queue import seconds
        from unittest.mock import Mock
        for older_first in [True,False]:
            waiting=self.final_sample({'SELF_CORRELATION':'ERROR'})
            waiting['alpha']='B'
            waiting['id']='B'
            waiting['admission']['next']='/alphas/B/correlations/self'
            for event in waiting['checkHistory']:
                response=event['response']
                response['path']=response['path'].replace('/X/','/B/')
            last=dict(self.final_sample(),advisorTimeout={'start':0})
            proof=dict(self.single('prod'),path='/alphas/Y/correlations/prod',at='2026-03-01T02:00:00Z')
            live=dict(alpha='Y',checkHistory=[dict(at=proof['at'],response=proof,status=200)])
            port=Mock()
            late=LateReviews([],port)
            late.rows=[last if older_first else waiting]
            current=[waiting if older_first else last]
            late.owners={late.rows[0]['alpha']:Path('older')}
            late.save=Mock()
            with patch('brain_v5_advisor.evaluate',return_value=False):
                late.step(None,[live],seconds(proof['at'])+60,current=current)
            self.assertEqual(last['finalRecovery']['recoveredAt'],seconds(proof['at']))
            self.assertEqual(waiting['admission']['status'],'advisor_deferred')
            if older_first:
                late.save.assert_called_once_with(Path('older'))
                port.dispatch.save.assert_not_called()
            else:
                late.save.assert_not_called()
                port.dispatch.save.assert_called_once_with(current)

    def test_one_recovery_precedes_other_pending_services(self):
        import brain_v5_advisor as a
        from brain_check_queue import seconds
        from copy import deepcopy
        first = self.final_sample(dict(SELF_CORRELATION='ERROR'))
        first['admission']['next']=a.path('X',a.SC)
        final = self.final_sample()
        final['alpha']='F'
        final['id']='Z'
        final['admission']['next']=a.path('F',a.PC)
        for event in final['checkHistory']:
            r=event['response']
            r['path']=r['path'].replace('/X/','/F/')
        def live(at):
            raw=dict(self.single('prod'),at=at,path=a.path('Y',a.PC))
            return dict(alpha='Y',checkHistory=[dict(response=raw,at=at,status=200)])
        one = live('2026-03-01T01:00:00Z')
        self.assertEqual(a.resume_after_recovery([first,final],[one]),['Z'])
        self.assertFalse(a.resume_after_recovery([first],[one,deepcopy(final)]))
        two = live('2026-03-01T01:10:00Z')
        self.assertEqual(a.resume_after_recovery([first],[two,final]),['trial'])
        now=seconds('2026-03-01T01:15:00Z')
        self.assertEqual([t[2] for t in a.route_options(first,now)],[a.path('X',a.PC)])
        raw=dict(self.single('prod'),at='2026-03-01T01:15:00Z')
        first['checkHistory'].append(dict(response=raw,at=raw['at'],status=200))
        self.assertEqual([t[2] for t in a.route_options(first,now+61)],[a.path('X',a.SC)])

    def double_missing(self):
        row = self.final_sample(dict(SELF_CORRELATION='ERROR'))
        single = dict(self.single('self'),body='')
        row['checkHistory'].append(dict(at=single['at'],response=single,status=200))
        row['admission']['next'] = single['path']
        row['advisorTimeout'] = dict(start=0,service='self',recoveredAt=1)
        return row

    def test_early_recovery_of_both_requires_an_unused_joint_receipt(self):
        import brain_v5_advisor as a
        from brain_check_queue import seconds
        from brain_v5_late import eligible, final_read
        from copy import deepcopy
        now = '2026-03-01T01:05:00Z'
        def witness(when=now, other='Y', **more):
            raw = dict(self.full(**more), at=when, path=a.path(other))
            return dict(alpha=other, checkHistory=[dict(response=raw,at=when,status=200)])
        job = self.double_missing()
        with patch('brain_v5_advisor.validate_new',return_value=True):
            self.assertTrue(eligible(job))
        self.assertIsNone(final_read([job], [], seconds(now)+3599))
        for proof in (witness(other='X'),witness('2026-03-01T01:04:59Z'),
                      witness(SELF_CORRELATION='ERROR'),witness(PROD_CORRELATION='PENDING'),
                      witness(DATA_DIVERSITY='PENDING')):
            self.assertFalse(a.resume_after_recovery([job],[proof]))
        used = dict(advisorTimeout=dict(service='self',recoveredAt=seconds(now)))
        self.assertFalse(a.resume_after_recovery([job],[witness(),used]))
        other = dict(deepcopy(job),id='z')
        self.assertEqual(a.resume_after_recovery([other,job],[witness()]),['trial'])
        self.assertEqual(job['finalRecovery']['service'],'full')
        self.assertEqual(job['finalRecovery']['index'],3)
        self.assertFalse(a.resume_after_recovery([other],[job,witness()]))
        self.assertFalse(a.resume_after_recovery([self.final_sample()],[job,witness()]))
        self.assertNotIn('coexistenceChecked',job['admission'])

    def test_last_number_precedes_joint_recovery_and_excludes_both_services(self):
        import brain_v5_advisor as a
        t = '2026-03-01T01:05:00Z'
        witness = dict(self.full(),at=t,path=a.path('Y'))
        observed = dict(alpha='Y',checkHistory=[dict(response=witness,at=t,status=200)])
        both = self.double_missing()
        prod = dict(self.final_sample(),id='last')
        self.assertEqual(a.resume_after_recovery([both,prod],[observed]),['last'])
        self.assertFalse(both.get('finalRecovery'))
        for key in ('self','prod'):
            invalid = self.double_missing()
            invalid['checkHistory'][-1 if key=='self' else -2]['response']=self.single(key)
            self.assertFalse(a.waiting_for_both(invalid))

    def test_joint_verdict_can_only_follow_one_blank_and_waits_for_check(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        import brain_v5_advisor as a
        from brain_check_queue import seconds
        def event(r,t):
            return dict(at=t,status=r['status'],response=r,verdicts={},values={})
        when='2026-03-01T03:00:00Z'
        for result,state in (('PENDING','advisor_deferred'),('FAIL','rejected')):
            job=self.double_missing()
            job.update(state='complete',simulation='ref',dispatch=dict(status=201),
                       admission=dict(status='pending',coexistenceChecked=True),
                       finalRecovery=dict(index=3,service='full'))
            job.pop('advisorStarted')
            port=SimpleNamespace(save=Mock(),research=SimpleNamespace(now=lambda:when),
                                 check_attempt=event,dispatch=SimpleNamespace(retry=lambda r:1))
            first=dict(self.full(),body='',at=when)
            final=dict(self.full(PROD_CORRELATION=result),at=when)
            get=Mock(side_effect=[first,final])
            self.assertEqual([r[2] for r in a.route_options(job,seconds(when))],[a.path('X')])
            with patch('time.time',return_value=seconds(when)):
                a.evaluate(job,get,port,True)
            self.assertFalse(a.route_options(job,seconds(when)+309))
            self.assertEqual([r[2] for r in a.route_options(job,seconds(when)+310)],[a.path('X')])
            a.evaluate(job,get,port,True)
            self.assertEqual([r.args for r in get.call_args_list],[(a.path('X'),)]*2)
            self.assertEqual(job['admission']['status'],state)
            self.assertNotIn('advisorReadyAt',job)

    def test_recovered_service_can_finish_one_remaining_item_after_two_timeouts(self):
        import brain_v5_advisor as a
        from brain_check_queue import seconds
        from brain_v5_late import eligible
        def witness(name='prod', when='2026-03-01T01:05:00Z', other='Y'):
            raw = dict(self.single(name),at=when,path='/alphas/'+other+'/correlations/'+name)
            return dict(alpha=other,checkHistory=[dict(response=raw,at=when,status=200)])
        row = self.final_sample()
        first = dict(start=0, service='self', recoveredAt=1)
        row['advisorTimeout'] = first
        self.assertFalse(a.resume_after_recovery([row], [witness('self')]))
        self.assertFalse(a.resume_after_recovery([row], [witness(other='X')]))
        self.assertFalse(a.resume_after_recovery([row], [witness(when='2026-03-01T01:04:59Z')]))
        blocked = dict(self.final_sample(dict(SELF_CORRELATION='ERROR')),advisorTimeout=first)
        self.assertFalse(a.resume_after_recovery([blocked],[witness()]))
        used = dict(advisorTimeout=dict(recoveredAt=seconds('2026-03-01T01:05:00Z')))
        self.assertFalse(a.resume_after_recovery([row],[witness(),used]))
        with patch('brain_v5_advisor.validate_new',return_value=True):
            self.assertTrue(eligible(row))
            self.assertFalse(eligible(blocked))
        self.assertEqual(a.resume_after_recovery([row],[witness()]),['trial'])
        self.assertIs(row['advisorTimeout'],first)
        self.assertEqual(row['finalRecovery']['service'],'prod')
        self.assertNotIn('coexistenceChecked',row['admission'])
        self.assertNotIn('advisorStarted',row)
        self.assertEqual([r[2] for r in a.route_options(row,seconds('2026-03-01T01:06:00Z'))],
                         [a.path('X',a.PC)])
        another = self.final_sample()
        self.assertFalse(a.resume_after_recovery([another],[witness(),row]))
        row['admission']=row['finalRecovery']['admission']
        self.assertFalse(a.resume_after_recovery([row],[witness(when='2026-03-01T03:00:00Z')]))

    def test_recovered_missing_item_has_only_one_blank_retry_and_no_exception_waiver(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        import brain_v5_advisor as a
        def event(r,t):
            return dict(at=t,status=r['status'],response=r,verdicts={},values={})
        for limited,above in ((False,False),(True,False),(False,True)):
            row = self.final_sample()
            row.update(state='complete',simulation='ref',dispatch=dict(status=201),
                       admission=dict(status='pending',coexistenceChecked=True),
                       advisorTimeout=dict(start=0,service='self'),
                       finalRecovery=dict(index=2,service='prod'))
            row.pop('advisorStarted')
            when='2026-03-01T03:00:00Z'
            port=SimpleNamespace(save=Mock(),research=SimpleNamespace(now=lambda:when),
                                 check_attempt=event,dispatch=SimpleNamespace(retry=lambda r:1))
            blank=dict(self.single('prod'),body='',at=when,status=429 if limited else 200)
            second=dict(self.single('prod',.7004),at=when) if above else blank
            get=Mock(side_effect=[blank,second])
            a.evaluate(row,get,port,True)
            if not limited:
                self.assertEqual(row['admission']['status'],'pending')
                a.evaluate(row,get,port,True)
            self.assertEqual(get.call_count,1 if limited else 2)
            self.assertTrue(all(call.args==(a.path('X',a.PC),) for call in get.call_args_list))
            self.assertEqual(row['admission']['status'],'correlation_review' if above else 'advisor_deferred')
            self.assertNotIn('advisorReadyAt',row)

    def test_two_stalled_direct_measurements_revert_to_full_check_first(self):
        import brain_v5_advisor as a
        from brain_check_queue import seconds
        def prior(alpha):
            full=dict(self.full(SELF_CORRELATION='ERROR',PROD_CORRELATION='PENDING'),path=a.path(alpha))
            blank=dict(self.single('prod'),path=a.path(alpha,a.PC),body='')
            return dict(alpha=alpha,checkHistory=[dict(at=r['at'],response=r,status=200)
                                                  for r in (full,blank)])
        x,y = prior('A'),prior('B')
        now=seconds('2026-03-01T00:10:00Z')
        self.assertFalse(a.production_leads([x,y],now))
        x['checkHistory'][-1]['response']['body']=self.single('prod')['body']
        self.assertTrue(a.production_leads([x,y],now))

    def test_high_prod_needs_explicit_platform_verdict(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from brain_v5_late import LateReviews,final_read,delayed_path
        import brain_v5_advisor as a
        from brain_check_queue import seconds
        def sample(**changes):
            row=self.final_sample(changes)
            row['checkHistory'][-1]['response']=self.single('prod',.7006)
            row['admission']=dict(status='correlation_review')
            return row
        self.assertIsNone(delayed_path(sample(SELF_CORRELATION='ERROR')))
        self.assertIsNone(delayed_path(sample(DATA_DIVERSITY='PENDING')))
        self.assertEqual(delayed_path(sample()),a.path('X'))
        start='2026-03-01T02:00:00Z'
        end='2026-03-01T02:05:11Z'
        for state in ('PASS','FAIL','ERROR','PENDING','empty'):
            port=SimpleNamespace(research=SimpleNamespace(now=Mock(side_effect=[start,end])),
                  check_attempt=lambda r,t:dict(at=t,status=r['status'],response=r,verdicts={},values={a.SC:.4}))
            late=LateReviews([],port)
            late.rows=[sample()]
            late.save=Mock()
            late.owners['X']=None
            blank=dict(self.full(),at=start,body='')
            response=dict(self.full(PROD_CORRELATION=state),at=end)
            if state=='empty':response['body']=''
            get=Mock(side_effect=[blank,response])
            t=seconds(start)
            late.observe(get,[],t)
            self.assertFalse(late.pending())
            self.assertIsNone(final_read(late.rows,[],t+309))
            late.observe(get,[],t+311)
            self.assertEqual(bool(late.pending()),state in ('PASS','FAIL'))
            self.assertEqual(get.call_count,2)
            self.assertTrue(all(call.args==(a.path('X'),) for call in get.call_args_list))
            self.assertIsNone(final_read(late.rows,[],t+8000))
            proof=a.assess('X',[e['response']for e in late.rows[0]['checkHistory']])
            self.assertEqual(a.verified('X',proof),state=='PASS')

    def test_empty_last_number_gives_one_followup_in_same_session_window(self):
        import brain_v5_advisor as a
        from brain_check_queue import seconds
        from brain_v5_late import LateReviews, final_read
        from types import SimpleNamespace
        from unittest.mock import Mock
        start='2026-03-01T02:00:00Z'
        end='2026-03-01T02:05:11Z'
        t=seconds(start)
        for state in ('pass','high','blank','limited'):
            row=self.final_sample()
            port=SimpleNamespace(research=SimpleNamespace(now=Mock(side_effect=[start,end])),
                      check_attempt=lambda r,t:dict(at=t,status=r['status'],response=r,verdicts={},values={}))
            late=LateReviews([],port)
            late.owners['X']=None
            late.save=Mock()
            late.rows=[row]
            initial=dict(self.single('prod'),at=start,body='')
            result=dict(self.single('prod',.71 if state=='high' else .55),at=end)
            if state=='limited':
                initial['status']=429
            if state=='blank':
                result['body']=''
            get=Mock(side_effect=[initial,result])
            late.observe(get,[],t)
            self.assertFalse(late.pending())
            self.assertIsNone(final_read([row],[],t+309))
            self.assertIsNone(final_read([row],[dict(state='pending')],t+310))
            self.assertIsNone(final_read([row],[],t+1800))
            row['checkHistory'][-1]['retryAfter']=600
            self.assertIsNone(final_read([row],[],t+310))
            row['checkHistory'][-1]['retryAfter']=1
            late.observe(get,[],t+311)
            self.assertEqual(get.call_count,1 if state=='limited' else 2)
            self.assertTrue(all(c.args==(a.path('X',a.PC),) for c in get.call_args_list))
            self.assertIsNone(final_read([row],[],t+624))
            self.assertEqual(bool(late.pending()),state in ('pass','high'))
            proof=a.assess('X',[e['response'] for e in row['checkHistory']])
            self.assertEqual(a.verified('X',proof),state=='pass')
            self.assertEqual(bool(a.blocked_measurement('X',row['checkHistory'])),state=='high')

    def test_delayed_read_only_for_idle_last_measurement(self):
        from brain_v5_late import final_read
        from brain_check_queue import seconds
        row = self.final_sample()
        end = seconds(row['checkHistory'][-1]['at'])
        now = end+3600
        self.assertIsNone(final_read([row], [], now-1))
        self.assertIsNone(final_read([self.final_sample(dict(SELF_CORRELATION='ERROR'))], [], now))
        self.assertIsNone(final_read([row], [dict(admission=dict(status='pending'))], now))
        self.assertIsNone(final_read([row], [dict(checkHistory=[
            dict(at='2026-03-01T00:40:00Z')])], now))
        self.assertIsNone(final_read([dict(row,advisorTimeout={'start':0})], [], now))
        self.assertEqual(final_read([row], [], now),(row, self.single('prod')['path']))
        row['checkHistory'][-1]['retryAfter']=4000
        self.assertIsNone(final_read([row], [], now))

    def test_idle_review_after_two_timeouts_observes_queue_and_item_delays(self):
        from brain_v5_late import final_read
        from brain_check_queue import seconds
        now = seconds('2026-03-01T02:05:00Z')
        row = dict(self.final_sample(), advisorTimeout={'start':1})
        self.assertIsNone(final_read([row],[], now-1))
        self.assertEqual(final_read([row],[], now),(row,self.single('prod')['path']))
        self.assertIsNone(final_read([row],[dict(state='pending')],now))
        recent = dict(checkHistory=[dict(at='2026-03-01T01:35:01Z')])
        self.assertIsNone(final_read([row],[recent],now))
        self.assertIsNone(final_read([row],[dict(finalRecovery={'idleAt':now-7199})],now))
        row['admission']['expiredAt']=now-7150
        self.assertIsNone(final_read([row],[],now))
        row['checkHistory'][-1]['retryAfter']=9000
        self.assertIsNone(final_read([row],[],now+100))

    def test_idle_review_excludes_incomplete_or_conflicting_records(self):
        from brain_v5_late import final_read
        from brain_check_queue import seconds
        now = seconds('2026-03-01T04:05:00Z')
        row = dict(self.final_sample(),advisorTimeout={'start':1})
        for other in (dict(self.final_sample(dict(SELF_CORRELATION='ERROR')),advisorTimeout={'start':1}),
                      dict(row,delayedRead={'index':1}),dict(row,finalRecovery={'index':2})):
            self.assertIsNone(final_read([other],[],now))
        row['checkHistory'][-1]['response']=self.single('prod',.73)
        self.assertIsNone(final_read([row],[],now))

    def test_idle_joint_observation_uses_last_budget_after_singles(self):
        import brain_v5_advisor as a
        from brain_check_queue import seconds
        from brain_v5_late import LateReviews, final_read
        from unittest.mock import Mock
        now = seconds('2026-03-01T02:05:00Z')
        row = self.double_missing()
        one = dict(self.final_sample(),id='z',advisorTimeout={'start':1})
        self.assertIsNone(final_read([row],[],now-1))
        self.assertIsNone(final_read([row],[dict(state='pending')],now))
        self.assertIsNone(final_read([row],[dict(finalRecovery={'idleAt':now-7199})],now))
        self.assertIsNone(final_read([row],[dict(checkHistory=[dict(at='2026-03-01T01:36:00Z')])],now))
        self.assertEqual(final_read([row,one],[],now),(one,a.path('X',a.PC)))
        self.assertEqual(final_read([row],[],now),(row,a.path('X')))
        get = Mock()
        late = LateReviews([],None)
        late.rows = [row]
        late.owners={'X':'d'}
        late.save=Mock()
        late.observe(get,[],now)
        get.assert_not_called()
        self.assertEqual(late.pending(),[row])
        self.assertEqual(row['finalRecovery']['service'],'full')
        self.assertEqual(row['finalRecovery']['idleAt'],now)
        self.assertEqual(row['finalRecovery']['index'],len(row['checkHistory']))
        self.assertNotIn('coexistenceChecked',row['admission'])
        self.assertEqual([r[2] for r in a.route_options(row,now)],[a.path('X')])
        row['admission']=row['finalRecovery']['admission']
        self.assertIsNone(final_read([row],[],now+8500))

    def test_idle_joint_requires_two_unresolved_empty_reads_and_no_failed_check(self):
        from brain_v5_late import final_read
        from brain_check_queue import seconds
        now=seconds('2026-03-01T04:05:00Z')
        for key,value in (('DATA_DIVERSITY','ERROR'),('PROD_CORRELATION','FAIL')):
            row=self.double_missing()
            initial=dict(SELF_CORRELATION='ERROR',PROD_CORRELATION='PENDING')
            initial[key]=value
            row['checkHistory'][0]['response']=self.full(**initial)
            self.assertIsNone(final_read([row],[],now))
        row=self.double_missing()
        row['checkHistory'][-1]['response']=self.single('self',.73)
        self.assertIsNone(final_read([row],[],now))
        row=self.double_missing()
        row['checkHistory'].pop()
        self.assertIsNone(final_read([row],[],now))
        row=self.double_missing()
        del row['advisorTimeout']
        self.assertIsNone(final_read([row],[],now))

    def test_idle_review_rechecks_current_holdings_and_shares_last_attempt(self):
        import brain_v5_advisor as a
        from brain_v5_late import LateReviews,final_read
        from brain_check_queue import seconds
        from unittest.mock import Mock
        now = seconds('2026-03-01T03:00:00Z')
        row = dict(self.final_sample(),advisorTimeout={'start':1})
        old, get = row['admission'], Mock()
        late = LateReviews([],None)
        late.rows=[row]
        late.owners={'X':'proof'}
        late.save=Mock()
        late.observe(get,[],now)
        get.assert_not_called()
        late.save.assert_called_once_with('proof')
        self.assertNotIn('advisorStarted',row)
        self.assertFalse(row['admission'].get('coexistenceChecked'))
        self.assertEqual(late.pending(),[row])
        self.assertEqual(row['finalRecovery']['index'],2)
        self.assertEqual(row['finalRecovery']['service'],'prod')
        self.assertEqual(row['finalRecovery']['idleAt'],now)
        row['admission']=old
        self.assertFalse(a.resume_after_recovery([row]))
        self.assertIsNone(final_read([row],[],now+9000))

    def test_closed_economic_veto_blocks_recovery_but_preserves_prior_observations(self):
        import json
        from brain_v5_late import LateReviews
        from types import SimpleNamespace
        from unittest.mock import Mock
        row=self.final_sample()
        def write(p,r):
            p.write_text(json.dumps(r),encoding='utf8')
        port=SimpleNamespace(research=SimpleNamespace(write=write))
        with TemporaryDirectory() as temp,patch('brain_v5_advisor.validate_new',return_value=True):
            folder=Path(temp)
            late=folder/'late'
            late.mkdir()
            write(folder/'checkpoint.json',dict(phase='paused',inflight=[],pendingAdmissions=[]))
            write(folder/'trial-end.json',dict(endedAt='2026-03-01T01:00:00Z'))
            write(folder/'results-state.json',[row])
            updated=dict(row,advisorTimeout=dict(start=0,end=1))
            write(late/'reviews.json',{'X':updated})
            record=dict(alpha='X',at='2026-03-01T02:00:00Z',finding='A matched control contradicts the premise')
            write(late/'withdrawals.json',{'trial':record})
            q=LateReviews([folder],port)
            self.assertFalse(q.rows)
            self.assertEqual(q.others[0]['checkHistory'],row['checkHistory'])
            get=Mock()
            q.step(get,[],10**10)
            get.assert_not_called()
            q.save(late)
            self.assertEqual(research.read(late/'reviews.json'),{'X':updated})
            self.assertEqual(research.read(folder/'results-state.json'),[row])
            for change in [dict(alpha='Y'),dict(finding=''),dict(at='2026-02-01T00:00:00Z')]:
                write(late/'withdrawals.json',{'trial':dict(record,**change)})
                with self.assertRaisesRegex(ValueError,'withdrawal'):
                    LateReviews([folder],port)

    def test_delayed_read_survives_restart_and_never_places_a_trade(self):
        from brain_v5_late import LateReviews
        from brain_check_queue import seconds
        from types import SimpleNamespace
        from unittest.mock import Mock
        import json
        now='2026-03-01T03:00:00Z'
        def write(p,data):
            p.write_text(json.dumps(data),encoding='utf8')
        port = SimpleNamespace(research=SimpleNamespace(write=write,now=lambda:now),
                               check_attempt=lambda r,t:dict(at=t,status=r['status'],response=r,
                                                            verdicts={},values={}))
        for blank in (True,False):
            with TemporaryDirectory() as temp,patch('brain_v5_advisor.validate_new',return_value=True):
                d = Path(temp)
                row = self.final_sample()
                write(d/'results-state.json',[row])
                write(d/'checkpoint.json',dict(phase='paused',inflight=[],pendingAdmissions=[]))
                write(d/'trial-end.json',dict(endedAt=now))
                late=LateReviews([d],port)
                receipt=dict(self.single('prod'),at=now)
                if blank:
                    receipt['body']=''
                get=Mock(return_value=receipt)
                late.step(get,[],seconds(now))
                get.assert_called_once_with(self.single('prod')['path'])
                late=LateReviews([d],port)
                self.assertEqual(research.read(d/'results-state.json'),[row])
                self.assertEqual(bool(late.pending()),not blank)
                self.assertEqual(late.rows[0]['checkHistory'][-1]['response'],receipt)
                self.assertFalse(late.rows[0]['admission'].get('coexistenceChecked'))
                late.observe(get,[],seconds(now)+7200)
                self.assertEqual(get.call_count,1)
                late.rows[0]['delayedRead']['path']=self.single()['path']
                late.save(d/'late')
                with self.assertRaises(ValueError):
                    LateReviews([d],port)

    def test_late_queue_binds_unchanged_receipts_and_reopens_once(self):
        import json
        from types import SimpleNamespace
        from brain_v5_late import LateReviews
        from brain_v5_advisor import resume_after_recovery
        at = '2026-03-01T00:05:00Z'
        def event(raw):
            return dict(at=raw['at'], response=raw, status=200)
        failed = dict(self.single(),body='')
        old = dict(id='trial',alpha='X',role='candidate',completedAt=at,
                   thesis=dict(rejectIf='reversal'),
                   economicReview=dict(alpha='X',retain=True,finding='kept',reviewedAt=at,rejectIf='reversal'),
                   checkHistory=[event(failed)],advisorStarted=1,
                   admission=dict(status='advisor_deferred',next=failed['path']))
        def write(p,r):
            p.write_text(json.dumps(r), encoding='utf8')
        port = SimpleNamespace(research=SimpleNamespace(write=write))
        with TemporaryDirectory() as temp, patch('brain_v5_advisor.validate_new',return_value=True):
            d = Path(temp)
            write(d/'results-state.json',[old,dict(old,id='skip',alpha='Z',role='control')])
            write(d/'checkpoint.json',dict(phase='paused',inflight=[],pendingAdmissions=[]))
            with self.assertRaises(ValueError):
                LateReviews([d],port)
            write(d/'trial-end.json',dict(endedAt=at))
            late = LateReviews([d],port)
            self.assertEqual([j['id'] for j in late.rows],['trial'])
            self.assertFalse(late.pending())
            self.assertEqual(len(late.others),1)
            renewed = dict(self.single(),path='/alphas/Y/correlations/self',at='2026-03-01T01:00:00Z')
            live = dict(id='other',alpha='Y',checkHistory=[event(renewed)])
            with patch('brain_v5_advisor.evaluate',return_value=True) as call:
                late.step(None,[live],2)
                self.assertEqual(call.call_count,1)
            late = LateReviews([d],port)
            self.assertEqual(len(late.pending()),1)
            self.assertEqual(research.read(d/'results-state.json')[0],old)
            late.rows[0]['admission']=old['admission']
            self.assertFalse(resume_after_recovery(late.rows,[live]))
            late.rows[0]['economicReview']['finding']='changed'
            late.save(d/'late')
            with self.assertRaises(ValueError):
                LateReviews([d],port)

    def test_prior_timeout_uses_final_full_check_once(self):
        from brain_v5_backlog import Backlog
        from brain_check_queue import seconds
        from unittest.mock import Mock
        b = Backlog.__new__(Backlog)
        b.port = Mock()
        b.reviewed = {'current':'approved'}
        b.jobs = {'X':{'id':'current'}}
        def evt(raw, when, retry=1):
            raw = dict(raw, at='2026-03-01T'+when+'Z')
            return dict(at=raw['at'], status=raw['status'], response=raw, retryAfter=retry)
        initial = self.full(SELF_CORRELATION='ERROR')
        empty = dict(self.single(), body='')
        h = [evt(initial,'00:00:00'), evt(empty,'00:02:00'), evt(empty,'00:26:59')]
        r = dict(id='current', alpha='X', checkHistory=h)
        b.refresh(r)
        self.assertEqual(r['next'], empty['path'])
        h.append(evt(empty,'00:27:00',400))
        b.refresh(r)
        self.assertEqual(r['next'], initial['path'])
        self.assertEqual(r['due'], seconds(h[-1]['at']) + 400)
        h.append(evt(dict(initial,status=429,body=''),'00:34:00',500))
        b.refresh(r)
        self.assertEqual(r['due'], seconds(h[-1]['at']) + 500)
        h.append(evt(dict(initial,body=''),'00:43:00'))
        b.refresh(r)
        self.assertEqual(r['due'], seconds(h[-1]['at']) + 315)
        for last, expected in [(initial,'deferred'),(dict(initial,body=''),'deferred'),
                               (self.full(),'passed'),(self.full(SELF_CORRELATION='FAIL'),'rejected')]:
            h.append(evt(last,'00:49:00'))
            b.refresh(r)
            self.assertEqual(r['state'], expected)
            h.pop()
        h.append(evt(initial,'00:49:00'))
        r['priorPolls'] = len(h)
        h.extend([evt(empty,'00:50:00'), evt(empty,'01:15:00')])
        b.refresh(r)
        self.assertEqual(r['state'],'deferred')

    def test_previous_awaits_diversity_before_correlations(self):
        from brain_v5_backlog import Backlog
        b = Backlog.__new__(Backlog)
        b.reviewed = {'current':'approved'}
        b.data = {'X':dict(id='current',alpha='X',state='pending',due=0,haveDiversity=True,
                           next='/alphas/X/correlations/self',checkHistory=[]),
                  'Y':dict(id='past',alpha='Y',state='pending',due=0,
                           next='/alphas/Y/check',checkHistory=[])}
        with patch('brain_prod_check.daily_busy',return_value=False):
            self.assertEqual(b.choose([],99999)['id'],'past')


    def test_change_poll_time_only_on_actual_measurements(self):
        import brain_v5_advisor as a
        from datetime import datetime
        raw = self.full()
        t = datetime.fromisoformat(raw['at']).timestamp()
        row = dict(alpha='X',checkHistory=[dict(at=raw['at'],response=dict(raw,body=''),status=200)])
        self.assertFalse(a.recent_turnaround([row],t+50))
        self.assertNotIn(raw['path'], [x[2] for x in a.route_options(row,t+50)])
        result = dict(at=raw['at'],response=self.single(),values={a.SC:.61},status=200)
        self.assertTrue(a.recent_turnaround([dict(checkHistory=[result])],t+60))
        self.assertFalse(a.recent_turnaround([dict(checkHistory=[result])],t+660))
        quick = a.recent_turnaround([dict(checkHistory=[result])],t+60)
        self.assertEqual(quick,{'self'})
        self.assertNotIn(raw['path'],[x[2] for x in a.route_options(row,t+50,quick)])
        self.assertIn(raw['path'],[x[2] for x in a.route_options(row,t+50,{'check'})])

    def test_early_empty_preserves_original_service_deadline(self):
        import brain_v5_advisor as a
        from brain_check_queue import seconds
        from datetime import datetime,timezone
        def empty(r,t):
            at=datetime.fromtimestamp(t,timezone.utc).isoformat()
            return dict(at=at,status=200,response=dict(r,at=at,body=''))
        raw=self.full(SELF_CORRELATION='ERROR')
        for kind,receipt,normal,extra in [('check',raw,310,168),('self',self.single(),165,40)]:
            origin=seconds(receipt['at'])
            history=[] if kind=='check' else [dict(at=raw['at'],status=200,response=raw)]
            history.extend([empty(receipt,origin),empty(receipt,origin+extra)])
            row=dict(alpha='X',checkHistory=history)
            def due(dt):
                return receipt['path'] in [x[2] for x in a.route_options(row,origin+dt)]
            with self.subTest(service=kind):
                self.assertFalse(due(normal-1))
                self.assertTrue(due(normal))
                history[-1]['retryAfter']=normal
                self.assertFalse(due(normal))
                self.assertTrue(due(extra+normal))
                history[-1]=empty(receipt,origin+normal-10)
                self.assertFalse(due(normal+19))
                self.assertTrue(due(normal+20))
                history[-1]=empty(receipt,origin+normal)
                self.assertFalse(due(normal+120))
                self.assertTrue(due(normal+(310 if kind=='check' else 300)))

    def test_try_full_again_only_if_both_direct_results_are_missing(self):
        import brain_v5_advisor as a
        from datetime import datetime
        raw = self.full(SELF_CORRELATION='ERROR',PROD_CORRELATION='PENDING')
        t = datetime.fromisoformat(raw['at']).timestamp()
        row = dict(alpha='X',checkHistory=[dict(at=x['at'],response=x,status=200)
                   for x in (raw,dict(self.single(),body=''),dict(self.single('prod'),body=''))])
        self.assertNotIn(raw['path'],[x[2] for x in a.route_options(row,t+710)])
        self.assertIn(raw['path'],[x[2] for x in a.route_options(row,t+730)])
        row['checkHistory'][-1]['response']=self.single('prod')
        self.assertNotIn(raw['path'],[x[2] for x in a.route_options(row,t+750)])


    def test_economic_plan_through_consultant_shortlist_and_time_ledger(self):
        self.measured_shortlist(False)

    def test_declared_control_rechecked_in_ledger(self):
        self.measured_shortlist(True)

    @patch('brain_v5_runtime.require_executor')
    def measured_shortlist(self, paired, permit):
        """Exercise real admission, category writer, daily reader and ledger on an isolated bank."""
        from datetime import datetime, timedelta
        from types import SimpleNamespace
        from copy import deepcopy
        import json
        import brain_consultant as rules
        import brain_consultant_daily as daily
        import brain_parallel_reserve as reserve
        import brain_v5_advisor as advisor
        from brain_v5_session import worker
        from brain_v5_ledger import consultant_receipts
        with TemporaryDirectory() as temp:
            root = Path(temp)
            bank, folder = root/'bank', root/'trial'
            bank.mkdir()
            folder.mkdir()
            def save(path, obj):
                self.assertTrue(path.is_relative_to(root))
                path.write_text(json.dumps(obj),encoding='utf8')
            api = worker(folder)
            source = Selection().idea()
            for k in ('detail','state','admission'):
                source.pop(k)
            plan = '2026-03-01T00:00:00Z'
            source['thesis']['plannedAt'] = plan
            proposals = [source]
            if paired:
                base = dict(deepcopy(source),id='C',role='control',formula='-rank(close)')
                source['thesis']['higherSharpeThan'] = 'C'
                proposals.append(base)
            save(folder/'batch-a.json',proposals)
            settings = api.research.BASE_SETTINGS | source['settings']
            sim = self.full(SELF_CORRELATION='PENDING',PROD_CORRELATION='PENDING',DATA_DIVERSITY='PENDING')
            metrics = dict(sharpe=2.1,fitness=1.5,turnover=.15,checks=sim['body']['is']['checks'])
            detail = dict(id='X',author='sample',regular={'code':source['formula']},type='REGULAR',
                          settings=settings | api.research.FULL_WINDOW)
            detail['is'] = metrics
            req = dict(type='REGULAR',regular=source['formula'],settings=settings)
            stamp = '2026-03-01T00:01:00Z'
            row = dict(deepcopy(source),alpha='X',state='complete',request=req,detail=detail,
                       registeredAt=plan,requestStartedAt=stamp,simulation='one',
                       dispatch={'status':201,'at':stamp},completedAt='2026-03-01T00:02:00Z',
                       reserveByAlpha=True)
            jobs = [row]
            if paired:
                def set_sub(entry, score):
                    checks = entry['detail']['is']['checks']
                    next(c for c in checks if c['name']=='LOW_SUB_UNIVERSE_SHARPE')['value'] = score
                control = dict(deepcopy(row), **base, alpha='Z',simulation='control')
                control['request']['regular'] = base['formula']
                control['detail'].update(id='Z', regular={'code':base['formula']})
                control['detail']['is']['sharpe'] = 1.8
                set_sub(control,1.0)
                set_sub(row,1.1)
                jobs.append(control)
            now = '2026-03-01T00:11:00Z'
            before = dict(id='Y',author='sample')
            save(folder/'baseline.json',dict(submitted=['Y'],reserve=[]))
            save(folder/'trial-start.json',dict(startedAt=plan))
            save(bank/'representatives.json',[])
            save(bank/'submitted-current.json',{'body':{'results':[before]}})
            port = SimpleNamespace(HERE=folder, save=lambda name,obj:save(folder/name,obj),
                                   check_attempt=api.check_attempt,dispatch=api.dispatch,
                                   research=SimpleNamespace(read=research.read,now=lambda:now))
            full = dict(self.full(SELF_CORRELATION='ERROR', PROD_CORRELATION='PENDING'),
                        at='2026-03-01T00:03:00Z')
            pack = [full, self.single(), self.single('prod'),dict(body=detail,path='/alphas/X')]
            def get(path):
                value = pack.pop(0)
                self.assertEqual(value['path'],path)
                return value
            pair = dict(r=.61,days=850,allowed=True)
            policy = SimpleNamespace(read=research.read,write=save,hard_reason=lambda *x:None,
                        tools=SimpleNamespace(daily=SimpleNamespace(family=lambda x:('idea','one')),
                        evidence=SimpleNamespace(series=lambda x:[],research=api.research)))
            with (patch.object(reserve,'BANK',bank),patch.object(daily,'BANK',bank),
                  patch.object(daily,'RESULTS',root/'old'),patch.object(reserve,'policy',return_value=policy),
                  patch.object(reserve,'sync_submitted',return_value=[before]),
                  patch.object(reserve,'curve',return_value=True),
                  patch.object(reserve,'coexistence_pair',return_value=(pair,False)),
                  patch.object(rules,'portfolio_change',return_value={})):
                from brain_v5_selection import apply_reviews
                self.assertTrue(advisor.evaluate(row,get,port,True))
                self.assertFalse(advisor.evaluate(row,get,port,True))
                decision = dict(alpha='X',retain=True,finding='The contrast retained the expected sign.',
                                reviewedAt='2026-03-01T00:02:30Z',rejectIf=row['thesis']['rejectIf'])
                apply_reviews(jobs,{'A':decision},port.save)
                for _ in range(2):
                    self.assertTrue(advisor.evaluate(row,get,port,True))
                    self.assertEqual(row['admission']['status'],'pending')
                    self.assertFalse(research.read(bank/'representatives.json'))
                self.assertTrue(advisor.evaluate(row,get,port,True))
                self.assertFalse(pack)
                self.assertEqual(row['admission']['status'],'admitted')
                self.assertEqual(advisor.readback(research.read,{'X'}),{'X'})
                save(folder/'results-state.json',jobs)
                end = datetime.fromisoformat(now)
                permit.assert_any_call(folder, 'admit', late=True)
                self.assertEqual(consultant_receipts(folder,end)['additions'],0)
                measured = consultant_receipts(folder,end+timedelta(minutes=9))
                self.assertEqual(measured['additions'],1)
                self.assertEqual(measured['twentyMinutes'][0]['added'],1)
                self.assertEqual(measured['products'][0]['mode'],'same_id')
                self.assertEqual(measured['products'][0]['prod'],.61)
                self.assertEqual(measured['products'][0]['submitted'],1)
                if paired:
                    save(folder/'results-state.json',[row])
                    with self.assertRaisesRegex(ValueError,'Unverified matched control'):
                        consultant_receipts(folder,end+timedelta(minutes=9))
                    set_sub(control,1.1)
                    save(folder/'results-state.json',jobs)
                    with self.assertRaisesRegex(ValueError,'Unconfirmed comparison'):
                        consultant_receipts(folder,end+timedelta(minutes=9))


    def test_refuted_forecast_cannot_reach_cloud_or_reserve(self):
        from brain_v5_selection import apply_reviews, reviewed
        from brain_v5_advisor import due_choice
        from copy import deepcopy
        row = dict(Selection().idea(),state='complete',alpha='X',completedAt='2026-01-01T00:00:00Z',
                   admission=dict(status='pending',coexistenceChecked=True))
        self.assertFalse(reviewed(row))
        self.assertIsNone(due_choice([row],100))
        decision = dict(alpha='X',retain=False,reviewedAt='2026-01-01T00:01:00Z',
                        finding='The prespecified test showed a weaker reversal.',
                        rejectIf=row['thesis']['rejectIf'])
        save = {}
        for mismatch in [dict(alpha='Y'),dict(reviewedAt='2025-12-31T00:00:00Z'),dict(finding=''),
                         dict(rejectIf='changed after the fact')]:
            with self.assertRaises(ValueError):
                apply_reviews([deepcopy(row)],{'A':decision|mismatch},save.__setitem__)
        self.assertEqual(apply_reviews([row],{'A':decision},save.__setitem__),['A'])
        self.assertFalse(reviewed(row))
        self.assertEqual(save['admission-X.json']['status'],'economic_rejected')
        self.assertIsNone(due_choice([row],100))


    def test_recover_another_needed_endpoint_despite_self_going_first(self):
        import brain_v5_advisor as a
        def event(raw):
            return dict(response=raw,at=raw['at'],status=raw['status'])
        first = self.full(SELF_CORRELATION='ERROR',PROD_CORRELATION='PENDING')
        job = dict(id='case',alpha='X',advisorStarted=100,admission=dict(
            status='advisor_deferred',next=a.path('X',a.SC)),checkHistory=[
            event(first),event(dict(self.single('prod'),body=''))])
        self.assertEqual(a.recovery_endpoints(job),{'self','prod'})
        evidence = dict(alpha='Y',checkHistory=[event(dict(self.single('prod'),
                            path=a.path('Y',a.PC),at='2026-03-01T01:00:00Z'))])
        self.assertEqual(a.resume_after_recovery([job],[evidence]),['case'])
        self.assertIn('advisorTimeout',job)
        self.assertEqual(job['admission']['status'],'pending')

    def test_high_prod_not_hidden_by_a_pending_self_check(self):
        import brain_v5_advisor as a
        c = self.full(SELF_CORRELATION='ERROR',PROD_CORRELATION='PENDING')
        h = [dict(response=x) for x in (c,self.single('prod',.70))]
        r = a.blocked_measurement('X',h)
        self.assertEqual((r['test'],r['value']),(a.PC,.70))
        self.assertIsNone(a.blocked_measurement('Y',h))
        self.assertIsNone(a.blocked_measurement('X',h+[dict(response=self.full())]))
        self.assertIsNone(a.blocked_measurement('X',h+[dict(response=self.single('prod',.67))]))


    def test_rare_first_read_waits_for_slow_lane_but_does_not_starve(self):
        from datetime import datetime
        import brain_v5_advisor as a
        def event(raw):
            return dict(response=raw, at=raw['at'],status=raw['status'],kind='advisor')
        c = self.full(SELF_CORRELATION='ERROR')
        t = datetime.fromisoformat(c['at']).timestamp()
        row = dict(id='current',alpha='X',admission={'status':'pending','coexistenceChecked':True},
                   checkHistory=[event(c)])
        earlier=[]
        for k in 'ABCDEF':
            raw = dict(self.single(),path=a.path(k,a.SC),body='')
            earlier.append(dict(id=k,alpha=k,checkHistory=[event(raw)]))
        self.assertIsNone(a.due_choice([row],t+500,earlier[:3]))
        self.assertIs(a.due_choice([row],t+601,earlier[:3]),row)
        self.assertEqual(row['advisorPath'],a.path('X',a.SC))
        self.assertIsNone(a.due_choice([row],t+601,earlier))


    def test_cold_production_screen_depends_on_distinct_recent_failed_checks(self):
        import brain_v5_advisor as a
        from brain_check_queue import seconds
        def previous(alpha, at, failed):
            c = self.full(SELF_CORRELATION='ERROR', PROD_CORRELATION='PENDING') if failed else self.full()
            c.update(at=at,path=a.path(alpha))
            return dict(alpha=alpha, checkHistory=[dict(at=at, status=200, response=c, kind='advisor')])
        x = previous('A','2026-03-01T00:00:00Z',True)
        y = previous('B','2026-03-01T00:10:00Z',True)
        fresh = previous('B','2026-03-01T00:21:00Z',False)
        now = seconds('2026-03-01T00:25:00Z')
        row = dict(id='x',alpha='X',admission=dict(status='pending',coexistenceChecked=True))
        self.assertFalse(a.production_leads([x,x],now))
        self.assertFalse(a.production_leads([x,y],now + 2101))
        self.assertTrue(a.production_leads([x,y],now))
        self.assertIs(a.due_choice([row],now,[x,y]),row)
        self.assertEqual(row['advisorPath'],a.path('X',a.PC))
        self.assertFalse(a.production_leads([x,fresh,y],now))
        self.assertIs(a.due_choice([row],now,[x,y,fresh]),row)
        self.assertEqual(row['advisorPath'],a.path('X'))

    def test_quiet_screen_reserves_first_retry_and_still_gets_full_check(self):
        from datetime import datetime,timezone
        from brain_check_queue import seconds
        import brain_v5_advisor as a
        start=self.single('prod')['at']
        now=seconds(start)
        def job(alpha):
            return dict(id=alpha,alpha=alpha,admission=dict(status='pending',coexistenceChecked=True),
                        checkHistory=[],economicReview=dict(reviewedAt=start))
        first=job('X')
        self.assertIs(a.due_choice([first],now),first)
        self.assertEqual(first['advisorPath'],a.path('X',a.PC))
        def empty(offset):
            at=datetime.fromtimestamp(now+offset,timezone.utc).isoformat()
            raw=dict(self.single('prod'),body='',at=at)
            first['checkHistory'].append(dict(response=raw,at=at,kind='advisor',status=200))
        empty(0)
        other=job('A')
        self.assertIsNone(a.due_choice([first],now+29))
        self.assertIs(a.due_choice([other,first],now+30),first)
        self.assertEqual(first['advisorPath'],a.path('X',a.PC))
        empty(30)
        self.assertIs(a.due_choice([other,first],now+60),other)
        self.assertEqual(other['advisorPath'],a.path('A'))
        self.assertIs(a.due_choice([first],now+60),first)
        self.assertEqual(first['advisorPath'],a.path('X',a.PC))
        empty(60)
        self.assertIs(a.due_choice([first],now+90),first)
        self.assertEqual(first['advisorPath'],a.path('X'))
        first['checkHistory'][-1]['response']['body']=self.single('prod')['body']
        self.assertIs(a.due_choice([first],now+90),first)
        self.assertEqual(first['advisorPath'],a.path('X'))
        self.assertEqual(a.assess('X',[h['response'] for h in first['checkHistory']])['state'],'pending')

    def test_closed_queue_allows_a_cold_start_after_five_quiet_minutes(self):
        import brain_v5_advisor as a
        from brain_check_queue import seconds
        raw = dict(self.single('prod'),path=a.path('Y',a.PC),body='')
        clock = seconds(raw['at'])
        old = dict(id='Y',alpha='Y',admission=dict(status='advisor_deferred'),
                   checkHistory=[dict(response=raw,at=raw['at'],status=200,kind='advisor')])
        fresh = dict(id='X',alpha='X',admission=dict(status='pending',coexistenceChecked=True))
        self.assertIs(a.due_choice([fresh],clock+299,[old]),fresh)
        self.assertEqual(fresh['advisorPath'],a.path('X'))
        self.assertIs(a.due_choice([fresh],clock+300,[old]),fresh)
        self.assertEqual(fresh['advisorPath'],a.path('X',a.PC))

    def test_sequential_screen_after_direct_value(self):
        import brain_v5_advisor as a
        from brain_check_queue import seconds
        raw = dict(self.single('prod',.78),path=a.path('Y',a.PC))
        clock = seconds(raw['at'])
        prior = dict(id='Y',alpha='Y',admission=dict(status='correlation_review'),
                     checkHistory=[dict(response=raw,at=raw['at'],status=200,kind='advisor',
                                        values={a.PC:.78})])
        fresh = dict(id='X',alpha='X',admission=dict(status='pending',coexistenceChecked=True))
        self.assertIs(a.due_choice([fresh],clock+31,[prior]),fresh)
        self.assertEqual(fresh['advisorPath'],a.path('X',a.PC))
        older = dict(self.single('prod'),at='2026-03-01T00:04:00Z',path=a.path('Z',a.PC),body='')
        waiting = dict(id='Z',alpha='Z',checkHistory=[dict(
            response=older,at=older['at'],status=200,kind='advisor')])
        self.assertIs(a.due_choice([fresh],clock+31,[prior,waiting]),fresh)
        self.assertEqual(fresh['advisorPath'],a.path('X'))

    def test_production_value_does_not_bypass_pending_full_check(self):
        import brain_v5_advisor as a
        from brain_check_queue import seconds
        raw = self.single('prod')
        clock = seconds(raw['at'])
        active = dict(id='X',alpha='X',admission=dict(status='pending',coexistenceChecked=True),
                      checkHistory=[dict(response=raw,at=raw['at'],status=200,kind='advisor',
                                         values={a.PC:.61})])
        other = dict(id='Y',alpha='Y',admission=dict(status='pending',coexistenceChecked=True))
        self.assertIs(a.due_choice([other,active],clock+31),active)
        self.assertEqual(active['advisorPath'],a.path('X'))

    def test_recovering_service_uses_first_slot_for_full_evidence(self):
        from brain_check_queue import seconds
        import brain_v5_advisor as a
        def empty(at):
            return dict(at=at,status=200,kind='advisor',response=dict(
                self.full(),at=at,body='',path=a.path('Y')))
        expired=dict(id='old',alpha='Y',checkHistory=[empty(t) for t in (
            '2026-03-01T00:00:00Z','2026-03-01T00:01:00Z','2026-03-01T00:02:00Z')])
        fresh=dict(id='X',alpha='X',admission=dict(status='pending',coexistenceChecked=True))
        now=seconds('2026-03-01T00:16:00Z')
        self.assertIs(a.due_choice([fresh],now,[expired]),fresh)
        self.assertEqual(fresh['advisorPath'],a.path('X'))

    def test_prod_retries_use_elapsed_time_including_after_restart(self):
        from datetime import datetime, timezone
        from brain_check_queue import seconds
        import brain_v5_advisor as a
        raw = dict(self.single('prod',.55), body='')
        now = seconds(raw['at'])
        row = dict(id='case',alpha='X',admission=dict(status='pending',coexistenceChecked=True),
                   checkHistory=[dict(at=raw['at'],status=200,kind='advisor',response=self.full(PROD_CORRELATION='PENDING'))])
        for offset, due in [(0,30),(32,62),(64,165),(166,465),(466,766)]:
            at = datetime.fromtimestamp(now+offset,timezone.utc).isoformat()
            row['checkHistory'].append(dict(at=at,status=200,kind='advisor',response=dict(raw,at=at)))
            self.assertIsNone(a.due_choice([row],now+due-1))
            self.assertIs(a.due_choice([row],now+due),row)
            self.assertEqual(row['advisorPath'],raw['path'])

    def test_extra_prod_look_yields_even_when_production_is_the_last_needed_check(self):
        from brain_check_queue import seconds
        from datetime import datetime, timezone
        import brain_v5_advisor as a
        raw=dict(self.single('prod'),body='')
        t=seconds(raw['at'])
        full=self.full(PROD_CORRELATION='PENDING')
        row=dict(id='A',alpha='X',admission=dict(status='pending',coexistenceChecked=True),
                 checkHistory=[dict(at=full['at'],status=200,kind='advisor',response=full)])
        fresh=dict(id='B',alpha='Y',admission=dict(status='pending',coexistenceChecked=True))
        def blank(offset):
            at=datetime.fromtimestamp(t+offset,timezone.utc).isoformat()
            row['checkHistory'].append(dict(at=at,status=200,kind='advisor',response=dict(raw,at=at)))
        blank(0)
        self.assertEqual(a.remaining_correlation(row),raw['path'])
        self.assertIs(a.due_choice([row,fresh],t+30),row)
        blank(31)
        self.assertIs(a.due_choice([row,fresh],t+61),fresh)
        self.assertIs(a.due_choice([row],t+61),row)
        blank(63)
        self.assertIs(a.due_choice([fresh,row],t+93),fresh)
        self.assertIsNone(a.due_choice([row],t+90))
        self.assertIsNone(a.due_choice([row],t+93))
        self.assertIsNone(a.due_choice([row],t+120))
        self.assertIs(a.due_choice([fresh,row],t+165),row)

    def test_spare_prod_look_skips_late_window_and_respects_server_wait(self):
        from brain_v5_checks import production_retry
        from datetime import datetime, timezone
        def blank(t):
            return dict(at=datetime.fromtimestamp(t,timezone.utc).isoformat(),status=200,response={'body':''})
        h=[blank(0),blank(32)]
        self.assertEqual(production_retry(h,62),(30,True))
        self.assertEqual(production_retry(h,89),(30,True))
        self.assertEqual(production_retry(h,90),(133,False))
        self.assertEqual(production_retry(h,120),(133,False))
        self.assertEqual(production_retry([blank(0),blank(92)],122),(73,False))
        import brain_v5_advisor as a
        from brain_check_queue import seconds
        raw=dict(self.single('prod'),body='')
        t=seconds(raw['at'])
        h=[dict(blank(t+n),response=raw,kind='advisor',retryAfter=100) for n in (0,32)]
        row=dict(id='A',alpha='X',admission=dict(status='pending',coexistenceChecked=True),
                 checkHistory=h)
        self.assertIsNone(a.due_choice([row],t+119))
        self.assertIsNone(a.due_choice([row],t+132))
        self.assertIs(a.due_choice([row],t+165),row)

    def test_prod_resume_preserves_late_looks_after_extra_past_observations(self):
        from datetime import datetime, timezone
        from brain_v5_checks import production_retry
        history=[dict(at=datetime.fromtimestamp(t,timezone.utc).isoformat(),status=200,response={'body':''})
                 for t in (0,32,64,96,166)]
        self.assertEqual(production_retry(history[:4],100),(69,False))
        self.assertEqual(production_retry(history,170),(299,False))

    def test_extra_prod_look_does_not_change_self_full_or_final_recovery(self):
        import brain_v5_advisor as a
        from brain_check_queue import seconds
        for service, test in [('self',a.SC),('prod',a.PC),('check',None)]:
            full=self.full(**({test:'PENDING'} if test else {}))
            hist=[dict(response=full,status=200,at=full['at'])] if test else []
            empty=dict(self.single(service) if test else full,body='')
            hist.append(dict(response=empty,status=200,at=empty['at']))
            row=dict(alpha='X',checkHistory=hist)
            if service=='prod':
                row['finalRecovery']=dict(service=service,index=1)
            t=seconds(empty['at'])
            with self.subTest(service=service):
                for dt in (30,60,90):
                    self.assertNotIn(empty['path'],[r[2] for r in a.route_options(row,t+dt)])
                self.assertIn(empty['path'],[r[2] for r in a.route_options(row,t+(165 if test else 310))])

    def test_prod_server_and_account_waits_dominate_early_looks(self):
        from brain_check_queue import seconds
        import brain_v5_advisor as a
        raw = dict(self.single('prod',.55),body='')
        now = seconds(raw['at'])
        e = dict(at=raw['at'],status=200,kind='advisor',response=raw,retryAfter=105)
        row = dict(id='case',alpha='X',admission=dict(status='pending',coexistenceChecked=True),
                   checkHistory=[e])
        self.assertIsNone(a.due_choice([row],now+104))
        self.assertIs(a.due_choice([row],now+105),row)
        row['checkDue']=now+174
        self.assertIsNone(a.due_choice([row],now+173))
        self.assertIs(a.due_choice([row],now+174),row)
        del row['checkDue']
        e.update(status=429,retryAfter=1,response=dict(raw,status=429))
        self.assertIsNone(a.due_choice([row],now+119))
        self.assertIs(a.due_choice([row],now+120),row)

    def test_prod_retries_skip_missed_checks_and_reset_after_inactivity(self):
        from datetime import datetime, timezone
        from brain_v5_checks import production_retry
        from brain_check_queue import seconds
        def production_delay(history):
            return production_retry(history,seconds(history[-1]['at']))[0]
        def evt(t, status=200):
            return dict(at=datetime.fromtimestamp(t,timezone.utc).isoformat(),status=status,response={'body':''})
        self.assertEqual(production_delay([evt(0),evt(130)]),35)
        self.assertEqual(production_delay([evt(0),evt(151)]),30)
        self.assertEqual(production_delay([evt(0),evt(173)]),292)
        self.assertEqual(production_delay([evt(0),evt(1800)]),30)
        self.assertEqual(production_delay([evt(0),evt(20,429),evt(170)]),30)

    def test_production_screen_cannot_replace_data_diversity_or_extend_wait(self):
        import brain_v5_advisor as a
        from brain_check_queue import seconds
        raw = self.single('prod',.53)
        now = seconds(raw['at'])
        row = dict(id='case',alpha='X',admission=dict(status='pending',coexistenceChecked=True))
        def event(r):
            return dict(at=r['at'],status=r['status'],response=r,kind='advisor')
        self.assertEqual(a.assess('X',[raw])['state'],'pending')
        row['checkHistory'] = [event(dict(raw,body=''))]
        self.assertEqual(a.route_options(row,now+29),[])
        self.assertEqual(a.route_options(row,now+30)[0][2],raw['path'])
        self.assertEqual(a.route_options(row,now+89)[0][2],raw['path'])
        self.assertEqual(a.route_options(row,now+90)[0][2],a.path('X'))
        self.assertEqual(a.route_options(row,now+300)[0][2],a.path('X'))
        row['checkHistory'] = [event(raw)]
        self.assertEqual(a.route_options(row,now+40)[0][2],a.path('X'))
        row['checkHistory'] = [event(self.single('prod',.70))]
        self.assertEqual(a.blocked_measurement('X',row['checkHistory'])['test'],a.PC)
        self.assertIsNone(a.blocked_measurement('Y',row['checkHistory']))
        self.assertIsNone(a.blocked_measurement('X',[event(dict(raw,body=''))]))
        row['checkHistory'] = [event(dict(raw,body='',status=429))]
        row['checkDue'] = now+420
        self.assertIsNone(a.due_choice([row],now+390))
        self.assertIs(a.due_choice([row],now+421),row)
        self.assertEqual(row['advisorPath'],a.path('X'))
        del row['checkDue']
        row['checkHistory'][0]['retryAfter'] = 700
        self.assertIsNone(a.due_choice([row],now+699))
        self.assertIs(a.due_choice([row],now+700),row)
        self.assertEqual(row['advisorPath'],a.path('X'))

    def test_handoff_retains_rate_limits_without_importing_prior_candidates(self):
        from brain_v5_session import worker
        from brain_check_queue import seconds, queued
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            api = worker(folder)
            event = dict(at='2026-03-01T00:59:00Z', kind='advisor', response={'body':''},
                         retryAfter=240, status=429)
            row = dict(id='sample', alpha='X', checkHistory=[event],
                       admission=dict(coexistenceChecked=True, status='pending'))
            api.save('results-state.json', [row,dict(id='other')])
            api.save('checkpoint.json', dict(phase='running', inflight=['unfinished']))
            with self.assertRaisesRegex(ValueError,'still active'):
                api.previous_checks(folder)
            api.save('checkpoint.json', dict(phase='paused', inflight=[]))
            carried = api.previous_checks(folder)
            now = seconds(event['at'])
            self.assertEqual(api.resume_check_time(carried), now + 240)
            self.assertEqual(len(carried),1)
            self.assertFalse(queued(carried[0]))
            api.PREVIOUS_REVIEWS = carried
            with patch.object(api.time, 'time', return_value=now + 2):
                self.assertEqual(api.check_health([])['recentStarts'],1)
                self.assertEqual(api.check_health([])['newLimit'],2)

    def test_deferred_reads_retain_their_cooldown_without_reopening_candidates(self):
        from brain_v5_session import worker
        from brain_check_queue import seconds,queued
        import json
        with TemporaryDirectory() as folder:
            root=Path(folder)
            home=root/'previous'
            home.mkdir()
            api=worker(home)
            api.save('checkpoint.json',dict(phase='paused',inflight=[]))
            api.save('results-state.json',[])
            api.save('slot-allocation.json',dict(recoverTrials=['old']))
            late=root/'old'/'late'
            late.mkdir(parents=True)
            at='2026-03-01T00:14:00Z'
            row=dict(id='past',alpha='X',admission=dict(status='pending',coexistenceChecked=True),
                     checkHistory=[dict(at=at,kind='advisor',status=429,retryAfter=120)])
            (late/'reviews.json').write_text(json.dumps({'X':row}),encoding='utf8')
            inherited=api.previous_checks(home)
            self.assertEqual(api.resume_check_time(inherited),seconds(at)+120)
            self.assertFalse(queued(inherited[0]))
            self.assertEqual(api.previous_checks(home,['old']),[])

    def test_prior_audit_outage_blocks_refill_and_checkpoint_together(self):
        from brain_v5_session import worker
        from datetime import datetime
        now = datetime.fromisoformat('2026-03-01T01:00:00Z').timestamp()
        with TemporaryDirectory() as folder:
            api = worker(Path(folder))
            events = []
            for minute in (42,50,59):
                raw = dict(self.single(),at=f'2026-03-01T00:{minute}:00Z',body='')
                events.append(dict(at=raw['at'],response=raw,kind='advisor',status=200))
            api.PREVIOUS_REVIEWS = [dict(id='earlier',alpha='X',checkHistory=events)]
            with (patch.object(api.time,'time',return_value=now),
                  patch.object(api,'load',return_value={'slots':8}),
                  patch.object(api,'dispatch_queue') as proposed):
                self.assertTrue(api.check_health([])['pauseSimulations'])
                api.fill_slots([],None,None,8,now+1200)
                proposed.assert_not_called()
                api.PREVIOUS_REVIEWS = []
                self.assertFalse(api.check_health([])['pauseSimulations'])


class Ledger(unittest.TestCase):
    def test_reference_groups_use_launch_ids_and_only_measured_candidates(self):
        from brain_v5_ledger import source_outcomes
        def item(key, ref):
            return dict(id=key, alpha=key, state='complete', role='candidate', dispatch={'status':201},
                        detail={'is':{'checks':[]}}, referenceId=ref)
        a = dict(item('a','restudied'), admission={'status':'rejected','pairs':[
            dict(against='original',allowed=False),dict(against='other',allowed=False)]})
        b = dict(item('b','trial'), admission={'status':'admitted'}, economicReview={'retain':True})
        c = dict(item('c',None), admission={'status':'economic_rejected'})
        rows = [a,b,c,dict(b,role='control'),dict(b,dispatch={'status':429}),dict(c,state='running')]
        with patch('brain_consultant.decision',return_value='passed'):
            g = source_outcomes(rows,dict(submitted=[],reserve=['original']),
                                {'restudied':'original'},[dict(alpha='b')])
        self.assertEqual(dict(g['inBank']), dict(measured=1,simulation=1,conflictWithReference=1))
        self.assertEqual(dict(g['outside']), dict(measured=1,simulation=1,coexistence=1,retained=1,added=1))
        self.assertEqual(dict(g['unspecified']), dict(measured=1,simulation=1,coexistence=1))

    def test_hourly_count(self):
        from datetime import datetime, timezone, timedelta
        from brain_v5_ledger import windows
        start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        end = start + timedelta(minutes=64)
        records = [dict(alpha=str(i), at=(start+timedelta(minutes=i)).isoformat())
                   for i in (0, 57, 60, 63, 64)]
        a, b = windows(start, end, records)
        self.assertEqual((a['ids'], b['ids']), (['0', '57'], ['60', '63']))
        self.assertEqual((a['seconds'], b['seconds']), (3600, 240))

    def test_twenty_minute_blocks_include_empty_and_tail(self):
        from brain_v5_ledger import cohorts, time_of
        a, b = time_of('2026-01-01T00:00:00Z'), time_of('2026-01-01T00:48:00Z')
        x = dict(alpha='X', at='2026-01-01T00:20:00Z', simulated=a.isoformat(), exceptions=0)
        rows = cohorts(a,b,[x],[{'dispatch':{'at':a.isoformat()}}],minutes=20)
        self.assertEqual([(w['added'],w['seconds'],w['carriedIn']) for w in rows],
                         [(0,1200,0),(1,1200,1),(0,480,0)])

    def test_repeats_account_for_handoff_and_cold_start(self):
        from brain_v5_ledger import repeats
        def trial(hour, name):
            begin = f'2026-01-01T{hour:02}:00:00Z'
            end = f'2026-01-01T{hour+1:02}:00:00Z'
            return dict(start=begin, asOf=end, additions=1, hours=[dict(seconds=3600,added=1)],
                        twentyMinutes=[dict(seconds=1200,added=i) for i in (1,0,0)],
                        products=[dict(alpha=name,formulaSettings=name,simulated=begin,at=begin)])
        a,b = trial(1,'a'),trial(3,'b')
        result = repeats([a,b],1)
        self.assertEqual(result['additions'],2)
        self.assertEqual(result['batches'][1]['gap'],3600)
        self.assertEqual(result['batches'][0]['emptyBlocks'],2)
        self.assertEqual(result['runsOnPace'],2)
        self.assertAlmostEqual(result['perHour'],2/3)
        with self.assertRaises(ValueError):
            repeats([a,trial(1,'c')],1)
        with self.assertRaises(ValueError):
            repeats([a,trial(2,'a')],1)
        collision = trial(2,'c')
        collision['products'][0]['formulaSettings']='a'
        with self.assertRaises(ValueError):
            repeats([a,collision],1)
        b['products'][0]['simulated']=a['start']
        with self.assertRaises(ValueError):
            repeats([a,b],1)

    def test_repeats_credit_late_readback_only_when_seen(self):
        from brain_v5_ledger import repeats
        def run(start,end):
            return dict(start='2026-01-01T'+start+'Z',asOf='2026-01-01T'+end+'Z',
                        products=[],additions=0,hours=[dict(seconds=2400,added=0)],twentyMinutes=[])
        a=run('01:00:00','01:40:00')
        b=run('01:45:00','02:25:00')
        receipt=dict(alpha='x',formulaSettings='f',simulated='2026-01-01T01:34:00Z',
                     at='2026-01-01T02:00:00Z')
        summary=repeats([a,b],1,late=[receipt])
        self.assertEqual((summary['additions'],summary['delayed']),(1,1))
        self.assertEqual([k['added']for k in summary['hours']],[0,1])
        self.assertEqual([k['added']for k in summary['twentyMinutes']],[0,0,0,1,0])
        self.assertEqual(summary['wallHoursOnPace'],0)
        self.assertEqual(summary['wallBlocksOnPace'],1)
        self.assertEqual([k['added']for k in summary['batches']],[0,0])
        self.assertAlmostEqual(summary['perHour'],60/85)
        for bad in [dict(receipt,simulated='2026-01-01T01:43:00Z'), dict(receipt,at=b['asOf']),
                    dict(receipt,at='2026-01-01T01:39:59Z'),dict(receipt,simulated='2025-12-20T01:20:00Z')]:
            with self.assertRaises(ValueError):
                repeats([a,b],1,late=[bad])
        for clash in [dict(receipt,alpha='y'),dict(receipt,formulaSettings='g')]:
            with self.assertRaises(ValueError):
                repeats([a,b],1,late=[receipt,clash])

    def test_asof_simulation_counts(self):
        from brain_v5_ledger import simulation_counts, time_of
        a, b = '2026-01-01T00:00:00Z', '2026-01-01T01:00:00Z'
        rows = [dict(dispatch=dict(status=201, at=t),state='complete',completedAt=end)
                for t,end in [(a,a),(a,b),(b,b)]]
        rows.append(dict(state='unconfirmed'))
        accepted, done = simulation_counts(rows, time_of(b))
        self.assertEqual((len(accepted),done), (2,1))
        with self.assertRaises(ValueError):
            simulation_counts(rows, time_of(a))

    def test_carryover(self):
        from datetime import datetime, timezone, timedelta
        from brain_v5_ledger import cohorts
        start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        middle = (start+timedelta(hours=1)).isoformat()
        end = start+timedelta(hours=2)
        product = dict(alpha='X', at=middle, simulated=start.isoformat(), exceptions=0)
        jobs = [{'dispatch': {'at': t}} for t in (start.isoformat(), middle)]
        a, b = cohorts(start, end, [product], jobs)
        self.assertEqual((a['accepted'], a['cohortAdded'], a['carriedOut'], a['added']), (1, 1, 1, 0))
        self.assertEqual((b['accepted'], b['cohortAdded'], b['carriedIn'], b['added']), (1, 0, 1, 1))
        self.assertEqual(b['withoutException'], 1)

    def proof(self):
        import brain_consultant as v4
        import brain_prod_check as pc
        checks = [dict(name=k, result='PASS') for k in v4.BASIC | {'LOW_2Y_SHARPE'}]
        settings = dict(v4.WINDOW, instrumentType='EQUITY', region='USA', delay=1, simulationMode='FULL')
        detail = {'id': 'X', 'type': 'REGULAR', 'settings': settings,
                  'is': dict(sharpe=2, fitness=1.2, turnover=.2, checks=checks)}
        value = dict(status=200, path=pc.endpoint('X'), body={'max': .51, 'schema': {'name': 'prodCorrelation'}})
        pairs = [dict(against='A', r=.45, days=800, allowed=True, group='submitted')]
        row = dict(alpha='X', detail=detail, prodCheck=value, request='expr',
                   researchEvidence=pc.local_evidence('X', checks, pairs, value),
                   reserveAdmission=dict(asOf='2026-01-01T01:00:00Z', submittedIds=['A'], report='r'))
        job = dict(row, state='complete', id='trial', simulation='sim', dispatch=dict(status=201, at='t'),
                   admission=dict(status='admitted'), checkHistory=[dict(response=value)], role='control',
                   family='study')
        report = dict(status='admitted', prodCheck=value, pairs=pairs, alpha='X')
        return row, job, report, lambda req: req, lambda _: 'expr'

    def test_accepts_new_control(self):
        from brain_v5_ledger import verify
        self.assertEqual(verify(*self.proof())['alpha'], 'X')

    def test_wrong_id(self):
        from brain_v5_ledger import verify
        p = self.proof()
        p[2]['prodCheck']['path'] = '/alphas/Y/correlations/prod'
        with self.assertRaises(ValueError):
            verify(*p)

    def test_no_historical_credit(self):
        from brain_v5_ledger import verify
        p = self.proof()
        p[1]['state'] = 'duplicate'
        with self.assertRaises(ValueError):
            verify(*p)

    def test_high_production_correlation(self):
        from brain_v5_ledger import verify
        p = self.proof()
        p[2]['prodCheck']['body']['max'] = .70
        p[0]['researchEvidence']['prodMax'] = .70
        with self.assertRaises(ValueError):
            verify(*p)

    def test_incomplete_pairs(self):
        from brain_v5_ledger import verify
        p = self.proof()
        p[2]['pairs'][0]['days'] = 499
        with self.assertRaises(ValueError):
            verify(*p)


if __name__ == '__main__':
    unittest.main()
