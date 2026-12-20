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
    def test_unmeasured_cross_source(self):
        from brain_v5_selection import combinations
        signals = {k: dict(formula='rank(close)') for k in 'abcde'}
        signals['d']['formula'] = 'rank('*60 + 'volume' + ')'*60
        items = list(combinations([['a'], ['b','c','d','e']], signals,
                                  {'a':3,'b':2,'c':1,'d':2,'e':2}, [dict(legs=['b','a'])], [.4]))
        self.assertEqual(items, [dict(id='a/e', legs=['a','e'], weight=.4)])

    def test_third_source(self):
        from brain_v5_selection import combinations
        signals = {k: dict(formula='rank(close)') for k in 'abc'}
        counts = {k:2 for k in signals}
        sets = [['a'], ['b'], ['c']]
        item, = combinations(sets, signals, counts, [dict(legs=['b','a'])], [.45,.33])
        self.assertEqual(item['confirm'], {'key':'c','weight':.33})
        with self.assertRaises(ValueError):
            list(combinations(sets, signals, counts, [], [.45]))
        with self.assertRaises(ValueError):
            list(combinations([['a'],['a']], signals, counts, [], [.4]))

    def test_spread(self):
        from brain_v5_selection import shortlist
        import numpy as np

        class Predictor:
            def forecast(self, items, blocks):
                return [dict(minN=3, max=r) for r in (.35,.4,.5,.55,.7,.61)]

            def estimate(self, item):
                return np.eye(6)[item['path']]

        specs = [dict(id=key, legs=list(key), path=i) for key,i in
                 [('ab',0), ('cd',0), ('ae',1), ('af',2), ('gh',3), ('ij',4)]]
        results = shortlist(Predictor(), specs, [], 8)
        self.assertEqual(results['belowLimit'], 5)
        self.assertEqual([x['id'] for x in results['candidates']], ['ab','ae','ij'])
        self.assertEqual(len(shortlist(Predictor(), specs, [], 1)['candidates']), 1)


class Panel(unittest.TestCase):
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


class Ledger(unittest.TestCase):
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
