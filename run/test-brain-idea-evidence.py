"""Offline evidence and timing tests. No account or operator catalog needed."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from brain_formula_preflight import operator_count
from brain_idea_evidence import compare_jobs, daily_bp, mean_spread, paired
from brain_idea_feedback import brief, feedback_entry, missing_guard_hint, read_feedback, recurring_guards
from brain_simulation_usage import in_flight_time


def version(name, returns, parent=None):
    return dict(id=name, family='idea', state='complete', parent=parent, prediction=name,
                detail={'id': name.upper(), 'settings': {'decay': 4}, 'regular': {'code': name},
                        'is': {'returns': returns, 'sharpe': 1, 'bookSize': 20000}})


def receipt(folder, name, amounts):
    data = [[f'2023-01-{i:02}', x] for i, x in enumerate(amounts, 1)]
    body = dict(schema=dict(name='daily-pnl'), records=data)
    path = folder / (name + '.json')
    path.write_text(json.dumps(dict(status=200, path=f'/alphas/{name}/recordsets/daily-pnl',
                                    body=body)), encoding='utf-8')
    return path


class PortfolioTests(unittest.TestCase):
    def test_common_days_scale_and_sharpe(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            receipt(folder, 'A', [-4, None, 12, 10])
            receipt(folder, 'B', [2, 40, 6, 4])
            result = compare_jobs(version('a', .1), version('b', .09, 'a'), [folder])
            daily = result['daily']
            self.assertTrue(result['isRegisteredParent'])
            self.assertEqual(daily['days'], 3)
            self.assertEqual(daily['excludedDays'], {'base': 0, 'new': 1})
            self.assertEqual(daily['base']['meanBp'], 3)
            self.assertEqual(daily['change']['meanBp'], -1)
            self.assertNotIn('interval95Bp', daily['change'])
            parts = daily['sharpeChange252']
            self.assertAlmostEqual(parts['mean'] + parts['volatility'], parts['total'])
            self.assertGreater(parts['total'], 0)
            self.assertIn('波动下降', result['comparison'])

    def test_identical_risk_and_flat_curve(self):
        x = pd.Series([1., -1., 3.], index=pd.date_range('2023-01-01', periods=3))
        self.assertEqual(paired(x, x+1)['sharpeChange252']['volatility'], 0.)
        self.assertNotIn('sharpeChange252', paired(x, x*0))
        self.assertEqual(mean_spread([.5]*30)['interval95Bp'], [.5, .5])
        with self.assertRaises(ValueError):
            paired(x, x.shift(4, freq='D'))

    def test_mismatched_receipt(self):
        with TemporaryDirectory() as tmp:
            path = receipt(Path(tmp), 'A', [2, 5])
            with self.assertRaisesRegex(ValueError, 'own daily'):
                daily_bp(path, 'B', 20000)

    def test_annual_scale_uses_prior_observations_only(self):
        idx = pd.date_range('2022-12-30', periods=4)
        x = pd.Series([0., 2., 1., 2.], index=idx)
        y = pd.Series([1., 5., 4., 20.], index=idx)
        info = paired(x, y)['priorRiskComparison']
        self.assertEqual(list(info['years']), ['2023'])
        self.assertEqual(info['years']['2023']['scaleBase'], 2.)
        self.assertEqual(info['meanBp'], 9.)

    def test_shared_missing_month_is_visible(self):
        x = pd.Series([1., -1.], index=pd.to_datetime(['2020-02-28', '2020-04-01']))
        self.assertEqual(paired(x, x)['monthsWithoutCommonData'], ['2020-03'])

    def test_unavailable_and_different_simulations(self):
        a, b = version('a', .1), version('b', .2)
        self.assertEqual(compare_jobs(a, b, [])['missingDailyPnl'], ['A', 'B'])
        b['detail']['settings']['decay'] = 7
        result = compare_jobs(a, b, [])
        self.assertEqual(result['settingChanges'], {'decay': [4, 7]})
        self.assertNotIn('daily', result)
        with self.assertRaises(ValueError):
            compare_jobs(a, a, [])
        with self.assertRaises(ValueError):
            compare_jobs(a, dict(b, state='running'), [])


def warned(code):
    return dict(id='warn', family='idea', state='complete', request=dict(regular=code),
                progress=dict(body=dict(status='WARNING', message='Incompatible unit for input of "add"',
                                        location=dict(type='UNITS', property='regular', start=0, end=len(code)),
                                        regular=code)))


class FeedbackTests(unittest.TestCase):
    def test_archive_prediction_checks_and_parent_change(self):
        a = version('a', .16)
        archive = dict(id='origin', family='idea', state='duplicate', duplicateOf='A', returnedDetail=a['detail'])
        b = version('b', .12, 'origin')
        b['admission'] = dict(status='rejected', pairs=[dict(allowed=False, against='z', r=.8)])
        c = version('c', .1, 'b')
        c['detail']['settings']['decay'] = 7
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / 'results-state.json'
            p.write_text(json.dumps([archive, b, c, dict(a, state='running')]), encoding='utf-8')
            out = brief(read_feedback(p, 'idea'))
            old, new, changed, pending = out['versions']
            self.assertEqual(old['source'], 'archived')
            self.assertEqual(new['changeVsParent']['returns'], -.04)
            self.assertEqual(new['conflicts'][0]['against'], 'z')
            self.assertEqual(out['predictions'][new['predictionIndex']], 'b')
            self.assertNotIn('changeVsParent', changed)
            self.assertNotIn('alpha', pending)

    def test_local_guard_suggestion_does_not_edit_request(self):
        job = warned('x=rank(close);if_else(is_nan(a+b+c),a+b+c,x)')
        prior = deepcopy(job)
        info = feedback_entry(Path('state.json'), 'idea', [job])['missingGuardSuggestions']['warn']
        code = job['request']['regular'].replace(info['before'], info['after'])
        self.assertEqual(code, 'x=rank(close);if_else(or(is_nan(a),or(is_nan(b),is_nan(c))),NaN,x)')
        self.assertEqual(info['operatorsAfter'], operator_count(code))
        self.assertEqual(job, prior)
        self.assertNotIn('missingGuardSuggestions', feedback_entry(Path('x'), 'other', [job]))

    def test_limit_and_unrelated_warning(self):
        job = warned('rank('*61+'if_else(is_nan(a+b)||is_nan(c),0,x)'+')'*61)
        self.assertFalse(missing_guard_hint(job)['withinLimit'])
        job['progress']['body']['status'] = 'COMPLETE'
        self.assertIsNone(missing_guard_hint(job))
        self.assertIsNone(missing_guard_hint(warned('rank(a+b)')))
        job = warned('is_nan(a+b)')
        job['request']['regular'] = 'is_nan(x+y)'
        self.assertIsNone(missing_guard_hint(job))

    def test_repeated_warning_before_registration(self):
        job = warned('if_else(is_nan(a+b),a+b,close)')
        draft = dict(id='draft', family='idea', formula='rank(if_else(is_nan(a+b),a+b,open))')
        rows = [draft, dict(draft, family='other'), dict(draft, formula='rank(close)')]
        suggestions = recurring_guards([job], rows)
        self.assertEqual(len(suggestions), 1)
        self.assertEqual(suggestions[0]['priorWarning'], 'warn')
        self.assertEqual(suggestions[0]['start'], 5)
        self.assertEqual(suggestions[0]['operatorsAfter'], operator_count(draft['formula']))
        self.assertIn('a+b', draft['formula'])

    def test_preview_excludes_same_batch_and_later_warnings(self):
        code = 'if_else(is_nan(a+b),a+b,open)'
        old, later = warned(code), warned(code)
        old['progress']['at'] = '2026-01-01T00:00:01Z'
        later['progress']['at'] = '2026-01-01T00:00:03Z'
        later['id'] = 'later'
        current = dict(warned(code), id='current', registeredAt='2026-01-01T00:00:02Z')
        draft = dict(id='current', family='idea', formula=code)
        hints = recurring_guards([old, current, later], [draft])
        self.assertEqual([h['priorWarning'] for h in hints], ['warn'])


def interval(name, start, end, status='COMPLETE'):
    def stamp(n):
        return f'2026-01-01T00:00:{n:02}+00:00'
    job = dict(id=name, simulation=name, dispatch=dict(status=201, at=stamp(start)), state='running')
    if end is not None:
        job.update(state='complete', progress=dict(at=stamp(end), body=dict(status=status)))
    return job


class IntervalTests(unittest.TestCase):
    def test_overlap_failure_gap_and_replay(self):
        a, b, c = interval('a', 0, 10), interval('b', 5, 12, 'FAIL'), interval('c', 15, 20, 'WARNING')
        b['family'], c['family'] = 'first', 'second'
        info = in_flight_time([a, b, a, c, dict(dispatch=dict(status=429))], 2)
        self.assertEqual(info['byConcurrencySeconds'], {0: 3, 1: 12, 2: 5})
        self.assertEqual(info['utilization'], .55)
        self.assertEqual(info['gaps'], [dict(after='b', before='c', seconds=3.)])
        self.assertEqual(info['accepted'], 3)
        self.assertEqual(info['gapSeconds'], {'changeFamily': 3.})
        with self.assertRaises(ValueError):
            in_flight_time([a, b], 1)

    def test_live_cutoff_and_missing_terminal(self):
        jobs = [interval('a', 0, 20), interval('b', 6, None), interval('c', 15, 30)]
        with self.assertRaises(ValueError):
            in_flight_time(jobs, 2)
        info = in_flight_time(jobs, 2, '2026-01-01T00:00:10Z')
        self.assertEqual(info['byConcurrencySeconds'], {1: 6, 2: 4})
        self.assertAlmostEqual(info['utilization'], .7)


if __name__ == '__main__':
    unittest.main()
