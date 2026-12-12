import unittest
from unittest.mock import patch

import pandas as pd

from brain_idea_contrast import contrast, expression, rewrite
from brain_idea_evidence import mean_spread


def job(name, code, *, delay=1):
    detail = {'id': name, 'regular': {'code': code}, 'settings': {'delay': delay},
              'is': {'returns': 0.1, 'sharpe': 1.5}, 'grade': 'GOOD'}
    return {'state': 'complete', 'id': name, 'detail': detail}


def curve(values, start='2019-01-01'):
    return pd.Series(values, index=pd.date_range(start, periods=len(values), freq='B'), dtype=float)


class ContrastTest(unittest.TestCase):
    def test_complete_tokens_not_substrings_or_cascades(self):
        edits = [(expression(a), expression(b)) for a, b in [('x', 'y'), ('y', 'w')]]
        code, counts = rewrite(expression('x+xx+x+y+"x"'), edits)
        self.assertEqual(code, expression('y+xx+y+w+"x"'))
        self.assertEqual(counts, [2, 1])
        self.assertEqual(rewrite(expression('x'), edits), (None, None))
        with self.assertRaises(ValueError):
            contrast([], [(' ', 'w')], [])

    def test_all_clauses_and_identical_settings_required(self):
        jobs = [job('a', 'x+y'), job('b', 'x-y'), job('c', 'w - z', delay=2),
                job('d', 'w + z'), job('e', 'x+y'), job('f', 'x-y+v'),
                {'state': 'failed', 'formula': 'w-z'}]
        result = contrast(jobs, [('x', 'w'), ('y', 'z')], [])
        self.assertEqual(result['unmatched'], ['b', 'f'])
        self.assertEqual(result['missingDaily'], ['a', 'd'])
        self.assertEqual(len(result['pairs']), 1)
        self.assertNotIn('equalPairs', result)

    @patch('brain_idea_contrast.observed_curve')
    def test_daily_differences_averaged_before_interval(self, read):
        jobs = [job('a', 'x+y'), job('b', 'x-y'), job('c', 'w+y'), job('d', 'w-y')]
        values = list(range(110))
        series = {'a': curve(values), 'b': curve(values, '2019-01-02'),
                  'c': curve([v * 2 for v in values]), 'd': curve([v * 2 for v in values])}
        read.side_effect = lambda detail, _: series[detail['id']]
        result = contrast(jobs, [('x', 'w')], [])
        summary = result['equalPairs']
        self.assertEqual(summary['days'], 109)
        self.assertEqual(summary['change60'], mean_spread([i + 1.5 for i in range(109)], 60))
        self.assertEqual(result['omitOnePairBp'], {'a': 56., 'b': 55.})
        self.assertEqual(result['sharedControls'], {})
        series['c'] = None
        partial = contrast(jobs, [('x', 'w')], [])
        self.assertEqual(partial['missingDaily'], ['c'])
        self.assertIn('daily', partial['pairs'][1])
        self.assertNotIn('equalPairs', partial)

    @patch('brain_idea_contrast.observed_curve')
    def test_shared_control_has_one_row_per_day(self, read):
        jobs = [job('a', 'x+y'), job('b', 'y+x'), job('c', 'w+w')]
        read.side_effect = lambda detail, _: curve([1., 2., 3.]) + (detail['id'] == 'c')
        result = contrast(jobs, [('x', 'w'), ('y', 'w')], [])
        self.assertEqual(result['sharedControls'], {'c': 2})
        self.assertEqual(result['equalPairs']['days'], 3)
        self.assertEqual(result['equalPairs']['change60']['meanBp'], 1.)


if __name__ == '__main__':
    unittest.main()
