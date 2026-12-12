import copy
import unittest

from brain_idea_variants import holding, prepare, tenor


def parent(name, formula, state='running', **settings):
    request = dict(type='REGULAR', regular=formula,
                   settings=dict(language='FASTEXPR', neutralization='MARKET', decay=4) | settings)
    return dict(id=name, family='study', request=request, state=state, formula=formula)


def spread(n):
    return f'(implied_volatility_call_{n}-implied_volatility_put_{n})/implied_volatility_mean_{n}'


class TestScope(unittest.TestCase):
    def test_tenor_does_not_edit_event(self):
        event = 'a=implied_volatility_mean_20/implied_volatility_mean_120; '
        self.assertEqual(tenor(event + spread(120), 60), event + spread(60))

    def test_tenor_only_when_unambiguous(self):
        self.assertIsNone(tenor(spread(20) + '+' + spread(60), 30))
        self.assertIsNone(tenor(spread(120).replace('put_120', 'put_20'), 30))
        self.assertIsNone(tenor(spread(120).replace('mean_120', 'mean_1200'), 30))
        with self.assertRaises(ValueError):
            tenor(spread(20), 0)

    def test_recent_and_delayed(self):
        event = 's=ts_mean(x,20); '
        original = event + 'ts_mean(if_else(a,s,0),40);'
        prior = event + 'ts_delay(ts_mean(if_else(a,s,0),20),20);'
        self.assertEqual(holding(original, '21-40'), prior)
        self.assertEqual(holding(prior, '1-40'), original)
        self.assertEqual(holding(prior, '41-60'), prior.replace('),20);', '),40);'))

    def test_composite_signal_is_not_one_window(self):
        for expression in ['ts_mean(a,20)+ts_delay(ts_mean(x,20),20)', 'ts_mean(a,b,5)',
                           'ts_mean(x,w)', 'ts_delay(ts_mean(a,20),1)+ts_mean(b,10)']:
            self.assertIsNone(holding(expression, '1-30'))
        for window in ['0-20', '10-2', '1', '-1-10']:
            with self.assertRaises(ValueError):
                holding('ts_mean(x,3)', window)


class TestPreview(unittest.TestCase):
    def test_skips_own_keeps_current_changes_separate(self):
        a = parent('A', 'ts_mean(' + spread(20) + ',20)')
        prior = copy.deepcopy(a)
        r = prepare([a], ['A'], [20, 30], ['1-20', '21-40'], ['MARKET', 'SECTOR'])
        self.assertEqual(prior, a)
        self.assertFalse(r['seen'])
        self.assertEqual(len(r['preview']), 3)
        term, window, group = [v['draft'] for v in r['preview']]
        self.assertEqual(term['formula'], 'ts_mean(' + spread(30) + ',20)')
        self.assertEqual(window['formula'], 'ts_delay(ts_mean(' + spread(20) + ',20),20)')
        self.assertEqual(window['settings'], {})
        self.assertEqual(group['formula'], a['formula'])
        self.assertEqual(group['settings'], {'neutralization': 'SECTOR'})
        self.assertNotIn('prediction', term)

    def test_history_includes_inflight_and_rejected_attempts(self):
        a = parent('A', 'ts_mean(x,20)')
        b = parent('B', ' ts_mean(x, 40 ) ')
        c = parent('C', 'ts_mean(x,40)', 'failed')
        d = parent('D', 'ts_mean(x,30)', decay=8)
        result = prepare([a, b, c, d], ['A'], windows=['1-40', '1-30'])
        self.assertEqual(result['seen'][0]['prior'],
                         [dict(id='B', state='running'), dict(id='C', state='failed')])
        self.assertEqual(len(result['preview']), 1)
        self.assertEqual(result['preview'][0]['value'], '1-30')

    def test_equivalent_variants_of_siblings_share_one_row(self):
        a = parent('A', 'ts_mean(x,20)')
        b = parent('B', 'ts_mean(x,10)')
        r = prepare([a, b], ['A', 'B'], windows=['1-40'])
        self.assertEqual(len(r['preview']), 1)
        self.assertEqual(r['preview'][0]['alsoFrom'][0]['parent'], 'B')
        with self.assertRaises(ValueError):
            prepare([a], ['B'], windows=['1-40'])

    def test_limit_is_checked_after_adding_delay(self):
        a = parent('A', 'ts_mean(' + '+'.join(['x']*64) + ',20)')
        r = prepare([a], ['A'], windows=['1-30', '21-40'])
        self.assertEqual([x['operators'] for x in r['preview']], [64])
        self.assertEqual(r['skipped'][0]['operators'], 65)


if __name__ == '__main__':
    unittest.main()
