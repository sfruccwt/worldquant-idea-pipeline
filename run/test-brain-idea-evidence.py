"""Offline evidence and timing tests. No account or operator catalog needed."""
from copy import deepcopy
from itertools import combinations
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from brain_formula_preflight import operator_count
from brain_idea_evidence import (compare_basket, compare_jobs, daily_bp, mean_spread, origins,
                                 pending_coexistence, simultaneous_bound, reference_correlations,
                                 paired, prior_exposure, prior_book, compare_inventory, concurrent_conflicts,
                                 field_usage, split_by_fields, swap_effect, admission_sensitivity,
                                 opposing_weights, decompose_change, admission_basis,
                                 personal_pool, portfolio_increment, basket_increments, fitness_room, admission_stress)
from brain_idea_feedback import (brief, feedback_entry, missing_guard_hint, read_feedback,
                                 history_concentrations, recurring_guards, sign_comparisons, masked_event_hints,
                                 linked_sign_controls, opposite_group_hints, event_rank_hints,
                                 hold_period_controls, raw_bucket_previews)
from brain_simulation_usage import in_flight_time


def version(name, returns, parent=None):
    return dict(id=name, family='idea', state='complete', parent=parent, prediction=name,
                detail={'id': name.upper(), 'settings': {'decay': 4}, 'regular': {'code': name},
                        'is': {'returns': returns, 'sharpe': 1, 'bookSize': 20000}})


class PendingCoexistenceTests(unittest.TestCase):
    def job(self,name,sharpe):
        row = version(name,.1)
        row['admission'] = dict(status='pending',coexistenceChecked=True)
        row['detail']['is'].update(startDate='2014-01-01',sharpe=sharpe)
        row['detail']['settings'].update(instrumentType='EQUITY', region='USA',universe='TOP3000',
                                       delay=1,startDate='2014-01-01',endDate='2023-12-31',simulationMode='FULL')
        return row

    def test_bound_requires_all_pairs_and_can_skip_the_first_version(self):
        self.assertEqual(simultaneous_bound([],[]),[])
        self.assertEqual(simultaneous_bound(list('abcd'),[('a','b'),('a','d')]),list('bcd'))
        self.assertEqual(simultaneous_bound(list('abc'),[('a','b'),('b','c'),('a','c')]),['a'])

    def test_bound_returns_first_maximum_for_every_five_version_conflict_pattern(self):
        names = list('cebad')
        pairs = list(combinations(names, 2))
        choices = [(list(group), set(combinations(group, 2)))
                   for n in range(len(names), 0, -1) for group in combinations(names, n)]
        for mask in range(1 << len(pairs)):
            conflicts = {pair for i, pair in enumerate(pairs) if mask & (1 << i)}
            expected = next(group for group, links in choices if conflicts.isdisjoint(links))
            self.assertEqual(simultaneous_bound(names, conflicts), expected, mask)

    def test_pair_specific_windows_align_by_date_and_keep_missing_references_unknown(self):
        days = pd.bdate_range('2019-01-01',periods=1200)
        raw = pd.Series(np.sin(np.arange(len(days))),index=days)
        target = raw.drop(days[50:95]).iloc[::-1]
        panel = pd.DataFrame(dict(a=raw.shift(1),b=raw.loc[days[350]:]*-3,
                                  c=raw.rolling(3).mean(),flat=0.,missing=np.nan)).iloc[:-10]
        expected = panel.iloc[:,:3].corrwith(target)
        actual = reference_correlations(target,panel)
        self.assertEqual(actual.index.tolist(),panel.columns.tolist())
        np.testing.assert_allclose(actual.iloc[:3],expected,atol=1e-12)
        self.assertTrue(actual.iloc[3:].isna().all())

    @patch('brain_idea_evidence.observed_curve')
    def test_two_windows_and_one_order_for_the_sharpe_exception(self,read):
        a,b,c = self.job('a',2),self.job('b',2),self.job('c',2.2)
        b['admission']['status']='deferred'
        raw = pd.Series(np.tile([1.,-1.],900),index=pd.date_range('2017-01-01',periods=1800,freq='B'))
        changed = raw.where(raw.index.year>=2020,-raw)
        read.side_effect = lambda d,_: changed if d['id']=='B' else raw
        report = pending_coexistence([c,b,a],[])
        self.assertEqual(report['full']['upperBound'],3)
        self.assertEqual(report['recent']['conflicts'],1)
        self.assertEqual(report['both']['optimisticExample'],['b','c'])
        c['detail']['settings']['universe']='OTHER'
        self.assertEqual(pending_coexistence([a,b,c],[])['both']['upperBound'],1)

    @patch('brain_idea_evidence.observed_curve')
    def test_category_counts_respect_conflicts_and_only_use_effective_simulation_labels(self,read):
        jobs = [self.job(k,2) for k in 'abcdef']
        for job,labels in zip(jobs,['AB','AB','A','C','ABC','D']):
            job['detail']['is']['checks'] = [
                dict(name='MATCHES_PYRAMID',result='PASS',pyramids=[dict(name=k) for k in labels])]
        jobs[-1]['detail']['is']['checks'][0]['effective'] = 0
        raw = pd.Series(np.tile([1.,-1.],300),index=pd.bdate_range('2020-01-02',periods=600))
        read.side_effect = lambda d,_: -raw if d['id']=='C' else raw
        result = pending_coexistence(jobs,[])['simulationPyramids']
        self.assertEqual(set(result),{'A','B','C'})
        self.assertEqual((result['A']['candidates'],result['B']['candidates']), (3,2))
        self.assertEqual(result['C']['candidates'],1)
        self.assertEqual(result['A']['both']['optimisticExample'],['a','c'])
        self.assertEqual(result['B']['both']['upperBound'],1)
        self.assertEqual(result['B']['full']['upperBound'],1)
        read.side_effect = lambda d,_: None if d['id']=='B' else raw
        result = pending_coexistence(jobs,[])['simulationPyramids']
        self.assertEqual((result['B']['both']['upperBound'],result['B']['both']['unknown']), (2,1))

    @patch('brain_idea_evidence.observed_curve')
    def test_pending_pairs_keep_their_own_dates_and_distinct_ends(self,read):
        jobs = [self.job(k,2) for k in 'abcd']
        raw = pd.Series(np.tile([1.,-1.],251),index=pd.bdate_range('2021-01-01',periods=502))
        curves = dict(A=raw.iloc[1:],B=raw.iloc[:-1],C=raw.iloc[3:],D=raw*0)
        read.side_effect = lambda d,_: curves[d['id']]
        result = pending_coexistence(jobs,[])
        for key in ('full','recent','both'):
            self.assertEqual((result[key]['conflicts'],result[key]['unknown']), (1,5))
        jobs[1]['detail']['settings']['endDate']='2023-06-30'
        result = pending_coexistence(jobs,[])
        self.assertEqual(result['recent']['unknown'],6)
        self.assertEqual(result['both']['conflicts'],1)
        read.side_effect = lambda d,_: None
        self.assertEqual(pending_coexistence(jobs,[])['both']['unknown'],6)

    @patch('brain_idea_evidence.inventory_curves')
    @patch('brain_idea_evidence.observed_curve')
    def test_basket_report_excludes_unknown_pairs_and_follows_the_frozen_roster(self,read,inventory):
        jobs = [self.job(k, 2) for k in 'abcdef']
        jobs[-1]['admission'] = dict(status='rejected', pairs=[dict(group='submitted', against='old'),
                                                              dict(group='reserve', against='unused')])
        dates = pd.bdate_range('2019-01-01','2023-12-31')
        rng = np.random.default_rng(15)
        a,b,pool = [pd.Series(rng.normal(size=len(dates)), index=dates) for _ in range(3)]
        series = dict(A=a, B=a*2, C=b, D=None, E=b.iloc[-200:])
        read.side_effect = lambda detail,_: series[detail['id']]
        inventory.return_value = {'old':pool}
        report = pending_coexistence(jobs, [], reference='f', output=Path('out'))
        inventory.assert_called_once_with({}, {'old'}, Path('out'), [])
        result = report['basketChanges']
        baskets = {tuple(r['versions']):r for r in result['rows']}
        self.assertEqual(set(baskets), {('a',), ('b',), ('c',), ('e',), ('a','c'), ('b','c')})
        self.assertEqual(result['excludedUnknownPairs'], 7)
        self.assertIsNone(baskets['e',]['priorVolatility'])
        self.assertAlmostEqual(baskets['a','c']['deltaSharpe'], baskets['b','c']['deltaSharpe'])
        self.assertEqual(baskets['a','c']['requiredOrder'], [])
        jobs[1]['detail']['is']['sharpe'] = 2.25
        directed = pending_coexistence(jobs, [], reference='f', output=Path('out'))
        triple = next(r for r in directed['basketChanges']['rows'] if len(r['versions']) == 3)
        self.assertEqual(triple['requiredOrder'], [('a','b')])
        self.assertGreater(report['both']['upperBound'], 2)
        with self.assertRaises(ValueError):
            pending_coexistence(jobs, [], reference='missing', output=Path('out'))
        jobs[-1]['admission']['pairs'][0]['against'] = 'A'
        with self.assertRaises(ValueError):
            pending_coexistence(jobs, [], reference='f', output=Path('out'))

    @patch('brain_idea_evidence.observed_curve')
    def test_local_waiting_and_reuse_are_not_extra_candidates(self,read):
        a,b,c,d,e = [self.job(k,2) for k in 'abcde']
        e['detail']['id']='A'
        d['admission']['coexistenceChecked']=False
        c['admission']['status']='rejected'
        read.side_effect=lambda detail,_: None if detail['id']=='B' else pd.Series([1.,2.])
        result=pending_coexistence([a,b,c,d,e],[])
        self.assertEqual((result['waiting'],result['distinct'],result['pairs']),(3,2,1))
        self.assertEqual(result['missingDaily'],['b'])
        self.assertEqual(result['both']['unknown'],1)
        self.assertEqual(result['both']['upperBound'],2)
        read.side_effect=lambda *_: pd.Series(np.arange(499.),index=pd.date_range('2020-01-01',periods=499))
        self.assertEqual(pending_coexistence([a,b],[])['full']['unknown'],1)


class FitnessTests(unittest.TestCase):
    def test_turnover_floor_and_missing_measurements(self):
        m=dict(sharpe=2,returns=.08,turnover=.40,checks=[
            dict(name='LOW_FITNESS',limit=1,result='FAIL')])
        info=fitness_room(m)
        self.assertAlmostEqual(info['turnoverAtLimit'],.32)
        self.assertAlmostEqual(info['returnsAtLimit'],.1)
        self.assertAlmostEqual(info['sharpeAtLimit'],np.sqrt(5))
        self.assertAlmostEqual(info['atTurnoverFloor'],1.6)
        self.assertEqual(info['verdict'],'FAIL')
        floor=fitness_room(dict(m,turnover=.08,returns=.015))
        self.assertIsNone(floor['turnoverAtLimit'])
        self.assertEqual(floor['atTurnoverFloor'],floor['implied'])
        for changes in [dict(checks=[]),dict(returns=-.03),dict(turnover=None),dict(sharpe=0)]:
            self.assertIsNone(fitness_room({**m,**changes}))

    def test_multiplicative_changes_even_without_daily_pnl(self):
        a,b=version('a',.1),version('b',.08)
        for job,s,t in [(a,1.8,.5),(b,1.6,.1)]:
            job['detail']['is'].update(sharpe=s,turnover=t,checks=[dict(name='LOW_FITNESS',limit=1)])
        result=compare_jobs(a,b,[])
        ratio=result['fitnessRatio']
        self.assertEqual(ratio['turnover'],2)
        self.assertAlmostEqual(ratio['combined'],ratio['sharpe']*ratio['returns']*ratio['turnover'])
        self.assertIn('missingDailyPnl',result)
        b['detail']['settings']['decay']=1
        self.assertNotIn('fitnessRatio',compare_jobs(a,b,[]))


class MaskedEventTests(unittest.TestCase):
    def test_fixed_product_can_reverse_the_other_comparison(self):
        code = 'a=returns; v=if_else(and(e*x>0,and(a*x<0,abs(a)<abs(x))),e,0); ts_mean(v,7)'
        positive = dict(id='pos',formula=code,settings={'decay':0})
        negative = dict(positive,id='neg',formula=code.replace('e*x>0','e * x < 0'))
        self.assertEqual(linked_sign_controls([negative,positive]),[
            dict(positive='pos',negative='neg',changed='e*x>0',fixed='a*x<0',
                 impliedPositive='e*a<0',impliedNegative='e*a>0')])
        self.assertFalse(linked_sign_controls([positive,dict(negative,settings={'decay':1})]))
        self.assertFalse(linked_sign_controls([positive,dict(negative,formula=negative['formula']+'+1')]))
        self.assertFalse(linked_sign_controls([positive]))
        self.assertEqual(positive['formula'],code)

    def test_sign_implication_requires_both_strict_tests_in_the_same_branch(self):
        def hints(held):
            return linked_sign_controls([dict(id=s,formula=f'if_else(and(x*e{s}0,{held}),e,0)')
                                         for s in ('>','<')])
        row, = hints('x*a>0')
        self.assertEqual((row['impliedPositive'],row['impliedNegative']),('e*a>0','e*a<0'))
        for held in ('or(x*a>0,r>0)', 'x*a>=0', 'x*a>0.2','e*a>0','b*a>0','x*x>0',
                     'if_else(x*a>0,p,q)', 'x*(a+y)>0','x*a>0==flag'):
            self.assertEqual(hints(held),[],held)

    def test_opposite_peer_filter_keeps_recipient_in_the_input_series(self):
        code = ('c=group_rank(cap,industry); x=returns; '
                'm=if_else(c < 0.5,group_mean(if_else(c>=0.5,x,NaN),1,industry),'
                'group_mean(if_else(c<0.5,x,NaN),1,industry)); x-m')
        row = dict(id='cross',formula=code)
        hint, = opposite_group_hints([row])
        self.assertEqual(row['formula'],code)
        self.assertEqual(hint['after'],'if_else(c<0.5,group_mean(x,if_else(c>=0.5,1,0),industry),'
                                      'group_mean(x,if_else(c<0.5,1,0),industry))')
        self.assertEqual(hint['operatorsAfter'], operator_count(code))
        self.assertTrue(hint['proposedFormula'].endswith('; x-m'))
        self.assertFalse(opposite_group_hints([dict(row,formula=hint['proposedFormula'])]))
        for part,replace in [('c>=0.5','c>0.5'), ('c>=0.5','c<0.5'), ('c>=0.5','c>=0.7'),
                             (',x,NaN',',y,NaN'), ('NaN','0'), ('1,industry','1,sector'),
                             ('1,industry','cap,industry'), ('c < 0.5','a < 0.5')]:
            new = code.replace(part,replace,1)
            self.assertFalse(opposite_group_hints([dict(row,formula=new)]),new)

    def test_zero_outside_event_is_only_a_preview(self):
        code=('w = volume >= adv20; t = if_else(w, (vwap-close)/vwap, NaN); '
              'e=if_else(and(w, t*(open-close)>=0),if_else(z>0,2*t,t),0); ts_mean(e,5)')
        draft={'id':'draft','formula':code}
        hint,=masked_event_hints([draft])
        self.assertEqual(draft['formula'],code)
        self.assertEqual(hint['after'],'if_else(w,if_else(t*(open-close)<0,0,if_else(z>0,2*t,t)),0)')
        self.assertEqual(hint['operatorsAfter'],operator_count(code))
        self.assertEqual(masked_event_hints([{'id':'nested','formula':hint['proposedFormula']}]),[])

    def test_other_conditions_or_intentional_missing_outputs_are_not_changed(self):
        code='t=if_else(event,close,NaN);if_else(and(event,t*open<=0),t,0)'
        hint,=masked_event_hints([dict(id='a',formula=code)])
        self.assertEqual(hint['after'],'if_else(event,if_else(t*open>0,0,t),0)')
        for original,changed in [('and(event','and(another'),('NaN','0'),(',t,0)',',t,NaN)'),
                                 ('t*open','other*open'),('and(','or('),('<=0','<0')]:
            self.assertFalse(masked_event_hints([dict(id='b',formula=code.replace(original,changed))]))

    def test_event_rank_keeps_non_events_out_of_the_rank_population(self):
        from brain_formula_preflight import operator_count
        code=('a = rank(if_else(e != 0, abs(e), NaN)); '
              'v=if_else(and(e*x>0,and(w==0,a<0.5)),e,0);ts_decay_linear(v,6)')
        draft=dict(id='v',formula=code)
        hint,=event_rank_hints([draft])
        self.assertEqual(draft['formula'],code)
        self.assertEqual(hint['after'],'ar=rank(if_else(e != 0, abs(e), NaN)); a=if_else(e==0,0,ar)')
        self.assertEqual(hint['operatorsAfter'],operator_count(code)+2)
        self.assertTrue(hint['withinLimit'])
        self.assertFalse(event_rank_hints([dict(draft, formula=hint['proposedFormula'])]))
        heavy=code.replace('a<0.5','a>=.5')+'+close'*(64-operator_count(code))
        self.assertEqual(operator_count(heavy),64)
        self.assertFalse(event_rank_hints([dict(draft,formula=heavy)])[0]['withinLimit'])

    def test_event_rank_does_not_change_other_uses_or_intentional_missingness(self):
        code='a=rank(if_else(e!=0,abs(e),NaN));if_else(and(x>0,a>=0.5),e,0)'
        self.assertEqual(len(event_rank_hints([dict(id='a',formula=code)])),1)
        for old,new in [('e!=0','g!=0'),('NaN','0'),('NaN))','NaN)+1)'),('a=','ar=x;a='),
                        ('and(','or('),(',e,0)',',x,0)'),(',e,0)',',e,NaN)'),('x>0','a>0'),
                        ('a>=0.5','b>=0.5'),('a>=0.5','x*a>=0.5')]:
            version=code.replace(old,new)
            self.assertFalse(event_rank_hints([dict(id='v',formula=version)]), version)

    def test_event_horizon_counts_nonzero_events_instead_of_weighted_values(self):
        source = ('s = ts_decay_linear(v, 7); if_else(ts_count_nans(g, 33)==0, '
                  'trade_when(or(v!=0,s==0),s,-1),NaN)')
        draft = dict(id='v', formula=source)
        [controls] = hold_period_controls([draft])
        self.assertEqual(draft['formula'], source)
        self.assertEqual(controls['days'], 7)
        self.assertEqual(controls['eventOnly']['proposedFormula'],
                         's=ts_decay_linear(v,7);held_event=v!=0;'
                         'if_else(ts_count_nans(g,33)==0,trade_when(held_event,s,-1),NaN)')
        self.assertIn('if_else(ts_sum(if_else(held_event,1,0),7)>0,trade_when(held_event,s,-1),0)',
                      controls['eventWindow']['proposedFormula'])
        for key in ('eventOnly','eventWindow'):
            self.assertFalse(hold_period_controls([dict(draft,formula=controls[key]['proposedFormula'])]))
        for old,new in [('or(v!=0','or(raw!=0'),('s==0','s<0'),('trade_when','if_else'),
                        ('s =','held_event=g;s ='),(',NaN)',',0)'),('-1)','exit)'),
                        ('-1),NaN)','-1)+v,NaN)')]:
            self.assertFalse(hold_period_controls([dict(draft,formula=source.replace(old,new))]))

    def test_explicit_event_window_precedes_grouping_and_removes_unused_mean(self):
        code = ('a=ts_mean(flow,5);on=or(flow!=0,a==0);h=trade_when(on,flow,-1);'
                'p=if_else(ts_count_nans(x,10)==0,h,NaN);group_mean(p,1,industry)')
        [hint] = hold_period_controls([dict(id='v',formula=code)])
        self.assertEqual(hint['eventWindow']['proposedFormula'],
                         'on=flow!=0;h=if_else(ts_sum(if_else(on,1,0),5)>0,trade_when(on,flow,-1),0);'
                         'p=if_else(ts_count_nans(x,10)==0,h,NaN);group_mean(p,1,industry)')
        self.assertNotIn('ts_mean', hint['eventOnly']['proposedFormula'])

    def test_nested_reduction_is_held_fixed_and_operator_headroom_is_reported(self):
        from brain_formula_preflight import operator_count
        nested = 'trade_when(or(on,h*t<0),if_else(on,a,0.5*h),-1)'
        code = ('a=ts_mean(v,7);on=or(v!=0,a==0);h=trade_when(on,a,-1);'
                f'if_else(ts_count_nans(g,33)==0,{nested},NaN)')
        code += '+close' * (64 - operator_count(code))
        [hint] = hold_period_controls([dict(id='v',formula=code)])
        self.assertIn(nested, hint['eventOnly']['proposedFormula'])
        self.assertTrue(hint['eventOnly']['withinLimit'])
        self.assertFalse(hint['eventWindow']['withinLimit'])
        self.assertEqual(hint['eventWindow']['operatorsAfter'], 66)
        self.assertEqual(hint['boundedHold']['operatorsAfter'],64)
        self.assertIn('h=add(ts_backfill(if_else(on,a,NaN),7),0,filter=true);',
                      hint['boundedHold']['proposedFormula'])
        for name in ('eventWindow','boundedHold'):
            self.assertIn('multiply(h,trade_when(or(on,h*t<0),if_else(on,1,0.5),-1),filter=true)',
                          hint[name]['proposedFormula'])

    def test_expiry_preserves_zero_release_and_skips_nonproportional_moves(self):
        source = ('a=ts_decay_linear(v,7);on=or(v!=0,a==0);h=trade_when(on,a,-1);'
                  'if_else(ts_count_nans(g,33)==0,trade_when(or(on,days_from_last_change(h)==1),'
                  'if_else(on,a,0),-1),NaN)')
        [hint] = hold_period_controls([dict(id='v',formula=source)])
        self.assertIn('if_else(on,1,0)',hint['eventWindow']['proposedFormula'])
        self.assertNotIn('boundedHold',hint)
        self.assertFalse(hold_period_controls([dict(id='v',formula=source.replace(',a,0)',',a,v)'))]))


@patch('brain_formula_preflight.field_types',return_value={'close':'MATRIX','cap':'MATRIX'})
class BucketPreviewTests(unittest.TestCase):
    code = 'group_rank(adv20, bucket(close, buckets="5,10,20"))'

    def test_one_group_per_unmeasured_field_and_breakpoint_set(self, fields):
        drafts = [dict(id='a',formula=self.code),dict(id='b',formula=self.code.replace(' ','')+'+close'),
                  dict(id='c',formula=self.code.replace('close','cap')),
                  dict(id='d',formula=self.code.replace('5,10','1,2'))]
        before = deepcopy(drafts)
        groups = raw_bucket_previews([],drafts)
        self.assertEqual([g['proposals'] for g in groups],[['a','b'],['c'],['d']])
        self.assertEqual(drafts,before)
        for input in ('rank(close)','volume/adv20','a+b','normalized'):
            self.assertFalse(raw_bucket_previews([], [dict(id='e',formula=self.code.replace('close',input))]))

    def test_measured_history_and_compiler_conflicts_are_separate(self, fields):
        draft = dict(id='a',formula=self.code)
        success = dict(id='b',state='complete',detail={'id':'A'},request={'regular':self.code})
        failed = dict(id='c',formula=self.code,state='failed',progress={'body':{
            'message':'Incompatible unit for input of "group_rank" at index 1, expected "Unit[Group:1]"'}})
        self.assertFalse(raw_bucket_previews([success],[draft]))
        group, = raw_bucket_previews([failed,success],[draft])
        self.assertEqual(group['measured'],['b'])
        self.assertEqual(group['groupTypeErrors'],['c'])
        other = dict(failed, settings={'unitHandling':'OFF'})
        self.assertFalse(raw_bucket_previews([other,success],[draft]))
        unrelated = dict(failed, progress={'body':{'message':'Incompatible unit for input of "min" at index 1'}})
        group, = raw_bucket_previews([unrelated],[draft])
        self.assertEqual(group['groupTypeErrors'],[])


class PortfolioIncrementTests(unittest.TestCase):
    def setUp(self):
        self.days = pd.bdate_range('2019-01-01', '2023-12-31')
        rng = np.random.default_rng(22)
        frame = pd.DataFrame(rng.normal(size=(len(self.days), 2)), index=self.days)
        centered = frame - frame.groupby(self.days.year).transform('mean')
        self.pool = centered[0] + .08
        self.candidate = centered[1].copy()
        self.candidate.loc['2019'] += .9

    def test_joint_additions_preserve_member_dates_and_original_weights(self):
        base = [self.pool, self.pool.shift(1) * 5]
        extra = dict(a=self.candidate, b=self.pool.shift(2).iloc[40:] * 7, c=self.candidate.iloc[-270:])
        groups = [['a'], ['b', 'a'], ['c'], ['b']]
        end = '2023-09-15'
        observed = basket_increments(base, extra, groups, end)
        self.assertEqual([r['versions'] for r in observed], groups)
        self.assertGreater(observed[0]['days'], observed[1]['days'])
        self.assertIsNone(observed[2]['deltaSharpe'])
        for row in (observed[0], observed[1], observed[3]):
            frame = pd.concat(base + [extra[k] for k in row['versions']], axis=1).dropna().loc[:end]
            recent = frame.loc[frame.index > pd.Timestamp(end) - pd.DateOffset(years=4)]
            pieces = [part / frame.loc[frame.index.year < year].std()
                      for year,part in list(frame.groupby(frame.index.year))[1:]]
            for part,metric,count in [(frame/frame.std(), 'deltaSharpe', 'days'),
                                      (recent/recent.std(), 'recentFourYears', 'recentDays'),
                                      (pd.concat(pieces), 'priorVolatility', 'priorDays')]:
                old = part.iloc[:, :len(base)].mean(axis=1)
                new = part.mean(axis=1)
                expected = (new.mean()/new.std() - old.mean()/old.std()) * np.sqrt(252)
                self.assertAlmostEqual(row[metric], expected, places=11)
                self.assertEqual(row[count], len(part))
                if len(row['versions']) > 1 and metric == 'priorVolatility':
                    for j,name in enumerate(row['versions']):
                        remaining = part.iloc[:, list(range(len(base))) + [len(base)+1-j]].mean(axis=1)
                        contribution = (new.mean()/new.std() - remaining.mean()/remaining.std()) * np.sqrt(252)
                        self.assertAlmostEqual(row['priorMarginal'][name], contribution, places=11)
        self.assertNotAlmostEqual(observed[1]['priorMarginal']['b'],
                                  observed[1]['priorVolatility']-observed[0]['priorVolatility'], places=7)

    def test_subset_with_no_remaining_risk_has_no_measurable_marginal(self):
        candidates = dict(hedge=-self.pool, alternative=self.candidate)
        [row] = basket_increments([self.pool], candidates, [['alternative', 'hedge']], '2023-12-31')
        self.assertIsNone(row['priorMarginal']['alternative'])
        self.assertIsNotNone(row['priorMarginal']['hedge'])
        self.assertIsNone(row['sameRisk'])

    def test_one_unit_does_not_reward_multiple_copies_or_scale_a_cancelled_mix(self):
        candidates = dict(a=self.candidate, copy=3*self.candidate, opposite=-self.candidate)
        one, pair, zero = basket_increments([self.pool], candidates,
                                             [['a'], ['copy', 'a'], ['a', 'opposite']], '2023-12-31')
        self.assertNotIn('sameRisk', one)
        self.assertNotAlmostEqual(pair['priorVolatility'], one['priorVolatility'])
        self.assertAlmostEqual(pair['sameRisk']['oneUnit'], one['priorVolatility'])
        self.assertAlmostEqual(pair['sameRisk']['vsBetterSingle'], 0.)
        self.assertAlmostEqual(zero['priorVolatility'], 0.)
        self.assertIsNone(zero['sameRisk'])

    def test_one_unit_uses_only_pre_year_joint_risk_and_the_same_calendar(self):
        rng = np.random.default_rng(991)
        frame = pd.DataFrame(rng.normal(size=(len(self.days), 3)), index=self.days, columns=list('abc'))
        frame -= frame.groupby(frame.index.year).transform('mean')
        frame += .1
        frame.loc['2022', 'c'] += frame.loc['2022', 'b'] * 3
        frame.loc['2020', 'a'] = np.nan
        both, three = basket_increments([self.pool], frame, [['b', 'c'], ['c', 'b', 'a']], '2023-12-31')
        self.assertGreater(both['priorDays'], three['priorDays'])
        for row in (both, three):
            panel = frame[row['versions']].dropna().assign(pool=self.pool)
            plans = []
            for year, part in list(panel.groupby(panel.index.year))[1:]:
                past = panel.loc[panel.index.year < year]
                risk = past.std()
                scale = (past[row['versions']] / risk[row['versions']]).sum(axis=1).std()
                values = part / risk
                mix = values[row['versions']].sum(axis=1) / scale
                plans.append(values[row['versions']].assign(mix=mix).add(values.pool, axis=0)
                             .assign(before=values.pool))
            choices = pd.concat(plans)
            scores = choices.mean() / choices.std() * np.sqrt(252)
            best = scores[row['versions']].idxmax()
            control = row['sameRisk']
            self.assertEqual(control['bestSingle'], best)
            self.assertAlmostEqual(control['oneUnit'], scores.mix - scores.before, places=11)
            self.assertAlmostEqual(control['bestSingleDelta'], scores[best] - scores.before, places=11)
            self.assertAlmostEqual(control['vsBetterSingle'], scores.mix - scores[best], places=11)
            self.assertGreater(control['vsBetterSingle'], 0.)

    def test_joint_additions_skip_zero_prior_risk_only_in_the_affected_basket(self):
        changed = self.candidate.copy()
        changed.loc['2019'] = 0
        candidates = dict(stable=self.candidate, later=changed, flat=self.pool * 0)
        first,second,empty = basket_increments([self.pool], candidates, [['stable'], ['later'], ['flat']],
                                               '2023-12-31')
        single = portfolio_increment(changed, [self.pool], '2023-12-31')
        self.assertEqual(first['priorDays']-second['priorDays'], len(changed.loc['2020']))
        self.assertAlmostEqual(second['priorVolatility'], single['priorVolatility']['deltaSharpe'])
        self.assertIsNone(empty['deltaSharpe'])
        self.assertIsNone(empty['priorVolatility'])
        self.assertEqual(basket_increments([self.pool], {}, [], '2023-12-31'), [])
        with self.assertRaises(ValueError):
            basket_increments([self.pool], candidates, [['later', 'later']], '2023-12-31')

    def test_increment_uses_same_dates_and_flags_year_dependence(self):
        changed = self.candidate.drop(self.days[100])
        result = portfolio_increment(changed, [self.pool], '2023-12-31')
        self.assertEqual(result['days'], len(self.days)-1)
        self.assertEqual(result['baseSize'], 1)
        self.assertGreater(result['deltaSharpe'], 0)
        self.assertIn('2019', result['omitYear']['signChanges'])
        self.assertLess(result['recentFourYears'], 0)
        self.assertAlmostEqual(result['meanContribution'] + result['volatilityContribution'],
                               result['deltaSharpe'])
        self.assertAlmostEqual(result['priorVolatility']['sameDates'], result['recentFourYears'])
        self.assertAlmostEqual(result['omitYear']['deltaSharpe']['2019'], result['recentFourYears'])
        self.assertEqual(len(result['omitQuarter']['deltaSharpe']), 20)

    def test_break_even_sharpe_keeps_the_actual_weight_and_uses_the_whole_pool(self):
        other = self.pool.shift(6).fillna(0.)
        refs = [self.pool,other]
        changed = self.candidate - .4*self.pool
        info = portfolio_increment(changed, refs, '2023-12-31')
        for result in (info,info['priorVolatility']):
            risk = result['additionRisk']
            self.assertAlmostEqual(result['deltaSharpe'],risk['candidateRiskOverTotal'] *
                                   (risk['candidateSharpe']-risk['breakEvenSharpe']))
        pool = sum(x/x.std() for x in refs)/len(refs)
        risk = info['additionRisk']
        self.assertAlmostEqual(risk['correlationWithPool'],changed.corr(pool))
        self.assertLess(risk['correlationWithPool'],0)
        self.assertGreater(risk['breakEvenSharpe'],0)
        needed = (changed-changed.mean())/changed.std()+risk['breakEvenSharpe']/np.sqrt(252)
        combined = (2*pool+needed)/3
        self.assertAlmostEqual(combined.mean()/combined.std()*np.sqrt(252),risk['poolSharpe'])

    def test_whole_month_without_common_returns_and_separate_risk_weight_effects(self):
        missing = self.days[(self.days.year == 2020) & (self.days.month == 3)]
        candidate = self.candidate.drop(missing)
        candidate.loc['2021'] *= 4.
        ref = self.pool.copy()
        ref.loc['2022'] *= 2.
        r = portfolio_increment(candidate, [ref, self.pool], '2023-12-31')
        self.assertEqual(r['missingMonths'], ['2020-03'])
        prior = r['priorVolatility']
        panel = pd.concat([ref, self.pool, candidate], axis=1).dropna()
        fixed = panel.loc['2020':]
        fixed = fixed / fixed.std()
        historical = pd.concat([panel.loc[str(year)] / panel.loc[:str(year-1)].std()
                                for year in range(2020, 2024)])
        self.assertEqual(prior['days'], len(fixed))
        self.assertTrue(historical.index.equals(fixed.index))

        def sharpe(x):
            return x.mean() / x.std() * np.sqrt(252)

        for key, pool, extra in [('sameDates',fixed,fixed), ('deltaSharpe',historical,historical),
                                 ('poolOnly',historical,fixed), ('candidateOnly',fixed,historical)]:
            mixed = pd.concat([pool.iloc[:, :2], extra.iloc[:, 2]], axis=1)
            self.assertAlmostEqual(prior[key], sharpe(mixed.mean(axis=1)) - sharpe(pool.iloc[:, :2].mean(axis=1)))
        self.assertAlmostEqual(prior['poolEffect'] + prior['candidateEffect'],
                               prior['deltaSharpe'] - prior['sameDates'])
        self.assertAlmostEqual(prior['poolEffect'] - prior['candidateEffect'],
                               prior['poolOnly'] - prior['candidateOnly'])

    def test_flat_candidate_on_later_dates_has_no_fixed_risk_comparison(self):
        candidate = self.candidate.copy()
        candidate.loc['2020':] = 0.
        r = portfolio_increment(candidate, [self.pool], '2023-12-31')
        self.assertEqual(r['missingMonths'], [])
        self.assertAlmostEqual(r['priorVolatility']['deltaSharpe'],0)
        self.assertIsNone(r['priorVolatility']['additionRisk'])
        self.assertIsNone(r['priorVolatility']['sameDates'])
        self.assertNotIn('candidateEffect', r['priorVolatility'])

    def test_scale_invariance_and_short_windows(self):
        result = portfolio_increment(self.pool*2, [self.pool], '2020-12-31')
        self.assertAlmostEqual(result['deltaSharpe'], 0)
        self.assertEqual(result['omitYear']['insufficient'], ['2019','2020'])
        self.assertNotIn('priorVolatility', result)
        with self.assertRaisesRegex(ValueError, '500'):
            portfolio_increment(self.pool, [self.pool], '2019-12-31')

    def test_unaligned_histories_are_joined_before_reestimating_each_quarter(self):
        from brain_consultant import portfolio_change
        second = self.pool.shift(4).dropna()
        third = self.candidate.iloc[:-12].drop(self.days[30])
        candidate = self.candidate.add(self.pool.shift(2)).dropna()
        refs = [self.pool, second, third]
        result = portfolio_increment(candidate, refs, '2023-12-31')
        base = portfolio_change(candidate, refs)
        self.assertEqual(result['days'], base['commonDays'])
        self.assertAlmostEqual(result['deltaSharpe'], base['deltaSharpe'])
        for quarter, delta in result['omitQuarter']['deltaSharpe'].items():
            def retain(series):
                return series[series.index.to_period('Q') != pd.Period(quarter)]
            expected = portfolio_change(retain(candidate), [retain(s) for s in refs])
            self.assertAlmostEqual(delta, expected['deltaSharpe'], places=10)

    def test_submitted_only_and_recorded_delta_check(self):
        job = version('a', .1)
        job['detail']['settings']['endDate'] = '2023-12-31'
        job['admission'] = dict(status='admitted', pairs=[
            dict(against='P', group='submitted'), dict(against='R', group='reserve')])
        with patch('brain_idea_evidence.inventory_curves',
                   return_value={'A': self.candidate, 'P': self.pool}) as inventory:
            result = personal_pool([job], [], Path('.'), [])[0]
            self.assertEqual(inventory.call_args.args[1], {'P'})
            self.assertEqual(result['baseSize'], 1)
            job['admission']['consultantProfile'] = dict(baseSize=1, commonDays=result['days'],
                                                        deltaSharpe=result['deltaSharpe']+.01)
            with self.assertRaisesRegex(ValueError, 'reproduce'):
                personal_pool([job], ['a'], Path('.'), [])


class AdmissionSensitivityTests(unittest.TestCase):
    def test_named_rejection_keeps_only_the_binding_dates_and_rechecks_other_names(self):
        dates=pd.bdate_range('2019-01-02',periods=1000)
        x=pd.Series([-1.,1.]*500,index=dates)
        y=pd.Series([1.,1.,-1.,-1.]*150,index=dates[-600:])
        x.iloc[-2]=y.iloc[-2]=45.
        job=version('a',.10)
        p=dict(against='B',group='submitted',start=y.index[0].date().isoformat(),
               end=y.index[-1].date().isoformat(),days=600,r=x.corr(y),comparable=False,
               candidateSharpe=1.9,counterpartSharpe=2.,allowed=False)
        self.assertGreater(p['r'],.70)
        job['admission']=dict(status='rejected',pairs=[p])
        self.assertFalse(admission_stress([job],[],Path('.'),[]))
        with patch('brain_idea_evidence.inventory_curves',return_value=dict(A=x,B=y)):
            result,=admission_stress([job],['a'],Path('.'),[])
        self.assertEqual(result['admission'],'rejected')
        self.assertEqual(result['blockedBy'],['B'])
        self.assertEqual(result['aboveLimitByException'],0)
        self.assertEqual(result['omitDay']['periods'],600)
        self.assertEqual(result['omitDay']['stillBlocked'],599)
        day,=result['omitDay']['cleared']
        self.assertEqual(day['period'],str(y.index[-2].date()))
        self.assertAlmostEqual(day['r'],x.corr(y.drop(y.index[-2])))
        self.assertEqual(result['omitQuarter']['periods'],len(y.index.to_period('Q').unique()))
        job['admission']['pairs'].append(dict(p,against='C',r=1.))
        blocked=admission_sensitivity(job,dict(A=x,B=y,C=x))
        self.assertEqual(blocked['omitDay']['cleared'],[])
        job['admission'].pop('pairs')
        with self.assertRaisesRegex(ValueError,'recorded comparisons'):
            personal_pool([job],['a'],Path('.'),[])

    def test_exception_direction_and_common_calendar(self):
        dates = pd.bdate_range('2020-01-02', periods=800)
        x = pd.Series([-1., 1.] * 400, index=dates)
        y = x.copy()
        y.iloc[0] = 40.
        y = y.drop(dates[250])
        job = version('a', .10)
        p = dict(r=x.corr(y), start='2020-01-02', end=str(dates[-1].date()), days=799,
                 comparable=True, candidateSharpe=1., counterpartSharpe=1.2, allowed=True)
        job['admission'] = dict(status='admitted', pairs=[dict(p, against='B', group='submitted'),
                                                          dict(p, against='C', group='reserve')])
        curves = dict(A=x, B=y, C=y)
        result = admission_sensitivity(job, curves)
        self.assertEqual(result['exempt'], 1)
        self.assertEqual(result['nearest']['against'], 'B')
        self.assertEqual([r['period'] for r in result['omitDay']['blocked']], ['2020-01-02'])
        self.assertEqual([r['period'] for r in result['omitQuarter']['blocked']], ['2020Q1'])
        self.assertAlmostEqual(result['omitQuarter']['blocked'][0]['r'], 1.)
        self.assertEqual(result['omitDay']['blocked'][0]['conflicts'], 1)
        job['admission']['pairs'][0]['candidateSharpe'] = 1.4
        self.assertEqual(admission_sensitivity(job, curves)['exempt'], 2)
        with self.assertRaisesRegex(ValueError, 'reproduce'):
            admission_sensitivity(job, dict(A=x, B=y.iloc[1:], C=y))

    def test_recorded_comparisons_preserve_direction_and_count_each_version_once(self):
        def admission(name, pairs):
            return dict(id=name, alpha=name, admission=dict(status='admitted', pairs=pairs))

        near = dict(against='old', group='reserve', r=.82, comparable=True,
                    candidateSharpe=2.17, counterpartSharpe=2.39, allowed=True)
        lower = dict(near, against='prior', group='submitted', counterpartSharpe=1.9)
        z = admission_basis([admission('low', [dict(near, r=.6999)]), admission('peer', [near]),
                             admission('new', [lower]), admission('both', [near, lower]),
                             admission('unclear', [dict(near, group='submitted')]), admission('missing', []),
                             dict(id='rejected', admission={'status': 'rejected'})])
        self.assertEqual(z['counts'], dict(belowLimit=1, higherReserve=1, higherCandidate=1, both=1, incomplete=2))
        checked = z['versions'][3]['exceptions']
        self.assertAlmostEqual(checked[0]['margin'], .003)
        self.assertTrue(checked[0]['oneStepSensitive'])
        self.assertFalse(checked[1]['oneStepSensitive'])

    def test_incomplete_comparisons_are_not_passes(self):
        x = pd.Series([1., -1.] * 250, index=pd.bdate_range('2020-01-01', periods=500))
        y = x.shift(1, fill_value=-1.)
        job = version('a', .10)
        job['admission'] = dict(status='admitted', pairs=[dict(against='B', group='reserve',
            r=x.corr(y), start='2020-01-01', end=str(x.index[-1].date()), days=500,
            comparable=False, candidateSharpe=1., counterpartSharpe=1.2, allowed=True)])
        result = admission_sensitivity(job, dict(A=x, B=y))
        self.assertEqual(len(result['omitDay']['insufficient']), 500)
        self.assertEqual(result['omitDay']['blocked'], [])
        self.assertEqual(result['omitQuarter']['periods'], len(result['omitQuarter']['insufficient']))


def receipt(folder, name, amounts):
    data = [[f'2023-01-{i:02}', x] for i, x in enumerate(amounts, 1)]
    body = dict(schema=dict(name='daily-pnl'), records=data)
    path = folder / (name + '.json')
    path.write_text(json.dumps(dict(status=200, path=f'/alphas/{name}/recordsets/daily-pnl',
                                    body=body)), encoding='utf-8')
    return path


class CrossIdeaTests(unittest.TestCase):
    def test_field_usage_separates_request_rejection_failure_and_admission(self):
        base = dict(openingSource='enhancementTodo', formula='close', request={'regular': 'call_20-put_20'})
        measured = dict(state='complete', simulation='done', detail={'grade': 'EXCELLENT'})
        rows = [dict(base, id='d', state='duplicate'), dict(base, id='r', state='rejected'),
                dict(base, id='x', simulation='failed', state='failed'),
                dict(base, id='p', simulation='pending', state='running'),
                dict(base, id='a', **measured, admission={'status': 'admitted'}),
                dict(base, id='b', **measured, admission={'status': 'rejected'}),
                dict(base, id='c', **measured, admission={'status': 'pending'})]
        usage = field_usage(rows, ['call_', 'put_'])
        self.assertEqual(usage['groups'], [dict(
            source='enhancementTodo', fields='withAll', registered=7, duplicates=1,
            requestRejected=1, accepted=5, failed=1, completed=3,
            excellentOrSpectacular=3, admissionRejected=1, admitted=1)])

    def test_field_usage_keeps_sources_apart_and_uses_measured_code(self):
        row = dict(id='a', state='complete', simulation='s', formula='call_1-put_1',
                   detail={'grade': 'GOOD', 'regular': {'code': 'call_1-close'}})
        groups = field_usage([dict(row, openingSource=s) for s in ('existingAlpha', 'autonomous')],
                             ['call_', 'put_'])['groups']
        self.assertEqual([(g['source'], g['fields'], g['excellentOrSpectacular']) for g in groups],
                         [('existingAlpha', 'remaining', 0), ('autonomous', 'remaining', 0)])

    def test_consultant_acceptance_and_reuse_do_not_depend_on_grades(self):
        import brain_consultant as v4
        from brain_idea_feedback import hypothesis_groups, matched_receipt
        labels = [dict(name=name, result='PASS') for name in v4.MANDATORY | {'LOW_2Y_SHARPE'}]
        complete = version('signal', .05)
        detail = complete['detail']
        detail.update(type='REGULAR', grade=None, settings=dict(v4.WINDOW, region='USA',
                      instrumentType='EQUITY', delay=1, simulationMode='FULL'))
        detail['is']['checks'] = labels
        complete.update(admission={'status':'admitted',
                                   'fullCheck':dict(status=200, body={'is':{'checks':labels}})},
                        dispatch={'status':201})
        archived = dict(complete, id='local', state='duplicate', dispatch=None,
                        admission={'status':'deferred'})
        reused = dict(complete, id='reused', state='platform_reused', admission={'status':'pending'})
        rows = [complete, archived, reused]
        group = field_usage(rows, ['signal'])['groups'][0]
        self.assertEqual(group['accepted'], 2)
        self.assertEqual(group['consultant'], dict(new=1, archived=2, simulationPassed=3,
                         completeCheckPassed=1, pending=1, deferred=1))
        self.assertEqual(group['admitted'], 1)
        self.assertFalse(matched_receipt(dict(reused, admission=None)))
        self.assertFalse(matched_receipt(dict(reused, state='receipt_mismatch')))
        versions = hypothesis_groups(rows, [complete])[0]['versions']
        self.assertEqual([v.get('source') for v in versions], [None, 'archived', 'archived'])
        self.assertTrue(all(v['alpha']==detail['id'] for v in versions))

    def test_direct_fields_exclude_local_names_functions_and_labels(self):
        codes = {'x': 'a=call_20; a-put_30', 'y': 'put_x=close; put_x*call_20',
                 'z': 'put_function(call_20)', 'w': 'call_20+group_rank(close,industry)',
                 'v': 'if_else(tag=="put_30",call_20,0)'}
        details = {k: {'regular': {'code': code}} for k, code in codes.items()}
        groups = split_by_fields(details, list(codes), ['call_', 'put_'])
        self.assertEqual(groups, {'withAll': ['x'], 'remaining': ['y', 'z', 'w', 'v']})
        with self.assertRaisesRegex(ValueError, 'each group'):
            split_by_fields(details, list(codes), ['call_'])
        with self.assertRaisesRegex(ValueError, 'missing measured'):
            split_by_fields({'z': {}}, ['z'], ['call_'])

    def test_sole_concurrent_conflict_requires_same_earlier_peers(self):
        a, b = version('a', .1), version('b', .2)
        for job in (a, b):
            job.update(registeredAt='2026-12-01T02:00:00Z', completedAt='2026-12-01T02:02:00Z',
                       prediction='persistent')
        old = dict(against='P', allowed=True)
        a['admission'] = dict(status='admitted', pairs=[old])
        b['admission'] = dict(status='rejected', pairs=[old, dict(against='A', allowed=False, r=.86)])
        row, = concurrent_conflicts([b, a])
        self.assertEqual((row['admitted'], row['blocked'], row['priorRosterCount']), ('a', 'b', 1))
        self.assertEqual(row['blockedReturns'], .2)
        for allowed in (True, False):
            other = deepcopy(b)
            other['admission']['pairs'].append(dict(against='Q', allowed=allowed))
            self.assertEqual(concurrent_conflicts([a, other]), [])
        self.assertEqual(concurrent_conflicts([a, dict(b, registeredAt='2026-12-01T10:03:10+08:00')]), [])
        self.assertEqual(concurrent_conflicts([a, dict(b, prediction='different')]), [])

    def test_swap_uses_both_sharpe_directions_and_keeps_other_blockers(self):
        base, alt, admitted, better, blocked, extra, missing = [version(k, .1) for k in 'abcdefg']
        for row in (alt, admitted, better, blocked, extra, missing):
            row['detail']['settings'].update(instrumentType='EQUITY', region='USA', delay=1,
                universe='TOP3000', startDate='2019-01-01', endDate='2023-12-31',
                testPeriod='P1Y', simulationMode='FULL')
            row['detail']['is'].update(startDate='2019-01-01', sharpe=2.3)
            row['admission'] = dict(status='rejected', pairs=[
                dict(against='A', group='reserve', r=.81, allowed=False)])
        admitted['admission'] = dict(status='admitted', pairs=[
            dict(against='A', group='reserve', r=.53, allowed=True)])
        alt['detail']['is']['sharpe'] = 2.52
        better['detail']['is']['sharpe'] = 2.8
        blocked['detail']['is']['sharpe'] = 2.29
        extra['admission']['pairs'].append(dict(against='X', group='submitted', r=.8, allowed=False))
        sample = pd.Series(range(500), index=pd.date_range('2019-01-01', periods=500))
        curves = {key: sample for key in 'bcdef'}
        curves['g'] = sample.iloc[1:]
        jobs = [base, alt, admitted, better, blocked, extra, missing]
        report = swap_effect(base, alt, jobs, curves)
        self.assertEqual(report['compared'], 3)
        self.assertEqual(report['unavailable'], ['g'])
        self.assertEqual([v['version'] for v in report['wouldBlock']], ['c'])
        self.assertEqual([v['version'] for v in report['wouldClear']], ['d', 'e'])
        curves['b'] = None
        self.assertEqual(swap_effect(base, alt, jobs, curves)['unavailable'], list('cdeg'))

    def test_past_mix_matches_fluctuations_without_choosing_high_mean(self):
        dates = pd.date_range('2020-12-28', periods=7)
        x = pd.DataFrame({'a': [1., 0., -1., 2., 4., 6., 8.],
                          'b': [10., 9., 11., 12., 14., 16., 18.]}, index=dates)
        y = .75 * x.a + .25 * x.b + 4
        y.iloc[-1] += 12
        report = prior_book(y, x)
        self.assertEqual(report['days'], 3)
        self.assertAlmostEqual(report['years']['2021']['weights']['a'], .75, places=5)
        self.assertAlmostEqual(report['remaining']['meanBp'], 8., places=5)
        limited = prior_book(2*x.a - x.b, x)
        self.assertAlmostEqual(limited['years']['2021']['weights']['a'], 1.)
        self.assertEqual(prior_book(y.iloc[:4], x.iloc[:4])['years'], {})

    def test_admission_freezes_roster_including_earlier_receipt_names(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp)
            bank = output / 'alpha-submit-ready-40-20261121'
            folder = bank / 'daily-pnl'
            folder.mkdir(parents=True)
            prior, benefit, outside, goal = [version(s, .1) for s in ('p', 'b', 'x', 'y')]
            listed = {'body': {'results': [prior['detail']]}}
            (bank / 'submitted-current.json').write_text(json.dumps(listed), encoding='utf8')
            (bank / 'representatives.json').write_text(json.dumps([benefit, outside]), encoding='utf8')
            goal['admission'] = {'pairs': [{'against': 'P', 'group': 'submitted'},
                                            {'against': 'B', 'group': 'reserve'}]}
            jobs = [goal, prior]
            receipt(folder, 'P', [1, 2, 4]).rename(bank / 'P-daily-pnl.json')
            receipt(folder, 'Y', [2, 3, 4])
            with self.assertRaisesRegex(ValueError, 'daily PnL: B'):
                compare_inventory(jobs, ['y'], 'y', output, [])
            receipt(folder, 'B', [2, 2, 1])
            report = compare_inventory(jobs, ['y'], 'y', output, [])
            self.assertEqual(report['roster'], {'P': 'submitted', 'B': 'reserve'})
            self.assertEqual(report['equalBook']['days'], 3)
            self.assertAlmostEqual(report['equalBook']['base']['meanBp'], 1.)
            split = compare_inventory(jobs, ['y'], 'y', output, [], ['p'])['fieldComparison']
            self.assertEqual(split['withAll']['members'], ['P'])
            self.assertEqual(split['remaining']['members'], ['B'])
            with self.assertRaisesRegex(ValueError, 'already counted'):
                compare_inventory(jobs, ['p'], 'y', output, [])
            with self.assertRaisesRegex(ValueError, 'recorded admission'):
                compare_inventory(jobs, ['y'], 'p', output, [])

    def test_same_returns_preserve_distinct_checks_and_reject_a_shorter_calendar(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            jobs = [version(name, .1) for name in ('a', 'b', 'c', 'd', 'e')]
            jobs[0]['progress'] = {'body': {'status': 'WARNING'}}
            jobs[0]['admission'] = {'status': 'rejected'}
            jobs[1].update(family='other', admission={'alpha': 'B', 'status': 'admitted'})
            receipt(folder, 'A', [2, 4, 6])
            receipt(folder, 'B', [2, 4, 6])
            receipt(folder, 'C', [2, 4])
            receipt(folder, 'D', [4, 8, 12])
            state = folder / 'results-state.json'
            state.write_text(json.dumps(jobs), encoding='utf-8')
            report = origins(state, [folder])
            self.assertEqual(report['admitted'], 1)
            info = report['sameDailyPnl']
            self.assertEqual((info['observed'], info['missing']), (4, 1))
            pair, = info['groups']
            self.assertEqual([v['admission'] for v in pair['versions']], ['rejected', 'admitted'])
            self.assertEqual(pair['versions'][0]['status'], 'WARNING')

    def test_identical_prior_curve_uses_exact_replica_then_preserves_new_differences(self):
        idx = pd.date_range('2020-12-29', periods=5)
        y = pd.Series([.1, .2, .8, 2., 3.], index=idx)
        past = y.to_frame('control')
        self.assertEqual(prior_exposure(y, past)['remaining']['meanBp'], 0.)
        changed = y.copy()
        changed.iloc[-1] += 1.
        self.assertEqual(prior_exposure(changed, past)['remaining']['meanBp'], .5)

    def test_parent_chain_including_another_directory_and_an_external_alpha(self):
        with TemporaryDirectory() as tmp:
            state, foreign = [Path(tmp) / k for k in ('main.json', 'other.json')]
            root = dict(version('seed', .1), role='control', alpha='SEED')
            parent = dict(version('intermediate', .1, 'SEED'), alpha='B')
            foreign.write_text(json.dumps([root, parent]), encoding='utf-8')
            leaf = dict(version('production', .1, 'intermediate'), enhancementTodoSource=str(foreign),
                        admission={'status': 'admitted', 'alpha': 'LEAF'})
            external = dict(version('other', .1, 'OLD'), startingAlpha='OLD',
                            admission={'status': 'admitted', 'alpha': 'X'})
            state.write_text(json.dumps([version('seed', .1), leaf, external]), encoding='utf-8')
            report = origins(state)
            self.assertEqual(report['admitted'], 2)
            group, = report['roots']
            self.assertEqual((group['state'], group['role']), (str(foreign), 'control'))
            self.assertEqual([p['version'] for p in group['members'][0]['parents']], ['intermediate', 'seed'])
            self.assertEqual(report['outside'][0]['externalAlpha'], 'OLD')

    def test_admitted_control_retains_rejected_candidate_and_unmeasured_sibling(self):
        a = dict(version('up', .02), prediction='up stronger', role='candidate', test='up',
                 admission={'status': 'rejected', 'reason': 'limit'})
        b = dict(version('flat', .04), prediction='up stronger', role='control', test='flat',
                 admission={'status': 'admitted', 'alpha': 'FLAT'})
        c = dict(version('down', .03), prediction='up stronger', role='control', state='duplicate',
                 duplicateOf='UP')
        with TemporaryDirectory() as tmp:
            state = Path(tmp) / 'state.json'
            state.write_text(json.dumps([a, b, c, dict(a, id='foreign', family='other'),
                                         dict(a, id='later', prediction='different')]), encoding='utf8')
            group, = origins(state)['admittedHypotheses']
        self.assertEqual(group['prediction'], 'up stronger')
        left, right, reused = group['versions']
        self.assertEqual((left['role'], left['returns'], left['admission']['reason']), ('candidate', .02, 'limit'))
        self.assertEqual((right['role'], right['test'], right['admission']['status']), ('control', 'flat', 'admitted'))
        self.assertEqual(reused['duplicateOf'], 'UP')
        self.assertNotIn('returns', reused)

    def test_prior_slopes_do_not_learn_the_later_return_or_copy_an_intercept(self):
        dates = pd.date_range('2020-12-28', periods=7)
        x = pd.DataFrame({'a': [1., 0., -1., 2., 4., 6., 8.],
                          'b': [0., -1., 1., 2., 4., 6., 8.]}, index=dates)
        y = 3 + 2*x.a - x.b
        y.iloc[-1] += 9
        report = prior_exposure(y, x)
        self.assertEqual(report['days'], 3)
        self.assertAlmostEqual(report['years']['2021']['slopes']['a'], 2.)
        self.assertAlmostEqual(report['years']['2021']['slopes']['b'], -1.)
        self.assertAlmostEqual(report['fittedMeanBp'], 6.)
        self.assertAlmostEqual(report['remaining']['meanBp'], 6.)
        self.assertEqual(prior_exposure(y, x.assign(c=x.b))['years'], {})

    def test_complementary_tilts_cancel_in_average_not_in_each_book(self):
        dates = pd.date_range('2021-12-28', periods=8)
        base = pd.Series([-1., 1., -1., 1.] * 2, index=dates)
        tilt = pd.Series([-1., -1., 1., 1.] * 2, index=dates)
        controls = base.to_frame('original')
        first, second = base + tilt, base - tilt
        result = opposing_weights(first, second, controls)
        self.assertAlmostEqual(result['correlation'], 0.)
        self.assertAlmostEqual(result['varianceShareOfAverage'], .5)
        self.assertAlmostEqual(result['halfDifference']['dailySdBp'], tilt.std())
        self.assertAlmostEqual(result['remainingCorrelation'], -1.)
        self.assertEqual(result['remainingDays'], 4)
        self.assertAlmostEqual(result['priorHalfDifference']['remaining']['meanBp'], 0.)
        other = opposing_weights(base, base, controls)
        self.assertNotIn('remainingCorrelation', other)
        self.assertEqual(other['halfDifference']['dailySdBp'], 0.)

    def test_two_book_reconstruction_holds_last_year_weights_fixed(self):
        dates = pd.date_range('2021-12-28', periods=8)
        x = pd.DataFrame({'core': [-1., 1., -1., 1.] * 2,
                          'rare': [-1., -1., 1., 1.] * 2}, index=dates)
        y = .96 * x.core + .04 * x.rare
        y.iloc[4:] = x.rare.iloc[4:] + 2.
        result = prior_book(y, x)
        self.assertAlmostEqual(result['years']['2022']['weights']['core'], .96)
        self.assertAlmostEqual(result['remaining']['meanBp'], 2.)
        self.assertLess(result['correlation'], .1)

    def test_two_book_reconstruction_is_fully_invested_with_no_short_weights(self):
        dates = pd.date_range('2021-12-28', periods=8)
        x = pd.DataFrame({'core': [-1., 1., -1., 1.] * 2,
                          'rare': [-1., -1., 1., 1.] * 2}, index=dates)
        for first, second in [('core', 'rare'), ('rare', 'core')]:
            result = prior_book(2. * x[first] - x[second], x)
            self.assertEqual(result['years']['2022']['weights'], {first: 1.})
        tied = prior_book(x.core, x.assign(rare=x.core))
        self.assertEqual(tied['years']['2022']['weights'], {'core': .5, 'rare': .5})

    def test_decompose_change_with_correlated_controls_preserves_intercept(self):
        dates = pd.date_range('2021-12-28', periods=8)
        x = pd.Series([-1., 1., -1., 1., 0., 2., 0., 2.], index=dates, name='parent')
        y = pd.Series([-1., -1., 1., 1., 3., 3., 5., 5.], index=dates)
        controls = (x + y).to_frame('related')
        target = 2. * x + .5 * y + 3.
        r = decompose_change(target, x, controls)
        self.assertEqual(r['days'], 4)
        self.assertAlmostEqual(r['years']['2022']['baseSlope'], 2.)
        self.assertAlmostEqual(r['years']['2022']['jointSlopes']['parent'], 1.5)
        self.assertAlmostEqual(r['totalChange']['meanBp'], 6.)
        self.assertAlmostEqual(r['baseResizing']['meanBp'], 1.)
        self.assertAlmostEqual(r['addedControls']['meanBp'], 2.)
        self.assertAlmostEqual(r['remaining']['meanBp'], 3.)
        self.assertAlmostEqual(r['jointVarianceReduction'], 1.)
        self.assertAlmostEqual(r['extraVarianceReduction'], .25/4.25)
        recoded = decompose_change(target, x, y.to_frame('independent'))
        self.assertAlmostEqual(recoded['addedControls']['meanBp'], r['addedControls']['meanBp'])

    def test_decompose_change_exposes_a_failed_forecast(self):
        dates = pd.date_range('2021-12-28', periods=8)
        x = pd.Series([-1., 1., -1., 1.] * 2, index=dates, name='base')
        v = pd.Series([-1., -1., 1., 1.] * 2, index=dates)
        y = x + v
        y.iloc[4:] = (x - v).iloc[4:]
        out = decompose_change(y, x, v.to_frame('control'))
        self.assertAlmostEqual(out['extraVarianceReduction'], -1.5)
        self.assertEqual(decompose_change(y, x, x.to_frame('duplicate'))['years'], {})

    def test_decompose_change_uses_the_same_dates_for_both_models(self):
        dates = pd.to_datetime(['2020-12-29', '2020-12-30', '2020-12-31', '2021-12-30',
                                '2021-12-31', '2022-01-03', '2022-01-04'])
        x = pd.Series([1., -1., 0., 1., 2., -2., 3.], index=dates, name='base')
        v = pd.Series([1., -1., 0., 2., 0., 1., 1.], index=dates)
        out = decompose_change(x + v, x, v.to_frame('control'))
        self.assertEqual(list(out['years']), ['2022'])
        self.assertEqual(out['days'], 2)
        self.assertAlmostEqual(out['totalChange']['meanBp'], 1.)

    def test_difference_uses_the_base_calendar_and_keeps_original_units(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            jobs = [version(name, .1) for name in ('a', 'b', 'c')]
            receipt(folder, 'A', [4, 90, 8])
            receipt(folder, 'B', [6, None, 10])
            receipt(folder, 'C', [0, 2, 4])
            report = compare_basket(jobs, ['a'], ['c'], [folder], subtract='b')
            self.assertEqual(report['excludedDaysByVersion'], {'a': 1, 'b': 0, 'c': 1})
            self.assertAlmostEqual(report['targetChange']['change']['meanBp'], -1.)
            self.assertIn('changeAttribution', report)
            self.assertAlmostEqual(report['contrastToControls']['new']['meanBp'], -1.)
            self.assertNotIn('equalBook', report)
            with self.assertRaisesRegex(ValueError, 'repeated Alpha'):
                compare_basket(jobs, ['a'], ['c'], [folder], subtract='c')

    def test_common_dates_and_missing_books(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            jobs = [version(name, .1) for name in ('a', 'b', 'c')]
            jobs[1]['detail']['settings']['decay'] = 20
            receipt(folder, 'A', [4, 6, 8])
            receipt(folder, 'B', [6, None, 10])
            with self.assertRaisesRegex(ValueError, 'Missing daily PnL: C'):
                compare_basket(jobs, ['a', 'b'], ['c'], [folder])
            receipt(folder, 'C', [0, 2, 4])
            report = compare_basket(jobs, ['a', 'b'], ['c'], [folder])
            self.assertEqual(report['settingDifferences']['decay']['b'], 20)
            self.assertEqual(report['equalBook']['days'], 2)
            self.assertEqual(report['excludedDaysByVersion'], {'a': 1, 'b': 0, 'c': 1})
            self.assertAlmostEqual(report['equalBook']['new']['meanBp'], 3.5)
            self.assertEqual(report['twoBooks']['rebuildControl']['years'], {})
            with self.assertRaisesRegex(ValueError, 'repeated Alpha'):
                compare_basket(jobs, ['a'], ['a'], [folder])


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

    def test_prior_conflicts_use_the_checked_dates_and_split_the_correlation_change(self):
        base, new = version('a', .1), version('b', .09)
        pair = dict(against='old', comparable=True, start='2023-01-02', end='2023-01-04',
                    days=3, r=.8, allowed=False)
        base['admission'] = {'pairs': [pair, dict(pair, against='pass', allowed=True)]}
        new['admission'] = {'pairs': [dict(pair, r=.3, allowed=True)]}
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            receipt(folder, 'A', [100, -2, 0, 2])
            receipt(folder, 'B', [-100, 0, -2, 2])
            row, = compare_jobs(base, new, [folder])['priorConflicts']
            self.assertEqual(row['days'], 3)
            self.assertAlmostEqual(row['baseNewCorrelation'], .5)
            self.assertAlmostEqual(row['projectedChange'], -.4)
            self.assertAlmostEqual(row['residualChange'], -.1)
            self.assertTrue(row['allowed'])
            self.assertEqual(row['meanChangeBp'], 0)
            new['admission']['pairs'][0].update(start='2023-01-01', days=4)
            row, = compare_jobs(base, new, [folder])['priorConflicts']
            self.assertIn('unavailable', row)
            self.assertNotIn('residualChange', row)
            new['admission'] = {'status': 'rejected'}
            row, = compare_jobs(base, new, [folder])['priorConflicts']
            self.assertIn('unavailable', row)

    def test_isolate_one_portfolio_setting_with_unchanged_platform_code(self):
        a, b = version('a', .1), version('b', .2)
        a['detail']['settings']['neutralization'] = 'INDUSTRY'
        b['detail']['settings']['neutralization'] = 'MARKET'
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            receipt(p, 'A', [-2, 4, 0])
            receipt(p, 'B', [0, 4, 4])
            self.assertNotIn('daily', compare_jobs(a, b, [p]))
            b['detail']['regular']['code'] = a['detail']['regular']['code']
            result = compare_jobs(a, b, [p])
            self.assertEqual(result['singleSetting'], 'neutralization')
            self.assertAlmostEqual(result['daily']['change']['meanBp'], 1.)
            b['detail']['settings']['decay'] = 8
            self.assertNotIn('daily', compare_jobs(a, b, [p]))
            b['detail']['settings']['neutralization'] = 'INDUSTRY'
            self.assertEqual(compare_jobs(a, b, [p])['singleSetting'], 'decay')
            b['detail']['settings'] = dict(a['detail']['settings'], universe='TOP500')
            self.assertNotIn('daily', compare_jobs(a, b, [p]))

    def test_concentration_day_stays_with_its_own_receipt(self):
        a, b = version('a', .1), version('b', .2)
        bad = dict(name='CONCENTRATED_WEIGHT', result='FAIL', date='2023-01-04',
                   value=.124, limit=.10)
        a['detail']['is']['checks'] = [bad]
        b['detail']['is']['checks'] = [dict(bad, result='PASS')]
        with TemporaryDirectory() as folder:
            p = Path(folder)
            receipt(p, 'A', [1] * 26)
            receipt(p, 'B', [1] * 3 + [5, 9, -1] + [1] * 18 + [3, 1])
            result = compare_jobs(a, b, [p])
            event, = result['daily']['concentrationDays']
            self.assertEqual(event['failed'], ['base'])
            self.assertEqual((event['onDateBp'], event['afterSumBp']), (2., 3.))
            self.assertEqual((event['days'], event['sumBp']), (24, 5.))
            self.assertEqual((event['outsideDays'], event['outsideMeanBp']), (2, .5))
            b['detail']['is']['checks'] = [dict(bad, value=.118)]
            event, = compare_jobs(a, b, [p])['daily']['concentrationDays']
            self.assertEqual(event['failed'], ['base', 'new'])
            bad['date'] = '2024-01-02'
            b['detail']['is']['checks'] = [dict(name='CONCENTRATED_WEIGHT', result='FAIL')]
            result = compare_jobs(a, b, [p])
            event, = result['daily']['concentrationDays']
            self.assertEqual(event, dict(failed=['base'], date='2024-01-02', observed=False))
            self.assertEqual(result['new']['concentration']['result'], 'FAIL')
            self.assertNotIn('date', result['new']['concentration'])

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
        self.assertEqual(info['years']['2023']['trainDays'], 2)
        self.assertEqual(info['days'], 2)
        self.assertEqual(info['rawMeanBp'], 10.5)
        self.assertEqual(info['rescalingBp'], 1.5)
        self.assertEqual(info['meanBp'], 9.)

    def test_rescaling_sums_on_common_days_across_unequal_years(self):
        idx = pd.to_datetime(['2020-12-30','2020-12-31','2021-12-30','2021-12-31','2022-01-03'])
        x = pd.Series([1., 2., 1., 2., 1.], index=idx)
        y = pd.Series([2., 4., 2., 4., 7.], index=idx)
        info = paired(x, y)['priorRiskComparison']
        self.assertEqual(info['days'], 3)
        self.assertEqual(info['rawMeanBp'], 3.)
        self.assertAlmostEqual(info['rescalingBp'], 4/3)
        self.assertAlmostEqual(info['meanBp'], 5/3)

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
    def test_concentration_preview_uses_only_visible_same_history_checks(self):
        code = 'u=ts_delay(close,1); k=ts_count_nans(u,20); if_else(or(volume<=0,k>0),NaN,u)'

        def job(name, status, text=code, day=1):
            check = dict(name='CONCENTRATED_WEIGHT', result=status)
            if status == 'FAIL':
                check.update(value=.3, limit=.1, date='2022-02-24')
            return dict(id=name, formula=text, completedAt=f'2026-01-0{day}T15:00:00Z',
                        detail={'settings': {'neutralization': 'INDUSTRY'}, 'is': {'checks': [check]}})

        drafts = [dict(id='new', formula=code.replace(',NaN,u)', ',NaN,-u)'))]
        past = [job('old', 'FAIL'), job('ok', 'PASS'), job('short', 'PASS', code.replace(',20', ',5')),
                job('different', 'FAIL', code.replace('close', 'open')),
                job('relaxed', 'FAIL', code.replace('k>0', 'k>2')), job('late', 'FAIL', day=3),
                dict(job('new', 'FAIL'), registeredAt='2026-01-02T14:00:00Z')]
        hint, = history_concentrations(past, drafts)
        self.assertEqual(hint['earlierChecks'], 2)
        self.assertEqual([c['id'] for c in hint['failures']], ['old'])
        self.assertEqual(hint['shorterWindows'], {5: {'PASS': 1, 'FAIL': 0}})
        self.assertEqual(history_concentrations(past[1:], drafts), [])

    LEGS = ('j=ts_delay(close,1); o=group_neutralize(open/j,industry); '
            'l=group_neutralize((close-open)/j,industry); v=group_neutralize(returns,industry); '
            'if_else(is_nan(v*o*l*z),NaN,if_else(max(z*v, z*l)<0,z,0))')

    def test_preview_mixed_sign_keeps_returns_and_the_missing_mask(self):
        for legs, split in [('z*v, z*l', 'and(z*v<0,z*l<0)'),
                            ('z*v,z*o,z*l', 'and(and(z*v<0,z*o<0),z*l<0)')]:
            code = self.LEGS.replace('z*v, z*l', legs)
            draft = {'id': 'draft', 'formula': code}
            edit, = sign_comparisons([draft])
            self.assertEqual(edit['proposedFormula'], code.replace(f'max({legs})<0', split))
            self.assertEqual(edit['operatorsAfter'], operator_count(edit['proposedFormula']))
            self.assertEqual(draft['formula'], code)

    def test_preview_reuses_a_product_only_to_fit_the_limit(self):
        code = self.LEGS + '+1' * (64 - operator_count(self.LEGS))
        edit, = sign_comparisons([{'id': 'draft', 'formula': code}])
        self.assertEqual(edit['operatorsIfSplit'], 65)
        self.assertTrue(edit['withinLimit'])
        self.assertEqual(operator_count(edit['proposedFormula']), 64)
        self.assertIn('move_product=z*v;', edit['proposedFormula'])
        self.assertIn('is_nan(move_product*o*l)', edit['proposedFormula'])
        self.assertIn('and(move_product<0,z*l<0)', edit['proposedFormula'])
        over, = sign_comparisons([{'id': 'more', 'formula': code + '+1'}])
        self.assertFalse(over['withinLimit'])

    def test_preview_skips_price_sum_unguarded_or_nonzero_comparisons(self):
        codes = [self.LEGS.replace('group_neutralize(returns,industry)', 'o+l'),
                 self.LEGS.replace('z*v, z*l', 'z*o,z*l'), self.LEGS.replace('v*o*l*z', 'v*o*z'),
                 self.LEGS.replace('<0', '<0.1'), self.LEGS.replace('<0', '<0+z')]
        self.assertFalse(sign_comparisons([{'id': str(i), 'formula': c} for i, c in enumerate(codes)]))

    def test_history_requirement_and_recurrence_have_separate_windows(self):
        a, b = version('a', .10), version('b', .14, 'a')
        for j, days, count in [(a, 20, 100), (b, 5, 130)]:
            j['detail']['regular']['code'] = (
                f'k=ts_count_nans(ts_delay(x,1),{days}); ts_mean(if_else(k>0,NaN,x),20)')
            j['detail']['is'].update(longCount=count, shortCount=81)
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / 'results-state.json'
            p.write_text(json.dumps([a, b]), encoding='utf-8')
            item = brief(read_feedback(p, 'idea'))['versions'][1]
        self.assertEqual(item['windowChanges'], [dict(operator='ts_count_nans', baseDays=20, newDays=5)])
        self.assertEqual(item['longCount'], 130)
        report = compare_jobs(a, b, [])
        self.assertEqual(report['windowChanges'], item['windowChanges'])
        self.assertIn('仅缺失值', report['comparison'])
        self.assertNotIn('daily', report)
        for j, n in [(a, 20), (b, 5)]:
            r = j['detail']['regular']
            r['code'] = r['code'].replace('NaN,x', f'NaN,ts_sum(x, {n})')
        report = compare_jobs(a, b, [])
        self.assertEqual([w['operator'] for w in report['windowChanges']], ['ts_count_nans', 'ts_sum'])
        self.assertIn('同时变化', report['comparison'])

    def test_window_matching_excludes_other_changes(self):
        a, b = version('a', .1), version('b', .15)
        a['detail']['regular']['code'] = 'ts_mean(if_else(x>0,x,0),20)'
        for expr in ('ts_mean(if_else(x>1,x,0),5)', 'ts_mean(if_else(x>0,x,0),20)+1',
                     'ts_sum(if_else(x>0,x,0),5)', 'ts_mean(if_else(x>0,x,0),20)'):
            b['detail']['regular']['code'] = expr
            self.assertNotIn('windowChanges', compare_jobs(a, b, []))
        a['detail']['regular']['code'] = 'ts_mean(x,20)'
        b['detail']['regular']['code'] = 'ts_mean(x,5)'
        b['detail']['settings']['decay'] = 6
        self.assertNotIn('windowChanges', compare_jobs(a, b, []))

    def test_sub_universe_moves_with_its_limit(self):
        a, b, c = version('a', .15), version('b', .17, 'a'), version('c', .11, 'b')
        for job, value, limit, decision in [(a, 1.05, 1.11, 'FAIL'), (b, 1.07, 1.17, 'FAIL'),
                                             (c, .94, .93, 'PASS')]:
            job['detail']['is']['checks'] = [dict(name='LOW_SUB_UNIVERSE_SHARPE',
                                                   value=value, limit=limit, result=decision)]
        missing = version('d', .12, 'a')
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / 'results-state.json'
            p.write_text(json.dumps([a, b, c, missing]), encoding='utf-8')
            first, longer, mixed, last = brief(read_feedback(p, 'idea'))['versions']
        self.assertEqual((first['subMargin'], longer['subMargin'], mixed['subMargin']), (-.06, -.10, .01))
        self.assertEqual(longer['changeVsParent']['subSharpe'], .02)
        self.assertEqual(longer['changeVsParent']['subLimit'], .06)
        self.assertEqual(longer['changeVsParent']['subMargin'], -.04)
        self.assertEqual(mixed['changeVsParent']['subSharpe'], -.13)
        self.assertEqual(mixed['changeVsParent']['subMargin'], .11)
        self.assertEqual(mixed['checks'][0]['result'], 'PASS')
        self.assertNotIn('subMargin', last)
        self.assertNotIn('subMargin', last['changeVsParent'])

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

    def test_first_batch_extends_a_direct_parents_mixed_sum(self):
        prefix = 'a=close;b=returns;'
        parent = warned(prefix + 'if_else(is_nan(a+b),NaN,a)')
        code = prefix + 'c=volume;rank(if_else(is_nan(a+b+c),a+b+c,b))'
        first = dict(id='first', family='next', parent='warn', formula=code)
        edit, = recurring_guards([parent], [first])
        revised = code[:edit['start']] + edit['after'] + code[edit['start']+len(edit['before']):]
        self.assertEqual(revised, prefix + 'c=volume;rank(if_else(or(is_nan(a),or(is_nan(b),is_nan(c))),NaN,b))')
        self.assertEqual(edit['operatorsAfter'], operator_count(revised))
        self.assertEqual(first['formula'], code)
        self.assertEqual(edit['priorWarning'], 'warn')

    def test_inherited_warning_requires_the_same_inputs_and_parent(self):
        parent = warned('a=close;b=returns;is_nan(a+b)')
        draft = dict(id='first', family='next', parent='warn', formula='a=close;b=returns;c=high;is_nan(a+b+c)')
        unrelated = [dict(draft, parent='other'), dict(draft, formula=draft['formula'].replace('returns', 'open')),
                     dict(draft, formula=draft['formula'].replace('a+b+c', 'a+c')),
                     dict(draft, formula=draft['formula'].replace('is_nan(a+b+c)', 'or(is_nan(a),is_nan(b))'))]
        self.assertEqual(recurring_guards([parent], unrelated), [])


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
