"""Offline V4 acceptance against synthetic BRAIN responses."""
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

import pandas as pd
import brain_consultant as v4
import brain_parallel_reserve as reserve
from brain_idea_opening import admission_pending


def checks(**overrides):
    rows = [dict(name=k, result=overrides.pop(k, 'PASS')) for k in sorted(v4.MANDATORY | {'IS_LADDER_SHARPE'})]
    next(x for x in rows if x['name'] == 'REGULAR_SUBMISSION').update(value=0, limit=4)
    rows.extend(dict(name=k, result=v) for k, v in overrides.items())
    return rows


def tower(n):
    return dict(name='MATCHES_PYRAMID', result='PASS', pyramids=[dict(name=k) for k in 'ABC'[:n]])


def job():
    return dict(state='complete', alpha='new', reserveByAlpha=True, family='idea',
                detail=dict(id='new', type='REGULAR', grade=None,
                            settings=dict(v4.WINDOW, instrumentType='EQUITY', region='USA',
                                          delay=1, simulationMode='FULL'),
                            **{'is': dict(sharpe=1.8, fitness=1.1, checks=checks(PROD_CORRELATION='PENDING'))}))


class Consultant(TestCase):
    def test_legacy_does_not_reenter(self):
        row = job()
        self.assertTrue(admission_pending(row))
        row['detail'].update(grade='SPECTACULAR')
        row['detail']['settings']['startDate'] = '2019-01-01'
        self.assertFalse(admission_pending(row))

    def test_incomplete_and_labels(self):
        self.assertTrue(v4.checks_pass(checks(POOL_ORTHOGONAL='WARNING')))
        self.assertFalse(v4.checks_pass(checks(UNRECOGNIZED='WARNING')))
        for name in v4.MANDATORY | {'IS_LADDER_SHARPE'}:
            self.assertFalse(v4.checks_pass([x for x in checks() if x['name'] != name]))
            for result in ('ERROR', 'PENDING', 'FAIL'):
                self.assertFalse(v4.checks_pass(checks(**{name: result})))
        self.assertEqual(v4.decision(checks(PROD_CORRELATION='FAIL', SELF_CORRELATION='ERROR')), 'rejected')

    def test_consultant_warning_evidence_does_not_override_required_checks(self):
        known = dict.fromkeys(('HT_TURNOVER', 'HT_HIGH_TURNOVER_RETURNS_RATIO', 'POOL_ORTHOGONAL',
                               'MATCHES_THEMES', 'OSMOSIS_ALLOCATION', 'CLUSTER_TEST'), 'WARNING')
        self.assertTrue(v4.checks_pass(checks(**known)))
        for name in ('HT_LIQUID_TOP200_SHARPE', 'HT_AFTER_COST_SHARPE', 'HT_INVESTABLE_MAX_TRADE_SHARPE',
                     'HT_INVESTABLE_MAX_POSITION_SHARPE', 'HT_INVESTABLE_MAX_TRADE_TURNOVER',
                     'HT_ORTHOGONAL_RAM_NEUTRALIZATION', 'UNITS'):
            with self.subTest(name=name):
                rows = checks(**known, **{name:'WARNING'})
                self.assertEqual(v4.decision(rows), 'pending')
                self.assertFalse(v4.checks_pass(rows))
                failed = checks(**known, PROD_CORRELATION='FAIL', **{name:'WARNING'})
                self.assertEqual(v4.decision(failed), 'rejected')
        for name in known:
            self.assertEqual(v4.decision(checks(**{name:'ERROR'})), 'pending')
            self.assertEqual(v4.decision(checks(**{name:'FAIL'})), 'rejected')

    def test_no_quota_consumed_for_admission(self):
        rows = checks(REGULAR_SUBMISSION='FAIL')
        self.assertEqual(v4.decision(rows), 'passed')
        self.assertFalse(v4.checks_pass(rows))
        rows = checks()
        next(x for x in rows if x['name'] == 'REGULAR_SUBMISSION')['value'] = 4
        self.assertFalse(v4.checks_pass(rows))

    def test_tower_limit_and_quarter(self):
        self.assertEqual(v4.pyramids([tower(3)]), [])
        self.assertEqual(v4.pyramids([tower(2)]), ['A', 'B'])
        days = ['2026-09-30', '2026-10-01', '2026-12-03']
        active = [{'dateSubmitted': day+'T09:00:00-05:00', 'is': {'checks': [tower(1)]}} for day in days]
        counts = v4.coverage(active, datetime(2026,12,18,tzinfo=v4.ET))
        self.assertEqual(dict(counts), {'A': 2})
        metrics = dict(sharpe=2, fitness=1.5)
        one = v4.profile(metrics, [tower(1)], counts)
        three = v4.profile(metrics, [tower(3)], counts)
        self.assertLess(v4.priority(one, metrics), v4.priority(three, metrics))

    def test_pending_profile_with_new_categories(self):
        rows = checks(PROD_CORRELATION='PENDING') + [tower(2)]
        self.assertEqual(v4.decision(rows), 'pending')
        profile = v4.profile({}, rows, {})
        self.assertEqual(profile['fills'], [])
        self.assertEqual(profile['advances'], ['A', 'B'])
        mixed = v4.profile({}, rows, {'A': 2})
        self.assertEqual(mixed['fills'], ['A'])
        self.assertEqual(mixed['advances'], ['A', 'B'])

    def test_historical_increment(self):
        s = pd.Series([1, -0.9, 0.7]*200)
        self.assertEqual(v4.portfolio_change(s[:150], [s]), {})
        self.assertAlmostEqual(v4.portfolio_change(s, [s])['deltaSharpe'], 0)

    def test_unseen_pyramids_in_pending_and_rejected_results(self):
        for verdict in ('PENDING', 'FAIL'):
            rows = checks(PROD_CORRELATION=verdict) + [tower(2)]
            info = v4.profile({}, rows, {})
            self.assertEqual(info['advances'], ['A', 'B'])
            self.assertEqual(info['fills'], [])
            partial = v4.profile({}, rows, {'A': 2})
            self.assertEqual(partial['fills'], ['A'])
            self.assertEqual(partial['advances'], ['A', 'B'])

    def test_split_admission_uses_only_the_matching_production_endpoint(self):
        rules = reserve.policy()
        with TemporaryDirectory() as tmp:
            bank = Path(tmp)/'output'/'bank'
            bank.mkdir(parents=True)
            rules.write(bank/'representatives.json', [])
            candidate = job()
            rows = checks(SELF_CORRELATION='PENDING', PROD_CORRELATION='PENDING',
                          DATA_DIVERSITY='PENDING', REGULAR_SUBMISSION='PENDING')
            candidate['detail']['is']['checks'] = rows + [tower(3)]
            endpoint = '/alphas/new/correlations/prod'
            with patch.object(reserve, 'BANK', bank), patch.object(reserve, 'sync_submitted', return_value=[]), \
                    patch.object(reserve, 'curve', return_value=True):
                def evaluate(maximum, path=endpoint, status=200):
                    def get(url):
                        self.assertEqual(url, endpoint)
                        return dict(path=path, status=status,
                                    body=dict(schema=dict(name='prodCorrelation'), max=maximum))
                    return reserve.admit(candidate, get, bank, current_idea=True)
                local = reserve.admit(candidate, self.fail, bank, current_idea=True, allow_platform_check=False)
                self.assertTrue(local['coexistenceChecked'])
                candidate['admission'] = local
                with patch.object(reserve, 'sync_submitted', side_effect=AssertionError):
                    self.assertEqual(evaluate(None)['status'], 'pending')
                self.assertEqual(evaluate(.4, '/alphas/other/correlations/prod')['status'], 'pending')
                self.assertEqual(evaluate(.4, status=429)['status'], 'pending')
                for number in (None, True, '0.1', 1.1, -2):
                    self.assertEqual(evaluate(number)['status'], 'pending')
                self.assertEqual(evaluate(.70)['status'], 'prod_review')
                self.assertEqual(rules.read(bank/'representatives.json'), [])
                candidate['detail']['is']['checks'].append(dict(name='UNITS', result='WARNING'))
                self.assertEqual(reserve.admit(candidate, self.fail, bank, current_idea=True)['status'],
                                 'research_review')
                candidate['detail']['is']['checks'].pop()
                result = evaluate(.6999)
                self.assertEqual(result['status'], 'admitted')
                entry, = rules.read(bank/'分类'/reserve.CURRENT_IDEA_FILE)
                self.assertNotIn('fullCheck', entry)
                self.assertEqual(entry['researchEvidence']['dataDiversity']['result'], 'PENDING')
                self.assertFalse(entry['researchEvidence']['submissionVerified'])
                self.assertEqual(entry['consultantProfile']['prod'], .6999)
                self.assertEqual(entry['consultantProfile']['pyramids'], [])

    def test_real_admission_path(self):
        rules = reserve.policy()
        with TemporaryDirectory() as tmp:
            bank = Path(tmp)/'output'/'bank'
            bank.mkdir(parents=True)
            rules.write(bank/'representatives.json', [])
            with patch.object(reserve, 'BANK', bank), patch.object(reserve, 'sync_submitted', return_value=[]), patch.object(reserve, 'curve', return_value=True):
                def evaluate(**overrides):
                    receipt = dict(status=200, body={'is': {'checks': checks(**overrides)}})
                    return reserve.admit(dict(job(), reserveByAlpha=False), lambda path: receipt, bank,
                                         current_idea=True)['status']
                self.assertEqual(evaluate(PROD_CORRELATION='PENDING'), 'pending')
                self.assertEqual(evaluate(SELF_CORRELATION='ERROR'), 'pending')
                self.assertEqual(evaluate(PROD_CORRELATION='FAIL'), 'rejected')
                self.assertEqual(rules.read(bank/'representatives.json'), [])
                self.assertEqual(evaluate(REGULAR_SUBMISSION='FAIL', POOL_ORTHOGONAL='WARNING'), 'admitted')
                self.assertEqual(rules.read(bank/'分类'/reserve.CURRENT_IDEA_FILE)[0]['alpha'], 'new')


if __name__ == '__main__':
    main()
