"""Exercise the current Idea campaign's registration without BRAIN."""

from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from brain_idea_feedback import read_feedback


CAMPAIGN = Path(__file__).resolve().parents[1] / 'output/alpha-idea-multi-agent-20261204/campaign.py'
spec = spec_from_file_location('current_idea_campaign', CAMPAIGN)
campaign = module_from_spec(spec)
spec.loader.exec_module(campaign)


def request(formula):
    return {'type': 'REGULAR', 'regular': formula, 'settings': campaign.research.BASE_SETTINGS.copy()}


def proposal(ident, formula, **extra):
    return {'id': ident, 'family': 'test', 'role': 'candidate',
            'designReview': 'reviewed design', 'formulaReview': 'reviewed formula',
            'formula': formula, **extra}


class RegistrationTests(unittest.TestCase):
    def test_archived_parent_unlocks_child_on_first_registration_and_restart(self):
        original = request('rank(close)')
        original['settings']['decay'] = 7
        detail = {'id': 'old-alpha', 'regular': {'code': original['regular']},
                  'settings': original['settings'] | campaign.research.FULL_WINDOW, 'is': {'sharpe': 1.1}}
        key = campaign.research.request_key(original)
        rows = [proposal('base', original['regular'], settings={'decay': 7}),
                proposal('enhanced', 'rank(open)', parent='base')]
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory) / 'results-state.json'
            batch = state.with_name('batch.json')
            campaign.research.write(batch, rows)
            with (patch.object(campaign.dispatch, 'STATE', state),
                  patch.object(campaign.reserve, 'reference', return_value=([], []))):
                jobs = []
                history = {key: detail['id']}
                account = {detail['id']: detail}
                campaign.register(jobs, history, [batch], account_details=account)
                self.assertEqual([j['state'] for j in jobs], ['duplicate', 'planned'])
                self.assertEqual(jobs[1]['request']['settings'], original['settings'])
                self.assertEqual(jobs[0]['returnedDetail'], detail)
                # A saved duplicate from before local copies of archived receipts were kept.
                jobs = campaign.research.read(state)[:1]
                del jobs[0]['returnedDetail']
                campaign.register(jobs, history, [batch], account_details=account)
                campaign.register(jobs, history, [batch], account_details=account)
                self.assertEqual([j['state'] for j in jobs], ['duplicate', 'planned'])
                feedback = read_feedback(state, 'test')
                self.assertEqual(feedback['versions'][0]['returnedDetail'], detail)
                self.assertEqual(feedback['referencesOutsideState'], [])
                self.assertFalse(campaign.result_counts(jobs)['accepted'])

    def test_local_reuse_waits_for_matching_platform_result(self):
        original = request('rank(close)')
        jobs = [{**proposal('first', original['regular']), 'state': 'running', 'request': original}]
        rows = [proposal('alias', original['regular']), proposal('child', 'rank(open)', parent='alias')]
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory) / 'results-state.json'
            batch = state.with_name('batch.json')
            campaign.research.write(batch, rows)
            with (patch.object(campaign.dispatch, 'STATE', state),
                  patch.object(campaign.reserve, 'reference', return_value=([], []))):
                waiting = campaign.register(jobs, {}, [batch])
                self.assertEqual([j['state'] for j in jobs], ['running', 'duplicate'])
                campaign.research.write(state.with_name('checkpoint.json'), {'waitingParents': waiting})
                self.assertEqual(read_feedback(state, 'test')['waitingParents'], [
                    {'id': 'child', 'family': 'test', 'parent': 'alias', 'reason': 'first: running'}])
                jobs[0].update(state='platform_reused', returnedDetail={
                    'id': 'old', 'regular': {'code': 'rank(volume)'}, 'is': {'sharpe': 1},
                    'settings': original['settings'] | campaign.research.FULL_WINDOW})
                self.assertTrue(campaign.register(jobs, {}, [batch]))
                self.assertEqual(len(jobs), 2)
                jobs[0]['returnedDetail']['regular']['code'] = original['regular']
                self.assertEqual(campaign.register(jobs, {}, [batch]), [])
                self.assertEqual([j['state'] for j in jobs], ['platform_reused', 'duplicate', 'planned'])

    def test_round_feedback_keeps_all_states_notes_and_referenced_baselines(self):
        root = {'id': 'root', 'family': 'older', 'state': 'complete', 'alpha': 'OLD', 'detail': {'is': {}}}
        other = {'id': 'older-variant', 'family': 'older', 'state': 'complete',
                 'directParent': 'OLD', 'controlAlpha': 'outside'}
        candidate = {'id': 'candidate', 'family': 'test', 'state': 'complete', 'parent': 'older-variant'}
        control = {'id': 'control', 'family': 'test', 'state': 'failed', 'progress': {'message': 'unavailable'}}
        unrelated = {'id': 'unrelated', 'family': 'third', 'state': 'running'}
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory) / 'results-state.json'
            campaign.research.write(state, [root, other, candidate, control, unrelated])
            entry = read_feedback(state, 'test')
            self.assertEqual(entry['versions'], [candidate, control])
            self.assertEqual(entry['referencedVersions'], [other, root])
            self.assertEqual(entry['referencesOutsideState'], ['outside'])
            self.assertEqual(entry['roundNotes'], '')
            notes = Path(entry['notes'])
            notes.parent.mkdir()
            notes.write_text('A 与 B 的对照仍待解释', encoding='utf-8')
            self.assertEqual(read_feedback(state, 'test')['roundNotes'], 'A 与 B 的对照仍待解释')

    def test_child_inherits_its_parent_and_can_compare_one_setting(self):
        parent_request = request('rank(close)')
        parent_request['settings'].update(decay=6, truncation=0.05)
        jobs = [{'id': 'parent', 'family': 'test', 'state': 'complete', 'request': parent_request}]
        rows = [proposal('signal', 'rank(open)', parent='parent'),
                proposal('slower', 'rank(close)', parent='parent', settings={'decay': 8}),
                proposal('unchanged', 'rank(close)', parent='parent'),
                proposal('other-scope', 'rank(close)', parent='parent', settings={'delay': 0})]
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory) / 'results-state.json'
            batch = state.with_name('batch.json')
            with (patch.object(campaign.dispatch, 'STATE', state),
                  patch.object(campaign.reserve, 'reference', return_value=([], []))):
                campaign.research.write(batch, rows[:3])
                campaign.register(jobs, {}, [batch], 'test')
                self.assertEqual([row['state'] for row in jobs[1:]], ['planned', 'planned', 'duplicate'])
                self.assertEqual(jobs[1]['request']['settings'], parent_request['settings'])
                self.assertEqual(jobs[2]['request']['settings'], parent_request['settings'] | {'decay': 8})
                self.assertEqual(jobs[3]['duplicateOf'], 'parent')
                checkpoint = campaign.progress(jobs, {'submitted': [], 'reserve': []}, 1, 'test')
                self.assertEqual(checkpoint['roundFeedback']['family'], 'test')
                campaign.research.write(batch, rows[3:])
                with self.assertRaisesRegex(ValueError, 'delay'):
                    campaign.register(jobs, {}, [batch], 'test')

    def test_only_local_rejections_allow_revision_of_existing_id(self):
        old = proposal('local', 'ts_min(close,5)')
        jobs = [
            {**old, 'state': 'rejected', 'request': request(old['formula']),
             'dispatch': {'status': 422, 'localPreflight': True}, 'disposition': 'unknown operator'},
            {**proposal('platform', 'ts_mean(close,5)'), 'state': 'failed',
             'request': request('ts_mean(close,5)'), 'dispatch': {'status': 201}},
        ]
        accepted_job = deepcopy(jobs[-1])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            batch = root / 'batch.json'
            campaign.research.write(batch, [proposal('local', 'rank(close)'),
                                             proposal('platform', 'rank(open)')])
            with patch.object(campaign.dispatch, 'STATE', root / 'results-state.json'), \
                    patch.object(campaign.reserve, 'reference', return_value=([], [])):
                campaign.register(jobs, {}, [batch], active_idea='test')
        self.assertEqual(jobs[0]['state'], 'planned')
        self.assertEqual(jobs[0]['request'], request('rank(close)'))
        self.assertNotIn('dispatch', jobs[0])
        self.assertEqual(jobs[1], accepted_job)

    def test_full_reserve_exact_formula_and_settings_are_checked_before_dispatch(self):
        def detail(alpha, formula):
            return {'id': alpha, 'regular': {'code': formula},
                    'settings': campaign.research.BASE_SETTINGS | campaign.research.FULL_WINDOW}

        submitted = [detail('submitted', 'rank(close)')]
        pending = [{'alpha': alpha, 'detail': detail(alpha, formula)}
                   for alpha, formula in [('combination', 'rank(open)'), ('historical', 'rank(volume)'),
                                          ('current', 'rank(cap)')]]
        proposals = [proposal('a', 'rank( close )'), proposal('b', 'rank(open)'),
                     proposal('c', 'rank(volume)'), proposal('d', 'rank(cap)'),
                     proposal('different_settings', 'rank(open)', settings={'decay': 6})]
        jobs = []
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            batch = root / 'batch.json'
            campaign.research.write(batch, proposals)
            with patch.object(campaign.dispatch, 'STATE', root / 'results-state.json'), \
                    patch.object(campaign.reserve, 'reference', return_value=(submitted, pending)) as reference:
                campaign.register(jobs, {}, [batch], active_idea='test')
            reference.assert_called_once_with()
        self.assertEqual([job.get('duplicateOf') for job in jobs[:4]],
                         ['submitted', 'combination', 'historical', 'current'])
        self.assertTrue(all(job['state'] == 'duplicate' for job in jobs[:4]))
        self.assertEqual(jobs[4]['state'], 'planned')

    def test_both_paths_and_controls_reject_before_queue_and_accept_correction(self):
        jobs = [
            {'id': 'parent', 'family': 'test', 'state': 'complete', 'request': request('rank(open)')},
            {'id': 'original', 'family': 'test', 'state': 'planned', 'request': request('rank(volume)')},
            {'id': 'inflight', 'family': 'test', 'state': 'running', 'request': request('rank(cap)')},
        ]
        inflight = deepcopy(jobs[-1])
        rows = [
            proposal('base', 'ts_min(close,5)', supersedes=['original']),
            proposal('enhancement', 'step=close;step', parent='parent'),
            proposal('control', '4*densify(industry)', parent='parent', role='control'),
            proposal('valid', 'rank(returns)'),
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            batch = root / 'batch.json'
            with patch.object(campaign.dispatch, 'STATE', root / 'results-state.json'), \
                    patch.object(campaign.reserve, 'reference', return_value=([], [])), \
                    patch.object(campaign.research, 'api', side_effect=AssertionError('No platform call')):
                campaign.research.write(batch, rows)
                campaign.register(jobs, {}, [batch], active_idea='test')
                indexed = {job['id']: job for job in jobs}
                for ident in ('base', 'enhancement', 'control'):
                    self.assertEqual(indexed[ident]['state'], 'invalid_formula')
                    self.assertIn('line 1', indexed[ident]['disposition'])
                    self.assertNotIn('dispatch', indexed[ident])
                self.assertEqual(indexed['original']['state'], 'planned')
                self.assertEqual(indexed['valid']['state'], 'planned')
                progress = campaign.progress(jobs, {'submitted': [], 'reserve': []}, 3)
                self.assertEqual({row['id'] for row in progress['localFormulaErrors']},
                                 {'base', 'enhancement', 'control'})
                self.assertEqual(progress['accepted'], 0)
                self.assertEqual(progress['inflight'], ['inflight'])
                self.assertNotIn('base', progress['queued'])
                saved = deepcopy(jobs)
                campaign.register(jobs, {}, [batch], active_idea='test')
                self.assertEqual(jobs, saved)

                rows[0]['formula'] = 'rank(ts_mean(close,5))'
                rows[1]['formula'] = 'rank(ts_delay(close,5))'
                rows[2]['formula'] = 'group_rank(close,industry)'
                campaign.research.write(batch, rows)
                campaign.register(jobs, {}, [batch], active_idea='test')
                indexed = {job['id']: job for job in jobs}
                self.assertEqual(len(indexed), len(jobs))
                self.assertEqual(indexed['original']['state'], 'superseded')
                self.assertEqual(indexed['inflight'], inflight)
                for ident in ('base', 'enhancement', 'control'):
                    self.assertEqual(indexed[ident]['state'], 'planned')
                    self.assertNotIn('formulaPreflight', indexed[ident])
                self.assertFalse(campaign.progress(jobs, {'submitted': [], 'reserve': []}, 3)['localFormulaErrors'])
                self.assertEqual(campaign.research.read(root / 'results-state.json'), jobs)
                self.assertFalse((root / 'command.json').exists())


if __name__ == '__main__':
    unittest.main()
