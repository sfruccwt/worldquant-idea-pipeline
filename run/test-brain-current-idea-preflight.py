"""Exercise the current Idea campaign's registration without BRAIN."""

from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from brain_idea_feedback import enhancement_todos, read_feedback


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


class SubmittedReferenceTests(unittest.TestCase):
    def test_per_alpha_uses_live_submission_seed_comparison_needs_metadata(self):
        rules = campaign.reserve.policy()
        submitted = {'id': 'public', 'author': 'owner', 'regular': {'code': 'rank(close)'},
                     'settings': {'delay': 1}}
        detail = {**submitted, 'id': 'candidate', 'grade': None, 'is': {}, 'type': 'REGULAR',
                  'settings': campaign.research.BASE_SETTINGS | campaign.research.FULL_WINDOW}
        submitted['settings'] = detail['settings']
        job = {'alpha': 'candidate', 'detail': detail, 'family': 'research', 'reserveByAlpha': True}
        with tempfile.TemporaryDirectory() as directory:
            bank = Path(directory) / 'output' / 'bank'
            bank.mkdir(parents=True)
            rules.write(bank / 'representatives.json', [])
            with (patch.object(campaign.reserve, 'BANK', bank),
                  patch.object(campaign.reserve, 'sync_submitted', return_value=[submitted]),
                  patch.object(campaign.reserve, 'curve', return_value=True),
                  patch.object(rules.brain, 'is_pass', return_value=True),
                  patch.object(rules.tools.daily, 'library', return_value={'public': {'seed_id': 'seed'}}) as read):
                result = campaign.reserve.admit(job, self.fail, bank, current_idea=True)
                self.assertEqual(result['reason'], 'same_formula_settings public')
                read.assert_not_called()
                job['seed_id'] = 'seed'
                detail['regular'] = {'code': 'rank(open)'}
                result = campaign.reserve.admit(job, self.fail, bank, current_idea=True)
                self.assertEqual(result['reason'], 'same_wsgp_seed public')
                read.assert_called_once_with()


class SimulationHistoryTests(unittest.TestCase):
    def detail(self, name, day, status='UNSUBMITTED'):
        return {'id': name, 'author': 'owner', 'status': status, 'type': 'REGULAR',
                'dateCreated': f'2026-12-{day:02d}T12:00:00-05:00',
                'settings': campaign.research.BASE_SETTINGS | campaign.research.FULL_WINDOW,
                'regular': {'code': 'rank(close)'}, 'is': {'sharpe': 1.23}}

    def test_ignore_submitted_only_history_and_resume_from_consultant_records(self):
        old = self.detail('old', 1)
        old['settings']['startDate'] = '2019-01-01'
        candidate, active = self.detail('tested', 10), self.detail('live', 15, 'ACTIVE')
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            daily = output / 'brain-daily-submission'
            for day in ('2026-12-01', '2026-12-15'):
                (daily / day).mkdir(parents=True)
            campaign.research.write(daily / '2026-12-01/account-latest.json', [old])
            campaign.research.write(daily / '2026-12-15/account-latest.json', [active])
            with (patch.object(campaign, 'HERE', output), patch.object(campaign, 'OUT', output),
                  patch.object(campaign.research, 'account') as recent):
                recent.return_value = {'tested': candidate, 'live': active, 'old': old}
                first = campaign.simulation_history('owner')
                recent.assert_called_once_with(full=False, cutoff=old['dateCreated'])
                self.assertEqual(first, {'tested': candidate, 'live': active})
                recent.return_value = {'more': self.detail('more', 17)}
                second = campaign.simulation_history('owner')
                recent.assert_called_with(full=False, cutoff=active['dateCreated'])
                self.assertEqual(second, {**first, **recent.return_value})
                with self.assertRaisesRegex(RuntimeError, 'account differs'):
                    campaign.simulation_history('other')
                self.assertEqual(recent.call_count, 2)

    def test_cold_history_and_cutoff_ties(self):
        first = self.detail('A', 15)
        later = self.detail('B', 15)
        with (tempfile.TemporaryDirectory() as tmp,
              patch.object(campaign, 'HERE', Path(tmp)), patch.object(campaign, 'OUT', Path(tmp)),
              patch.object(campaign.research, 'account') as recent):
            recent.return_value = {'A': first}
            campaign.simulation_history('owner')
            recent.assert_called_once_with(full=True, cutoff=None)
            recent.return_value = {'B': later}
            self.assertEqual(campaign.simulation_history('owner'), {'A': first, 'B': later})
            recent.assert_called_with(full=False, cutoff=first['dateCreated'])
            recent.return_value = {'C': {**first, 'author': 'other'}}
            with self.assertRaisesRegex(RuntimeError, 'account differs'):
                campaign.simulation_history('owner')
            self.assertEqual(campaign.load('consultant-history.json', {})['rows'], [first, later])


class RegistrationTests(unittest.TestCase):
    def test_kth_element_needs_its_own_named_k(self):
        for code in ('kth_element(close,14)', 'kth_element(close,14,2)',
                     'add(kth_element(close,14,k=1),kth_element(open,14,2),filter=true)'):
            with self.subTest(code=code):
                errors = campaign.inspect_request(request(code))['errors']
                self.assertEqual([e['category'] for e in errors], ['missing_argument'])
                self.assertEqual(errors[0]['start'], code.rindex('kth_element'))
        code = 'x0=if_else(volume>0,close,NaN); ts_delay(kth_element(x0,14,k=2),1)'
        self.assertEqual(campaign.inspect_request(request(code))['errors'], [])

    def test_preview_uses_registered_parent_settings_after_review(self):
        from brain_idea_variants import prepare
        jobs = [dict(id='A', family='test', state='running', request=request('ts_mean(close,20)'))]
        jobs[0]['request']['settings']['decay'] = 9
        response = prepare(jobs, ['A'], windows=['21-40'], groups=['INDUSTRY'])
        rows = []
        for name, item in zip(['B', 'C'], response['preview']):
            draft = item['draft']
            rows.append(proposal(name, draft['formula'], parent=draft['parent'], settings=draft['settings']))
        with tempfile.TemporaryDirectory() as directory:
            batch = Path(directory) / 'candidates.json'
            campaign.research.write(batch, rows)
            with (patch.object(campaign.dispatch, 'STATE', Path(directory) / 'state.json'),
                  patch.object(campaign.reserve, 'reference', return_value=([], []))):
                self.assertEqual(len(campaign.register(jobs, {}, [batch])), 2)
                self.assertEqual(len(jobs), 1)
                jobs[0]['state'] = 'complete'
                self.assertEqual(campaign.register(jobs, {}, [batch]), [])
                self.assertEqual([j['state'] for j in jobs[1:]], ['planned', 'planned'])
                self.assertEqual(jobs[1]['request']['regular'], 'ts_delay(ts_mean(close,20),20)')
                self.assertEqual(jobs[1]['request']['settings'], jobs[0]['request']['settings'])
                self.assertEqual(jobs[2]['request']['settings'],
                                 jobs[0]['request']['settings'] | {'neutralization': 'INDUSTRY'})

    def test_registers_one_mixed_batch_before_any_sends(self):
        jobs = []
        rows = [proposal('a', 'rank(close)'), proposal('b', 'rank(close)'),
                proposal('c', 'missing_operator(close)')]
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory) / 'results-state.json'
            batch = state.with_name('batch.json')
            campaign.research.write(batch, rows)
            with (patch.object(campaign.dispatch, 'STATE', state),
                  patch.object(campaign.dispatch, 'save', wraps=campaign.dispatch.save) as save,
                  patch.object(campaign.reserve, 'reference', return_value=([], []))):
                self.assertEqual(campaign.register(jobs, {}, [batch]), [])
                self.assertEqual([j['state'] for j in jobs], ['planned', 'duplicate', 'invalid_formula'])
                self.assertEqual(campaign.research.read(state), jobs)
                self.assertEqual(campaign.register(jobs, {}, [batch]), [])
                save.assert_called_once_with(jobs)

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

    def test_reconciliation_retries_accepted_simulation_without_a_new_post(self):
        job = {**proposal('pending', 'rank(close)'), 'state': 'unresolved', 'simulation': 'existing',
               'request': request('rank(close)'), 'requestStartedAt': '2026-01-01T00:00:00+00:00',
               'dispatchCommand': 'dispatch-pending'}
        with tempfile.TemporaryDirectory() as directory:
            with (patch.object(campaign.dispatch, 'HERE', Path(directory)),
                  patch.object(campaign.dispatch, 'save'), patch.object(campaign.research, 'account', return_value={}) as check):
                campaign.dispatch.reconcile(job, [job])
                check.assert_called_once()
                self.assertEqual(job['state'], 'running')
                self.assertEqual(job['simulation'], 'existing')

    def test_peer_inflight_waits_then_reuses_and_parent_failure_settles(self):
        peer = {**proposal('peer', 'rank(close)'), 'state': 'running', 'request': request('rank(close)')}
        job = {**proposal('bad', 'rank(volume)'), 'state': 'failed', 'request': request('rank(volume)')}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            batch = path / 'batch-01.json'
            campaign.research.write(batch, [proposal('copy', 'rank(close)'), proposal('child', 'rank(open)', parent='bad')])
            jobs = [job]
            with (patch.object(campaign.dispatch, 'STATE', path / 'results-state.json'),
                  patch.object(campaign.reserve, 'reference', return_value=([], []))):
                waiting = campaign.register(jobs, {}, [batch], peers=[peer])
                self.assertEqual([row['id'] for row in waiting], ['copy'])
                self.assertEqual(jobs[1]['state'], 'parent_failed')
                peer.update(state='complete', detail={'id': 'original', 'is': {'sharpe': 1.5},
                            'settings': peer['request']['settings'] | campaign.research.FULL_WINDOW,
                            'regular': {'code': 'rank(close)'}})
                self.assertFalse(campaign.register(jobs, {}, [batch], peers=[peer]))
                self.assertEqual(jobs[-1]['state'], 'duplicate')
                self.assertEqual(jobs[-1]['returnedDetail']['id'], 'original')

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


class AutomaticAdmissionTests(unittest.TestCase):
    def measured(self, ident, role='candidate', grade='SPECTACULAR'):
        req = request('rank(close)')
        return {**proposal(ident, req['regular'], role=role), 'state': 'complete',
                'request': req, 'alpha': ident,
                'detail': {'id': ident, 'type': 'REGULAR', 'grade': grade, 'regular': {'code': req['regular']},
                           'is': {}, 'settings': req['settings'] | campaign.research.FULL_WINDOW}}

    def test_all_consultant_roles_checked_without_nomination(self):
        control = self.measured('control', 'control')
        candidate = self.measured('candidate', grade=None)
        low = self.measured('old', grade='EXCELLENT')
        low['detail']['settings']['startDate'] = '2019-01-01'
        control['admission'] = {'status': 'ineligible', 'reason': 'control or grade'}
        with patch.object(campaign.reserve, 'admit', side_effect=[
                {'status': 'admitted', 'alpha': 'control'},
                {'status': 'rejected', 'alpha': 'candidate', 'reason': '逐对相关未通过',
                 'pairs': [{'against': 'old', 'r': .72, 'allowed': False}]}]) as admit:
            self.assertTrue(campaign.evaluate_admission(control, None))
            self.assertTrue(campaign.evaluate_admission(candidate, None))
            self.assertFalse(campaign.evaluate_admission(low, None))
            self.assertFalse(campaign.evaluate_admission(control, None))
            self.assertEqual(admit.call_count, 2)
            self.assertTrue(admit.call_args_list[0].args[0]['reserveByAlpha'])
        self.assertEqual(enhancement_todos([control, candidate, low])[0]['conflicts'][0]['against'], 'old')

    def test_basic_failure_includes_actual_check_and_is_deferred(self):
        job = self.measured('subpool', role='control')
        job['detail']['is']['checks'] = [
            {'name': name, 'result': 'PASS'} for name in sorted(campaign.reserve.BASIC_CHECKS)
            if name != 'LOW_SUB_UNIVERSE_SHARPE'
        ] + [{'name': 'LOW_SUB_UNIVERSE_SHARPE', 'result': 'FAIL', 'value': .68, 'limit': .85}]
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(campaign, 'HERE', Path(directory)):
                campaign.evaluate_admission(job, lambda path: self.fail('Failed basic check must not call BRAIN'))
            self.assertEqual(job['admission']['failedChecks'], [
                {'name': 'LOW_SUB_UNIVERSE_SHARPE', 'result': 'FAIL', 'value': .68, 'limit': .85}])
            state = Path(directory) / 'results-state.json'
            campaign.research.write(state, [job])
            todo = read_feedback(state, 'test')['enhancementTodos'][0]
            self.assertEqual(todo['id'], 'subpool')
            self.assertEqual(todo['failedChecks'], job['admission']['failedChecks'])
            campaign.research.write(state.with_name('enhancement-decisions.json'),
                                    {'subpool': {'decision': 'close', 'reason': 'No economically grounded change'}})
            self.assertEqual(read_feedback(state, 'test')['enhancementTodos'], [])

    def test_slow_cloud_check_is_retried_after_handoff(self):
        row = self.measured('slow', grade=None)
        pending = {'status': 'pending', 'alpha': 'slow', 'coexistenceChecked': True,
                   'fullCheck': {'status': 200, 'body': {'is': {'checks': [
                       {'name': 'PROD_CORRELATION', 'result': 'PENDING'}]}}}}
        with patch.object(campaign.reserve, 'admit', side_effect=[
                *[deepcopy(pending) for _ in range(4)], {'status': 'admitted', 'alpha': 'slow'}]):
            for _ in range(4):
                row['checkDue'] = 0
                campaign.evaluate_admission(row, None)
            self.assertEqual(row['admission']['status'], 'deferred')
            self.assertFalse(campaign.admission_pending(row))
            self.assertEqual(len(row['checkHistory']), 4)
            self.assertFalse(campaign.evaluate_admission(row, None))
            row['checkDue'] = 0
            self.assertTrue(campaign.evaluate_admission(row, None))
            self.assertEqual(row['admission']['status'], 'admitted')

    def test_earliest_due_check_precedes_recent_retry_without_stopping_local_review(self):
        retry, first, later, fresh = [self.measured(k) for k in ('retry','first','later','fresh')]
        jobs = [retry, first, later, fresh]
        for row, due in zip(jobs, (99, 53, 122)):
            row.update(admission=dict(status='pending',coexistenceChecked=True), checkDue=due)
        later['admission']['status'] = 'deferred'
        retry['checkAttempts'] = 1
        queued = dict(status='pending',coexistenceChecked=True)
        checked = dict(queued,fullCheck={'status':200})
        with (patch.object(campaign.time, 'time', return_value=100),
              patch.object(campaign.reserve, 'admit', side_effect=[queued,checked]) as admit):
            self.assertFalse(campaign.evaluate_admission(retry, None, jobs=jobs))
            self.assertFalse(campaign.evaluate_admission(later, None, jobs=jobs))
            self.assertFalse(campaign.evaluate_admission(first, None, jobs=jobs, allow_platform_check=False))
            self.assertTrue(campaign.evaluate_admission(fresh, None, jobs=jobs))
            self.assertFalse(admit.call_args.kwargs['allow_platform_check'])
            self.assertNotIn('checkAttempts', fresh)
            self.assertTrue(campaign.evaluate_admission(first, None, jobs=jobs))
            self.assertTrue(admit.call_args.kwargs['allow_platform_check'])
            self.assertEqual(first['checkDue'], 130)
            self.assertEqual(first['checkAttempts'], 1)
            self.assertEqual(admit.call_count, 2)
        self.assertIs(campaign.next_correlation_check(jobs, 131), retry)
        retry['admission']['status'] = 'rejected'
        self.assertIsNone(campaign.next_correlation_check(jobs, 121))
        self.assertIs(campaign.next_correlation_check(jobs, 131), later)
        self.assertEqual(jobs, [retry, first, later, fresh])

    def test_global_delay_expires_during_local_reviews_without_advancing_a_new_arrival(self):
        first, rejected, fresh = jobs = [self.measured(k) for k in ('waiting','failed','new')]
        first.update(admission=dict(status='pending',coexistenceChecked=True), checkDue=1.)
        queued = dict(status='pending',coexistenceChecked=True)
        outcomes = [dict(status='rejected'), queued, dict(queued,fullCheck={'status':200})]
        with (patch.object(campaign.time,'time',return_value=29.7) as clock,
              patch.object(campaign.reserve,'admit',side_effect=outcomes) as admit):
            for row in (first,rejected):
                campaign.evaluate_admission(row,None,allow_platform_check=False,jobs=jobs)
            self.assertEqual(admit.call_count,1)
            clock.return_value = 30.1
            campaign.evaluate_admission(fresh,None,allow_platform_check=True,jobs=jobs)
            self.assertFalse(admit.call_args.kwargs['allow_platform_check'])
            self.assertNotIn('checkHistory',fresh)
            self.assertIs(campaign.next_correlation_check(jobs,clock.return_value),first)
            clock.return_value = 31.
            campaign.evaluate_admission(first,None,allow_platform_check=True,jobs=jobs)
            self.assertTrue(admit.call_args.kwargs['allow_platform_check'])
            self.assertEqual(first['checkAttempts'],1)
            self.assertEqual(admit.call_count,3)

    def test_empty_check_retry_uses_only_alternate_due_turns(self):
        oldest, later, earlier = [self.measured(k) for k in ('first', 'later', 'earlier')]
        oldest.update(admission=dict(status='pending', coexistenceChecked=True), checkDue=1.)
        for row, start in ((later, '00:05:00'), (earlier, '00:01:00')):
            response = dict(status=200, body='', headers={'retry-after':'1.0'})
            row.update(admission=dict(status='deferred', coexistenceChecked=True, fullCheck=response),
                       checkDue=1300., checkHistory=[campaign.check_attempt(response, '1970-01-01T'+start+'Z')])
        jobs = [oldest, later, earlier]
        self.assertIs(campaign.next_correlation_check(jobs, 1300), oldest)
        finished = dict(admission=dict(status='rejected'), checkHistory=[dict(status=200)])
        jobs.append(finished)
        self.assertIs(campaign.next_correlation_check(jobs, 1299), oldest)
        self.assertIs(campaign.next_correlation_check(jobs, 1300), earlier)
        self.assertIs(campaign.next_correlation_check(jobs, 1860), later)
        self.assertIs(campaign.next_correlation_check(jobs, 2100), oldest)
        with (patch.object(campaign.time, 'time', return_value=1300),
              patch.object(campaign.reserve, 'admit', return_value=dict(
                  status='pending', coexistenceChecked=True, fullCheck=dict(status=429))) as admit):
            self.assertFalse(campaign.evaluate_admission(earlier, None, allow_platform_check=False, jobs=jobs))
            admit.assert_not_called()
            self.assertTrue(campaign.evaluate_admission(earlier, None, jobs=jobs))
            self.assertIs(campaign.next_correlation_check(jobs, 1350), oldest)
            self.assertEqual(admit.call_count, 1)

    def test_only_exact_empty_checks_with_retry_header_may_move_up(self):
        oldest, other = self.measured('oldest'), self.measured('other')
        oldest.update(admission=dict(status='pending', coexistenceChecked=True), checkDue=1.)
        other.update(admission=dict(status='pending', coexistenceChecked=True), checkDue=100.)
        for status, body, delay in ((200, '', None), (200, '', '0'), (200, None, '1'),
                                    (200, ' ', '1'), (200, {}, '1'), (429, '', '1'), (200, '', '1')):
            response = dict(status=status, body=body, headers={'retry-after':delay})
            other['admission']['fullCheck'] = response
            other['checkHistory'] = [campaign.check_attempt(response, '1970-01-01T00:00:00Z')]
            self.assertIs(campaign.next_correlation_check([oldest,other], 899), oldest)
            expected = other if (status, body, delay)==(200, '', '1') else oldest
            self.assertIs(campaign.next_correlation_check([oldest,other], 900), expected)

    def test_first_response_keeps_odd_turns_and_requires_the_whole_simulation_verdict(self):
        oldest, pending, candidate, later = [self.measured(k) for k in ('old','unknown','candidate','later')]
        for due, row in enumerate((oldest, pending, candidate, later), 1001):
            row.update(checkDue=due, admission=dict(status='pending', coexistenceChecked=True))
        checks = [dict(name=k, result='PASS') for k in campaign.v4.BASIC | {'LOW_2Y_SHARPE'}]
        candidate['detail']['is']['checks'] = checks + [dict(name='HT_TURNOVER', result='WARNING')]
        later['detail']['is']['checks'] = checks
        pending['detail']['is']['checks'] = checks + [dict(name='HT_AFTER_COST_SHARPE', result='WARNING')]
        past = dict(admission=dict(status='rejected'))
        jobs = [later, candidate, pending, oldest, past]
        def attempt(n, status=429):
            return dict(status=status, at=f'1970-01-01T00:{n:02}:00Z')
        for n in range(1, 18):
            past['checkHistory'] = [attempt(i) for i in range(1,n)]
            self.assertIs(campaign.next_correlation_check(jobs, 1200), candidate if n % 8 == 0 else oldest)
        past['checkHistory'] = [attempt(i) for i in range(2,8)]
        candidate['checkHistory'] = [attempt(1)]
        self.assertIs(campaign.next_correlation_check(jobs, 1200), candidate)
        candidate['checkDue'] = 1201
        self.assertIs(campaign.next_correlation_check(jobs, 1200), later)
        candidate['checkDue'] = 1003
        candidate['admission']['coexistenceChecked'] = False
        self.assertIs(campaign.next_correlation_check(jobs, 1200), later)
        candidate['admission']['coexistenceChecked'] = True
        candidate['checkHistory'] = [attempt(1,200), attempt(2)]
        past['checkHistory'].pop(0)
        self.assertIs(campaign.next_correlation_check(jobs, 1200), later)
        later['admission']['fullCheck'] = dict(status=200)
        self.assertIs(campaign.next_correlation_check(jobs, 1200), oldest)

    def test_first_response_preserves_expiring_or_multiple_rechecks_and_skips_recent_clusters(self):
        oldest, candidate = [self.measured(k) for k in ('old','candidate')]
        for due, row in enumerate((oldest, candidate), 1):
            row.update(checkDue=due, admission=dict(status='pending', coexistenceChecked=True))
        candidate['detail']['is']['checks'] = [
            dict(name=k, result='PASS') for k in campaign.v4.BASIC | {'IS_LADDER_SHARPE'}]
        def empty(k, at, due=5):
            raw = dict(status=200, body='', headers={'retry-after':'1.0'})
            return dict(id=k, checkDue=due, admission=dict(status='deferred', coexistenceChecked=True, fullCheck=raw),
                        checkHistory=[campaign.check_attempt(raw, '1970-01-01T'+at+'Z')])
        waiting = empty('waiting','00:00:00')
        past = dict(admission=dict(status='rejected'), checkHistory=[
            dict(status=429, at=f'1970-01-01T00:{i:02}:00Z') for i in range(2,8)])
        jobs = [oldest, candidate, waiting, past]
        self.assertIs(campaign.next_correlation_check(jobs, 1499), candidate)
        self.assertIs(campaign.next_correlation_check(jobs, 1500), waiting)
        jobs.append(empty('also','00:01:00'))
        past['checkHistory'].pop()
        self.assertIs(campaign.next_correlation_check(jobs, 1400), waiting)
        jobs.pop()
        for i in range(3):
            jobs.append(empty(str(i),'00:20:00',2100))
        past['checkHistory'] = past['checkHistory'][:3]
        self.assertIs(campaign.next_correlation_check(jobs, 1400), waiting)
        self.assertIs(campaign.next_correlation_check(jobs, 1801), candidate)

    def test_spare_even_turn_requires_previous_due_and_never_postpones_a_recheck(self):
        oldest, candidate = [self.measured(k) for k in ('old','candidate')]
        for row in (oldest, candidate):
            row.update(checkDue=0, admission=dict(status='pending', coexistenceChecked=True))
        candidate['detail']['is']['checks'] = [
            dict(name=k, result='PASS') for k in campaign.v4.BASIC | {'IS_LADDER_SHARPE'}]
        past = dict(admission=dict(status='rejected'), checkHistory=[
            dict(status=429, at=f'1970-01-01T00:{i:02}:00Z', elapsedSeconds=1) for i in range(1,10)])
        jobs = [oldest, candidate, past]
        candidate['checkDue'] = 480
        self.assertIs(campaign.next_correlation_check(jobs, 960), oldest)
        candidate['checkDue'] = 479
        self.assertIs(campaign.next_correlation_check(jobs, 960), candidate)
        empty = dict(status=200, body='', headers={'retry-after':'1.0'})
        waiting = dict(checkDue=90, admission=dict(status='pending', coexistenceChecked=True, fullCheck=empty),
                       checkHistory=[campaign.check_attempt(empty, '1970-01-01T00:01:00Z')])
        past['checkHistory'].pop(0)
        self.assertIs(campaign.next_correlation_check([*jobs, waiting], 960), waiting)

    def test_spare_first_check_observes_eight_request_gap_across_versions_and_restart(self):
        for code in (200,429):
            oldest, first, second = [self.measured(k) for k in ('old','first','second')]
            for due, row in enumerate((oldest, first, second),1):
                row.update(checkDue=due, admission=dict(status='pending', coexistenceChecked=True))
            for row in (first, second):
                row['detail']['is']['checks'] = [
                    dict(name=k, result='PASS') for k in campaign.v4.BASIC | {'LOW_2Y_SHARPE'}]
            def attempt(n, status=429):
                return dict(status=status, at=f'1970-01-01T00:{n:02}:00Z')
            past = dict(admission=dict(status='rejected'), checkHistory=[attempt(i) for i in range(2,10)])
            first['checkHistory'] = [attempt(1)]
            jobs = [first, second, oldest, past]
            self.assertIs(campaign.next_correlation_check(jobs, 600), first)
            first['checkHistory'].append(attempt(10,code))
            first['checkDue'] = 630
            for n in range(11,19):
                copy = deepcopy(jobs)
                turn = campaign.next_correlation_check(copy,n*60)
                self.assertIs(turn, copy[1] if n==18 else copy[2])
                past['checkHistory'].append(attempt(n))

    def test_wait_expires_while_loading_daily_pnl_and_oldest_check_gets_the_same_round(self):
        first, second, before, after = [self.measured(k) for k in ('first', 'second', 'before', 'after')]
        jobs = [second, first, before, after]
        first.update(admission=dict(status='deferred', coexistenceChecked=True), checkDue=2.)
        second.update(admission=dict(status='pending', coexistenceChecked=True), checkDue=5.)
        until = 30.
        visited = []
        queued = dict(status='pending', coexistenceChecked=True)
        with patch.object(campaign.time, 'time', return_value=22.) as clock:
            def classify(job, get, here, *, current_idea, allow_platform_check):
                nonlocal until
                visited.append((job['id'],allow_platform_check))
                clock.return_value += 11.
                if allow_platform_check:
                    until = clock.return_value + 30.
                    return dict(queued,fullCheck=dict(status=429))
                return dict(queued)

            with patch.object(campaign.reserve, 'admit', side_effect=classify):
                for job in campaign.admission_turns(jobs, lambda now: now >= until):
                    campaign.evaluate_admission(job, None, allow_platform_check=clock.return_value >= until, jobs=jobs)
        self.assertEqual(visited, [('before', False), ('first', True), ('after', False)])
        self.assertNotIn('checkHistory', after)
        self.assertNotIn('checkHistory', second)

    def test_free_slot_returns_to_dispatch_between_reviews_and_preserves_due_check(self):
        waiting, first, second = jobs = [self.measured(k) for k in ('old', 'first', 'second')]
        waiting.update(admission=dict(status='pending', coexistenceChecked=True), checkDue=30.)
        with patch.object(campaign.time, 'time', return_value=29.) as clock:
            turns = campaign.admission_turns(jobs, lambda now: now >= 30., refill=True)
            self.assertIs(next(turns), first)
            first.update(admission=dict(status='pending', coexistenceChecked=True), checkDue=64.)
            clock.return_value = 34.
            self.assertIs(next(turns), waiting)
            waiting['checkDue'] = 64.
            self.assertEqual(list(turns), [])
            self.assertEqual(list(campaign.admission_turns(jobs, lambda now: now >= 64.)), [second])

    def test_refill_respects_global_throttle_opening_and_batch(self):
        planned = dict(id='one', family='current', state='planned')
        throttle = dict(id='two', family='other', state='throttled', dispatchDue=120.)
        later = dict(id='three', family='current', state='planned', dispatchDue=150.)
        jobs = [planned, throttle, later]
        self.assertEqual(campaign.dispatch_queue(jobs, {'one'}, 'current', 119.), [])
        self.assertEqual(campaign.dispatch_queue(jobs, None, 'current', 120.), [planned])
        self.assertEqual(campaign.dispatch_queue(jobs, {'three'}, 'current', 150.), [later])
        self.assertEqual(campaign.dispatch_queue(jobs, None, None, 150.), jobs)

    def test_poll_due_during_comparison_waits_only_for_the_due_check(self):
        first, second, waiting = [self.measured(k) for k in ('first', 'second', 'waiting')]
        waiting.update(admission=dict(status='pending', coexistenceChecked=True), checkDue=75.)
        running = dict(id='running', state='running',
                       dispatch={'at': '1970-01-01T00:00:00Z', 'headers': {'retry-after': '90'}})
        jobs = [first, second, waiting, running]
        with patch.object(campaign.time, 'time', return_value=70.) as clock:
            turns = campaign.admission_turns(jobs, lambda now: now >= 75.)
            self.assertIs(next(turns), first)
            clock.return_value = 91.
            self.assertIs(next(turns), waiting)
            self.assertEqual(list(turns), [])
            first['admission'] = {'status': 'rejected'}
            self.assertEqual(list(campaign.admission_turns(jobs, lambda now: False)), [second])
            clock.return_value = 80.
            first.pop('admission')
            self.assertEqual(list(campaign.admission_turns(jobs, lambda now: False)), [first, second])

    def test_fill_slots_uses_current_allocation_and_stops_on_ambiguous_receipt(self):
        allocation = {'slots': 2, 'priority': ['last']}
        jobs = [dict(id=k, family='test', state='planned') for k in ('first', 'next', 'last')]
        jobs.append(dict(id='live', state='running'))
        sent = []

        def send(job, _jobs):
            sent.append(job['id'])
            job['state'] = 'uncertain'

        with (patch.object(campaign, 'load', return_value=allocation),
              patch.object(campaign.dispatch, 'stopped', return_value=False),
              patch.object(campaign.dispatch, 'send', side_effect=send)):
            campaign.fill_slots(jobs, None, 'test', 8, float('inf'))
            self.assertEqual(sent, ['last'])
            campaign.fill_slots(jobs, None, 'test', 8, float('inf'))
            self.assertEqual(sent, ['last'])
            allocation['slots'] = 8
            allocation['shutdown'] = {'drainAt': '1970-01-01T00:00:00Z'}
            campaign.fill_slots(jobs, None, 'test', 8, float('inf'))
            self.assertEqual(sent, ['last'])
            allocation.pop('shutdown')
            campaign.fill_slots(jobs, None, 'test', 8, float('inf'))
            self.assertEqual(sent, ['last', 'first'])

    def test_unlimited_run_refills_after_due_check_before_local_review(self):
        for target in (None, 1):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                visits = []
                waiting = self.measured('waiting')
                waiting.update(admission=dict(status='pending', coexistenceChecked=True))
                planned = [dict(proposal(k, 'rank(open)'), state='planned', request=request('rank(open)'))
                           for k in ('one', 'two', 'three')]
                campaign.research.write(root / 'results-state.json', [waiting, self.measured('local'), *planned])
                campaign.research.write(root / 'slot-allocation.json', {'slots': 2})

                def admit(job, get, *_args, **kwargs):
                    visits.append(job['id'])
                    self.assertEqual(kwargs['allow_platform_check'], job['id'] == 'waiting')
                    if job['id'] == 'waiting':
                        return dict(status='pending', coexistenceChecked=True, fullCheck=get('/alphas/waiting/check'))
                    return dict(status='pending', coexistenceChecked=True)

                def send(job, _jobs):
                    visits.append(job['id'])
                    job['state'] = 'running'

                with (patch.object(campaign, 'HERE', root), patch.object(campaign, 'TARGET', target),
                      patch.object(campaign, 'simulation_history', return_value={}),
                      patch.object(campaign, 'sample_activity', return_value={'accountActivity': {'httpStatus': 200}}),
                      patch.object(campaign, 'register', return_value=[]),
                      patch.object(campaign.reserve, 'reference', return_value=([{'id': 'old', 'author': 'owner'}], [])),
                      patch.object(campaign.reserve, 'refresh_submitted'),
                      patch.object(campaign.reserve, 'admit', side_effect=admit),
                      patch.object(campaign.research, 'get', return_value={'body': {'id': 'owner'}}),
                      patch.object(campaign.research, 'api', return_value={'status': 200, 'body': ''}) as api,
                      patch.object(campaign.dispatch, 'stopped', return_value=False),
                      patch.object(campaign.dispatch, 'save'),
                      patch.object(campaign.dispatch, 'send', side_effect=send),
                      patch.object(campaign.time, 'time', return_value=1000),
                      patch.object(campaign.time, 'sleep', side_effect=StopIteration)):
                    with self.assertRaises(StopIteration):
                        campaign.run()
                    api.assert_called_once_with('/alphas/waiting/check')
                if target is None:
                    self.assertEqual(visits, ['waiting', 'one', 'two', 'local'])
                else:
                    self.assertEqual(visits, ['waiting', 'local', 'one', 'two'])

    def test_end_of_local_round_checks_due_time_again_and_honors_longer_wait(self):
        waiting, fresh = [self.measured(k) for k in ('waiting', 'fresh')]
        waiting.update(admission=dict(status='pending', coexistenceChecked=True), checkDue=31.)
        with patch.object(campaign.time, 'time', return_value=29.) as clock:
            turns = campaign.admission_turns([waiting, fresh], lambda now: now >= 30.)
            self.assertIs(next(turns), fresh)
            clock.return_value = 32.
            self.assertEqual(list(turns), [waiting])
            self.assertEqual(list(campaign.admission_turns([waiting], lambda now: now >= 1200.)), [])
            self.assertEqual(list(campaign.admission_turns([waiting], lambda now: True)), [waiting])

    def test_restart_honors_check_delay_across_versions(self):
        row = self.measured('slow')
        receipt = {'status': 429, 'headers': {'retry-after': '1200'}}
        pending = {'status': 'pending', 'coexistenceChecked': True, 'fullCheck': receipt}
        row['checkAttempts'] = 3
        with (patch.object(campaign.time, 'time', return_value=1000),
              patch.object(campaign.research, 'now', return_value='1970-01-01T00:16:40Z'),
              patch.object(campaign.reserve, 'admit', return_value=pending)):
            campaign.evaluate_admission(row, None)
        self.assertEqual(row['admission']['status'], 'deferred')
        self.assertEqual(row['checkDue'], 2200)
        other = {'checkHistory': [{'at': '1970-01-01T00:20:00Z', 'status': 200}]}
        self.assertEqual(campaign.resume_check_time([row, other]), 2200)
        row['checkHistory'][-1].pop('retryAfter')
        self.assertEqual(campaign.resume_check_time([row, other]), 2200)
        receipt['headers'].clear()
        self.assertEqual(campaign.resume_check_time([row, other]), 1230)
        self.assertEqual(campaign.resume_check_time([{'checkDue': 5000}]), 0)

    def test_partial_correlation_value_remains_after_empty_retry(self):
        row = self.measured('partial')
        checks = [dict(name='SELF_CORRELATION',result='PASS',value=0.6563),
                  dict(name='PROD_CORRELATION',result='ERROR',limit=0.7)]
        replies = [dict(status=200,body={'is':{'checks':checks}}),dict(status=200,body=None)]
        with patch.object(campaign.reserve, 'admit', side_effect=[
                dict(status='pending',coexistenceChecked=True,fullCheck=response) for response in replies]):
            for _ in replies:
                row['checkDue'] = 0
                self.assertTrue(campaign.evaluate_admission(row, None))
        self.assertEqual(row['checkHistory'][0]['values'], {'SELF_CORRELATION':0.6563})
        self.assertEqual(row['checkHistory'][1]['values'], {})
        self.assertEqual(row['admission']['status'], 'pending')

    def test_check_records_the_queue_decision_before_a_recheck_becomes_due(self):
        oldest, retry = jobs = [self.measured(k) for k in ('oldest', 'retry')]
        oldest.update(admission=dict(status='pending', coexistenceChecked=True), checkDue=1.)
        empty = dict(status=200, body='', headers={'retry-after': '1.0'})
        retry.update(admission=dict(status='deferred', coexistenceChecked=True, fullCheck=empty),
                     checkDue=960., checkHistory=[campaign.check_attempt(empty, '1970-01-01T00:01:00Z')])
        limited = dict(status=429, body={'detail': 'THROTTLED'}, elapsedSeconds=.7)
        with (patch.object(campaign.time, 'time', return_value=956.) as clock,
              patch.object(campaign.research, 'now', return_value='1970-01-01T00:16:05Z')):
            def compare(*args, **kwargs):
                clock.return_value = 965.
                self.assertIs(campaign.next_correlation_check(jobs, clock.return_value), retry)
                return dict(status='pending', coexistenceChecked=True, fullCheck=limited)

            with patch.object(campaign.reserve, 'admit', side_effect=compare):
                self.assertTrue(campaign.evaluate_admission(oldest, None, jobs=jobs))
        attempt, = oldest['checkHistory']
        self.assertEqual(attempt['selectedAt'], '1970-01-01T00:15:56+00:00')
        self.assertEqual(attempt['at'], '1970-01-01T00:16:05Z')
        self.assertEqual(attempt['response'], limited)
        self.assertNotIn('selectedAt', retry['checkHistory'][0])
        self.assertEqual(oldest['checkDue'], 995.)

    def test_last_structured_receipt_survives_throttled_and_empty_retries(self):
        row = self.measured('old')
        checks = [dict(name='SELF_CORRELATION', result='PASS', value=.4989),
                  dict(name='PROD_CORRELATION', result='ERROR'),
                  dict(name='HT_AFTER_COST_SHARPE', result='WARNING')]
        first = dict(status=200, elapsedSeconds=.7, body={'is': {'checks': checks}})
        row['admission'] = dict(status='pending', coexistenceChecked=True, fullCheck=first)
        row['checkHistory'] = [dict(at='2026-12-18T10:20:30Z', status=200, elapsedSeconds=.7,
                                    verdicts={'SELF_CORRELATION': 'PASS', 'PROD_CORRELATION': 'ERROR'})]
        row['checkAttempts'] = 1
        throttle = dict(status=429, headers={'retry-after': None}, body={'detail': 'THROTTLED'})
        empty = dict(status=200, headers={'retry-after': '1.0'}, body='')
        replies = [dict(status='pending', coexistenceChecked=True, fullCheck=x) for x in (throttle, empty)]
        with patch.object(campaign.reserve, 'admit', side_effect=replies):
            for _ in replies:
                row['checkDue'] = 0
                campaign.evaluate_admission(row, None)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'results-state.json'
            campaign.research.write(path, [row])
            saved, = campaign.research.read(path)
        history = saved['checkHistory']
        self.assertEqual([h['response'] for h in history], [first, throttle, empty])
        self.assertEqual(history[0]['values'], {'SELF_CORRELATION': .4989})
        self.assertEqual([h['retryAfter'] for h in history], [0, 0, 1])
        self.assertEqual([h['verdicts'] for h in history[1:]], [{}, {}])
        self.assertEqual(saved['checkAttempts'], 3)
        self.assertEqual(saved['admission'], replies[-1])

    def test_unavailable_check_remains_pending_with_a_timed_attempt(self):
        for error, category in [('Browser response unavailable for /check', 'responseTimeout'),
                                ('Failed to fetch', 'fetchFailed')]:
            row = self.measured('slow')
            def admit(candidate, get, *args, **kwargs):
                return {'status': 'pending', 'coexistenceChecked': True,
                        'fullCheck': get('/alphas/slow/check')}
            with (patch.object(campaign.research, 'api', side_effect=RuntimeError(error)) as api,
                  patch.object(campaign.time, 'monotonic', side_effect=[5,145]),
                  patch.object(campaign.reserve, 'admit', side_effect=admit)):
                campaign.evaluate_admission(row, campaign.timed_check)
            api.assert_called_once_with('/alphas/slow/check')
            self.assertTrue(campaign.admission_pending(row))
            attempt = row['checkHistory'][-1]
            self.assertEqual(attempt['elapsedSeconds'], 140)
            self.assertEqual(attempt['transportError'], category)
            self.assertIsNone(attempt['status'])
            self.assertNotIn(error, str(row))
        with (patch.object(campaign.research, 'api', side_effect=RuntimeError('Protocol mismatch')),
              self.assertRaisesRegex(RuntimeError, 'Protocol mismatch')):
            campaign.timed_check('/alphas/slow/check')

    def test_check_401_blocks_dispatch_until_owner_is_verified(self):
        waiting = self.measured('waiting')
        waiting['detail'].update(author='owner', dateCreated='2026-01-01')
        waiting['admission'] = dict(status='pending', coexistenceChecked=True)
        planned = dict(proposal('planned', 'rank(open)'), state='planned', request=request('rank(open)'))
        issued = []

        def check(job, get, *args, **kwargs):
            response = get('/alphas/waiting/check')
            return dict(status='pending', coexistenceChecked=True, fullCheck=response)

        def api(path):
            issued.append((clock.return_value, path))
            if path == '/users/self':
                return {'status': 200, 'body': {'id': 'owner'}}
            return {'status': 401, 'headers': {'retry-after': '60'}}

        def advance(seconds):
            if clock.return_value == 1060:
                raise StopIteration
            self.assertEqual(campaign.load('checkpoint.json', {})['phase'], 'waiting_for_login')
            clock.return_value += 30

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / 'brain-daily-submission' / 'day'
            archive.mkdir(parents=True)
            campaign.research.write(archive / 'account-latest.json', [waiting['detail']])
            campaign.research.write(root / 'results-state.json', [waiting, planned])
            campaign.research.write(root / 'slot-allocation.json', {'slots': 8})
            with (patch.object(campaign, 'HERE', root), patch.object(campaign, 'OUT', root),
                  patch.object(campaign.time, 'time', return_value=1000) as clock,
                  patch.object(campaign.time, 'sleep', side_effect=advance),
                  patch.object(campaign.reserve, 'reference', return_value=([waiting['detail']], [])),
                  patch.object(campaign.reserve, 'refresh_submitted'),
                  patch.object(campaign.reserve, 'admit', side_effect=check),
                  patch.object(campaign.research, 'get', return_value={'body': {'id': 'owner'}}),
                  patch.object(campaign.research, 'account', return_value={}),
                  patch.object(campaign.research, 'api', side_effect=api),
                  patch.object(campaign, 'sample_activity', return_value={'accountActivity': {'httpStatus': 200}}),
                  patch.object(campaign, 'register', return_value=[]),
                  patch.object(campaign.dispatch, 'STATE', root / 'results-state.json'),
                  patch.object(campaign.dispatch, 'stopped', return_value=False),
                  patch.object(campaign.dispatch, 'send') as send):
                with self.assertRaises(StopIteration):
                    campaign.run()
                self.assertEqual(issued, [(1000, '/alphas/waiting/check'), (1060, '/users/self'),
                                          (1060, '/alphas/waiting/check')])
                send.assert_not_called()
                self.assertEqual(campaign.load('checkpoint.json', {})['queued'], ['planned'])

    def test_pending_and_duplicate_do_not_create_enhancement_todos(self):
        pending = self.measured('pending')
        duplicate = self.measured('duplicate')
        duplicate['admission'] = {'status': 'rejected', 'alpha': 'duplicate',
                                  'reason': 'same_formula_settings existing'}
        with patch.object(campaign.reserve, 'admit', return_value={
                'status': 'pending', 'alpha': 'pending', 'reason': '等待完整检查'}) as admit:
            campaign.evaluate_admission(pending, None)
            self.assertTrue(campaign.admission_pending(pending))
            self.assertFalse(campaign.evaluate_admission(pending, None))
            self.assertEqual(admit.call_count, 1)
        self.assertEqual(enhancement_todos([pending, duplicate]), [])

    def test_target_met_still_checks_unprocessed_receipts(self):
        first = self.measured('first')
        first['admission'] = {'status': 'admitted', 'alpha': 'first'}
        control = self.measured('late-control', 'control')
        for job in (first, control):
            job['detail'].update(author='account', dateCreated='2026-01-01')
        active = [{'alpha': 'first', 'detail': first['detail']}]

        def admit(job, *_args, **_kwargs):
            active.append({'alpha': job['alpha'], 'detail': job['detail']})
            return {'status': 'admitted', 'alpha': job['alpha']}

        with tempfile.TemporaryDirectory() as directory:
            workdir = Path(directory)
            archive = workdir / 'brain-daily-submission' / 'old'
            archive.mkdir(parents=True)
            campaign.research.write(archive / 'account-latest.json', [first['detail']])
            campaign.research.write(workdir / 'baseline.json', {'submitted': [], 'reserve': []})
            campaign.research.write(workdir / 'results-state.json', [first, control])
            with (patch.object(campaign, 'HERE', workdir), patch.object(campaign, 'OUT', workdir),
                  patch.object(campaign, 'TARGET', 1),
                  patch.object(campaign.reserve, 'reference', side_effect=lambda: ([], active)),
                  patch.object(campaign.reserve, 'refresh_submitted'),
                  patch.object(campaign.reserve, 'admit', side_effect=admit) as check,
                  patch.object(campaign.research, 'get', return_value={'body': {'id': 'account'}}),
                  patch.object(campaign.research, 'account', return_value={}),
                  patch.object(campaign.research, 'api'),
                  patch.object(campaign, 'sample_activity'),
                  patch.object(campaign, 'record_usage'),
                  patch.object(campaign, 'handoff_current_round'),
                  patch.object(campaign.dispatch, 'STATE', workdir / 'results-state.json'),
                  patch.object(campaign.dispatch, 'stopped', return_value=False),
                  patch.object(campaign.dispatch, 'send', side_effect=AssertionError('No new simulation'))):
                campaign.run()
                self.assertEqual(check.call_count, 1)
                self.assertEqual(check.call_args.args[0]['id'], 'late-control')
            checkpoint = campaign.research.read(workdir / 'checkpoint.json')
            self.assertEqual(checkpoint['phase'], 'completed')
            self.assertEqual(checkpoint['pendingAdmissions'], [])
            self.assertEqual(set(checkpoint['admitted']), {'first', 'late-control'})

    def test_deferred_start_requires_its_own_reviewed_prediction(self):
        parent = self.measured('parent', role='control')
        parent['admission'] = {'status': 'rejected', 'alpha': 'parent', 'reason': '子池不足'}
        row = proposal('new', 'rank(open)', parent='parent', enhancementTodo='parent')
        with tempfile.TemporaryDirectory() as directory:
            batch = Path(directory) / 'batch.json'
            campaign.research.write(batch, [row])
            with patch.object(campaign.dispatch, 'STATE', batch.with_name('results-state.json')), \
                    patch.object(campaign.reserve, 'reference', return_value=([], [])):
                with self.assertRaisesRegex(ValueError, 'Missing economic prediction'):
                    campaign.register([parent], {}, [batch])
                row['prediction'] = 'A new, independently reviewed economic prediction'
                campaign.research.write(batch, [row])
                jobs = [parent]
                campaign.register(jobs, {}, [batch])
                self.assertEqual(jobs[1]['state'], 'planned')
                self.assertEqual(enhancement_todos(jobs)[0]['followUps'], ['new'])


if __name__ == '__main__':
    unittest.main()
