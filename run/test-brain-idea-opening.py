"""Offline checks for V3 opening, candidate groups and deferred research priority."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import brain_idea_opening as opening

CAMPAIGN = Path(__file__).resolve().parents[1] / 'output/alpha-idea-multi-agent-20261204/campaign.py'
spec = spec_from_file_location('v3_campaign', CAMPAIGN)
campaign = module_from_spec(spec)
spec.loader.exec_module(campaign)


def rejected(ident, family, *, state='complete'):
    return {'id': ident, 'family': family, 'alpha': ident, 'state': state,
            'detail': {'id': ident, 'grade': 'EXCELLENT', 'is': {'sharpe': 1.5}},
            'admission': {'status': 'rejected', 'alpha': ident, 'reason': 'LOW_SUB_UNIVERSE_SHARPE',
                          'failedChecks': ['LOW_SUB_UNIVERSE_SHARPE']}}


class AdmissionQueueTests(unittest.TestCase):
    def job(self, ident, status, due, attempts=0):
        settings = campaign.v4.WINDOW | dict(instrumentType='EQUITY', region='USA', delay=1, simulationMode='FULL')
        return {'id': ident, 'state': 'complete', 'checkDue': due, 'checkAttempts': attempts,
                'detail': {'id': ident, 'type': 'REGULAR', 'settings': settings, 'is': {'sharpe': 2}},
                'admission': {'status': status, 'coexistenceChecked': True}}

    def test_oldest_due_first_without_reordering_simulations(self):
        jobs = [self.job('retry', 'deferred', 70), self.job('future', 'pending', 101),
                self.job('first', 'pending', 20), self.job('same', 'deferred', 20),
                self.job('done', 'rejected', 0), self.job('new', None, 0)]
        del jobs[-1]['checkDue'], jobs[-1]['admission']
        original = jobs.copy()
        self.assertEqual([job['id'] for job in campaign.due_admissions(jobs, 100)],
                         ['first', 'same', 'retry', 'new'])
        self.assertEqual(jobs, original)

    def test_retries_cannot_starve_first_checks_or_bypass_cooldown(self):
        jobs = [self.job(str(i), 'deferred', 0, 4) for i in range(24)]
        jobs.append(self.job('first', 'pending', 1))
        checked = []

        def no_verdict(job, *args, **kwargs):
            checked.append(job['id'])
            return {'status': 'pending', 'coexistenceChecked': True, 'fullCheck': {'status': 200, 'body': ''}}

        with patch.object(campaign.reserve, 'admit', side_effect=no_verdict):
            for now in range(100, 1100, 40):
                with patch.object(campaign.time, 'time', return_value=now):
                    ready = campaign.due_admissions(jobs, now)
                    self.assertFalse(campaign.evaluate_admission(ready[0], None, allow_platform_check=False))
                    self.assertTrue(campaign.evaluate_admission(ready[0], None))
            self.assertEqual(checked, [job['id'] for job in jobs])
            self.assertEqual(jobs[0]['checkDue'], 1000)
            self.assertEqual(jobs[-1]['checkDue'], 1090)
            self.assertEqual(jobs[-1]['checkAttempts'], 1)
            self.assertEqual(campaign.due_admissions(jobs, 1090)[0]['id'], '0')


class OpeningTests(unittest.TestCase):
    def setUp(self):
        self.rng = random.Random(20261210)
        self.pools = {theme: [f'{theme}-{i}' for i in range(32)] for theme in range(1, 22)}

    def test_shared_themes_and_alternation_survive_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            path = directory / 'openings.json'
            themes, sources = [], []
            for i in range(22):
                worker = directory / ('a' if i % 2 else 'b')
                with opening.transaction(path) as state:
                    ticket = opening.claim(state, worker, self.pools, self.rng)
                    themes.append(ticket['theme'])
                    sources.append(ticket['source'])
                # Claim after restart returns the same ticket and group.
                with opening.transaction(path) as state:
                    self.assertEqual(opening.claim(state, worker, self.pools), ticket)
                    self.assertIsNone(opening.active_assignment(path, worker))
                    selected = ticket['offeredAlphaIds'][0] if ticket['source'] == 'existingAlpha' else None
                    opening.begin(state, worker, f'idea-{i}', selected)
                self.assertEqual(opening.active_assignment(path, worker)['family'], f'idea-{i}')
                with opening.transaction(path) as state:
                    opening.close(state, worker, '研究已完成')
            self.assertEqual(set(themes[:21]), set(range(1, 22)))
            self.assertEqual(len(set(themes[:21])), 21)
            self.assertNotEqual(themes[20], themes[21])
            self.assertEqual(sources, ['autonomous', 'existingAlpha'] * 11)

    def test_balanced_groups_and_used_starts(self):
        self.assertEqual(list(map(len, opening.balanced_groups(range(11), self.rng))), [11])
        self.assertEqual(list(map(len, opening.balanced_groups(range(12), self.rng))), [6, 6])
        state = opening.empty_state()
        alpha_ids = [str(i) for i in range(32)]
        shown, chosen = set(), set()
        for _ in range(4):
            group, cycle = opening.draw_group(state, 3, alpha_ids, self.rng)
            self.assertEqual(cycle, 1)
            self.assertEqual(len(group), 8)
            self.assertFalse(shown & set(group))
            shown.update(group)
            chosen.add(group[0])
            state['alphaPools']['3']['used'].append(group[0])
        self.assertEqual(shown, set(alpha_ids))
        next_group, cycle = opening.draw_group(state, 3, alpha_ids, self.rng)
        self.assertEqual(cycle, 2)
        self.assertFalse(chosen & set(next_group))
        remaining = next_group + sum(state['alphaPools']['3']['groupsRemaining'], [])
        self.assertEqual(set(remaining), set(alpha_ids) - chosen)
        self.assertEqual(len(remaining), 28)
        small = opening.empty_state()
        group, _ = opening.draw_group(small, 3, ['a', 'b'], self.rng)
        small['alphaPools']['3']['used'].append(group[0])
        self.assertEqual(opening.draw_group(small, 3, ['a', 'b'], self.rng)[0], group[1:])

    def test_outstanding_offer_is_reserved_and_empty_pool_falls_back(self):
        state = opening.empty_state()
        state['openings'] = [{'theme': 3, 'phase': 'offered', 'offeredAlphaIds': ['a', 'b']}]
        self.assertEqual(opening.draw_group(state, 3, ['a', 'b'], self.rng)[0], [])
        state = opening.empty_state()
        state['nextSource'] = 'existingAlpha'
        with tempfile.TemporaryDirectory() as directory:
            ticket = opening.claim(state, Path(directory), {}, self.rng)
            self.assertEqual(ticket['source'], 'autonomous')
            self.assertEqual(ticket['fallback'], 'noClassifiedAlpha')
            self.assertEqual(state['nextSource'], 'existingAlpha')

    def test_deferred_queue_takes_priority_across_executors(self):
        with tempfile.TemporaryDirectory() as directory:
            a, b = Path(directory) / 'a', Path(directory) / 'b'
            state = opening.empty_state()
            first = opening.claim(state, a, self.pools, self.rng)
            opening.begin(state, a, 'original')
            jobs = [rejected('parent', 'original', state='running')]
            opening.write(a / 'results-state.json', jobs)
            self.assertEqual(opening.claim(state, b, self.pools)['phase'], 'waitingForEnhancementTodos')
            with self.assertRaisesRegex(ValueError, 'Settle'):
                opening.close(state, a, '尚在途')
            jobs[0]['state'] = 'complete'
            opening.write(a / 'results-state.json', jobs)
            opening.close(state, a, '原题已完成')
            remaining = list(state['themesRemaining'])
            next_source = state['nextSource']
            todo = opening.claim(state, b, self.pools)
            self.assertEqual(todo['source'], 'enhancementTodo')
            self.assertEqual(todo['todo']['id'], 'parent')
            self.assertEqual(todo['todoWorkdir'], str(a.resolve()))
            self.assertEqual(opening.claim(state, a, self.pools)['phase'], 'waitingForEnhancementTodos')
            self.assertEqual(state['themesRemaining'], remaining)
            self.assertEqual(state['nextSource'], next_source)
            todo = opening.begin(state, b, 'enhancement')
            with self.assertRaisesRegex(ValueError, 'claimed rejected direct parent'):
                opening.validate_proposal(todo, {'id': 'child', 'family': 'enhancement', 'prediction': 'new'}, jobs)
            metadata = opening.validate_proposal(todo, {'id': 'child', 'family': 'enhancement', 'prediction': 'new',
                                                       'parent': 'parent', 'enhancementTodo': 'parent'}, jobs)
            self.assertEqual(metadata['startingAlpha'], 'parent')
            self.assertEqual(metadata['enhancementTodoSource'], str(a / 'results-state.json'))
            opening.write(b / 'results-state.json', [rejected('child', 'enhancement')])
            opening.close(state, b, '已尝试，保留实际失败原因')
            self.assertEqual(opening.campaign_todos(a), [])
            self.assertEqual(opening.claim(state, a, self.pools)['todo']['id'], 'child')
            opening.close(state, a, '无其他有经济依据的改法')
            next_open = opening.claim(state, b, self.pools, self.rng)
            self.assertEqual(next_open['source'], next_source)
            self.assertEqual(next_open['theme'], remaining[0])
            self.assertNotEqual(first['theme'], next_open['theme'])

    def test_finished_worker_todo_can_use_original_receipt_in_another_run(self):
        from brain_idea_feedback import read_feedback
        with tempfile.TemporaryDirectory() as directory:
            a, b = Path(directory) / 'finished', Path(directory) / 'next'
            state = opening.empty_state()
            opening.claim(state, a, self.pools, self.rng)
            opening.begin(state, a, 'original')
            parent = rejected('parent', 'original')
            parent['request'] = {'type': 'REGULAR', 'regular': 'rank(close)',
                                 'settings': campaign.research.BASE_SETTINGS | {'decay': 7}}
            opening.write(a / 'results-state.json', [parent, {'id': 'not-sent', 'family': 'original', 'state': 'planned'}])
            opening.write(a / 'checkpoint.json', {'phase': 'completed', 'pendingAdmissions': [], 'inflight': []})
            opening.close(state, a, '达到本次目标')
            self.assertEqual(opening.claim(state, a, self.pools)['phase'], 'completed')
            ticket = opening.claim(state, b, self.pools)
            self.assertEqual(opening.describe(ticket, {})['parentVersion'], parent)
            active = opening.begin(state, b, 'deferred')
            batch = b / 'batch-001.json'
            row = {'id': 'augmented', 'family': 'deferred', 'parent': 'parent', 'enhancementTodo': 'parent',
                   'prediction': '经济预测', 'formula': 'rank(open)', 'role': 'candidate',
                   'designReview': 'review', 'formulaReview': 'review'}
            opening.write(batch, [row])
            jobs = []
            with patch.object(campaign.dispatch, 'STATE', b / 'results-state.json'), \
                    patch.object(campaign.reserve, 'reference', return_value=([], [])):
                campaign.register(jobs, {}, [batch], active_idea='deferred', opening=active)
            self.assertEqual(jobs[0]['state'], 'planned')
            self.assertEqual(jobs[0]['request']['settings']['decay'], 7)
            self.assertEqual(read_feedback(b / 'results-state.json', 'deferred')['referencedVersions'][0]['id'], 'parent')
            jobs[0]['state'] = 'failed'
            opening.write(b / 'results-state.json', jobs)
            opening.close(state, b, '回测未形成可继续的结果')
            self.assertEqual(opening.campaign_todos(a), [])

    def test_begin_only_selects_offered_alpha_and_close_requires_registered_batch(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            state = opening.empty_state()
            state['nextSource'] = 'existingAlpha'
            ticket = opening.claim(state, path, self.pools, self.rng)
            with self.assertRaisesRegex(ValueError, 'offered group'):
                opening.begin(state, path, 'idea', 'outside')
            opening.begin(state, path, 'idea', ticket['offeredAlphaIds'][0])
            opening.write(path / 'batch-001.json', [{'id': 'proposed', 'family': 'idea'}])
            with self.assertRaisesRegex(ValueError, 'proposed'):
                opening.close(state, path, '完整结题')

    def test_registered_versions_keep_opening_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            workdir = Path(directory)
            state = opening.empty_state()
            ticket = opening.claim(state, workdir, self.pools, self.rng)
            active = opening.begin(state, workdir, 'idea')
            row = {'id': 'first', 'family': 'idea', 'role': 'candidate', 'prediction': '经济预测',
                   'designReview': 'review', 'formulaReview': 'review', 'formula': 'rank(close)'}
            batch = workdir / 'batch-001.json'
            opening.write(batch, [dict(row, id='other', family='unclaimed'), row])
            jobs = []
            with patch.object(campaign.dispatch, 'STATE', workdir / 'results-state.json'), \
                    patch.object(campaign.reserve, 'reference', return_value=([], [])):
                campaign.register(jobs, {}, [batch], active_idea=active['family'], opening=active)
            self.assertEqual([job['id'] for job in jobs], ['first'])
            self.assertEqual(jobs[0]['openingId'], ticket['id'])
            self.assertEqual(jobs[0]['openingTheme'], ticket['theme'])
            self.assertEqual(jobs[0]['openingSource'], 'autonomous')

    def test_duplicate_todo_across_directories_is_claimed_once(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state = opening.empty_state()
            for name in ('a', 'b', 'c'):
                path = root / name
                job = rejected(name, 'original')
                job['alpha'] = job['admission']['alpha'] = 'same' if name != 'c' else 'alias'
                job['request'] = {'regular': 'rank(open)', 'settings': campaign.research.BASE_SETTINGS}
                opening.write(path / 'results-state.json', [job])
                state['campaigns'].append(str(path))
            self.assertEqual(opening.claim(state, root / 'x', {})['source'], 'enhancementTodo')
            self.assertEqual(opening.claim(state, root / 'y', {})['phase'], 'waitingForEnhancementTodos')
            opening.close(state, root / 'x', '没有独立可检验的后续问题')
            self.assertEqual(opening.claim(state, root / 'y', {})['source'], 'autonomous')

    def test_unmatched_platform_reuse_cannot_hold_a_family_open(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state = opening.empty_state()
            opening.claim(state, root, {})
            opening.begin(state, root, 'family')
            detail = {'grade': 'EXCELLENT', 'is': {'sharpe': 1.5}, 'regular': {'code': 'rank(open)'},
                      'settings': campaign.research.BASE_SETTINGS | campaign.research.FULL_WINDOW}
            job = {'id': 'a', 'family': 'family', 'state': 'platform_reused', 'returnedDetail': detail,
                   'request': {'regular': 'rank(close)', 'settings': campaign.research.BASE_SETTINGS}}
            opening.write(root / 'results-state.json', [job])
            self.assertFalse(campaign.admission_pending(job))
            self.assertEqual(opening.close(state, root, '平台返回的公式不同')['phase'], 'closed')

    def test_starting_alpha_uses_tested_formula_and_historical_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            state = opening.empty_state()
            state['nextSource'] = 'existingAlpha'
            ticket = opening.claim(state, path, self.pools, self.rng)
            alpha = ticket['offeredAlphaIds'][0]
            request = {'regular': 'rank(open)', 'type': 'REGULAR',
                       'settings': campaign.research.BASE_SETTINGS | {'decay': 0}}
            material = {'testedFormula': 'rank(open + 0.001)', 'request': request}
            active = opening.begin(state, path, 'baseline', alpha, {alpha: material})
            expected = request | {'regular': material['testedFormula']}
            self.assertEqual(active['baselineRequest'], expected)
            self.assertEqual(opening.describe(active, {alpha: material})['selectedMaterial']['request'], expected)
            row = {'id': 'base', 'family': 'baseline', 'useStartingAlpha': True, 'prediction': 'signal',
                   'designReview': 'review', 'formulaReview': 'review'}
            batch = path / 'batch-01.json'
            opening.write(batch, [row])
            detail = {'id': alpha, 'is': {'sharpe': 1}, 'regular': {'code': expected['regular']},
                      'settings': expected['settings'] | campaign.research.FULL_WINDOW}
            jobs = []
            with patch.object(campaign.dispatch, 'STATE', path / 'results-state.json'):
                campaign.register(jobs, {campaign.research.request_key(expected): alpha}, [batch],
                                  opening=active, account_details={alpha: detail})
            self.assertEqual(jobs[0]['request'], expected)
            self.assertEqual(jobs[0]['state'], 'duplicate')

    def test_shared_goal_and_continuous_mode(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state = root / 'openings.json'
            goal = {'campaigns': [str(root / 'a'), str(root / 'b')]}
            opening.write(state, goal)
            jobs = [rejected(str(i), 'test') for i in range(22)]
            for job in jobs:
                job['admission']['status'] = 'admitted'
            opening.write(root / 'b' / 'results-state.json', jobs[20:])
            with (patch.object(campaign, 'HERE', root / 'a'), patch.object(campaign, 'OPENING_STATE', state),
                  patch.object(campaign.reserve, 'reference', return_value=([], jobs))):
                view = campaign.progress(jobs[:21], {'submitted': [], 'reserve': []}, 1)
                self.assertFalse(view['targetReached'])
                self.assertEqual(len(view['sharedAdmitted']), 22)
                opening.write(state, goal | {'target': 22})
                self.assertTrue(campaign.progress(jobs[:21], {'submitted': [], 'reserve': []}, 1)['targetReached'])

    def test_dispatch_loop_respects_the_claim_not_slot_file(self):
        with tempfile.TemporaryDirectory() as directory:
            workdir = Path(directory)
            state_path = workdir / 'openings.json'
            archive = workdir / 'brain-daily-submission' / 'old'
            archive.mkdir(parents=True)
            detail = {'id': 'history', 'author': 'account', 'dateCreated': '2026-01-01',
                      'regular': {'code': 'rank(close)'}, 'is': {'sharpe': 1},
                      'settings': campaign.research.BASE_SETTINGS | campaign.research.FULL_WINDOW}
            opening.write(archive / 'account-latest.json', [detail])
            opening.write(workdir / 'baseline.json', {'submitted': ['history'], 'reserve': []})
            opening.write(workdir / 'slot-allocation.json', {'slots': 1, 'activeIdea': 'wrong-family'})
            with (patch.object(campaign, 'HERE', workdir), patch.object(campaign, 'OUT', workdir),
                  patch.object(campaign, 'OPENING_STATE', state_path),
                  patch.object(campaign.reserve, 'reference', return_value=([detail], [])),
                  patch.object(campaign.reserve, 'refresh_submitted'),
                  patch.object(campaign.research, 'get', return_value={'body': {'id': 'account'}}),
                  patch.object(campaign.research, 'account', return_value={}),
                  patch.object(campaign, 'sample_activity'),
                  patch.object(campaign.dispatch, 'stopped', return_value=False),
                  patch.object(campaign.dispatch, 'send', side_effect=AssertionError('No simulation')),
                  patch.object(campaign, 'register', return_value=[]) as register,
                  patch.object(campaign.time, 'sleep', side_effect=InterruptedError('one loop'))):
                with self.assertRaises(InterruptedError):
                    campaign.run()
                register.assert_not_called()
                with opening.transaction(state_path) as state:
                    opening.claim(state, workdir, self.pools, self.rng)
                    opening.begin(state, workdir, 'assigned-family')
                with self.assertRaises(InterruptedError):
                    campaign.run()
                self.assertEqual(register.call_args.args[3], 'assigned-family')
                self.assertEqual(register.call_args.kwargs['opening']['family'], 'assigned-family')


    def test_login_loss_holds_queue_until_same_account_is_back(self):
        for source in ('dispatch', 'activity', 'check'):
            with self.subTest(source=source), tempfile.TemporaryDirectory() as directory:
                path = Path(directory)
                archive = path / 'brain-daily-submission' / 'old'
                archive.mkdir(parents=True)
                detail = {'id': 'old', 'author': 'owner', 'dateCreated': '2026-01-01',
                          'regular': {'code': 'rank(close)'}, 'is': {'sharpe': 1},
                          'settings': campaign.research.BASE_SETTINGS | campaign.research.FULL_WINDOW}
                opening.write(archive / 'account-latest.json', [detail])
                opening.write(path / 'slot-allocation.json', {'slots': 3})
                jobs = [{'id': k, 'family': 'topic', 'state': 'planned',
                         'request': {'regular': f'rank({field})', 'settings': campaign.research.BASE_SETTINGS}}
                        for k, field in zip('abc', ['close', 'open', 'volume'])]
                if source == 'check':
                    jobs.append({'id': 'done', 'family': 'topic', 'state': 'complete',
                                 'detail': {**detail, 'type': 'REGULAR', 'id': 'candidate'}})
                opening.write(path / 'results-state.json', jobs)
                clock = 1000
                attempts, polls, reads, snapshots = [], [], [], []
                replies = iter([{'status': 401, 'headers': {'retry-after': '60'}},
                                {'status': 200, 'body': {'id': 'other'}},
                                {'status': 200, 'body': {'id': 'owner'}}])

                def identify(endpoint):
                    if source == 'check' and endpoint == '/alphas/candidate/check':
                        if reads:
                            return {'status': 200}
                        return {'status': 401, 'headers': {'retry-after': '45'}}
                    self.assertEqual(endpoint, '/users/self')
                    reads.append(clock)
                    return next(replies)

                def admit(job, get, *args, **kwargs):
                    self.assertEqual(source, 'check')
                    return {'status':'pending', 'coexistenceChecked':True,
                            'fullCheck':get('/alphas/candidate/check')}

                def send(job, jobs):
                    attempts.append((job['id'], clock))
                    if source == 'dispatch' and job['id'] == 'b':
                        job.update(state='rejected', dispatch={'status': 401, 'headers': {'retry-after': '45'}})
                    else:
                        job.update(state='running', simulation=job['id'], dispatch={'status': 201})

                def tick(seconds):
                    nonlocal clock
                    snapshots.append(opening.read(path / 'checkpoint.json'))
                    if len(reads) == 3 or len(snapshots) > 8:
                        raise InterruptedError('end of replay')
                    clock += 30

                status = 401 if source == 'activity' else 200
                with (patch.object(campaign, 'HERE', path), patch.object(campaign, 'OUT', path),
                      patch.object(campaign, 'OPENING_STATE', None),
                      patch.object(campaign.reserve, 'reference', return_value=([detail], [])),
                      patch.object(campaign.reserve, 'refresh_submitted'),
                      patch.object(campaign.research, 'get', return_value={'body': {'id': 'owner'}}),
                      patch.object(campaign.research, 'account', return_value={}),
                      patch.object(campaign.research, 'api', side_effect=identify),
                      patch.object(campaign.reserve, 'admit', side_effect=admit),
                      patch.object(campaign.dispatch, 'save'),
                      patch.object(campaign, 'sample_activity', return_value={'accountActivity': {'httpStatus': status}}),
                      patch.object(campaign.dispatch, 'stopped', return_value=False),
                      patch.object(campaign.dispatch, 'send', side_effect=send),
                      patch.object(campaign.dispatch, 'receive', side_effect=lambda job, jobs: polls.append((job['simulation'], clock))),
                      patch.object(campaign, 'register', return_value=[]),
                      patch.object(campaign.time, 'time', side_effect=lambda: clock),
                      patch.object(campaign.time, 'sleep', side_effect=tick)):
                    with self.assertRaises(InterruptedError):
                        campaign.run()
                self.assertEqual(snapshots[-1]['phase'], 'running')
                self.assertEqual(snapshots[-2]['phase'], 'waiting_for_login')
                if source == 'dispatch':
                    self.assertEqual(reads, [1060, 1120, 1150])
                    self.assertEqual(attempts, [('a', 1000), ('b', 1000), ('c', 1150)])
                    self.assertEqual(polls, [('a', 1150)])
                    self.assertEqual(snapshots[-2]['queued'], ['c'])
                    self.assertEqual(snapshots[-2]['platformRejected'], 1)
                elif source == 'check':
                    self.assertEqual(reads, [1060, 1120, 1150])
                    self.assertEqual(attempts, [(k, 1150) for k in 'abc'])
                    self.assertEqual(polls, [])
                else:
                    self.assertEqual(reads, [1030, 1090, 1120])
                    self.assertEqual(attempts, [(k, 1120) for k in 'abc'])
                    self.assertEqual(polls, [])


if __name__ == '__main__':
    unittest.main()
