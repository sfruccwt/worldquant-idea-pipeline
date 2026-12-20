"""Require an economic forecast, its observables and a way to refute it before dispatch."""
from datetime import datetime, timezone

from brain_formula_preflight import input_names


def validate(item):
    plan = item.get('thesis') or {}
    for name in ('actor', 'mechanism', 'horizon', 'comparison', 'rejectIf'):
        if not str(plan.get(name) or '').strip():
            raise ValueError(f"{item['id']} missing economic premise: {name}")
    for name in ('prediction', 'test', 'source', 'designReview', 'formulaReview'):
        if not str(item.get(name) or '').strip():
            raise ValueError(f"{item['id']} missing {name}")
    fields = set(input_names(item['formula']))
    mapped = set()
    for observation in plan.get('observations', []):
        if not observation.get('fields') or not str(observation.get('meaning') or '').strip():
            raise ValueError(f"{item['id']} explain each economic observation")
        mapped.update(observation['fields'])
    if not fields or fields != mapped:
        raise ValueError(f"{item['id']} economic field mapping: {sorted(fields ^ mapped)}")
    if item.get('role') not in ('candidate', 'control'):
        raise ValueError(f"{item['id']} specify the role before simulation")
    if plan['rejectIf'].strip() == plan['comparison'].strip():
        raise ValueError('A comparison must specify a falsifying outcome')
    if item.get('registeredAt'):
        times = [plan['plannedAt'], item['registeredAt']]
        if item.get('requestStartedAt'):
            times.append(item['requestStartedAt'])
        stamps = [datetime.fromisoformat(s).astimezone(timezone.utc) for s in times]
        if stamps != sorted(stamps):
            raise ValueError(f"{item['id']} prediction must precede the simulation")


def reviewed(job):
    """Tie the interpretation of the measured result to its predeclared rejection condition."""
    review = job.get('economicReview') or {}
    return (review.get('alpha') == job['alpha'] and review.get('retain') is True
            and bool(str(review.get('finding') or '').strip())
            and review.get('rejectIf') == job['thesis']['rejectIf']
            and datetime.fromisoformat(review['reviewedAt']) >= datetime.fromisoformat(job['completedAt']))


def apply_reviews(jobs, decisions, save):
    changed = []
    for job in jobs:
        status = job.get('admission') or {}
        decision = decisions.get(job['id'])
        if not (decision and job.get('thesis') and job['state'] == 'complete'
                and job.get('role') == 'candidate' and status.get('status') in ('pending','advisor_deferred')
                and (status.get('coexistenceChecked') or status['status'] == 'advisor_deferred')):
            continue
        if job.get('economicReview'):
            if job['economicReview'] != decision:
                raise ValueError('Existing economic assessment differs: '+job['id'])
            continue
        if (type(decision.get('retain')) is not bool
                or not reviewed(dict(job,economicReview=dict(decision,retain=True)))):
            raise ValueError('Review the correct measured forecast: '+job['id'])
        job['economicReview'] = decision
        if not decision['retain']:
            job['admission'] = dict(status='economic_rejected', alpha=job['alpha'],
                                    reason=decision['finding'], economicReview=decision)
            save(f"admission-{job['alpha']}.json",job['admission'])
        else:
            job['admission']['reason'] = '等待顾问检查'
        changed.append(job['id'])
    return changed


def register(ideas):
    """Freeze the hypotheses and roles in the same file as the submitted expressions."""
    at = datetime.now(timezone.utc).isoformat()
    for item in ideas:
        validate(item)
        item['thesis'] = {**item['thesis'], 'plannedAt': at}
    return ideas
