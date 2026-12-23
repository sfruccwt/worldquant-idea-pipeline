"""Register a testable prediction and a way to refute it before dispatch."""
from datetime import datetime, timezone

from brain_formula_preflight import input_names


def validate(item):
    plan = item.get('thesis') or {}
    predictive = plan.get('mode') == 'predictive'
    for name in (('comparison', 'rejectIf') if predictive else
                 ('actor', 'mechanism', 'horizon', 'comparison', 'rejectIf')):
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
    if not fields or (not predictive and fields != mapped):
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


def comparison_id(plan):
    keys = [key for key in ('higherSharpeThan','higherReturnThan') if key in plan]
    if not keys:
        return None
    if len(keys)!=1 or not isinstance(plan[keys[0]],str) or not plan[keys[0]].strip():
        raise ValueError('Select one explicit same-wave comparison')
    return plan[keys[0]]


def contrast(job, controls):
    """Read the two predeclared, same-settings arms without interpreting other evidence."""
    from math import isfinite
    from brain_consultant_daily import matches
    plan = job['thesis']
    control = controls.get(comparison_id(plan))
    if not control or any(row.get('state') != 'complete' or not row.get('simulation')
                          or (row.get('dispatch') or {}).get('status') != 201
                          or row['detail']['id'] != row['alpha'] for row in (job, control)):
        return None
    if (control['role'] != 'control' or control['family'] != job['family']
            or control['alpha'] == job['alpha']
            or control['thesis']['plannedAt'] != plan['plannedAt']
            or control['request']['settings'] != job['request']['settings']
            or control['detail']['settings'] != job['detail']['settings']
            or control['detail']['author'] != job['detail']['author']
            or any(row['formula'] != row['request']['regular'] or not matches(row,row['detail'])
                   for row in (control,job))):
        raise ValueError('Mismatched measured control: ' + job['id'])
    validate(control)
    if plan.get('higherReturnThan'):
        left,right = (r['detail']['is'] for r in (job,control))
        x,y = left.get('returns'),right.get('returns')
        a,b = left.get('bookSize'),right.get('bookSize')
        if (any(type(v) not in (int,float) or not isfinite(v) for v in (x,y,a,b))
                or a <= 0 or a != b):
            return None
        return dict(control=control['alpha'],completedAt=control['completedAt'],
                    candidateReturn=x,controlReturn=y,bookSize=a,higher=x>y)

    def scores(row):
        m = row['detail']['is']
        sub = next((c.get('value') for c in m['checks'] if c['name']=='LOW_SUB_UNIVERSE_SHARPE'), None)
        return m.get('sharpe'), sub
    x, y = scores(job), scores(control)
    if any(type(v) not in (int, float) or not isfinite(v) for v in (*x,*y)):
        return None
    return dict(control=control['alpha'], completedAt=control['completedAt'],
                candidateScores=x, controlScores=y, higher=x[0]>y[0] and x[1]>y[1])


def require_contrast(job, controls, decision):
    if not comparison_id(job['thesis']) or not decision.get('retain'):
        return
    result = contrast(job, controls)
    if (not result or not result['higher'] or
            datetime.fromisoformat(decision['reviewedAt']) < datetime.fromisoformat(result['completedAt'])):
        raise ValueError('Unconfirmed comparison: ' + job['id'])


def rejection(job, controls):
    if not comparison_id(job['thesis']):
        return
    result = contrast(job, controls)
    if not result or result['higher']:
        return
    if job['thesis'].get('higherReturnThan'):
        return dict(alpha=job['alpha'], retain=False, reviewedAt=datetime.now(timezone.utc).isoformat(),
                    rejectIf=job['thesis']['rejectIf'], finding=(
                        f"同资本年化收益 {result['candidateReturn']:.4%}，"
                        f"未高于对照 {result['control']} 的 {result['controlReturn']:.4%}。"))
    a, b = result['candidateScores']
    c, d = result['controlScores']
    return dict(alpha=job['alpha'], retain=False, reviewedAt=datetime.now(timezone.utc).isoformat(),
                rejectIf=job['thesis']['rejectIf'], finding=(
                    f"全池和子池夏普为 {a}、{b}，对照 {result['control']} 为 {c}、{d}，未同时严格胜出。"))


def apply_reviews(jobs, decisions, save):
    changed = []
    controls = {j['id']:j for j in jobs if j.get('role')=='control'}
    for job in jobs:
        status = job.get('admission') or {}
        decision = decisions.get(job['id'])
        if not (job.get('thesis') and job['state'] == 'complete'
                and job.get('role') == 'candidate' and status.get('status') in ('pending','advisor_deferred')
                and (status.get('coexistenceChecked') or status['status'] == 'advisor_deferred')):
            continue
        if job.get('economicReview'):
            if decision and job['economicReview'] != decision:
                raise ValueError('Existing economic assessment differs: '+job['id'])
            continue
        if not decision:
            decision = rejection(job, controls)
            if not decision:
                continue
        require_contrast(job, controls, decision)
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
    by_id = {j['id']:j for j in ideas}
    for item in ideas:
        validate(item)
        other = comparison_id(item['thesis'])
        if other is not None:
            control = by_id.get(other)
            if (item['role'] != 'candidate' or not control or control['role'] != 'control'
                    or control['family'] != item['family'] or control['settings'] != item['settings']):
                raise ValueError('Specify a same-wave control with identical settings: ' + item['id'])
        item['thesis'] = {**item['thesis'], 'plannedAt': at}
    return ideas
