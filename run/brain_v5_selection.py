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


def register(ideas):
    """Freeze the hypotheses and roles in the same file as the submitted expressions."""
    at = datetime.now(timezone.utc).isoformat()
    for item in ideas:
        validate(item)
        item['thesis'] = {**item['thesis'], 'plannedAt': at}
    return ideas
