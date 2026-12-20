"""Read-only comparison library for V5 researchers. No signal generation or BRAIN requests."""
import argparse
from datetime import datetime, timezone
from pathlib import Path

import brain_parallel_reserve as reserve
from brain_consultant import decision, scope
from brain_data import OUTPUT
from brain_formula_preflight import input_names
from brain_v5_research import read
from brain_v5_runtime import persist

TRADING = {'neutralization', 'truncation', 'decay'}


def fixed(settings):
    return {k:v for k,v in settings.items() if k not in TRADING}


def observations(history, account, settings, study, aliases, sources, submitted, active, bank):
    """Keep both positive and negative measurements under the same fixed settings."""
    defaults = fixed(settings)
    seen = set()
    for row in history:
        alpha, config = row['id'], row['settings']
        metrics = row.get('is') or {}
        checks = metrics.get('checks') or []
        code = (row.get('regular') or {}).get('code')
        if (alpha in seen or row.get('author') != account or row.get('type') != 'REGULAR'
                or not code or not checks or not scope(config) or fixed(config) != defaults):
            continue
        seen.add(alpha)
        folder, job = study.get(alpha, ('',{}))
        original = aliases.get(alpha,alpha)
        ids = {alpha,original}
        old = sources.get(original,{})
        report = job.get('admission') or {}
        sub = next((r.get('value') for r in checks if r['name']=='LOW_SUB_UNIVERSE_SHARPE'),None)
        yield dict(alpha=alpha,original=original,existing=bool(ids & bank),
                   active=bool(ids & active),submitted=bool(ids & submitted),
                   sourceFolder=folder,sourceId=job.get('id'),role=job.get('role'),
                   referenceId=job.get('referenceId'),
                   title=job.get('title') or old.get('description') or row.get('name'),
                   prediction=job.get('prediction'),test=job.get('test'),
                   comparison=(job.get('thesis') or {}).get('comparison'),
                   rejectIf=(job.get('thesis') or {}).get('rejectIf'),
                   retain=(job.get('economicReview') or {}).get('retain'),
                   review=(job.get('economicReview') or {}).get('finding'),outcome=report.get('status'),
                   conflicts=[p['against'] for p in report.get('pairs',[]) if not p['allowed']],
                   simPass=decision(checks,simulation=True)=='passed',
                   failed=[r['name'] for r in checks if r.get('result')=='FAIL'],
                   sharpe=metrics.get('sharpe'),sub=sub,fitness=metrics.get('fitness'),
                   turnover=metrics.get('turnover'),margin=metrics.get('margin'),
                   bookSize=metrics.get('bookSize'),returns=metrics.get('returns'),
                   drawdown=metrics.get('drawdown'),scenarios=scenarios(metrics),
                   coverage=[metrics.get('longCount'),metrics.get('shortCount')],
                   fields=sorted(set(input_names(code))),formula=code,
                   settings={k:v for k,v in config.items() if k in TRADING})


def compare_curves(curves, details, references, group, end):
    """Find possible conflicts in one pass, then use admission rules on individual pairs."""
    import pandas as pd
    end = pd.Timestamp(end)
    subset = curves[list(details)+sorted(references)]
    if group=='submitted':
        start = end - pd.DateOffset(years=4) + pd.Timedelta(days=1)
        subset = subset.loc[start:end]
    correlations = subset.corr(min_periods=500).loc[list(details),sorted(references)]
    summary = {}
    for alpha,detail in details.items():
        usable = correlations.loc[alpha].dropna()
        row = dict(scope=len(references),comparable=len(usable),conflicts=[],exceptions=[])
        summary[alpha] = row
        if usable.empty:
            continue
        nearest = usable.idxmax()
        sample = dict(alpha=alpha,detail=detail)
        for other in sorted({nearest,*usable[usable>=.70-1e-9].index}):
            pair, reverse = reserve.coexistence_pair(sample,references[other],group)
            if pair['r'] is None or abs(pair['r']-float(usable[other])) > 1e-7:
                raise ValueError('Inconsistent daily PnL comparison: '+alpha+' '+other)
            if not (pair['allowed'] or reverse):
                row['conflicts'].append(other)
            elif pair['r'] >= .70:
                row['exceptions'].append(dict(against=other,r=pair['r'],
                   candidateSharpe=pair.get('candidateSharpe'),otherSharpe=pair.get('counterpartSharpe'),
                   forward=bool(pair['allowed']),reverse=bool(reverse)))
            if other == nearest:
                row.update(nearest=nearest,r=pair['r'],days=pair['days'])
    return summary


def comparison_neighbors(curves, subjects, notes):
    """Local co-movement with a measured peer is a research clue, never a platform check."""
    peers = sorted(set(notes).intersection(curves.columns))
    if not peers or not subjects:
        return {}
    pnl = curves[sorted(set(subjects).union(peers))]
    corr = pnl.corr(min_periods=500).loc[list(subjects), peers]
    out = {}
    for alpha in subjects:
        valid = corr.loc[alpha].drop(index=alpha, errors='ignore').dropna()
        if valid.empty or valid.max() < .70:
            continue
        source = valid.idxmax()
        pair = pnl[[alpha,source]].dropna()
        out[alpha] = dict(peer=source, r=float(valid[source]), days=len(pair),
                          first=pair.index[0].date().isoformat(), last=pair.index[-1].date().isoformat(),
                          peerObservation=notes[source])
    return out


def link_comparisons(controls):
    """Track each actual benchmark and the prior challenges to it."""
    by_alpha = {r['alpha']:r for r in controls}
    for row in controls:
        baseline = row.get('referenceId')
        if baseline and baseline in by_alpha and baseline != row['alpha']:
            by_alpha[baseline].setdefault('comparedBy', []).append(row['alpha'])


def scenarios(metrics):
    """Only compare the reported alternative views on the original simulation's book."""
    from math import isfinite
    size = metrics.get('bookSize')
    out = {}
    if type(size) not in (int, float) or not isfinite(size) or size <= 0:
        return out
    for key in ('investabilityConstrained', 'riskNeutralized'):
        saved = metrics.get(key) or {}
        if saved.get('bookSize') != size:
            continue
        values = {name:saved[name] for name in ('returns','turnover','margin','sharpe','drawdown')
                  if type(saved.get(name)) in (int,float) and isfinite(saved[name])}
        if values:
            out[key] = values
    return out


def prior_observations(notes):
    """Supplement the experiment log with dated, raw consultant receipts."""
    for path in (OUTPUT/'v42-prod-pilot-20261219').glob('pc-*.json'):
        receipt = read(path)
        parts = receipt.get('path','').split('/')
        if len(parts)==5 and parts[:2]==['','alphas'] and parts[3:]==['correlations','prod']:
            note_production(notes,parts[2],receipt)
    for path in (OUTPUT/'brain-daily-submission').glob('????-??-??/results-state.json'):
        for row in read(path,[]):
            if row.get('alpha'):
                note_production(notes,row['alpha'],row.get('fullCheck') or {})


def local_pnl(tools, subjects):
    """Use an exact ID for each saved PnL, including controls outside the active bank."""
    files = [(p.stem[6:],p) for p in OUTPUT.glob('alpha-idea-v5-*/late/curve-*.json')]
    bank = OUTPUT/'v42-research-pilot-20261219/validation-bank/daily-pnl'
    files.extend((p.stem,p) for p in bank.glob('*.json'))
    for alpha,path in files:
        if alpha not in subjects or tools.curve(alpha):
            continue
        receipt = read(path)
        if (receipt.get('status')==200 and receipt.get('path')==f'/alphas/{alpha}/recordsets/daily-pnl'
                and ((receipt.get('body') or {}).get('schema') or {}).get('name')=='daily-pnl'):
            tools.evidence._curves[alpha] = path


def pending_studies(folder):
    """Economically retained controls whose consultant verdict may still arrive."""
    pending = {}
    previous = read(folder/'slot-allocation.json',{}).get('recoverTrials',[])
    for root in [folder, *(folder.parent/name for name in previous)]:
        late = read(root/'late/reviews.json',{})
        withdrawn = read(root/'late/withdrawals.json',{})
        for original in read(root/'results-state.json',[]):
            key = original.get('alpha')
            row = late.get(key,original)
            state = (row.get('admission') or {}).get('status')
            if (not key or row.get('role')!='candidate' or row['id'] in withdrawn
                    or state not in ('advisor_deferred','window_pending','pending')
                    or not (row.get('economicReview') or {}).get('retain')):
                continue
            pending[key] = dict(id=row['id'],title=row.get('title'),outcome=state)
    return pending


def overlap(details, submitted, pending, end, notes, waiting):
    """Report coverage separately from the count of blocked reference IDs."""
    tools = reserve.policy().tools
    local_pnl(tools, details)
    ids = set(submitted) | set(pending)
    details = {k:v for k,v in details.items() if k not in ids and tools.curve(k)}
    missing = sorted(k for k in ids if not tools.curve(k))
    if missing:
        raise ValueError('Missing reference PnL: '+', '.join(missing))
    curves = tools.evidence.pd.DataFrame({k:tools.evidence.series(k) for k in sorted(ids|set(details))})
    out = {k:{} for k in details}
    for group,refs in [('submitted',submitted),('reserve',pending)]:
        for alpha,row in compare_curves(curves,details,refs,group,end).items():
            out[alpha][group] = row
    return dict(asOf=datetime.now(timezone.utc).isoformat(),
                submitted=sorted(submitted),reserve=sorted(pending),comparisons=out,
                productionNeighbors=comparison_neighbors(curves, details, notes),
                pendingNeighbors=comparison_neighbors(curves, details, waiting))


def note_production(notes, alpha, receipt):
    """A dated observation belongs only to its original control."""
    from brain_v5_advisor import PC, correlation, rows_of
    value = correlation(alpha, PC, receipt)
    label = 'direct'
    if value is None:
        row = next((r for r in rows_of(alpha,receipt)
                    if r['name']==PC and r.get('result') in ('PASS','FAIL')), {})
        value, label = row.get('value'), row.get('result')
    at = receipt.get('at')
    if not at or type(value) not in (float,int) or not -1 <= value <= 1:
        return
    if alpha not in notes or datetime.fromisoformat(at) > datetime.fromisoformat(notes[alpha]['at']):
        notes[alpha] = dict(at=at,value=value,verdict=label)


def build(folder, directory, archive):
    if not read(folder/'trial-end.json',{}).get('endedAt'):
        raise ValueError('Provide a closed trial')
    history = read(folder/'consultant-history.json')
    current = [j['detail'] for j in read(folder/'results-state.json') if j['state']=='complete']
    config = current[0]['settings']
    measured = history['rows'] + current
    sent,ideas = reserve.reference(current_idea=True)
    submitted = {s['id']:dict(alpha=s['id'],detail=s) for s in sent}
    active = {r['alpha']:r for r in ideas}
    live = set(submitted) | set(active)
    bank = set(submitted) | {r['alpha'] for r in read(reserve.BANK/'representatives.json')}
    aliases = {r['newID']:r['alpha'] for r in read(archive/'historical-projections.json',[])}
    origins = read(archive/'historical-sources.json',{})
    study, notes = {}, {}
    for path in OUTPUT.glob('v5-improvement-*/*/events.json'):
        for event in read(path,[]):
            if event.get('alpha') and event.get('response'):
                note_production(notes,event['alpha'],event['response'])
    prior_observations(notes)
    roots = [*OUTPUT.glob('alpha-idea-v[45]-*'),OUTPUT/'v42-research-pilot-20261219']
    for root in sorted(roots):
        if root!=archive and not (root/'trial-end.json').is_file():
            if read(root/'checkpoint.json',{}).get('phase') not in ('completed','paused'):
                continue
        for job in read(root/'results-state.json',[]):
            if job.get('state')=='complete' and job.get('alpha'):
                study[job['alpha']] = (root.name,job)
                for event in job.get('checkHistory',[]):
                    note_production(notes,job['alpha'],event.get('response') or {})
        for alpha,updated in read(root/'late/reviews.json',{}).items():
            for event in updated.get('checkHistory',[]):
                note_production(notes,alpha,event['response'])
    controls = list(observations(measured,history['account'],config,study,aliases,origins,
                                 set(submitted),live,bank))
    basis = {r['alpha'] for r in controls if r['simPass'] and not r['active']}
    waiting = pending_studies(folder)
    data = overlap({r['id']:r for r in measured if r['id'] in basis},submitted,active,config['endDate'],notes,waiting)
    link_comparisons(controls)
    for row in controls:
        row['historicalProduction'] = notes.get(row['alpha'])
        row['productionNeighbor'] = data['productionNeighbors'].get(row['alpha'])
        row['awaiting'] = row['alpha'] in waiting
        row['pendingNeighbor'] = data['pendingNeighbors'].get(row['alpha'])
        row['overlap'] = data['comparisons'].get(row['alpha'])
    persist(directory/'overlap.json',data)
    persist(directory/'controls.json',controls)
    return len(controls),len(data['comparisons'])


def topics(trial, directory, cycle, desk=None, reference=None, question=None):
    """Show parallel questions and unscreened drafts without publishing any proposal."""
    prefix = f'{cycle:02}'
    if any(x is not None for x in (desk,reference,question)):
        if not (desk and reference and question and question.strip()):
            raise ValueError('Provide the desk, the measured reference and the economic question')
        if not desk.isalpha() or len(desk) != 1:
            raise ValueError('Use one desk letter')
        home = directory / f'desk-{desk}'
        persist(home/f'topic-{prefix}.json', dict(desk=desk,reference=reference,question=question,
                at=datetime.now(timezone.utc).isoformat()))
    notes = [read(p) for p in directory.glob(f'desk-*/topic-{prefix}.json')]
    submitted = {r['id'] for path in trial.glob('batch-*.json') for r in read(path)}
    drafts = []
    for path in sorted(directory.glob(f'desk-*/draft-{prefix}-*.json')):
        batch = read(path)
        candidates = [r for r in batch if r.get('role') == 'candidate']
        for row in candidates:
            drafts.append(dict(file=str(path.relative_to(directory)), id=row['id'],
                               reference=row.get('referenceId'), question=row['title'],
                               controls=[r['id'] for r in batch if r.get('role')=='control'
                                         and r['family']==row['family']],
                               registered=row['id'] in submitted))
    need = []
    decisions = read(trial/'economic-reviews.json',{})
    for r in read(trial/'results-state.json',[]):
        if (r.get('role')=='candidate' and r['state']=='complete'
                and (r.get('admission') or {}).get('status')=='pending'
                and not r.get('economicReview') and r['id'] not in decisions):
            need.append(r['id'])
    return dict(questions=sorted(notes,key=lambda r:r['at']),drafts=drafts,unreviewed=need)


def changes(before, after):
    """Preserve the order of assignments. Report both sides of each change."""
    from difflib import ndiff
    def statements(code):
        return [part.strip() for part in code.split(';') if part.strip()]
    return [line for line in ndiff(statements(before), statements(after))
            if line.startswith(('- ', '+ '))]


def inspect_draft(row, references):
    from brain_formula_preflight import FIELD_SCOPE, inspect_request
    from brain_v5_selection import validate
    report = {k:row[k] for k in ('id','role','title','family','source','prediction','test',
                                 'designReview','formulaReview','thesis','formula','settings','parent')
              if k in row}
    problems = []
    try:
        validate(row)
    except ValueError as exc:
        problems.append(str(exc))
    config = dict(FIELD_SCOPE, language='FASTEXPR', unitHandling='VERIFY')
    inspected = inspect_request(dict(type='REGULAR', regular=row['formula'], settings=config))
    report['operatorCount'] = inspected['operatorCount']
    # Validity checks that mix field units can fail even when used only for masking.
    import re
    sums = [part.strip() for part in row['formula'].split(';')
            if re.search(r'\bis_nan\s*\(\s*(?:add\s*\(|\w+\s*\+)', part)]
    if sums:
        report['verifySameUnits'] = sums
    problems.extend(e['message'] for e in inspected['errors'])
    if row['settings'].keys() - TRADING:
        problems.append('Only trading controls may vary')
    key = row.get('referenceId')
    reference = references.get(key)
    if reference:
        report['reference'] = {k:reference[k] for k in (
            'alpha','title','review','comparedBy','settings','historicalProduction','productionNeighbor',
            'awaiting','pendingNeighbor','conflicts','overlap','simPass','failed','sharpe','sub','returns','bookSize') if reference.get(k) is not None}
        report['changes'] = changes(reference['formula'],row['formula'])
        if not report['changes']:
            problems.append('No change in formula from the measured reference')
    elif key:
        problems.append('Reference not in this catalog: ' + key)
    report['issues'] = problems
    return report


def incoming(trial, directory, cycle):
    """Review all rows of each fresh file together, including its experimental controls."""
    sent = {r['id'] for path in trial.glob('batch-*.json') for r in read(path)}
    references = None
    for path in sorted(directory.glob(f'desk-*/draft-{cycle:02}-*.json')):
        rows = read(path)
        registered = [r['id'] for r in rows if r['id'] in sent]
        if len(rows)==len(registered):
            continue
        if references is None:
            references = {r['alpha']:r for r in read(directory/'controls.json',[])}
        yield dict(file=str(path.relative_to(directory)), registered=registered,
                   rows=[inspect_draft(r,references) for r in rows])


def precedents(controls, reference):
    """Keep the chosen reference, direct comparisons and studies sharing its parent."""
    parent = next((r.get('referenceId') for r in controls if r['alpha']==reference), None)
    for r in controls:
        link = r.get('referenceId')
        if r['alpha']==reference:
            relation = '基准'
        elif link==reference:
            relation = '直接对照'
        elif parent and link==parent:
            relation = '同源'
        else:
            continue
        if not any(r.get(k) for k in ('review','rejectIf','awaiting','pendingNeighbor')):
            continue
        yield dict(relation=relation,alpha=r['alpha'],reference=link,
                   title=r.get('title'),prediction=r.get('prediction'),rejectIf=r.get('rejectIf'),
                   retain=r.get('retain'),review=r.get('review'),outcome=r.get('outcome'),
                   awaiting=bool(r.get('awaiting')),pendingNeighbor=r.get('pendingNeighbor'))


def show_precedents(directory, reference):
    import json
    if not reference or reference=='independent':
        return
    for item in precedents(read(directory/'controls.json',[]),reference):
        print(json.dumps(item,ensure_ascii=False))


def show_topics(board):
    for row in board['questions']:
        print(row['desk'], row['reference'], row['question'])
    for r in board['drafts']:
        status = '已登记' if r['registered'] else r['file']
        print(status, r['id'], *r['controls'], r['reference'], r['question'])
    print('待复核',*board['unreviewed'])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trial',type=Path)
    parser.add_argument('directory',type=Path)
    action=parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--archive',type=Path)
    action.add_argument('--topics',type=int)
    action.add_argument('--incoming',type=int)
    action.add_argument('--precedents')
    parser.add_argument('--desk')
    parser.add_argument('--reference')
    parser.add_argument('--question')
    args = parser.parse_args()
    if args.incoming is not None:
        import json
        for batch in incoming(args.trial,args.directory,args.incoming):
            print(json.dumps(batch, ensure_ascii=False))
    elif args.topics is not None:
        show_topics(topics(args.trial,args.directory,args.topics,args.desk,args.reference,args.question))
        show_precedents(args.directory,args.reference)
    elif args.precedents:
        show_precedents(args.directory,args.precedents)
    else:
        print('Matched observations and comparable controls:',*build(args.trial,args.directory,args.archive))
