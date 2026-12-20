"""Complete recently measured research entries after reviewing the original hypotheses."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
import shutil

import brain_parallel_reserve as reserve
from brain_reserve_categories import CURRENT_IDEA_FILE, category
from brain_v5_advisor import assess, verified, record, identity, readback
from brain_prod_check import daily_busy


def now():
    return datetime.now(timezone.utc).isoformat()


def review(folder, apply=False):
    if apply:
        from brain_v5_runtime import require_executor
        require_executor(folder, 'promote')
    rules = reserve.policy()
    read = rules.read
    out = folder/'advisor-audit'
    verdicts = read(out/'audit.json')
    chosen = read(out/'economic-review.json')
    originals = {p['id']: p for f in folder.glob('batch-*.json') for p in read(f)}
    jobs = {j['id']: j for j in read(folder/'results-state.json')}
    before = read(folder/'baseline.json')
    historical = set(before['submitted'] + before['reserve'])
    ready = [item for item in verdicts.values() if item['state']=='passed' and item['id'] in chosen]
    if not ready or daily_busy():
        return []
    target = reserve.BANK/'representatives.json'
    classified = reserve.BANK/'分类'/CURRENT_IDEA_FILE
    with reserve.reserve_transaction():
        if daily_busy():
            return []
        current = read(reserve.BANK/'submitted-current.json')['body']['results']
        live = {row['id'] for row in current}
        all_rows = read(target)
        latest = [item for item in all_rows if category(item)==CURRENT_IDEA_FILE]
        if latest != read(classified):
            raise ValueError('Unified and current Idea lists differ')
        known = {item['alpha']:item for item in latest}
        if len(known) != len(latest):
            raise ValueError('Duplicate Alpha')
        updates = {}
        for result in ready:
            name, alpha = result['id'], result['alpha']
            job, initial = jobs[name], originals[name]
            if alpha in historical or alpha in live or alpha not in known:
                continue
            row = known[alpha]
            if row.get('advisorEvidence'):
                continue
            if not (chosen[name].strip() and row.get('role')=='candidate'
                    and row['id']==name and row['alpha']==job['alpha']
                    and row.get('researchEvidence',{}).get('submissionVerified') is False
                    and job['state']=='complete' and job.get('simulation') and job['dispatch']['status']==201
                    and job['admission']['status']=='admitted' and job['request']==row['request']
                    and all(row[k]==job[k]==value for k,value in initial.items())
                    and datetime.fromisoformat(job['registeredAt'])<=datetime.fromisoformat(job['requestStartedAt'])
                    and identity(row,result['detail']) and identity(job,row['detail'])
                    and {j['author'] for j in current}=={row['detail']['author']}
                    and row['reserveAdmission'].get('active') and row['reserveAdmission']['report'].endswith(
                        folder.name+'/admission-'+alpha+'.json')):
                raise ValueError('Inconsistent prior research: '+name)
            proof=assess(alpha,[h['response'] for h in job['checkHistory']+result['checkHistory']])
            if not verified(alpha,proof) or proof!=result['proof']:
                raise ValueError('Receipt mismatch: '+name)
            if set(row['reserveAdmission']['submittedIds']) != live:
                print('Refresh self correlation after portfolio change',name)
                continue
            references=[('submitted',dict(alpha=j['id'],detail=j)) for j in current]
            references += [('reserve',j) for j in latest if j['alpha'] != alpha]
            if any(x is not row and rules.hard_reason(row,x) in ('same_id','same_formula_settings') for x in all_rows):
                raise ValueError('Duplicate formula or ID')
            pairs=[]
            for group,other in references:
                if rules.hard_reason(row,other) or not reserve.curve(other['alpha']):
                    raise ValueError('Unverified comparison: '+other['alpha'])
                pair,reverse=reserve.coexistence_pair(row,other,group)
                pairs.append(dict(pair,group=group,against=other['alpha'],allowed=pair['allowed'] or reverse))
            if any(p['r'] is None or not p['allowed'] or p['days']<500 for p in pairs):
                print('Coexistence review',name)
                continue
            evidence=record(alpha,proof,pairs)
            if evidence['selfMax'] is not None and abs(evidence['localSelfMax']-evidence['selfMax'])>.001:
                print('Review divergent self correlation',name)
                continue
            updates[alpha]=dict(alpha=alpha,id=name,proof=proof,pairs=pairs,detail=result['detail'],
                                review=chosen[name],originalEvidence=deepcopy(row['researchEvidence']))
            row.update(researchEvidence=evidence,fullCheck=proof['fullCheck'],advisorEvidence=proof,
                       economicReview=chosen[name])
            print(name,alpha,proof['source'],evidence['selfMax'],evidence['prodMax'],len(pairs))
        if not apply or not updates:
            return list(updates)
        snapshot=out/('before-'+datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S-%f'))
        snapshot.mkdir()
        for file in (target,classified):
            shutil.copyfile(file,snapshot/file.name)
        if daily_busy():
            return []
        for a,item in updates.items():
            rules.write(out/f'review-{a}.json',item)
        try:
            rules.write(target,all_rows)
            rules.write(classified,latest)
            if readback(read,set(updates))!=set(updates) or read(classified)!=latest or read(target)!=all_rows:
                raise ValueError('Daily shortlist or readback mismatch')
        except Exception:
            for file in (target,classified):
                rules.write(file,read(snapshot/file.name))
            raise
        for a,item in updates.items():
            item['readbackAt']=now()
            rules.write(folder/f'advisor-{a}.json',item)
    return list(updates)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('folder',type=Path)
    cli.add_argument('--apply',action='store_true')
    args=cli.parse_args()
    print('Confirmed' if args.apply else 'Eligible',review(args.folder.resolve(),args.apply))
