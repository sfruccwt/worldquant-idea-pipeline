"""Read only existing BRAIN production correlations in a paired timing study."""
import argparse
from datetime import datetime, timezone
import json
import msvcrt
import os
from pathlib import Path
import time

import brain_prod_check as prod
from brain_data import OUTPUT
from brain_v5_advisor import PC, DD, SC, assess, correlation, rows_of, path
from brain_v5_checks import PROD_LOOKS, daily_resume_after
from brain_v5_research import read
from brain_v5_selection import reviewed
from brain_v5_runtime import require_diagnostic

# Times relative to the first reply for this ID. Both arms have the same last look.
LOOKS = {'early': PROD_LOOKS, 'usual': (0, 165, 465)}


def now():
    return datetime.now(timezone.utc).isoformat()


def seconds(value):
    return datetime.fromisoformat(value).timestamp()


def write(file, value):
    temp = file.with_suffix('.next')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(file)


def sources(plan):
    """Only closed, positively reviewed, unsubmitted IDs still missing a production value."""
    authors = set()
    found = {}
    for line in plan['pairs']:
        for arm in LOOKS:
            member = line[arm]
            directory = OUTPUT / member['trial']
            if (directory.resolve().parent != OUTPUT.resolve() or
                    not directory.name.startswith('alpha-idea-v5-') or
                    not read(directory/'trial-end.json') or
                    read(directory/'checkpoint.json')['phase'] != 'paused'):
                raise ValueError('Only closed V5 trials')
            old = next(t for t in read(directory/'results-state.json') if t['id']==member['id'])
            alpha = old['alpha']
            row = read(directory/'late/reviews.json',{}).get(alpha,old)
            if (alpha != member['alpha'] or alpha in found or not alpha.isalnum()
                    or row['id'] in read(directory/'late/withdrawals.json',{})
                    or row['role']!='candidate' or row['admission']['status']!='advisor_deferred'
                    or not reviewed(row) or row['detail']['id']!=alpha or row['detail'].get('dateSubmitted')):
                raise ValueError('No eligible dormant candidate: '+member['id'])
            replies = [h['response'] for h in row['checkHistory']]
            full = next((r for r in reversed(replies) if rows_of(alpha,r)),None)
            checks = {c['name']:c['result'] for c in rows_of(alpha,full or {})}
            if (assess(alpha,replies)['state']!='pending' or checks.get(DD)!='PASS'
                    or checks.get(PC) not in ('PENDING','ERROR') or checks.get(SC)=='FAIL'
                    or any(correlation(alpha,PC,r) is not None for r in replies)
                    or not any(r.get('path')==path(alpha,PC) and r.get('body')=='' for r in replies)):
                raise ValueError('Only unresolved production values')
            authors.add(row['detail']['author'])
            found[alpha]=row
    if len(authors)!=1 or not 1 <= len(plan['pairs']) <= 7:
        raise ValueError('Expected one account and one to seven pairs')
    return authors.pop(), found


def ended(events, arm):
    return len(events)>=len(LOOKS[arm]) or bool(events and events[-1]['result']!='empty')


def next_look(plan, records):
    """Keep only one active pair. Alternate the order of the two first requests."""
    history = {}
    for event in records:
        history.setdefault(event['alpha'],[]).append(event)
    starts = [seconds(e['at']) for e in records if e['index']==0]
    floor = 0
    if records:
        last = records[-1]
        floor = seconds(last['at'])+max(prod.GAP, last['retryAfter'])
    for number,pair in enumerate(plan['pairs'],1):
        beginning = min((seconds(history[m['alpha']][0]['at']) for m in pair.values()
                         if m['alpha'] in history),default=0)
        options = []
        for arm in LOOKS:
            alpha=pair[arm]['alpha']
            seen=history.get(alpha,[])
            if ended(seen,arm):
                continue
            if seen:
                due = seconds(seen[0]['at'])+LOOKS[arm][len(seen)]
            else:
                offset = {'usual':0,'early':40} if number%2 else {'early':0,'usual':110}
                due = beginning+offset[arm]
                if len(starts)>=3:
                    due = max(due,starts[-3]+301)
            # When the shared start limit binds, retain the assigned start order.
            first_arm = 'usual' if number%2 else 'early'
            options.append((max(floor,due),due,arm!=first_arm,arm,alpha,len(seen)))
        if options:
            due,_,_,arm,alpha,index=min(options)
            return dict(pair=number,arm=arm,alpha=alpha,index=index,due=due)


def observe(item, request):
    alpha = item['alpha']
    url = path(alpha,PC)
    start = now()
    raw = request(url)
    if raw.get('path') != url:
        raise ValueError('Wrong response path')
    value = correlation(alpha,PC,raw)
    retry = float((raw.get('headers') or {}).get('retry-after') or 0)
    if value is not None:
        outcome='measured'
    elif raw.get('status')==200 and raw.get('body')=='' and retry>0:
        outcome='empty'
    elif raw.get('status')==429:
        outcome='limited'
        retry=max(retry,60)
    else:
        outcome='inspect'
    return dict(**item,started=start,at=now(),status=raw['status'],result=outcome,
                retryAfter=retry,value=value,response=raw)


def active_check():
    if prod.daily_busy():
        return True
    for trial in OUTPUT.glob('alpha-idea-v*/checkpoint.json'):
        if time.time()-trial.stat().st_mtime>180:
            continue
        c=read(trial,{})
        if c.get('phase')!='paused' and any(c.get(k) for k in
                 ('pendingAdmissions','latePending','prodActive','deferredChecks')):
            return True
    return False


def probe(folder, plan, api, author):
    account=api('/users/self')
    if account.get('status')!=200 or account['body']['id']!=author:
        raise RuntimeError('Study account differs from the recorded simulations')
    events=read(folder/'events.json',[])
    limit=seconds(plan['end'])
    while True:
        item=next_look(plan,events)
        if not item:
            print('Completed pairs',len(plan['pairs']),flush=True)
            return
        if (folder/'STOP').exists() or time.time()>limit:
            print('Study paused',flush=True)
            return
        due=max(item['due'],daily_resume_after(OUTPUT, lambda r:float((r.get('headers')or{}).get('retry-after')or 0)))
        if time.time()<due:
            time.sleep(min(due-time.time()+.01,5))
            continue
        if active_check():
            print('Other check active. Pausing before another request.',flush=True)
            return
        require_diagnostic()
        write(folder/'pending.json',item)
        event=observe(item,api)
        events.append(event)
        write(folder/'events.json',events)
        write(folder/'pending.json',None)
        print(event['at'],event['pair'],event['arm'],event['index'],event['result'],flush=True)
        if event['result'] in ('inspect','limited'):
            print('Stop on service signal',event['status'],flush=True)
            return


def run(folder):
    import brain_v5_session as session
    require_diagnostic()
    folder=folder.resolve()
    if folder.parent.parent!=OUTPUT.resolve() or folder.name!='prod-pairs':
        raise ValueError('Use a separate study inside the local output directory')
    plan=read(folder/'plan.json')
    if plan['looks']!={k:list(v) for k,v in LOOKS.items()} or plan['owner']!=os.environ.get('CODEX_THREAD_ID'):
        raise ValueError('Design or study owner changed')
    with (folder/'probe.lock').open('a+b') as stream:
        msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
        author,rows=sources(plan)
        prior=read(folder/'events.json',[])
        if read(folder/'pending.json') or (prior and prior[-1]['result'] in ('limited','inspect')):
            raise ValueError('Inspect last request before resuming')
        if not next_look(plan,prior) or active_check() or (folder/'STOP').exists() or time.time()>seconds(plan['end']):
            return
        allowed={path(a,PC) for a in rows}|{'/users/self'}
        transport=session.worker(folder)
        def get(url):
            if url not in allowed:
                raise ValueError('Read-only measurement scope')
            return transport.research.api(url,method='GET')
        transport.run=lambda:probe(folder,plan,get,author)
        write(folder/'worker.json',dict(startedAt=now(),pid=os.getpid(),slots=0))
        session.connected(folder,transport)
        cleanup=read(folder/'browser-cleanup.json',{})
        if not cleanup.get('closed') or cleanup.get('remaining')!=0:
            raise RuntimeError('Check the diagnostic page')


def summarize(plan, events):
    """Recompute complete paired measurements from raw replies, excluding no failed ID."""
    from statistics import median
    if plan['looks']!={k:list(v) for k,v in LOOKS.items()} or plan['slots']!=0 or plan['endpoint']!='prod':
        raise ValueError('Not the registered zero-slot protocol')
    members={pair[arm]['alpha']:(n,arm) for n,pair in enumerate(plan['pairs'],1) for arm in LOOKS}
    if not members or len(members)!=2*len(plan['pairs']):
        raise ValueError('Duplicate ID')
    history={alpha:[] for alpha in members}
    gaps,starts,first=[],[],{}
    for i,event in enumerate(events):
        alpha=event['alpha']
        n,arm=members[alpha]
        h=history[alpha]
        if (n!=event['pair'] or arm!=event['arm'] or event['index']!=len(h) or ended(h,arm)):
            raise ValueError('Unexpected ID, order or repeat after completion')
        start,end=seconds(event['started']),seconds(event['at'])
        if not seconds(plan['prepared'])<=start<=seconds(plan['end']) or end<start or start<event['due']:
            raise ValueError('Request outside the registered interval')
        if i:
            prev=events[i-1]
            gaps.append(start-seconds(prev['at']))
            if gaps[-1]<max(prod.GAP,prev['retryAfter']):
                raise ValueError('Account spacing violation')
        if h:
            if start<seconds(h[0]['at'])+LOOKS[arm][len(h)]:
                raise ValueError('Premature check')
        else:
            first.setdefault(n,arm)
            if len(starts)>=3 and start-starts[-3]<300:
                raise ValueError('Excessive starts')
            starts.append(start)
        raw=event['response']
        value=correlation(alpha,PC,raw)
        retry=float((raw.get('headers') or {}).get('retry-after') or 0)
        if (raw.get('path')!=path(alpha,PC) or value!=event['value'] or event['status']!=raw['status']
                or event['retryAfter']!=retry or event['result']!=('measured' if value is not None else 'empty')
                or (value is None and (raw['status']!=200 or raw.get('body')!='' or retry<=0))):
            raise ValueError('Invalid measurement or incomplete study')
        h.append(event)
    if next_look(plan,events):
        raise ValueError('Planned observations pending')
    ids=[]
    for alpha,(n,arm) in members.items():
        h=history[alpha]
        origin=seconds(h[0]['at'])
        elapsed=seconds(h[-1]['at'])-origin
        value=h[-1]['value']
        ids.append(dict(pair=n,arm=arm,alpha=alpha,requests=len(h),value=value,
                        lookSeconds=[round(seconds(e['started'])-origin,3) for e in h[1:]],
                        measuredSeconds=elapsed if value is not None else None,
                        observedSeconds=elapsed))
    totals={}
    for arm in LOOKS:
        group=[r for r in ids if r['arm']==arm]
        times=[r['measuredSeconds'] for r in group if r['value'] is not None]
        totals[arm]=dict(ids=len(group),requests=sum(r['requests'] for r in group),measured=len(times),
                         within90=sum(t<=90 for t in times),belowLimit=sum(
                             r['value'] is not None and r['value']<.70 for r in group),
                         medianMeasuredSeconds=round(median(times),2) if times else None)
    pairs=[{r['arm']:r['measuredSeconds'] for r in ids if r['pair']==n} for n in range(1,len(first)+1)]
    both=[p for p in pairs if None not in p.values()]
    return dict(start=events[0]['started'],end=events[-1]['at'],arms=totals,results=ids,
                orderChanges=[n for n,arm in first.items() if arm!=('usual' if n%2 else 'early')],
                minAccountGap=round(min(gaps),3),requests=len(events),
                limited=sum(e['status']==429 for e in events),
                empty=sum(e['result']=='empty' for e in events),
                pairs=dict(both=len(both),earlyOnly=totals['early']['measured']-len(both),
                           usualOnly=totals['usual']['measured']-len(both),
                           neither=sum(p['early'] is None and p['usual'] is None for p in pairs),
                           fasterEarly=sum(p['early']<p['usual'] for p in both),
                           fasterUsual=sum(p['early']>p['usual'] for p in both)))


def report(folder):
    events=read(folder/'events.json',[])
    cleanup=read(folder/'browser-cleanup.json',{})
    worker=read(folder/'worker.json')
    if (not events or read(folder/'pending.json') or not cleanup.get('closed') or cleanup.get('remaining')!=0
            or worker['slots']!=0 or seconds(cleanup['at'])<max(seconds(worker['startedAt']),seconds(events[-1]['at']))):
        raise ValueError('Wait for the final response and page cleanup')
    result=summarize(read(folder/'plan.json'),events)
    write(folder/'report.json',result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('--report',action='store_true',help='Verify saved receipts offline')
    args=parser.parse_args()
    if args.report:
        print(json.dumps(report(args.folder)['arms'],ensure_ascii=False,indent=2))
    else:
        run(args.folder)
