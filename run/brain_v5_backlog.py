"""Read-only consultant review of a closed simulation batch."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import time

import brain_check_queue as checks
import brain_prod_check as prod
from brain_v5_advisor import assess, correlation, identity, rows_of, recovery_time, DD, SC, PC


class Backlog:
    def __init__(self, folder, transport):
        self.parent = folder
        self.out = folder/'advisor-audit'
        self.out.mkdir(exist_ok=True)
        self.port = transport
        self.source = transport.research.read(folder/'results-state.json')
        cp = transport.research.read(folder/'checkpoint.json')
        if cp['phase'] != 'paused' or cp['inflight']:
            raise ValueError('Review a closed simulation batch')
        review = self.out/'economic-review.json'
        self.reviewed = transport.research.read(review) if review.exists() else {}
        log = self.out/'audit.json'
        self.data = transport.research.read(log) if log.exists() else {}
        self.jobs = {j['alpha']:j for j in self.source if j.get('alpha') in cp['admitted']}
        for alpha, j in self.jobs.items():
            r = self.data.setdefault(alpha,dict(id=j['id'],alpha=alpha,checkHistory=[]))
            if r['id'] != j['id'] or r['alpha'] != alpha:
                raise ValueError('Review identity mismatch')
            self.refresh(r)
        self.save()

    def save(self):
        self.port.research.write(self.out/'audit.json', self.data)

    def refresh(self, r):
        alpha = r['alpha']
        h = r['checkHistory']
        j = self.jobs[alpha]
        responses = [a['response'] for a in j.get('checkHistory',[]) + h]
        proof = assess(alpha,responses)
        r['state'] = proof['state']
        r['haveDiversity'] = any(c['name'] == DD and c['result'] == 'PASS'
                                 for a in responses for c in rows_of(alpha, a))
        if r['haveDiversity'] and r['id'] not in self.reviewed and r['state'] != 'rejected':
            r['state'] = 'diversity_only'
            return
        if proof['state'] != 'pending':
            r['proof'] = proof
            if proof['state']=='passed':
                r.setdefault('verifiedAt',self.port.research.now())
            return
        url = proof['next']
        r['next'] = url
        polls = [x for x in h[r.get('priorPolls', 0):] if x['response'].get('path')==url]
        seen = [k for k in polls if k.get('status')==200]
        # A full check can take five minutes in an overloaded session.
        r['due'] = 0
        if polls:
            last = polls[-1]
            gap = 90 if last['status']==429 else 60
            if seen and seen[-1] == last:
                if not rows_of(alpha,last['response']):
                    gap = (315 if url.endswith('/check') else 185) if len(seen)<3 else 360
                else:
                    gap = checks.delay(polls)
            r['due'] = checks.seconds(last['at'])+max(gap,last.get('retryAfter') or 0)
        elapsed = (checks.seconds(seen[-1]['at']) - checks.seconds(seen[0]['at'])
                   if len(seen) > 1 else 0)
        timed_out = len(seen) >= 6 or len(polls) >= 12 or elapsed >= prod.BUDGET
        if timed_out:
            r['state'] = 'deferred'
            if '/correlations/' in url and r['haveDiversity'] and seen:
                self.final_check(r, h, seen[0])

    @staticmethod
    def final_check(r, history, first):
        """One full decision after a stalled direct measurement, including one delayed read."""
        check = f"/alphas/{r['alpha']}/check"
        # The fallback is per ID. Restarts or a later recovery must not create a new budget.
        direct = next(e for e in history if '/correlations/' in e['response']['path'])
        attempts = [e for e in history if e['response']['path'] == check and e['at'] > direct['at']]
        if attempts:
            last = attempts[-1]
            received = [e for e in attempts if e['status'] == 200]
            if (any(rows_of(r['alpha'], e['response']) for e in attempts) or len(received) >= 2
                    or len(attempts) >= 4 or last['at'] < first['at']):
                return
            gap = 315 if checks.blank(last) else 90
            r['due'] = checks.seconds(last['at']) + max(gap, last.get('retryAfter') or 0)
        else:
            last = history[-1]
            r['due'] = checks.seconds(last['at']) + max(300, last.get('retryAfter') or 0)
        r.update(state='pending', next=check)

    def open(self):
        return [r for r in self.data.values() if r['state']=='pending']

    def earliest(self):
        return max((checks.seconds(h['at'])+max(h.get('retryAfter') or 0,60 if h['status']==429 else 30)
                    for r in self.data.values() for h in r['checkHistory']),default=0)

    def choose(self, extra, now):
        if now < self.earliest() or prod.daily_busy():
            return None
        rows = list(self.data.values())+extra
        for r in self.data.values():
            if r['state'] != 'deferred' or r.get('priorPolls'):
                continue
            last = checks.seconds(r['checkHistory'][-1]['at'])
            recovered = recovery_time(rows, r['alpha'], r['next'].split('/')[-1])
            if recovered > last:
                r.update(priorPolls=len(r['checkHistory']), recoveredAt=recovered)
                self.refresh(r)
                self.save()
        state = checks.health(rows,now)
        if now < state['nextProbeAt']:
            return None
        active = Counter()
        for r in rows:
            for url in ('/check','/correlations/self'):
                hh=[e for e in r.get('checkHistory',[]) if e['response'].get('path','').endswith(url)
                    and e.get('status')==200]
                if hh and checks.blank(hh[-1]) and now-checks.seconds(hh[-1]['at'])<600:
                    active[url]+=1
        choices=[]
        for r in self.open():
            if r['due']>now:continue
            url = r['next']
            h=[e for e in r['checkHistory'] if e['response'].get('path')==url and e.get('status')==200]
            if not h and url.endswith('/check') and active['/check']>=3:continue
            if not h and url.endswith('/self') and active['/correlations/self']>=3:continue
            if checks.fresh(r,now) and state['recentStarts']>=state['newLimit']:continue
            important = r['id'] in self.reviewed
            priority = 0 if not r.get('haveDiversity') else 1 if h else 2
            choices.append((priority,not important,r['due'],r['id'],r))
        return min(choices)[-1] if choices else None

    def step(self,r,get):
        j=self.jobs[r['alpha']]
        if not r.get('detail'):
            r['detail']=self.port.research.get('/alphas/'+r['alpha'])['body']
        if not identity(j,r['detail']):
            raise ValueError('Account, Alpha or settings mismatch: '+r['id'])
        started=time.time()
        response=get(r['next'])
        event=self.port.check_attempt(response,self.port.research.now())
        event.update(kind='advisor',selectedAt=started)
        event['verdicts'].update({c['name']:c['result'] for c in rows_of(r['alpha'],response)
                                  if c['name'] in (DD,SC,PC,'MATCHES_PYRAMID')})
        for name in (SC,PC):
            v=correlation(r['alpha'],name,response)
            if v is not None:event['values'][name]=v
        r['checkHistory'].append(event)
        self.refresh(r)
        self.save()
        print(event['at'],r['id'],r['alpha'],response.get('path'),response.get('status'),r['state'],
              event['verdicts'],event['values'],Counter(x['state'] for x in self.data.values()),flush=True)
        return response.get('status')
