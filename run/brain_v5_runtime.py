"""Persistent controller for V5 development. Only the assigned thread may produce."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import msvcrt
import os
from pathlib import Path
import subprocess

from brain_data import CODE, OUTPUT
from brain_v5_research import read


HOME = OUTPUT / 'v5-improvement-runtime'
SLOT_LIMIT = 4
NEXT = {
    'design': '依据实测瓶颈登记要改变的方法、比较对象和验收指标。',
    'develop': '实现并离线检查改动。诊断只收集只读证据，生产验证须交给独立会话。',
    'observe': '观察指定会话的检查点。不要替它编写候选、派发模拟或入库。',
    'review': '按事前指标比较真实结果，记录保留、修改或放弃的理由。',
    'hold': '等待用户对齐。不得自行重启生产或开始新一轮。',
}
BOUNDARY = '改进者负责方法、代码、诊断与验收。生产者独立起题、执行和收口。V5 不正式提交。'


def now():
    return datetime.now(timezone.utc).isoformat()


def actor():
    return os.environ.get('CODEX_THREAD_ID', '').strip()


def revision():
    return subprocess.check_output(['git','rev-parse','HEAD'],cwd=CODE,text=True).strip()


def clean_version():
    head = revision()
    if subprocess.run(['git','diff','--quiet','HEAD','--'],cwd=CODE).returncode:
        raise PermissionError('独立实验需要已提交的干净版本。')
    return head


def persist(path, state):
    tmp = path.with_suffix('.next')
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    tmp.replace(path)


def state():
    return read(HOME/'state.json')


def quota_pause_reason():
    try:
        guard = json.loads((OUTPUT/'codex-weekly-quota-guard.json').read_text(encoding='utf-8'))
        timestamp = datetime.now(timezone.utc).timestamp()
        if timestamp >= guard['weeklyReset']:
            return None
        if guard['paused']:
            return 'Codex 周额度达到暂停线，请保存断点并等用户恢复。'
        if timestamp >= guard['validUntil']:
            return 'Codex 周额度监测失去新读数，请暂停派发并回收在途结果。'
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError):
        return 'Codex 周额度监测状态无法读取，请暂停派发。'


def role(s):
    if not s or not actor():
        return 'unbound'
    if actor() == s['owner']:
        return 'controller'
    if s['phase']=='observe' and actor()==s['release']['executor']:
        return 'executor'
    return 'observer'


def view(s):
    if not s:
        return dict(role='unbound',production=False,next='尚未绑定改进会话。生产入口关闭。')
    r=role(s)
    active=s.get('release')
    data=dict(role=r, boundary=BOUNDARY, goal=s['goal'], slotLimit=SLOT_LIMIT, cycle=s['cycle'], phase=s['phase'],
              agreement=s.get('agreement'),
              next=NEXT[s['phase']], hypothesis=s.get('hypothesis'), criterion=s.get('criterion'),
              kind=s.get('kind'), evidence=s.get('evidence'), conclusion=s.get('conclusion'),
              production=False, updated=s['updated'])
    last=next((item for item in reversed(s['history']) if item['action']=='decide'),None)
    if last and last['cycle']<s['cycle']:
        data['previousDecision']=last['conclusion']
    if active:
        data['release']=active
        if s['phase']=='observe':
            folder=OUTPUT/active['folder']
            check=read(folder/'checkpoint.json',{})
            data['progress']={k:check[k] for k in ('at','phase','accepted','completed') if k in check}
            if r=='executor':
                try:
                    require_executor(folder,'status')
                except PermissionError as exc:
                    data['next']=str(exc)
                else:
                    data.update(next='执行已登记的独立实验，只在授权目录和期限内工作。',production=True)
    if r not in ('controller','executor'):
        data['next']='只读查看任务，不能接管本轮。'
    elif reason := quota_pause_reason():
        data.update(next=reason, production=False)
    return data


@contextmanager
def transition(action):
    """A single atomic state includes the decision history and the next valid step."""
    if not actor():
        raise PermissionError('缺少真实会话标识，禁止改变任务。')
    HOME.mkdir(parents=True,exist_ok=True)
    with (HOME/'controller.lock').open('a+b') as lock:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        s=state()
        if action=='init':
            if s is not None:
                raise ValueError('保留现有任务。请用 status 读取。')
            s=dict(owner=actor(), cycle=0, phase='design', history=[])
        elif role(s)!='controller':
            raise PermissionError('仅已绑定的改进会话可改变试验阶段。')
        yield s
        s['updated']=now()
        s['history'].append(dict(action=action, **{k:v for k,v in s.items() if k not in ('owner','history')}))
        persist(HOME/'state.json',s)


def deny(action,reason,s=None):
    if action!='status' and HOME.is_dir():
        event=dict(at=now(),action=action,reason=reason,role=role(s),phase=(s or {}).get('phase'))
        with (HOME/'denied.jsonl').open('a',encoding='utf-8') as stream:
            stream.write(json.dumps(event,ensure_ascii=False)+'\n')
    following=NEXT.get((s or {}).get('phase'),'请先读取任务状态。')
    raise PermissionError(f'V5 拒绝 {action}。{reason} {following}')


def current_trial(folder, action='settle'):
    if not Path(folder).name.startswith('alpha-idea-v5-r2-'):
        return None
    import sys
    path = str(OUTPUT.parent / 'research-runtime' / 'run')
    if path not in sys.path:
        sys.path.insert(0, path)
    import wq_runtime
    try:
        return wq_runtime.gate('A', folder, action)
    except (KeyError, ValueError) as exc:
        raise PermissionError(str(exc)) from exc


def require_executor(folder, action, *, late=False):
    """Fail closed even when called via a direct script or after a process restart."""
    if trial := current_trial(folder, action):
        return {key: trial[key] for key in ('cycle', 'version', 'executor')}
    s=state()
    if role(s)!='executor':
        deny(action,'只允许已分配的独立执行会话。',s)
    grant=s['release']
    target=Path(folder).resolve()
    approved=OUTPUT/grant['folder']
    recovery = (late and action=='admit' and target.name=='late' and target.parent.parent==OUTPUT
                and target.parent.name in grant['recover'])
    review = action=='promote' and target.parent==OUTPUT and target.name==grant['review']
    if target!=approved and not (recovery or review):
        deny(action,'工作目录与授权不符。',s)
    alloc=read(approved/'slot-allocation.json',{})
    closing = action in ('admit','promote')
    if not closing and (reason := quota_pause_reason()):
        deny(action,reason,s)
    if (not in_scope(alloc,grant) or (approved/'STOP').exists()
            or (review and alloc.get('reviewFolder')!=target.name)
            or (recovery and target.parent.name not in alloc.get('recoverTrials',[]))):
        deny(action,'本轮已停机、名额变化或超出范围。',s)
    if alloc['slots']==0:
        # A previously started worker may finish reviews without opening simulation slots.
        start=read(approved/'trial-start.json',{})
        if (action not in ('run','campaign','admit','promote') or not (approved/'results-state.json').exists()
                or start.get('binding')!=dict(cycle=s['cycle'],version=grant['version'],executor=actor())):
            deny(action,'零名额仅允许原执行者收尾。',s)
    drain, end = window(alloc,grant)
    if datetime.now(timezone.utc).timestamp()>=(end if closing else drain):
        deny(action,'本轮执行期限已到。',s)
    if clean_version()!=grant['version']:
        deny(action,'执行版与发布时的 Git 提交不一致。',s)
    return dict(cycle=s['cycle'],version=grant['version'],executor=actor())


def require_diagnostic():
    s=state()
    if role(s)!='controller' or s['phase']!='develop' or s.get('kind')!='diagnostic':
        deny('probe','只有改进会话在诊断阶段可以启动只读计时。',s)


def check_origin(folder, job):
    marker = require_executor(folder,'dispatch')
    if job.get('binding') != marker:
        deny('dispatch','候选未由本版执行会话登记。',state())


def bind_transport(research):
    """Wrap the actual module shared by the dispatcher and the API adapter."""
    if getattr(research.api,'v5_bound',False) is True:
        return
    original = research.api

    def guarded(endpoint, method='GET', request_body=None, ident=None):
        if method!='GET':
            if method!='POST' or endpoint!='/simulations':
                deny('write','只读诊断和 V5 研究均无权提交。',state())
            require_executor(research.HERE,'POST /simulations')
            if Path(research.HERE).name.startswith('alpha-idea-v5-r2-A-'):
                from brain_idea_trial import settled_requests
                if research.request_key(request_body) in settled_requests(research.HERE, research):
                    raise PermissionError('本次模拟已人工核销，禁止重发。')
        return original(endpoint,method,request_body,ident)

    guarded.v5_bound=True
    research.api=guarded


def in_scope(alloc,grant):
    return (alloc.get('pipeline')=='V5' and 0<=alloc.get('slots',-1)<=min(SLOT_LIMIT,grant['slots'])
            and set(alloc.get('recoverTrials',[])).issubset(grant['recover'])
            and alloc.get('reviewFolder') in (None,grant['review']))


def window(alloc,grant):
    """A local shutdown can move earlier, never past the original release."""
    timer=alloc.get('shutdown',{})
    def cutoff(key,field):
        bound=datetime.fromisoformat(grant[key])
        return min(bound,datetime.fromisoformat(timer.get(field,grant[key]))).timestamp()
    end=cutoff('end','pauseAt')
    return min(end,cutoff('drain','drainAt')), end


def execution_window(folder,allocation):
    """Return the immutable time bounds; on revocation, only drain in-flight work."""
    if Path(folder).name.startswith('alpha-idea-v5-r2-'):
        try:
            trial = current_trial(folder, 'settle')
            import wq_runtime
            wq_runtime.quota('A')
            if wq_runtime.load()['A'].get('hold'):
                return None
        except (PermissionError, ValueError):
            return None
        if (Path(folder)/'STOP').exists() or quota_pause_reason():
            return None
        drain, end = window(allocation, trial)
        return (drain, end) if datetime.now(timezone.utc).timestamp() < end else None
    s=state()
    if role(s)!='executor' or Path(folder).resolve()!=OUTPUT/s['release']['folder']:
        return None
    grant=s['release']
    if (Path(folder)/'STOP').exists() or quota_pause_reason() or not in_scope(allocation,grant):
        return None
    drain,end=window(allocation,grant)
    if datetime.now(timezone.utc).timestamp()>=end:
        return None
    return drain,end


def release(s, folder, executor):
    if s['kind']!='experiment' or not executor.strip() or executor.strip()==s['owner']:
        raise PermissionError('生产实验须指定另一个真实会话，诊断任务无法派发。')
    p=Path(folder).resolve()
    alloc=read(p/'slot-allocation.json',{})
    if (p.parent!=OUTPUT or not p.name.startswith('alpha-idea-v5-') or alloc.get('pipeline')!='V5'
            or not 0<alloc.get('slots',0)<=SLOT_LIMIT or (p/'trial-start.json').exists()
            or (p/'results-state.json').exists() or (p/'STOP').exists() or any(p.glob('batch-*.json'))):
        raise ValueError(f'需要独立空白 V5 实验目录，名额须已协调且不超过 {SLOT_LIMIT} 路。')
    timer=alloc['shutdown']
    start=datetime.now(timezone.utc)
    if not start<datetime.fromisoformat(timer['drainAt'])<=datetime.fromisoformat(timer['pauseAt']):
        raise ValueError('无有效的停止时间。')
    s['release']=dict(version=clean_version(),executor=executor.strip(),folder=p.name,
                      start=start.isoformat(),drain=timer['drainAt'],end=timer['pauseAt'],slots=alloc['slots'],
                      recover=alloc.get('recoverTrials',[]),review=alloc.get('reviewFolder'))
    s['phase']='observe'


def collect(s):
    from brain_v5_ledger import reconcile
    grant=s['release']
    folder=OUTPUT/grant['folder']
    start=read(folder/'trial-start.json',{})
    worker=read(folder/'worker.json',{})
    check=read(folder/'checkpoint.json',{})
    close=read(folder/'browser-cleanup.json',{})
    binding=dict(cycle=s['cycle'],version=grant['version'],executor=grant['executor'])
    if (start.get('binding')!=binding or worker.get('binding')!=binding
            or start.get('startedAt')!=grant['start']
            or check.get('phase') not in ('paused','completed') or check.get('inflight')
            or check.get('queued') or check.get('pendingAdmissions') or check.get('latePending')
            or not close.get('closed') or close.get('remaining')!=0
            or not datetime.fromisoformat(grant['start']) <= datetime.fromisoformat(worker['startedAt'])
                <= datetime.fromisoformat(check['at']) <= datetime.fromisoformat(close['at'])):
        raise ValueError('缺少独立身份、最终检查点或关闭回执。')
    jobs=read(folder/'results-state.json',[])
    if (not jobs or any(j.get('binding')!=binding for j in jobs)
            or any(not datetime.fromisoformat(grant['start']) <= datetime.fromisoformat(j['requestStartedAt'])
                   < datetime.fromisoformat(grant['drain']) for j in jobs if j.get('requestStartedAt'))):
        raise ValueError('存在来源不明的候选。')
    result=reconcile(folder,datetime.fromisoformat(close['at']))
    if not result['measured'] or result['simulationsInProgress'] or result['accepted']!=check.get('accepted'):
        raise ValueError('缺少完整的实测结果。')
    s['evidence']={k:result[k] for k in ('accepted','measured','seconds','additions','perHour')}
    s['phase']='review'


def need(s,phase):
    if s['phase']!=phase:
        raise ValueError('当前处于 '+s['phase']+'。'+NEXT[s['phase']])


def apply(action, **values):
    if action=='status':
        return view(state())
    if any(isinstance(v,str) and not v.strip() for v in values.values()):
        raise ValueError('需要明确的试验或决策内容。')
    with transition(action) as s:
        if action=='init':
            s.update(goal=values['goal'])
        elif action=='design':
            need(s,'design')
            if reason := quota_pause_reason():
                deny(action,reason,s)
            if values['kind'] not in ('diagnostic','experiment'):
                raise ValueError('Unknown study type')
            s.update(cycle=s['cycle']+1,phase='develop',kind=values['kind'],
                     hypothesis=values['hypothesis'],criterion=values['criterion'],
                     evidence=None,release=None,conclusion=None)
        elif action=='release':
            need(s,'develop')
            if reason := quota_pause_reason():
                deny(action,reason,s)
            release(s,values['folder'],values['executor'])
        elif action=='collect':
            need(s,'observe')
            collect(s)
        elif action=='evidence':
            need(s,'develop')
            f=Path(values['file']).resolve()
            if s['kind']!='diagnostic' or not f.is_relative_to(OUTPUT) or f.suffix!='.json':
                raise ValueError('只接受本机诊断记录。生产实测必须用 collect 核对。')
            report=read(f,{})
            if report.get('kind')!='diagnostic' or not report.get('metrics') or report.get('simulations')!=0:
                raise ValueError('需要可核对的零模拟诊断记录。')
            s.update(phase='review',evidence=dict(file=str(f.relative_to(OUTPUT)),metrics=report['metrics']))
        elif action=='decide':
            need(s,'review')
            s.update(phase='hold' if values.get('hold') else 'design', conclusion=values['conclusion'])
        elif action=='hold':
            s.update(phase='hold',conclusion=values['reason'])
        elif action=='align':
            need(s,'hold')
            s.update(phase='design',agreement=values['agreement'],release=None)
        else:
            raise ValueError('Unknown action')
    return view(s)


def main():
    cli=argparse.ArgumentParser(description=BOUNDARY)
    cmds=cli.add_subparsers(required=True,dest='action')
    for action in ('status','collect'):
        cmds.add_parser(action)
    for action,arg in [('init','goal'),('evidence','file'),('hold','reason'),('align','agreement')]:
        cmds.add_parser(action).add_argument(arg)
    design=cmds.add_parser('design')
    design.add_argument('kind',choices=['diagnostic','experiment'])
    design.add_argument('hypothesis')
    design.add_argument('criterion')
    grant=cmds.add_parser('release')
    grant.add_argument('folder')
    grant.add_argument('executor')
    decision=cmds.add_parser('decide')
    decision.add_argument('conclusion')
    decision.add_argument('--hold',action='store_true')
    try:
        print(json.dumps(apply(**vars(cli.parse_args())),ensure_ascii=False,indent=2))
    except (PermissionError,ValueError) as error:
        cli.error(str(error))


if __name__=='__main__':
    main()
