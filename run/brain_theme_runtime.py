"""Persistent controller for Theme development. Only the assigned thread may produce."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import msvcrt
import os
from pathlib import Path
import subprocess

from brain_data import CODE, OUTPUT


def read(path, default=None):
    return json.loads(path.read_text(encoding='utf-8-sig')) if path.exists() else default


HOME = OUTPUT / 'theme-improvement-runtime'
SLOT_LIMIT = 4
NEXT = {
    'design': '依据实测瓶颈登记要改变的方法、比较对象和验收指标。',
    'develop': '实现并离线检查改动。诊断只收集只读证据，生产验证须交给独立会话。',
    'observe': '观察指定会话的检查点。不要替它编写候选、派发模拟或入库。',
    'review': '按事前指标比较真实结果，记录保留、修改或放弃的理由。',
    'hold': '等待用户对齐。不得自行重启生产或开始新一轮。',
}
BOUNDARY = '改进者负责方法、代码、诊断与验收。生产者独立起题、执行和收口。Theme 不正式提交。'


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
    if s['phase']=='observe' and actor() in s['release']['researchers']:
        return 'researcher'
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
                    try:
                        require_executor(folder,'readback')
                    except PermissionError:
                        pass
                    else:
                        data['next']='已停派。如运行中断，确认原进程退出后用 readback 收回已有回执。'
                else:
                    data.update(next='执行已登记的独立实验，只在授权目录和期限内工作。',production=True)
    if r=='researcher':
        data.update(next='独立登记预测、对照和复核，仅执行者可请求模拟与入库。')
    if r not in ('controller','executor','researcher'):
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
    raise PermissionError(f'Theme 拒绝 {action}。{reason} {following}')


def marker(s):
    g=s['release']
    return dict(cycle=s['cycle'],version=g['version'],executor=g['executor'])


def in_scope(alloc, grant):
    return (alloc.get('pipeline')=='Theme'
            and 0<=alloc.get('slots',-1)<=min(SLOT_LIMIT,grant['slots']))


def window(alloc,grant):
    """A local shutdown can move earlier, never past the original release."""
    timer=alloc.get('shutdown',{})
    def cutoff(key,field):
        bound=datetime.fromisoformat(grant[key])
        return min(bound,datetime.fromisoformat(timer.get(field,grant[key]))).timestamp()
    end=cutoff('end','pauseAt')
    return min(end,cutoff('drain','drainAt')), end



def permission(folder,action,research=False):
    s=state()
    if role(s) not in (('executor','researcher') if research else ('executor',)):
        deny(action,'仅允许本轮绑定的独立会话。',s)
    grant=s['release']
    target=Path(folder).resolve()
    if target!=OUTPUT/grant['folder']:
        deny(action,'工作目录与授权不符。',s)
    alloc=read(target/'slot-allocation.json',{})
    if not in_scope(alloc,grant) or (target/'STOP').exists():
        deny(action,'本轮已停止或名额越界。',s)
    drain,end=window(alloc,grant)
    current=datetime.now(timezone.utc).timestamp()
    if action=='readback':
        check=read(target/'checkpoint.json',{})
        if role(s)!='executor' or (alloc['slots'] and current<drain) or check.get('origin')!=marker(s):
            deny(action,'仅原执行者可在停派后收回本轮已有回执。',s)
    else:
        starting = action not in ('admit','review','resume')
        if starting and (reason := quota_pause_reason()):
            deny(action,reason,s)
        if (starting and not alloc['slots']) or current>=(drain if starting else end):
            deny(action,'超出派发或复核时段。',s)
    if clean_version()!=grant['version']:
        deny(action,'版本与发布时的 Git 提交不同。',s)
    return marker(s)


def require_executor(folder,action):
    return permission(folder,action)


def release(s,folder,executor,researchers):
    members=[executor,*researchers]
    if (s['kind']!='experiment' or s['owner'] in members or len(set(members))!=len(members)
            or not all(i.strip() for i in members)):
        raise PermissionError('改进者、执行者和其他研究者必须独立。')
    p=Path(folder).resolve()
    alloc=read(p/'slot-allocation.json',{})
    if (p.parent!=OUTPUT or not p.name.startswith('alpha-theme-')
            or alloc.get('pipeline')!='Theme' or not 0<alloc.get('slots',0)<=SLOT_LIMIT
            or any(path.name!='slot-allocation.json' for path in p.iterdir())):
        raise ValueError('需独立空白 Theme 目录，最多四路。')
    timer=alloc['shutdown']
    start=datetime.now(timezone.utc)
    if not start<datetime.fromisoformat(timer['drainAt'])<=datetime.fromisoformat(timer['pauseAt']):
        raise ValueError('无有效的停止时间。')
    s['release']=dict(version=clean_version(),executor=executor,researchers=researchers,folder=p.name,
                      start=start.isoformat(),drain=timer['drainAt'],end=timer['pauseAt'],slots=alloc['slots'])
    s['phase']='observe'


def collect(s):
    from brain_theme import instant, evidence
    from brain_theme_trial import report
    from brain_theme_research import same_run,simulation,prod
    g=s['release']
    folder=OUTPUT/g['folder']
    check=read(folder/'checkpoint.json',{})
    close=read(folder/'browser-cleanup.json',{})
    jobs=read(folder/'results-state.json',[])
    runs=read(HOME/'theme-trials.json',[])
    binding=marker(s)
    if (not runs or runs[-1].get('origin')!=binding or check.get('origin')!=binding
            or check.get('phase')!='completed' or check.get('inflight')
            or not close.get('closed') or close.get('remaining')!=0):
        raise ValueError('本轮尚未结清，核对受理、关闭和会话记录。')
    t=runs[-1]
    if (t['start']!=g['start'] or t['version']!=g['version'] or not t['sameVersion']
            or not instant(t['start'])<=instant(close['at'])<=instant(t['end'])
            or t['producer']!=g['executor'] or t['slots']!=g['slots']):
        raise ValueError('当前记录与发布范围不一致。')
    allowed=[g['executor'],*g['researchers']]
    job_map={j['id']:j for j in jobs}
    if len(job_map)!=len(jobs) or set(job_map)!=set(t['proposals']):
        raise ValueError('登记与执行记录不完整。')
    for j in jobs:
        p=t['proposals'][j['id']]
        if (j['origin']!=binding or j['researcher'] not in allowed
                or any(j[k]!=v for k,v in p.items()) or
                (j.get('requestStartedAt') and not instant(g['start'])<=instant(j['requestStartedAt'])<instant(g['drain']))):
            raise ValueError('提案、版本或授权时间不一致。')
    for a in t['admitted']:
        j=job_map[a['proposal']]
        d=a['detail']
        if (j['role']!='candidate' or j['alpha']!=a['alpha'] or j.get('detail')!=d
                or not same_run(j,d,g['start'],a['at'],check['account'])
                or simulation(d)[0]!='passed' or prod(a['alpha'],a['pc'])[0]!='passed'
                or a['target'] not in evidence(d,list(a['themes'].values()),a['at'])['themes']
                or not a['review']['retain'] or not a['pairs'] or not all(p['days']>=500 for p in a['pairs'])
                or t['results'][j['id']]['status']!='admitted'):
            raise ValueError('入库证据不完整。')
    summary=report(runs,read(folder/'catalog.json')['body'],t['end'])
    group=next(x for x in summary['series'] if x['version']==g['version'] and x['slots']==g['slots'])
    result=group['trials'][-1]
    accepted=sum((j.get('dispatch') or {}).get('status')==201 for j in jobs)
    if accepted!=check['accepted'] or result['new']!=len(t['admitted']):
        raise ValueError('受理或新增计数不一致。')
    s['evidence']=dict(accepted=accepted,measured=sum(bool(j.get('detail')) for j in jobs),
                       seconds=result['seconds'],additions=result['new'],perHour=result['rate'],
                       versionHourly=group['hourly'],trials=len(group['trials']),
                       outcomes=check['outcomes'])
    persist(folder/'summary.json',summary)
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
            release(s,values['folder'],values['executor'],values.get('researchers',[]))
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
    grant.add_argument('researchers',nargs='*')
    decision=cmds.add_parser('decide')
    decision.add_argument('conclusion')
    decision.add_argument('--hold',action='store_true')
    try:
        print(json.dumps(apply(**vars(cli.parse_args())),ensure_ascii=False,indent=2))
    except (PermissionError,ValueError) as error:
        cli.error(str(error))


if __name__=='__main__':
    main()
