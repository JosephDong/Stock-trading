"""Supplementary 96-hour exit and entry-calendar comparison on fixed signals."""
from pathlib import Path
from datetime import timedelta

from ashare_event.common import ROOT, parse_time, read_json, write_csv
from ashare_event.incremental_cycle import fingerprint
from scripts.v6_cycle import immutable
from scripts.v6_data import locked_write
from scripts.v7_account import OUT, PLAN, replay
from scripts.v7_cycle import previous, registration, verify_choice, review
from scripts.v7_deadline import POLICIES, replay as controlled
from scripts.v7_panel import panel, segment

DIRECTORY=ROOT/'runs/20261223-v7-buffer'


def one(part,key,rows):
    name=key if key not in PLAN['validation'] else part[3].date().isoformat()
    model=previous(name)
    folder=OUT/'development'/key if key in PLAN['development'] else OUT/key
    ref=PLAN['baseline'] if key in PLAN['development'] else 'baseline'
    for suffix,stress in [('',False),('_stress',True)]:
        old=read_json(folder/(ref+suffix+'.json'))
        base=replay(part,model,PLAN['baseline'],stress)
        if base['ledger']!=old['ledger']:
            raise ValueError('Reference differs: '+key)
        for policy in ('baseline',*POLICIES):
            a=base if policy=='baseline' else controlled(part,model,policy,stress)
            if a['selected']!=base['selected']:
                raise ValueError('Signal ranking changed')
            m=a['metrics']
            if m['t1_violations'] or m['open_positions'] or m['missing_or_partial']:
                raise ValueError('Incomplete account')
            immutable(DIRECTORY/key/(policy+suffix+'.json'),a)
            rows.append(dict(period=key,policy=policy,stress=stress,signals=m['signals'],
                             denied=m.get('blocked_signals',0),infeasible=m.get('blocked_t1_signals',0),
                             buffer=m.get('blocked_buffer_signals',0),calendar=m.get('blocked_calendar_signals',0),
                             closed=m['closed_trades'],late=m['delayed_over_144h_trades'],
                             severe=m['severe_loss_trades'],profit=m['closed_net_profit'],deployed=m['deployed'],
                             delayed=m['delayed_past_plan'],drawdown=m['max_drawdown']))
    print(key,'verified',flush=True)


def source(split,rows):
    data=panel(split)
    if split=='train':
        dates=[parse_time(d) for d in PLAN['development']]
        for start,end in zip(dates,dates[1:]+[data[4]]):
            one(segment(data,start,end),start.date().isoformat(),rows)
    else:
        one(data,split,rows)


def export(rows):
    names={'baseline':'原 144 小时','t1_144':'只排除 T+1 不可行的买入','early_96':'96 小时计划卖出',
           'guarded_96':'96 小时并校验退出机会'}
    write_csv(DIRECTORY/'分段结果.csv',rows)
    text=['# 预留卖出时间的追加复核','',
          '本项试验在发现超时持仓后设计，使用同一批历史记录。每段各自以十万元启动，沿用 V6 的滚动新闻评分。每组筛选前的股票和消息完全相同。表内金额为独立账户盈亏简单相加。','',
          '检查日历时，要求有效期内每一种可能的买入时间都能按 T+1 在 144 小时内卖出。最后一组还要求从计划卖出时点起至上限前至少有三个五分钟成交确认时点。退出条件仍为止盈 3%、止损 2%，96 小时是主动卖出计划，144 小时是持仓上限。可执行性仍受临时停牌、跌停和成交量影响。','',
          '| 时期 | 方案 | 拦截信号 | 成交 | 超过 144 小时 | 重亏 | 净盈亏元 | 双倍滑点盈亏元 |',
          '|---|---|---:|---:|---:|---:|---:|---:|']
    for title,periods in [('2024 至 2025',PLAN['development']+PLAN['validation']),('2026',PLAN['review'])]:
        for key,name in names.items():
            selected=[r for r in rows if r['period'] in periods and r['policy']==key]
            if len(selected)!=2*len(periods):
                raise ValueError('Partial comparison')
            values=[sum(r[k] for r in selected if not r['stress']) for k in ('denied','closed','late','severe','profit')]
            stress=sum(r['profit'] for r in selected if r['stress'])
            text.append('| %s | %s | %d | %d | %d | %d | %.2f | %.2f |'%(title,name,*values,stress))
    text+=['','交易日历按历史开放日期重建，不能保证临时休市等信息在下单时全部可知。历史超时数为零不能保证未来按时退出。','',
           '[逐段记录](分段结果.csv)']
    (DIRECTORY/'退出余量复核.md').write_text('\n'.join(text)+'\n',encoding='utf8')
    print('\n'.join(text[8:16]))


def main():
    registration()
    for s in PLAN['review']:
        review(s,verify_choice(True),verify_choice(False))
    locked_write(DIRECTORY/'design.json',dict(role='retrospective_only',policies=list(POLICIES),
        files={p.name:fingerprint(p) for p in [Path(__file__),ROOT/'scripts/v7_deadline.py',OUT/'plan.json']}))
    rows=[]
    for s in ['train',*PLAN['validation'],*PLAN['review']]:
        source(s,rows)
    immutable(DIRECTORY/'results.json',rows)
    export(rows)


if __name__=='__main__':
    main()
