"""Retrospective exposure diagnostic. First fold calibrates the next fold only."""
from pathlib import Path
from datetime import timedelta
from tempfile import TemporaryDirectory
from shutil import copyfile
from collections import Counter
from ashare_event.common import ROOT, read_json, write_json, write_csv, parse_time, digest
from ashare_event.v4_model import decide, evaluate
from scripts.v5_data import OUT, PLAN, division
from scripts.v5_train import SETTINGS
from scripts.v5_open import decision_time
from scripts.v5_test import verify_access

HERE=ROOT/'runs/20261223-v6-cap'


def first_orders(events,days,model):
    selected,_=decide(events,model,'fitted',3)
    queue=[]
    for e in selected:
        at=decision_time(e['published_at'],days,model['entry_minutes'],0)
        if at >= parse_time(e['published_at'])+timedelta(hours=168):
            continue
        for c in e['candidates']:
            queue.append((at,e['published_at'],e['id'],c['code']))
    allowed={}
    for at,pub,n,code in sorted(queue):
        allowed.setdefault(at.date(),(n,code))
    return set(allowed.values())


def block(part, key, folder, records, capital):
    rows,prices,days,left,right=part
    model=read_json(folder/('model.json' if key=='blind' else 'R1_model.json'))
    baseline=read_json(folder/('blind_R1.json' if key=='blind' else 'R1.json'))
    accepted=first_orders(rows,days,model)
    limited=[{**e,'candidates':[{**c,'eligible':(e['id'],c['code']) in accepted} for c in e['candidates']]} for e in rows]
    ratio=capital[1]/capital[0] if capital[0] else None
    scenarios=[('原方案',rows,10000),('每日首个信号',limited,10000)]
    if ratio is not None:
        scenarios.append(('等比例减仓',rows,10000*min(1,ratio)))
    for i,(name,events,budget) in enumerate(scenarios):
        cfg,execution,training=SETTINGS
        settings=({**cfg,'account':{**cfg['account'],'event_budget':budget}},execution,training)
        result=evaluate((events,prices,days,left,right),model,'fitted',180,settings,rule=model['rule'])
        if i==0 and digest(result['ledger'])!=digest(baseline['ledger']):
            raise ValueError('baseline drift '+key)
        if i==1 and set(map(tuple,result['selected']))!=accepted:
            raise ValueError('unexpected signals')
        m=result['metrics']
        trades=result['trades']
        if m['open_positions'] or not m['marking_complete'] or m['missing_or_partial']:
            raise ValueError('partial records')
        entries=Counter(t['entry_at'][:10] for t in trades)
        deployed=sum(t['entry_cash'] for t in trades)
        exposure=sum(d['market_value'] for d in result['daily_equity'])
        if i<2:
            capital[i]+=deployed
        records.append(dict(阶段=key,策略=name,预算=budget,成交=len(trades),投入=deployed,持仓元日=exposure,
                            最大同日买入=max(entries.values(),default=0),严重亏损=m['severe_loss_trades'],
                            净盈亏=m['closed_net_profit'],最大回撤=m['max_drawdown']))
        write_json(HERE/'accounts'/(key+'_'+str(i)+'.json'),result)
    print(key,'ok',flush=True)


def period(split, records,capital):
    if split=='blind':
        with TemporaryDirectory() as temp:
            for f in OUT.glob('*.json'):
                copyfile(f,Path(temp)/f.name)
            part=division(split,Path(temp))
        block(part,split,OUT,records,capital)
        return
    rows,prices,days,left,end=division(split,HERE)
    starts=[parse_time(t) for t in SETTINGS[0]['development_folds']] if split=='train' else [left]
    for start,stop in zip(starts,starts[1:]+[end]):
        key=start.date().isoformat() if split=='train' else split
        selected=[e for e in rows if start<=parse_time(e['published_at'])<stop-timedelta(days=PLAN['reserve_days'])]
        block((selected,prices,days,start,stop),key,OUT/'folds'/key,records,capital)


def main():
    if verify_access()['status']!='complete':
        raise PermissionError('exposed data only')
    rows=[]
    capital=[0,0]
    for s in [*PLAN['development'],'blind']:
        period(s,rows,capital)
    write_csv(HERE/'分段账户.csv',rows)
    report=['# 同日信号集中度复核','','本次仅使用已观察数据。第一段只用于标定，随后六段逐段重放 V5 对应时期的权重和账户。原始账户流水须逐笔复现。','',
            '每日首个信号按预定下单时间、发布时间、新闻编号和股票代码依次排序。当日只接受第一只，即使未成交也不递补。等比例减仓保留所有原信号，每段开始时用此前各段两组累计实际投入的比值调整单笔预算。交易股数取整和最低佣金会造成风险敞口差异。','',
            '| 方案 | 成交 | 严重亏损 | 严重亏损率 | 累计投入元 | 净盈亏元 | 每万元持仓日盈亏元 | 单日最多买入 |',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name in ('原方案','每日首个信号','等比例减仓'):
        data=[r for r in rows if r['策略']==name and r['阶段']!=rows[0]['阶段']]
        count,severe,paid,profit,exp=[sum(r[k] for r in data) for k in ['成交','严重亏损','投入','净盈亏','持仓元日']]
        report.append('| %s | %d | %d | %.2f%% | %.0f | %.2f | %.2f | %d |'%(name,count,severe,
            100*severe/count,paid,profit,10000*profit/exp,max(r['最大同日买入'] for r in data)))
    report+=['','各段初始资金分别为十万元，金额直接相加。持仓元日按收盘持仓市值逐日相加，不包含平仓日的盘中时长。严重亏损按实际投入净亏损至少 5% 统计。该诊断不能作为新样本检验。','',
             '[分段账户](分段账户.csv)']
    print('\n'.join(report[8:11]))
    (HERE/'同日集中度复核.md').write_text('\n'.join(report),encoding='utf8')

if __name__=='__main__':
    main()
