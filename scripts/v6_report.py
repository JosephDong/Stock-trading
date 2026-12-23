"""Chinese research exports. Run only after the supplemental evaluation is complete."""
from collections import Counter
from statistics import mean
from datetime import timedelta

from ashare_event.common import parse_time, read_json, write_csv
from ashare_event.v4_news import load_news
from scripts.v6_data import BATCH, OUT, CFG, SPLITS, V5
from scripts.v6_update import NEXT, closed_proof


def trade_map(account):
    return {(t['news_id'],t['code']):t for t in account['trades']}


def detail(account,news):
    trades=trade_map(account)
    events={(e['news_id'],e['code']):e for e in account['events']}
    scores={(s['id'],s['code']):s for s in account['scores']}
    for uid,code in account['selected']:
        pair=uid,code
        trade,event=trades.get(pair,{}),events.get(pair,{})
        score=scores[pair]
        yield dict(新闻名称=news[uid]['title'],来源='财联社',新闻出现时间=news[uid]['published_at'],
                   股票名称=event.get('name',code),代码=code,评分=score['score'],入选门槛=score['threshold'],
                   模型估计重亏概率=score.get('estimated_severe_probability'),
                   状态=trade.get('status',event.get('status','行情缺失')),买入下单=trade.get('entry_order_at'),
                   买入成交=trade.get('entry_at'),买价=trade.get('entry_price'),股数=trade.get('quantity'),
                   实际投入元=trade.get('entry_cash'),触发时刻=trade.get('trigger_at'),卖出成交=trade.get('exit_at'),
                   卖价=trade.get('exit_price'),退出或跳过原因=trade.get('exit_reason',event.get('reason')),
                   费用含滑点元=trade.get('fees'),净盈亏元=trade.get('net_profit'),
                   投入净收益率=trade.get('return_on_deployed_cash'),持有小时=trade.get('holding_hours'),
                   延迟小时=trade.get('deadline_delay_hours'),原文='https://www.cls.cn/detail/'+str(uid))


def attribution(baseline,challenger):
    a,b=trade_map(baseline),trade_map(challenger)
    if any(t['status']!='closed' for t in [*a.values(),*b.values()]):
        return []
    groups=[('共同成交',a.keys()&b.keys()),('仅 V5 成交',a.keys()-b.keys()),('仅新模型成交',b.keys()-a.keys())]
    result=[]
    for name,keys in groups:
        pnl=[sum(ledger[k]['net_profit'] for k in keys if k in ledger) for ledger in (a,b)]
        result.append(dict(组别=name,组合数=len(keys),旧模型净盈亏=pnl[0],新模型净盈亏=pnl[1],差额=pnl[1]-pnl[0]))
    difference=challenger['metrics']['ending_equity']-baseline['metrics']['ending_equity']
    if abs(sum(r['差额'] for r in result)-difference)>.01:
        raise ArithmeticError('Account attribution mismatch')
    return result


def calibration(account):
    scores={(s['id'],s['code']):s['estimated_severe_probability'] for s in account['scores']}
    sample=[(scores[p],int(t['return_on_deployed_cash']<=-.05)) for p,t in trade_map(account).items()
            if t['status']=='closed' and scores[p] is not None]
    if not sample:
        return None
    return dict(成交数=len(sample),平均预测=mean(x for x,y in sample),实际发生率=mean(y for x,y in sample),
                Brier分数=mean((x-y)**2 for x,y in sample))


def exposure_overlap(cohort,legacy):
    # Descriptive only. Never exclude a target because of another article in its future.
    by_code={}
    for a in legacy:
        for uid,code in a['selected']:
            event=next((e for e in a['events'] if e['news_id']==uid and e['code']==code),None)
            if event:
                by_code.setdefault(code,[]).append(parse_time(event['published_at']))
    return sum(any(abs(parse_time(e['published_at'])-at)<=timedelta(days=7)
                   for at in by_code.get(e['code'],[])) for e in cohort['events'])


def report():
    closed_proof()
    design=read_json(OUT/'selection.json')
    key=design['primary']
    source=read_json(BATCH/'manifest.json')
    news={r['id']:r for r in load_news(BATCH)}
    final=read_json(OUT/'repeat_summary.json')
    previous=read_json(OUT/'forward_summary.json')
    model=read_json(OUT/'model.json')
    n=Counter()
    for split in SPLITS:
        for e in read_json(OUT/split/'market.json')['audit']:
            if e['admitted']:
                n[split]+=1
    values=final['metrics']
    profit=lambda m:m['ending_equity']-m['initial_cash']
    gap=profit(values[key])-profit(values['V5'])
    verdict='继续空仓' if final['action']=='cash' else '仅进入后续模拟观察'
    lines=['# 策略 A V6 补样与风险复核','',
           '**%s。** 预先选定 %s。2026 年 6 月 22 日至 11 月 30 日的新新闻账户净盈亏 %.2f 元，V5 在相同新闻池为 %.2f 元，差额 %+.2f 元。'%(
               verdict,key,profit(values[key]),profit(values['V5']),gap),'',
           '本批新闻与旧库的编号、正文哈希和事件组无重复，但市场日期与旧实验重叠，不能视为全新的未来行情。定时快讯有覆盖偏差，历史文本与证券简称可能回填。','',
           '## 新增样本与训练','',
           '财联社 %d 个交易日原始快讯 %d 条，保留 %d 条，初筛 %d 条，预留结算期后共有 %d 条事件。每笔信号至少等待发布后的 180 个自然分钟。各阶段最后 14 个自然日仅跟踪已有仓位。'%(
               source['sessions'],source['raw'],source['retained'],sum(source['eligible_by_split'].values()),sum(n.values())),'',
           '| 阶段 | 保留新闻 | 初筛事件 | 进入行情复核 |','|---|---:|---:|---:|']
    labels=['训练','开发复核一','开发复核二','2026 年上半年复核','2026 年下半年复核']
    for split,title in zip(SPLITS,labels):
        lines.append('| %s | %d | %d | %d |'%(title,source['by_split'][split],source['eligible_by_split'][split],n[split]))
    lines+=['','- V5 只用往期旧样本拟合，其下半年复核参数与已发布的 V5 检验版一致。','- R1 增加新样本，保留 V5 训练方法。','- R2 再加入交易前波动、成交额及经营披露等因子。','- R3 单独拟合已成交样本的投入收益和严重亏损概率，降低同日密集事件的权重。收益正向极值截到 10%，保留全部下行。效用分为预测收益减去重亏概率乘 5 个百分点。','',
            '五段滚动开发使用截至各段起点已成熟的标签。挑战方案至少赢三段，风险分提升超过配对均值的一倍标准误，严重亏损率不升，成交和行情达到要求，才可替换当前方案。用于选模的门槛是经验规则。','',
            '| 方案 | 五段合计平仓 | 严重亏损 | 合计净盈亏元 | 平均风险分 |','|---|---:|---:|---:|---:|']
    for k,m in design['development'].items():
        lines.append('| %s | %d | %d | %.2f | %.2f%% |'%(k,m['trades'],m['severe'],m['profit'],100*m['risk_mean']))
    lines+=['','各段账户独立以 10 万元启动，每个事件 1 万元，同时至多持有 5 只。表内合计为各段简单相加。下半年模型 %s 使用 %d 组事件、%d 个组合、%d 个入模因子。'%
            (key,model['fit_events'],model['fit_pairs'],len(model['features'])),'',
            '## 两段新新闻复核','',
            '采用 T+1、3% 止盈、2% 止损、144 自然小时持有上限。实际无法卖出时按规则延期。五分钟区间成交均价为近似成交价，无法还原排队。净盈亏已扣费用，单边滑点 0.1%，压力情景 0.2%。严重亏损按实际投入净亏损至少 5% 统计。风险分为账户净收益率减严重亏损金额占初始资金比例，再减最大回撤绝对值的四分之一。','',
            '| 阶段 | 方案 | 信号 | 成交 | 未平 | 严重亏损 | 净盈亏元 | 压力盈亏元 | 风险分 | 回撤 |',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    records,checks,risk,comparison=[],[],[],[]
    for split,name,data in [('forward','1 月 1 日至 6 月 7 日',previous),('repeat','6 月 22 日至 11 月 30 日',final)]:
        stage=OUT/split
        for variant in CFG['variants']:
            m=data['metrics'][variant]
            stress=data['metrics'][variant+'_stress']
            lines.append('| %s | %s | %d | %d | %d | %d | %.2f | %.2f | %.2f%% | %.2f%% |'%(
                name,variant,m['signals'],m['filled_trades'],m['open_positions'],m['severe_loss_trades'],
                profit(m),profit(stress),100*m['risk_value'],100*m['max_drawdown']))
            account=read_json(stage/(variant+'.json'))
            rows=[{'阶段':name,'策略':variant,**item} for item in detail(account,news)]
            checks+=rows
            if variant==key:
                records+=rows
            if variant=='R3':
                cal=calibration(account)
                if cal:
                    risk.append(dict(阶段=name,**cal))
        a,b=[read_json(stage/(k+'.json')) for k in ['V5',key]]
        comparison.extend([dict(阶段=name,**r) for r in attribution(a,b)])
    write_csv(OUT/'入选新闻与模拟投资.csv',records)
    write_csv(OUT/'各方案逐笔明细.csv',checks)
    write_csv(OUT/'重亏估计复核.csv',risk)
    write_csv(OUT/'新旧盈亏差额.csv',comparison)
    overlap=exposure_overlap(b,[read_json(V5/'blind_R1.json')])
    lines+=['','下半年预选方案中，%d 个信号在旧 V5 检验账户的同股信号前后 7 个自然日内。此项只用于披露重叠，不改变样本。'%overlap,'']
    for row in final['intervals']:
        lo,hi=row['vs_matched']
        lines.append('- %d 日为块，同一组完整交易日配对重抽 %d 次，%s 对 V5 的净收益率差 95%% 区间为 %.2f 至 %.2f 个百分点。'%(
            row['block_sessions'], row['repeats'], key, lo*100,hi*100))
    conditions={'size_and_coverage':'成交数、结算及覆盖','risk':'基础和压力风险分','severe':'严重亏损率',
                'forward':'上半年综合复核','paired':'配对收益差下界'}
    failed='、'.join(conditions[k] for k,ok in final['checks'].items() if not ok)
    lines+=['','未通过的条件为 '+(failed or '无')+'。其余方案仅作对照，不能在查看复核结果后重新挑选。']
    if (NEXT/'receipt.json').exists():
        update=read_json(NEXT/'receipt.json')
        lines+=['','## 复核后的追加训练','',
                '保持 %s 方案不变，训练组合从 %d 增至 %d。该版本已看到上述行情，尚无新的独立检验成绩。'%(
                key,update['before'],update['after'])]
    lines+=['','[入选新闻与模拟投资](入选新闻与模拟投资.csv) · [逐笔对照](各方案逐笔明细.csv) · [差额分解](新旧盈亏差额.csv) · [重亏估计](重亏估计复核.csv)']
    (OUT/'研究结果.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print(lines[2])


if __name__=='__main__':
    report()
