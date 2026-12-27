"""Private V9 summaries. Never select a model from the realized evaluation results."""
from collections import Counter
from datetime import timedelta
from statistics import mean

from ashare_event.common import read_json, write_csv
from scripts.v9_cycle import train, gate
from scripts.v9_data import OUT, PLAN, SPLITS, BATCH, SETTINGS, bounds

NAMES={'base':'原时段模型','refit':'加样重训','lag':'加样与采样延迟','all':'全候选'}
CHECKS={'size':'成交事件数','complete':'行情与结算','risk':'风险调整收益','severity':'重亏率比较'}
SCENARIOS={'':'常规','_stress':'双倍滑点'}


def coefficient_table(split,models):
    output=[]
    for key in ('base','refit','lag'):
        m=models[key]
        for k,w,scale in zip(m['features'],m['weights'],m['scale']):
            output.append(dict(阶段=split,方案=NAMES[key],因子=k,标准化权重=w,原始单位斜率=w/scale,
                支持数=m['support'][k],训练组合数=m['fit_pairs'],训练事件数=m['fit_events'],
                盘中组合数=m['intraday_pairs'],门槛=m['threshold'],训练截止不含=m['cutoff']))
    return output


def aggregate(split,key,suffix,metrics):
    def total(k):
        return sum(m[k] for m in metrics)
    return dict(阶段=split,方案=NAMES[key],滑点=SCENARIOS[suffix],信号=total('signals'),成交事件=total('filled_events'),
                平仓=total('closed_trades'),净盈亏元=round(total('closed_net_profit'),2),重亏=total('severe_loss_trades'),
                重亏金额元=round(total('severe_amount'),2),当日入场=total('same_day_entries'),未平仓=total('open_positions'),
                行情缺口=total('missing_or_partial'),延期=total('delayed_exits'),费用元=round(total('fees'),2),
                分段最差回撤=min(m['max_drawdown'] for m in metrics),
                分段平均风险分=mean(m['risk_value'] for m in metrics))


def news_table(split):
    folder=OUT/split
    pairs={(r['news_id'],r['code']):r for r in read_json(folder/'labels.json')}
    target={}
    for e in read_json(folder/'events.json'):
        for c in e['candidates']:
            k=e['id'],c['code']
            r=pairs[k]
            target[k]=dict(新闻名称=e['title'],来源=e['source'],新闻出现时间=e['published_at'],采样时间=e['anchor'],
                 采样滞后分钟=round(c['features']['observation_lag']*90,3),股票名称=c['name'],股票代码=c['code'],
                 新闻编号=e['id'],阶段=split,标签=r['status'],单独模拟状态=r.get('label_status'),
                 单独模拟投入回报率=r.get('deployed_return'),单独模拟重亏=r.get('severe'),训练目标=r.get('target'),
                 原文链接=e.get('url'))
    if set(target)!=set(pairs):
        raise ValueError('News inventory mismatch')
    if split!='train':
        for name,title in NAMES.items():
            a=read_json(folder/(name+'.json'))
            selected=set(map(tuple,a['selected']))
            ledger={(t['news_id'],t['code']):t for t in a['trades']}
            events={(t['news_id'],t['code']):t for t in a['events']}
            for k,row in target.items():
                t,ev=ledger.get(k,{}),events.get(k,{})
                row[title+'入选']='是' if k in selected else '否'
                row[title+'状态']=t.get('status',ev.get('status','缺行情' if k in selected else ''))
                row[title+'买入']=t.get('entry_at')
                row[title+'卖出']=t.get('exit_at')
                row[title+'净盈亏元']=t.get('net_profit')
                row[title+'原因']=t.get('exit_reason',ev.get('reason'))
    return list(target.values())


def describe(rows,labels,models,decision):
    m=read_json(BATCH/'manifest.json')
    status='仅供后续模拟检验' if decision['passed'] else '未通过复核，保留空仓基准'
    out=['# V9 盘中补样与采样延迟','',f'**{status}。** 只做历史模拟。市场日期与此前研究重合，新文章不构成独立的未来验证。','',
         f'新增 {m["pages"]:,} 页，保留 {m["retained"]:,} 条快讯。{len(labels)} 个新闻与股票组合进入回放，'
         f'其中 {sum(r["标签"]=="mature" for r in labels)} 个得到可用标签。训练段仅产生标签，其后每段先保存模型，再读取该段行情。','',
         '## 2026 年两段复核','',
         '每段独立以 10 万元起步，每条新闻预算 1 万元，最多持有 5 只。合计只加总平仓金额和笔数。'
         '从历史页面采样后至少等待 5 分钟，再以完整五分钟区间确认成交。实际推送时间未知。'
         '买入次日才可卖，止盈 3%，止损 2%，计划最长持有 144 个自然小时，受阻如实延期。'
         '投入现金亏损达到 5% 计为重亏。','',
         '| 阶段 | 方案 | 信号 | 平仓 | 重亏 | 延期 | 常规净盈亏元 | 双倍滑点元 |',
         '|---|---|---:|---:|---:|---:|---:|---:|']
    for split in PLAN['review']+['合计']:
        label='合计' if split=='合计' else ' 至 '.join([bounds(split)[0].strftime('%m-%d'),
                (bounds(split)[1]-timedelta(days=1)).strftime('%m-%d')])
        for key in NAMES:
            a,b=(rows[split,key,s] for s in SCENARIOS)
            out.append(f'| {label} | {NAMES[key]} | {a["信号"]} | {a["平仓"]} | {a["重亏"]} | {a["延期"]} | '
                       f'{a["净盈亏元"]:+,.2f} | {b["净盈亏元"]:+,.2f} |')
    out+=['','每段要求三种拟合方案在两种滑点下各成交至少 15 个事件，行情与结算完整且没有超期。'
          '延迟方案的风险分须为正、超过两种对照且重亏率不增加。风险分为账户回报减重亏金额占初始资金的比例及四分之一的回撤幅度。']
    for period,checks in decision['by_split'].items():
        missed=[CHECKS[k] for k,v in checks.items() if not v]
        out.append('- '+period+' '+('、'.join(missed)+'未通过' if missed else '通过全部条件'))
    out+=['','## 每次加入新样本后的权重','',
          '旧模型使用当段之前对应的 V8 权重。加样重训沿用原有因子。第三组额外区分有没有盘中观测时间、'
          '采样与发布相差的分钟数除以 90。较早样本缺少相同的观测记录，两项均置零。该区别也可能反映数据来源变化。'
          '下表为标准化权重，分数用于排序。','',
          '| 时点 | 原训练数 | 重训数 | 新增组合 | 因子数 | 有采样记录 | 相对延迟 |',
          '|---|---:|---:|---:|---:|---:|---:|']
    for split,group in models.items():
        base=group['base']['fit_pairs']
        model=group['lag']
        w=dict(zip(model['features'],model['weights']))
        fields=' | '.join(f'{w[k]:+.6f}' if k in w else '未纳入' for k in PLAN['new_features'])
        out.append(f'| {split} | {base} | {model["fit_pairs"]} | {model["fit_pairs"]-base} | {len(w)} | {fields} |')
    out+=['','追加重训版 next 使用了全部已结清的样本，尚无独立验证。'
          '供货语义复核见[文本核验](../20261227-v9-review/文本核验.md)。本批中“满足客户的规模化交付需求”被误识别为已交付，'
          '该消息本就通过了旧规则。未据事后表现移除样本。','',
          '[新闻与投资结果](新闻与投资结果.csv) · [分段汇总](分段汇总.csv) · [因子权重](因子权重.csv) · [逐笔明细](逐笔明细.csv)']
    return '\n'.join(out)+'\n'


def main():
    metrics,models,rows,labels,weights={},{},{},[],[]
    for s in SPLITS:
        labels.extend(news_table(s))
        if s!='train':
            metrics[s]=read_json(OUT/s/'receipt.json')['metrics']
            models[s]=read_json(OUT/s/'models.json')
    models['next']=read_json(OUT/'next_models.json')
    for s,group in models.items():
        if train(s)!=group:
            raise ValueError('Unreproduced refit '+s)
        weights.extend(coefficient_table(s,group))
    for s in SPLITS[1:]+['合计']:
        for key in NAMES:
            for suffix in SCENARIOS:
                parts=PLAN['review'] if s=='合计' else [s]
                rows[s,key,suffix]=aggregate(s,key,suffix,[metrics[p][key+suffix] for p in parts])
    decision=read_json(OUT/'decision.json')
    check={s:gate(metrics[s]) for s in PLAN['review']}
    if decision!=dict(by_split=check,passed=all(all(d.values()) for d in check.values())):
        raise ValueError('Review gate mismatch')
    write_csv(OUT/'新闻与投资结果.csv',labels)
    write_csv(OUT/'因子权重.csv',weights)
    write_csv(OUT/'分段汇总.csv',list(rows.values()))
    (OUT/'研究结果.md').write_text(describe(rows,labels,models,decision),encoding='utf-8')
    print('Verified',len(labels),'pairs and',len(models),'vintages',dict(Counter(r['标签'] for r in labels)))


if __name__=='__main__':
    main()
