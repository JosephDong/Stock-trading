"""Reproduce the primary delivery audit and the separately registered context check."""
from collections import Counter

from ashare_event.common import ROOT, read_json, write_csv
from scripts.v9_context import extended
from scripts.v9_delivery import PriorDeliveries
from scripts.v9_review import OUT,STAGES,evaluate,finish,hash_file,source_rows,unpack


def run():
    plan = read_json(OUT/'context-rule.json')['state']
    for f in [ROOT/'scripts/v9_context.py',ROOT/'scripts/v9_delivery.py',OUT/'early/complete.json',OUT/'rules.json']:
        if hash_file(f)!=plan['sources'][f.name]:
            raise ValueError('Changed diagnostic '+f.name)
    records,unmatched,total=[],0,0
    for stage in STAGES:
        finish(stage)
        keys=read_json(OUT/stage/'key.json')
        unmatched+=sum(not k['pairs'] and k['probability'] is not None for k in keys.values())
        total+=sum(k['probability'] is not None for k in keys.values())
        records.extend(r for r in unpack(keys,read_json(OUT/stage/'labels.json')) if r['probability'])
    expanded=set()
    prior=PriorDeliveries()
    for e,anchor,old,reserve in source_rows():
        for issuer in e['issuer_matches']:
            reason,claim=extended(e,issuer)
            if claim and prior.accept(e['id'],anchor,claim)==e['id'] and not reserve:
                expanded.add((e['id'],issuer['code']))
    for r in records:
        r['context']=(r['id'],r['code']) in expanded
    totals=Counter(r['truth'] for r in records)
    report=['# 盘中供货新闻的文本盲判','',
            f'分层样本共 {total} 条新闻，其中 {unmatched} 条没有可比的公司匹配。'
            f'其余 {len(records)} 个新闻与股票组合由两个独立的模型会话分期判读。'
            f'判读结果有 {totals["yes"]} 个肯定、{totals["uncertain"]} 个存疑、{totals["no"]} 个否定。'
            '判读时隐藏原筛选、预测和收益。每期一位判读者，缺少双人一致性检验。','',
            '下列数字只检验已实际供货这一项。旧规则覆盖其他事件类型，对应的未命中不能解释成旧策略误判了利好。'
            '同句规则在训练段以外没有选中任何候选，精确率无定义。跨句方案在前两段诊断后才提出，只有后两段可供复核。','',
            '| 阶段 | 版本 | 组合 | 通过 | 命中 | 漏选 | 待定 | 加权精确率 | 加权召回率 |',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    table=[]
    def fmt(v):
        return '—' if v is None else f'{v:.1%}'
    for stage,splits in STAGES.items():
        for split in splits:
            group=[r for r in records if r['split']==split]
            for model,title in [('v8','旧筛选'),('v9','同句'),('context','跨句')]:
                m=evaluate([dict(r,predicted=r[model]) for r in group])
                table.append(dict(stage=stage,split=split,model=model,**m))
                unclear=m['uncertain_positive']+m['uncertain_negative']
                report.append(f'| {split} | {title} | {m["total"]} | {m["predicted_positive"]} | '
                              f'{m["tp"]} | {m["fn"]} | {unclear} | {fmt(m["precision"])} | {fmt(m["recall"])} |')
    report+=['','表中计数为抽样原数，精确率与召回率用抽中概率的倒数加权，排除存疑项。'
             '分母为零记为横线。将存疑项分别当作最不利或最有利标签得到的边界见 [指标表](判读对照.csv)，边界不是置信区间。','',
             '前两段漏选的案例包括机构调研归因与供货动作分句披露。跨句规则将调研来源追溯到前两句，'
             '在前两段找回宏昌科技和天奇股份，但后两段未复现。'
             '后两段还有“批量化出货”“量产交付”等表述，以及子公司是否受控、累计销量是否构成首次披露等判断分歧。','',
             '本次不把供货识别作为强制入选条件，不据此评价交易收益。后续使用新采样时段独立检查。']
    write_csv(OUT/'判读对照.csv',table)
    write_csv(OUT/'判读配对.csv',records)
    (OUT/'文本核验.md').write_text('\n'.join(report)+'\n',encoding='utf8')


if __name__=='__main__':
    run()
