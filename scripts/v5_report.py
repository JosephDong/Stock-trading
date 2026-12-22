"""Export Chinese audit tables from a completed, immutable evaluation."""
from ashare_event.common import read_json, write_csv
from ashare_event.incremental_data import archive_usage
from ashare_event.v4_news import load_news
from scripts.v5_data import OUT, BLIND, PREVIOUS, PLAN, POOL, EXTRA
from scripts.v5_test import verify_access
from scripts.v5_train import VARIANTS, WAIT


def table_row(key, m, stress=None):
    net = m['ending_equity'] - m['initial_cash']
    downside = '—' if not stress else '%.2f'%(stress['ending_equity']-stress['initial_cash'])
    return ('| %s | %d | %d | %.2f | %d | %d | %.2f%% | %.2f%% | %s | %d | %d |' %
            (key, m['signals'], m['closed_trades'], net, m['same_day_stop'], m['severe_loss_trades'],
             100*m['max_drawdown'], 100*m['risk_value'], downside, m['open_positions'], m['missing_or_partial']))


def positions(key, titles):
    account = read_json(OUT/('blind_'+key+'.json'))
    trades = {(t['news_id'],t['code']):t for t in account['trades']}
    signals = {(e['news_id'],e['code']):e for e in account['events']}
    scores = {(s['id'],s['code']):s for s in account['scores']}
    for pair in account['selected']:
        news, code = pair
        s, e, t = scores[tuple(pair)], signals.get(tuple(pair),{}), trades.get(tuple(pair),{})
        item = titles[news]
        yield {'新闻名称':item['title'], '来源':'财联社', '发布时间':item['published_at'],
               '股票名称':e.get('name',code), '股票代码':code, '得分':s['score'], '门槛':s['threshold'],
               '状态':t.get('status',e.get('status','缺行情')), '下单':t.get('entry_order_at'),
               '买入确认':t.get('entry_at'), '买价':t.get('entry_price'), '股数':t.get('quantity'),
               '触发时间':t.get('trigger_at'), '离场确认':t.get('exit_at'), '退出或跳过原因':t.get('exit_reason',e.get('reason')),
               '实际投入元':t.get('entry_cash'), '费用含滑点元':t.get('fees'), '净盈亏元':t.get('net_profit'),
               '投入净收益率':t.get('return_on_deployed_cash'), '最大不利变动':t.get('max_adverse_return'),
               '原文':'https://www.cls.cn/detail/'+str(news)}


def weights():
    models = {'V4':read_json(PREVIOUS), **{v:read_json(OUT/('model_'+v+'.json')) for v in VARIANTS}}
    coefficients = {k:dict(zip(m['features'],m['weights'])) for k,m in models.items()}
    names = sorted(set().union(*[set(v) for v in coefficients.values()]))
    write_csv(OUT/'标准化权重对照.csv', [{'因子':n, **{k:v.get(n) for k,v in coefficients.items()}}
                                       for n in names])
    return models


def report():
    receipt = verify_access()
    if receipt['status'] != 'complete':
        raise PermissionError('Await completed evaluation')
    result, development, forward = [read_json(OUT/(key+'.json')) for key in ['evaluation','selection','forward']]
    primary, scores = result['primary'], result['metrics']
    titles = {r['id']:r for r in load_news(BLIND)}
    for k in ['V4',*VARIANTS]:
        write_csv(OUT/(k+'_入选新闻和模拟交易.csv'), list(positions(k,titles)))
    for split in PLAN['development']:
        for wait in (0,WAIT):
            rows = read_json(OUT/('labels_%s_%d.json'%(split,wait)))
            archive_usage([dict(news_id=r['news_id'], code=r['code'], event_group=r['event_group'],
                                split=split, purpose='v5_exposed_development', open_wait=wait, return_exposed=True,
                                label_status=r['status']) for r in rows], (EXTRA if split=='forward' else POOL).name, OUT.name)
    models = weights()
    model = models[primary]
    manifest = read_json(BLIND/'manifest.json')
    audit = read_json(OUT/'blind_mapping.json')
    action = '继续空仓' if result['decision']=='cash' else '仅进入后续模拟观察'
    text = ['# 策略 A V5 滚动重训与跨期复核','',
            '预先选定 **%s**，结论为 **%s**。历史回放无法证明稳定盈利或新闻的因果效应。'%(primary,action),'',
            '## 新样本检验','',
            '2026-06-22 至 11-30 共 %d 个交易日，%d 条原始快讯保留 %d 条。%d 条新闻有公司映射，其中 %d 个新闻与股票组合符合正向条件。行情跟踪至 12-18。'%
            (manifest['sessions'],manifest['raw'],len(titles),sum(a['admitted'] for a in audit),
             sum(len(a['codes']) for a in audit if a['admitted'])),'',
            '每个账户各自以 10 万元启动，单条新闻预算 1 万元，最多 5 只股票。收益按账户期末权益计算，含交易费与单边 0.1% 滑点，压力情景按单边 0.2%。严重亏损指实际投入亏损达到 5%。风险分为账户净收益率减严重亏损金额占初始资金的比例，再减去最大回撤绝对值的四分之一。','',
            '| 方案 | 信号 | 平仓 | 净盈亏元 | 买入日触发止损 | 严重亏损 | 最大回撤 | 风险分 | 压力盈亏元 | 未平 | 行情缺口 |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k in ['V4',*VARIANTS,'wait_15','wait_30','wait_60']:
        text.append(table_row(k,scores[k],scores.get(k+'_stress')))
    text += ['', 'R1 采用新样本重估新闻因子，R2 根据开盘后等 30 分钟的收益重新训练，R3 另加开盘行情。wait 各行沿用 R1 相同信号，只延后买入。除预选模型与 V4 的比较外，其余为诊断，不据此替换模型。','']
    for interval in result['intervals']:
        lo,hi = interval['vs_matched']
        text += ['- 以 %d 个交易日为块，配对重抽 %d 次，%s 相对 V4 的累计收益差 95%% 区间为 %.2f 至 %.2f 个百分点。' %
                 (interval['block_sessions'], interval['repeats'], primary,lo*100,hi*100)]
    gates = dict(coverage='行情及结算',size='最少成交事件数',risk='基础和压力风险分',forward='前期风险分',
                 severe='严重亏损率',paired='配对收益差下界')
    text += ['', '未通过的条件为 '+('、'.join(gates[k] for k,ok in result['checks'].items() if not ok) or '无')+'。',
             '', '## 训练与选择','',
             '三轮均固定岭惩罚 10 和训练分数的 75% 分位。标签由独立交易的净收益扣除严重亏损和不利波动惩罚得到。同一事件全部股票在选模时点前完成观察才可训练。各折留出最后 14 个自然日跟踪尾仓。滚动比较采用 5 个独立起始账户，后面的总额是简单相加。','',
             '| 方案 | 总平仓 | 当日触发止损 | 严重亏损 | 净盈亏合计元 | 平均风险分 |',
             '|---|---:|---:|---:|---:|---:|']
    for key,m in development['summary'].items():
        text.append('| %s | %d | %d | %d | %.2f | %.2f%% |'%(key,m['trades'],m['same_day_stop'],m['severe'],m['profit'],100*m['risk_mean']))
    text += ['', '挑战者须多数折胜出、平均风险分差超过一倍配对标准误、严重亏损率不升并满足覆盖和笔数要求。五折比较仅作筛选。2026 年 1 至 5 月已用于旧版研究，本次只作开发复核，随后加入最终重训。%s 在该段模拟净盈亏 %.2f 元。'%
             (primary,forward[primary]['closed_net_profit']), '',
             '最终用 %d 组事件、%d 个组合拟合 %d 个因子，阈值 %.9f。权重是标准化后的岭回归系数，分数不等同于上涨概率。'%(model['fit_events'],model['fit_pairs'],len(model['features']),model['threshold']),
             '', '## 交易假设与限制','',
             '发布至少 180 个自然分钟后才可下单，晚于该时点才采到的消息不入场。开盘特征仅使用已完成的竞价五分钟线。每次下单最早在区间结束时以区间成交均价确认，触及买入涨停或卖出跌停按无法成交处理。止盈 3%，止损 2%，T+1，持有上限 144 自然小时，无法卖出则保留并记录延期。','',
             '财联社定时抽样不能代表全部新闻，历史正文和证券简称可能回填。五分钟成交与复权等价份额无法重建真实排队、分红和税务。压力结果、对照模型和小样本区间都不能保证未来收益。','',
             '本地可查 ['+primary+' 逐笔清单]('+primary+'_入选新闻和模拟交易.csv)、[训练汇总](滚动训练汇总.csv)、[系数对照](标准化权重对照.csv)、[锁定记录](freeze.json) 与 [行情访问记录](access.json)。']
    (OUT/'研究结果.md').write_text('\n'.join(text)+'\n',encoding='utf8')
    print('\n'.join(text[12:20]))


if __name__ == '__main__':
    report()
