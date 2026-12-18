"""Paired block resampling, parameter trace, and concise local reports."""
from collections import Counter
import numpy as np

from .common import read_json, write_json, write_csv
from .incremental_cycle import fingerprint
from .v4_data import CFG, POOL, EXTRA, V3
from .v4_factors import DESCRIPTIONS
from .v4_pipeline import verify

NAMES = {'old':'V3 原门槛', 'matched':'V3 同候选池', 'expert':'专家评分', 'all':'全部符合条件',
         'refit':'原因子重训', 'news':'增加新闻因子', 'full':'增加新闻和行情因子'}


def paired_intervals(account, baseline, cfg):
    series = [a['daily_equity'] for a in (account,baseline)]
    if not series[0] or [d['date'] for d in series[0]] != [d['date'] for d in series[1]]:
        raise ValueError('Paired accounts require identical trading days')
    returns = np.array([[d['daily_return'] for d in group] for group in series])
    n, width = len(series[0]), cfg['bootstrap_blocks']
    rng = np.random.RandomState(cfg['seed'])
    starts = rng.randint(n, size=(cfg['bootstrap_repeats'], (n+width-1)//width))
    idx = ((starts[...,None] + np.arange(width)) % n).reshape(len(starts), -1)[:,:n]
    paths = (1 + returns[:,idx]).prod(axis=-1) - 1
    return {'days': n, 'block_sessions': width, 'repeats': len(starts),
            'primary': np.quantile(paths[0],[.025,.975]).tolist(),
            'vs_matched': np.quantile(paths[0]-paths[1],[.025,.975]).tolist()}


def detail_table(out, split, key):
    account = read_json(out / (split + '_' + key + '.json'))
    positions = {(t['news_id'],t['code']):t for t in account['trades']}
    items = []
    for event in account['events']:
        pair = event['news_id'],event['code']
        t = positions.get(pair,{})
        items.append({'标题':event['title'], '发布时间':event['published_at'], '股票':event['name'],
                      '代码':event['code'], '状态':t.get('status',event['status']),
                      '入场确认':t.get('entry_at'), '入场价格':t.get('entry_price'), '成交股数':t.get('quantity'),
                      '离场确认':t.get('exit_at'), '退出原因':t.get('exit_reason',event.get('reason')),
                      '费用含滑点':t.get('fees'), '净盈亏元':t.get('net_profit'),
                      '实际投入回报率':t.get('return_on_deployed_cash'), '最大不利变动':t.get('max_adverse_return'),
                      '原文':'https://www.cls.cn/detail/'+str(pair[0])})
    write_csv(out / (split + '_主模型入选与账本.csv'), items)
    return account


def report(out):
    state = verify(out)
    receipt = read_json(out/'test_access.json')
    if (receipt['status'] != 'complete' or receipt['freeze'] != fingerprint(out/'freeze.json') or
            receipt['metrics_sha256'] != fingerprint(out/'test_metrics.json')):
        raise ValueError('Incomplete or changed evaluation')
    key, suite = state['primary'], state['suite']
    cfg, trained = read_json(CFG), read_json(out/'trained.json')
    dataset = read_json(POOL/'manifest.json')
    metrics = read_json(out/'test_metrics.json')
    extra = read_json(out/'forward_metrics.json')
    later = read_json(out/'forward_access.json')
    if (later['status'] != 'complete' or later['freeze'] != receipt['freeze'] or
            later['metrics_sha256'] != fingerprint(out/'forward_metrics.json')):
        raise ValueError('Unverified supplemental test')
    results = {}
    lines = ['# 策略 A 第四版 · 事件交易复核', '',
             '模型和入场时机在查看末段行情前固定。本轮主模型为**%s**，验证决定为**%s**。每个账户独立使用十万元，单事件最多一万元，同时至多持有五只股票。'
             % (NAMES[key], '现金' if state['action']=='cash' else '允许模拟交易'), '',
             '合并 %d 条历史记录，保留 %d 条，其中 %d 条未见于原筛选库。排除超时修订、重复和错时记录。交易日定时采样偏向盘后，缓存无法代表全市场新闻。'
             % (dataset['raw_rows'], dataset['retained'],dataset['counts_by_prior_status']['unseen']), '',
             '## 数据及参数', '',
             '| 阶段 | 新闻数 | 映射事件数 | 有行情的股票对 | 时段有缺口 | 完全缺失 |',
             '|---|---:|---:|---:|---:|---:|']
    for s, title in [('train','训练'), ('validation','验证'),('holdout','历史留出'), ('forward','2026 追加')]:
        selected = read_json(out/('market_'+s+'.json'))['selection']
        counts = Counter(r['status'] for r in read_json(out/('coverage_'+s+'.json')))
        lines.append('| %s | %d | %d | %d | %d | %d |' % (title,len(selected),
                     sum(bool(r['codes']) for r in selected), counts['available']+counts['partial'],counts['partial'],counts['missing']))
    lines += ['', '训练截止 2025-02-20，验证期 2025-02-21 至 09-14，留出期新闻 09-15 至 12-10，行情允许延至 12-25。验证和留出排除了以前筛过的新闻，仍可能与早期研究处于相同市场环境。', '',
              '另取 2026 年 1 至 5 月财联社新闻，每个交易日增加一个盘中时段。单独保留 %d 条，行情截止 6 月 19 日。两个检验期共用同一份事先锁定的模型和交易规则。' % read_json(EXTRA/'manifest.json')['retained'], '',
              '| 模型 | 入场等待（分钟） | 训练对数 | 启用因子数 | 岭惩罚 | 分位 | 分数门槛 | 训练期滚动净收益率 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name, run in trained['models'].items():
        model = run['model']
        lines.append('| %s | %d | %d | %d | %g | %.0f%% | %.7f | %+.2f%% |' %
                     (NAMES[name],model['entry_minutes'],model['fit_pairs'],len(model['features']),model['alpha'],
                      model['selection_quantile']*100,model['threshold'],run['choice']['metrics']['total_return']*100))
    prior = read_json(V3)
    names = {**prior['feature_config']['factors'], **DESCRIPTIONS}
    coefficients = []
    for feat, desc in names.items():
        item = {'因子':feat, '含义':desc}
        for name in ('old','refit','news','full'):
            model = suite[name]['model']
            if feat in model['features']:
                i = model['features'].index(feat)
                item[name+'标准化权重'] = model['weights'][i]
                item[name+'原单位系数'] = model['weights'][i] / model['scale'][i]
            if name == 'full':
                item['完整模型非众数对数'] = model['support'][feat]
        coefficients.append(item)
    write_csv(out/'参数与支持度.csv', coefficients)
    lines += ['', '仅在训练期滚动搜索，每个预测时段只使用此前已完成退出或到期的标签。每组试 3 个等待时长、3 个惩罚系数和 3 个分位。低于 8 个非众数观测的列不参与该次拟合。每组各自选参，组间差异同时包含因子和参数的变化。', '',
              '账户排序使用净收益率减去严重亏损金额占初始资金比例，再减去最大回撤绝对值的四分之一。单笔按实际投入亏损至少 5% 记为严重。训练至少成交 20 个事件，验证至少 15 个。验证期另保留旧的日收益风险门槛，并要求加倍滑点后风险得分为正。']
    for tag, title, data in [('validation','开发验证',state['metrics']), ('holdout','已固定模型的历史留出回放',metrics),
                             ('forward','2026 年追加检验，沿用锁定模型',extra)]:
        lines += ['', '## '+title, '', '| 模型 | 信号 | 成交 | 净盈亏（元） | 严重亏损 | 最大回撤 | 滑点加倍净盈亏（元） |',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for name in NAMES:
            m = data[name]
            lines.append('| %s | %d | %d | %+.2f | %d | %.2f%% | %+.2f |' %
                         (NAMES[name]+('（主）' if name==key else ''),m['signals'],m['filled_trades'],
                          m['ending_equity']-m['initial_cash'],m['severe_loss_trades'],m['max_drawdown']*100,
                          data[name+'_stress']['ending_equity']-m['initial_cash']))
        acct = detail_table(out,tag,key)
        reference = read_json(out/(tag+'_matched.json'))
        if acct['metrics'] != data[key] or reference['metrics'] != data['matched']:
            raise ValueError('Inconsistent account files')
        stats = paired_intervals(acct,reference,cfg)
        stats['exclude_largest_closed_profit'] = acct['metrics']['closed_net_profit'] - max(
            [0]+[t['net_profit'] for t in acct['trades'] if t['status']=='closed'])
        results[tag] = stats
        m = data[key]
        lines += ['', '主模型共 %d 个成交事件，期末 %d 个持仓，%d 个信号行情不全。扣除最大一笔盈利后，已平仓净盈亏为 %+.2f 元。' %
                  (m['filled_events'],m['open_positions'],m['missing_or_partial'],stats['exclude_largest_closed_profit']), '',
                  '主模型收益率的 95%% 重抽样区间为 [%+.2f%%, %+.2f%%]，相对同候选池 V3 的差额区间为 [%+.2f, %+.2f] 个百分点。'
                  % tuple(v*100 for v in stats['primary']+stats['vs_matched'])]
    lines += ['', '## 分开检查样本、因子和等待时间', '',
              '下表固定完整因子模型在训练期选定的岭惩罚、分位和入场时长。旧样本行只用已用过且满足本版规则的样本重新标注和拟合。每行用各自的训练分数计算门槛，特征支持度也按各自样本计算。', '',
              '| 控制组 | 训练对数 | 验证净盈亏（元） | 留出净盈亏（元） | 留出严重亏损 |',
              '|---|---:|---:|---:|---:|']
    for control,label in [('prior_only','旧样本、原因子'),('same_refit','扩样、原因子'),
                          ('same_news','扩样、加入新闻因子'),('full','扩样、加入新闻和行情因子')]:
        val, test = state['metrics'][control], metrics[control]
        lines.append('| %s | %d | %+.2f | %+.2f | %d |' % (label,suite[control]['model']['fit_pairs'],
                     val['ending_equity']-val['initial_cash'],test['ending_equity']-test['initial_cash'],test['severe_loss_trades']))
    lines += ['', '等待时间对照沿用完整模型的同一组买入信号。若几种等待时间都落在同一段休市期，它们对应相同的可下单时刻。', '',
              '| 等待（分钟） | 验证净盈亏（元） | 留出净盈亏（元） | 留出成交 | 相对 5 分钟改变入场或成交状态 |',
              '|---|---:|---:|---:|---:|']
    def entries(minutes):
        a = read_json(out / ('holdout_delay_%d.json'%minutes))
        return {(r['news_id'],r['code']):r['entry_at'] for r in a['trades']}, a['selected']
    start, signals = entries(5)
    for delay in cfg['entry_minutes']:
        current, actual = entries(delay)
        if actual != signals:
            raise ValueError('Delay controls must have identical selected signals')
        variant = 'delay_%d'%delay
        v,h = state['metrics'][variant],metrics[variant]
        count = sum(start.get(pair)!=current.get(pair) for pair in set(start)|set(current))
        lines.append('| %d | %+.2f | %+.2f | %d | %d |' % (delay,v['ending_equity']-v['initial_cash'],
                     h['ending_equity']-h['initial_cash'],h['filled_trades'],count))
    action_return = metrics[key]['total_return'] if state['action']=='simulate' else 0.
    later_return = extra[key]['total_return'] if state['action']=='simulate' else 0.
    lines += ['', '按验证期预定动作，原留出期和追加期模拟账户收益分别为 %+.2f%%、%+.2f%%。上表为各自假设执行的回放。'% (action_return*100,later_return*100), '',
              '## 如何理解这些数字', '',
              '- 同候选池 V3 沿用 V3 权重和门槛。原门槛行还要求原白名单通过。两行均使用这次的时点名称、近重复处理和成交规则。',
              '- 预定时长后遇休市顺延。五分钟结束按该段成交均价确认，以相邻两段成交量的较小值限制参与量。费用包含滑点，常规单边 0.1%，压力情形 0.2%。',
              '- 止盈 3%、止损 2%，最早下一交易日卖出，最长计划持有 144 自然小时。受限或停牌可能延后，五分钟数据无法证实实际排队顺序。复权持仓近似再投资。',
              '- 按相同交易日、连续五日为块循环重抽 2,000 次。短期区间只反映这段行情的抽样不确定性，没有覆盖选参偏差、制度及市场环境的变化。无法据此认定因果关系或稳定盈利。', '',
              '[参数表](参数与支持度.csv) · [逐条评分](holdout_逐条评分.csv) · [模拟明细](holdout_主模型入选与账本.csv) · [追加检验](forward_主模型入选与账本.csv)', '']
    write_json(out/'uncertainty.json',results)
    (out/'研究结果.md').write_text('\n'.join(lines),encoding='utf-8')
