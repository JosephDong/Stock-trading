"""Summarize time controls and preserve a separate, unpromoted challenger refit."""
from statistics import mean

from ashare_event.common import read_json, write_csv, parse_time
from scripts.v6_cycle import immutable
from scripts.v6_data import CFG as OLD
from scripts.v6_update import NEXT
from scripts.v7_account import PLAN, MODES, OUT
from scripts.v7_cycle import registration, review, stored_labels, verify_choice
from scripts.v7_training import fit_model, same_predictor


def summarize(values):
    count=sum(v['closed_trades'] for v in values)
    return dict(平仓=count,重亏=sum(v['severe_loss_trades'] for v in values),
                净盈亏元=sum(v['closed_net_profit'] for v in values),
                超过144小时=sum(v['delayed_over_144h_trades'] for v in values),
                超计划=sum(v['delayed_past_plan'] for v in values),
                风险分=mean(v['risk_value'] for v in values))


def render():
    registration()
    mode,variant=verify_choice(True),verify_choice(False)
    final={s:review(s,mode,variant) for s in PLAN['review']}
    labels=[r for s in ['train',*PLAN['validation'],*PLAN['review']] for r in stored_labels(s)]
    cut=parse_time(OLD['bounds'][-1])
    if not same_predictor(fit_model(labels,cut,'fixed',PLAN['baseline']),read_json(NEXT/'model.json')):
        raise ValueError('Refitted baseline no longer matches V6 after the review')
    for family in PLAN['variants']:
        model=fit_model(labels,cut,family,mode)
        immutable(OUT/('refit_'+family+'.json'),
                  {**model,'evaluation_status':'awaiting_new_holdout','trading_enabled':False})
    timings=read_json(OUT/'timing.json')
    scores=read_json(OUT/'scoring.json')
    records,late,trades=[],[],[]
    body=['# 策略 B 买卖时间与策略 A 再训练','',
          '全部数据已在历史研究中观察。下述比较不能代替未来行情检验。以 10 万元账户、每条新闻 1 万元、最多同时持有 5 只股票回放，止盈 3%、止损 2%，T+1。严重亏损为亏损达到实际投入的 5%。各阶段独立启动，金额按阶段简单相加。','',
          '## 固定信号，仅改变计划时间','',
          '所有信号先等待发布后的 180 个自然分钟，再满足开盘等待要求。买卖最早在相应五分钟区间结束时确认。24 和 48 小时是计划退出时间，硬上限仍为 144 小时。若计划落在休市，尽量在此前最后一个可成交区间卖出。T+1、成交量、停牌、跌停和长假可能导致延期。', '',
          '| 开盘等候分钟 | 计划小时 | 参与选择 | 平仓 | 重亏 | 净盈亏元 | 双倍滑点元 | 超过 144 小时 |',
          '|---:|---:|---|---:|---:|---:|---:|---:|']
    for m in MODES:
        a,b=[summarize([x[m+suffix] for x in timings.values()]) for suffix in ('','_stress')]
        body.append('| %s | %s | %s | %d | %d | %.2f | %.2f | %d |'%(
                    *m.split('-'),'是' if m in PLAN['contest'] else '仅对照',a['平仓'],a['重亏'],
                    a['净盈亏元'],b['净盈亏元'],a['超过144小时']))
    body+=['','前三个滚动窗口按风险分、重亏率、成交数量和双倍滑点结果比较。入选时间方案为 **%s**。数字依次表示开盘等候分钟及计划持仓小时。不同时间的成交笔数可以不同。'%mode,'',
           '## 重训与复核','',
           '固定模型沿用 V6 的滚动权重。匹配重训用入选时间方案的净收益与亏损惩罚。多情景重训将四种候选时间下的平均效用与最差效用各占一半，整组标签都已成熟且每只股票至少成交过一次才纳入。两段 2025 年复核用于选择，2026 年只复核选择结果。','',
           '| 阶段 | 方案 | 平仓 | 重亏 | 净盈亏元 | 双倍滑点元 | 超过 144 小时 |',
           '|---|---|---:|---:|---:|---:|---:|']
    methods={'baseline':'V6 原方案','fixed':'固定模型','matched':'匹配重训','robust':'多情景重训'}
    blocks=['validation','holdout','forward','repeat']
    titles=['2025 春夏','2025 秋冬','2026 年初至 6 月上旬','2026 年 6 月下旬至 11 月']
    for s,title in zip(blocks,titles):
        metrics=scores[s] if s in scores else final[s]['metrics']
        for k,name in methods.items():
            a,b=metrics[k],metrics[k+'_stress']
            body.append('| %s | %s | %d | %d | %.2f | %.2f | %d |'%(
                        title,name,a['closed_trades'],a['severe_loss_trades'],a['closed_net_profit'],
                        b['closed_net_profit'],a['delayed_over_144h_trades']))
    for s,values in {**timings,**scores,**{k:v['metrics'] for k,v in final.items()}}.items():
        folder=OUT/'development'/s if s in timings else OUT/s
        for k,m in values.items():
            records.append(dict(阶段=s,方案=k,**summarize([m]),最大回撤=m['max_drawdown'],
                           未平=m['open_positions'],行情缺列=m['missing_or_partial'],当日止损=m['same_day_stop']))
            if k.endswith('_stress'):
                continue
            for t in read_json(folder/(k+'.json'))['trades']:
                row=dict(阶段=s,方案=k,新闻=t['title'],股票=t['name'],代码=t['code'],发布时间=t['published_at'],
                    买入=t['entry_at'],卖出=t.get('exit_at'),持仓小时=t.get('holding_hours'),计划小时=m['planned_holding_hours'],
                    退出原因=t.get('exit_reason'),净盈亏=t.get('net_profit'),投入净收益率=t.get('return_on_deployed_cash'),
                    卖出笔数=t['exit_fills'],卖出受阻次数=t['blocked_sell_observations'],原文='https://www.cls.cn/detail/'+str(t['news_id']))
                if (t.get('holding_hours') or 0)>144:
                    late.append(row)
                if (s in timings and k==mode) or (s not in timings and k==variant):
                    trades.append(row)
    write_csv(OUT/'分段汇总.csv',records)
    write_csv(OUT/'超144小时逐笔复核.csv',late)
    write_csv(OUT/'选定方案成交对照.csv',trades)
    outcome='保持空仓' if final['repeat']['action']=='cash' else '仅作后续模拟观察'
    body+=['','入选 **%s**，结果为 **%s**。风险分以账户收益扣除重亏损失占比和四分之一最大回撤。超出 144 小时的持仓按实际平仓价记录，且不满足本次严格筛选条件。'%(
              methods[variant],outcome),
           '', '若计划在买入当天收盘进入待卖状态，最后一个五分钟区间首次触发止盈止损也可能登记为时间退出。卖出仍需满足 T+1。超时清单按时间方案分别列出，同一笔交易可能出现在多个方案中。','',
           '复核结束后用完整样本保存三份候选权重。固定模型的因子、归一化参数、系数和阈值已与 V6 追加版核对。多情景权重仅供研究。', '',
           '[分段汇总](分段汇总.csv) · [成交对照](选定方案成交对照.csv) · [超时复核](超144小时逐笔复核.csv)']
    (OUT/'研究结果.md').write_text('\n'.join(body)+'\n',encoding='utf8')
    print(mode,variant,outcome)


if __name__=='__main__':
    render()
