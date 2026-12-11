from __future__ import annotations

from .common import ROOT, read_json


def export_table(audit_path=None, output=None):
    audit_path = audit_path or ROOT / 'runs/20261211-publication-baseline/publication_baseline_review.json'
    output = output or ROOT / 'reports/news_returns_108.md'
    audit = read_json(audit_path)
    rows = audit['table']
    lines = ['# 新闻发布后的股价涨幅（108 个新闻—股票组合）', '',
             '本表保留原实验的 100 条新闻与 108 个新闻—股票组合。它是历史记录，未经新版策略 A 重新筛选；其中的关联错误和非利好消息也保留，便于复核。', '',
             '涨幅 =（目标时刻观测价格 ÷ 新闻发布时基准价格 − 1）× 100%。3h、1天、3天、7天分别为 3、24、72、168 个自然小时。', '',
             '盘中基准使用此前最近一根已完成五分钟 K 线的收盘价近似；开盘后前五分钟使用开盘价。午休、盘后及休市发布的新闻采用最近交易时段的收盘价。分子分母使用一致复权口径。', '',
             '目标时刻若休市或个股停牌，按原约定顺延至后续首个可观测交易价格，所以列名代表目标窗口，实际观测可能更晚。', '',
             '例如普利特：2023-12-20 19:05:57 发布，基准是当天 15:00 的 12.84 元；3h 目标为当晚 22:05:57，实际取价为 2023-12-21 09:30 的 12.95 元，涨幅约 0.86%。所有时间均为北京时间。', '',
             '| 新闻名称 | 来源 | 新闻出现时间 | 对应的股票名称 | 新闻出现后3h的股价涨幅 | 新闻出现后1天的股价涨幅 | 新闻出现后3天的股价涨幅 | 新闻出现后7天的股价涨幅 |',
             '|---|---|---|---|---:|---:|---:|---:|']
    for row in rows:
        values = [row['新闻名称'], '[%s](%s)' % (row['来源'], row['来源链接']),
                  row['新闻出现时间'], row['对应的股票名称']]
        for horizon in ['3', '24', '72', '168']:
            value = row['returns'][horizon] * 100
            values.append('0.00%' if abs(value) < .005 else '%+.2f%%' % value)
        lines.append('| ' + ' | '.join(str(value).replace('|', '\\|').replace('\n', ' ') for value in values) + ' |')
    lines.extend(['', '来源记录：`runs/20261211-publication-baseline/publication_baseline_review.json`。',
                  '价格变化是同期观测结果，不能据此将全部涨幅归因于该条新闻。', ''])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text('\n'.join(lines), encoding='utf-8')
    assert len(rows) == 108 and len({(row['news_id'], row['对应的股票名称']) for row in rows}) == 108
    return output
