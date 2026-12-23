# 策略 A V6 追加重训版

本版已纳入后续成熟标签，尚未独立检验。请勿将此前的回放成绩归给本版。

方案 R1 使用 31 个因子，训练截止时间为 2026-12-19T00:00:00+08:00（不含），共 3,103 个事件、3,105 个组合。仅供历史研究，`trading_enabled` 始终为 false。工具不联网、不下单，也不模拟成交和账户持仓。

## 快速验证

解压 `strategy-a-v6-next.zip`，进入 `strategy-a-v6-next` 目录。独立包只需 Python 3.8 及以上版本的标准库。

```sh
python score.py
python score.py example_news.json --features
python score.py example_features.json --output result.json
```

两种输入对同一虚构示例的 `utility` 均约为 -0.017415137。新闻模式还会列出因修改过晚被排除的第二条新闻。输出文件须使用新名称。

## 输入约定

- `example_features.json` 演示直接评分。`eligible` 是资格核验结果，须填布尔值。按 `feature_names.json` 提供全部有限数值。请自行核对预计算数据的观测时间。
- `example_news.json` 演示原文评分。`news` 提供编号、标题、正文、首次发布时间和可核验的最后修改时间，默认北京时间。发布后超过五分钟修改的新闻会被排除。
- `issuers` 按生效日提供完整证券简称快照。`relations` 可替换内置的带日期关系，空列表仅做直接匹配。建议一并提供此前 30 个自然日的同批新闻，程序只使用输入中可见的历史，无法复原未提供的去重档案。
- `daily` 可提供发布日前 45 个自然日内的同股不复权日线。字段为 `code`、`date`、`volume`（股）、`amount`（元）、`tradestatus`（正常为 "1"）、`adjustflag`（不复权为 "3"）及 `pctChg`（涨 1% 填 1，也可提供 `close` 与 `preclose`）。当日及未来日线不参与计算。缺少有效交易日会影响 5 日成交额、动量或 10 日波动率等相关因子。

## 解读

输入因子按训练均值和标准差标准化。岭回归直接估计包含亏损惩罚的效用分。此方案未单独估计重亏概率，`estimated_severe_probability` 为 null。`utility` 供排序使用，不代表盈利概率。每条新闻在通过资格核验且达到门槛的候选中最多选三只，`selected` 仅为研究标记。历史模拟至少等待新闻发布后 180 个自然分钟，开盘无额外等待。

`SHA256SUMS.txt` 列出包内文件校验值。从完整项目源码根目录运行 `python scripts/build_v6_release.py strategy-a-v6-next.zip --directory models/v6-next` 可重建独立包。直接在源码目录使用新闻模式需要先安装项目依赖。
