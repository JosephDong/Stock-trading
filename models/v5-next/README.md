# 策略 A V5 追加重训版

本版已将原检验期的成熟标签纳入训练，尚未独立检验。

本模型采用 R1 方案，按 29 个因子为新闻与股票的组合评分。工具只用于历史研究，不提供实时行情，不连接券商，`trading_enabled` 始终为 false。

## 快速验证

解压 `strategy-a-v5-next.zip`，进入 `strategy-a-v5-next` 文件夹。独立包只需 Python 3.8 或更新版本的标准库。

```sh
python score.py
python score.py example_news.json --features
python score.py example_features.json --output result.json
```

两种输入对同一虚构示例应得到约 0.001043953 的 `utility`。第二条新闻因修改过晚被排除。输出文件须使用新名称。

## 准备输入

- `example_features.json` 演示直接输入。`eligible` 为布尔值，表示公司身份与事件资格是否已核验通过。`features` 需给出 `feature_names.json` 所列全部有限数值。
- `example_news.json` 演示从原文计算。`news` 提供唯一编号、标题、正文、首次发布时间及可核验的最后修改时间，默认北京时间。发布后超过五分钟修改的新闻会被排除。
- `issuers` 按生效日提供完整证券名称快照。可用 `relations` 替换公开的带日期关系，传入空列表只做直接匹配。建议一并输入此前 30 个自然日的新闻，供去重及计算新颖性。
- `daily` 可提供发布日之前的同股日线，填写 `code`、`date`、`volume`（股）、`amount`（元）、`tradestatus`（交易日用字符串 1）和 `adjustflag`（不复权用字符串 3）。缺少近五个有效交易日的成交额会影响回购或增持特征。

## 解释结果

各因子按训练均值和标准差标准化，乘系数求和并加上截距，得到包含风险惩罚的效用分。分数不能直接解释为涨幅或盈利概率。通过资格审核且达到门槛的候选，每条新闻取分数最高的三只，`selected` 仅标记研究筛选结果。历史模拟设定为新闻后至少 180 个自然分钟、开盘后至少 0 分钟才可下单。工具不模拟成交、费用或账户持仓。

独立包附 `SHA256SUMS.txt`。下载完整项目源码后，可在根目录运行 `python scripts/build_v5_release.py strategy-a-v5-next.zip --directory models/v5-next` 重建独立包。源码版直接输入因子只需标准库，直接运行新闻模式需要先安装根目录的项目依赖。
