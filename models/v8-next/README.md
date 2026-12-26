# 策略 A V8 盘中新闻模拟评分

追加重训版使用了第二段复核期内已结清的标签，尚未独立检验。此前回放成绩不能归给本版。

仅作离线模拟，不联网、不上传新闻或收益、不下单。程序只输出候选排序，不模拟成交或账户持仓。训练截止时间为 2026-12-19T00:00:00+08:00（不含），共 3,197 个事件、3,199 个组合，含 94 个新增盘中组合。模型使用 34 个因子。

## 本地验证

解压 `strategy-a-v8-next.zip` 并进入 `strategy-a-v8-next` 目录。只需 Python 3.9 及以上版本的标准库。

```sh
python -I -S score.py
python -I -S score.py example_news.json --features
python -I -S score.py example_features.json --output result.json
```

两种输入对同一虚构新闻的 `utility` 均约为 -0.012917030。输出文件名须未被占用。

## 时间和输入

- 两种模式均使用北京时间。时段因子取原始发布时间 `published_at`。观测时间 `anchor` 指这篇稿件可见的采样截止时刻，不代表经核实的送达时间。示例在午间 12:25 发布，12:26 修订，13:30 观测，仍按午间评分。模拟下单时间下界 `earliest_order_at` 为 13:35，实际还受交易日历和完整区间等约束。
- 当前稿件须在模型截止后发布。原始发布时间限周一至周五 09:30 至 14:50，程序不核验节假日。最后修订时间 `modified_at` 须介于发布和观测之间，距发布至多 5 分钟。观测不得晚于本机当前时间，须在同日且距发布至多 90 分钟。
- `example_features.json` 可一次提供多个事件。每只股票的 `eligible` 是已核验的布尔资格。按 `feature_names.json` 提供全部有限数值，时段因子可省略，填写时必须和发布时间一致。程序无法查证预计算因子是否使用未来信息，需自行核实其来源和可见时间。
- `example_news.json` 每次只评一篇。请提供截至发布时的完整证券简称快照 `issuers`，按 `known_from` 整批替换。`relations` 可替换内置的带日期关系。候选合并原资格和盘中直接证据资格，同股只计一次。输出 `legacy` 和 `precision` 标记两种来源。
- 必须显式提供 `history` 和 `daily`。前者填此前 30 天同批已保留的新闻，格式同当前稿件，每篇的观测时间必须严格早于当前发布时间。后者填发布日前 45 个自然日内不复权日线，字段为 `code`、`date`、`amount`（元）、`volume`（股）、`adjustflag`（3）和 `tradestatus`（正常为 1）。当日和未来日线会报错。
- 空列表只表示未提供记录。新闻模式的 `history_scope` 为 `supplied_only`，无法还原旧档案排重、同页筛选及遗漏的历史。输入不完整会影响新颖度、同股新闻及回购金额相对成交额等因子，不能据此复现完整回放。

模型按训练均值和尺度标准化，再用岭回归估计含亏损惩罚的效用分。它只用于排序。每个事件中通过资格和分数门槛的前三只标为 `selected`，同分按代码排序。`trading_enabled` 始终为 false。

`SHA256SUMS.txt` 列出包内文件校验值。可在项目根目录运行 `python -I -S scripts/build_v8_release.py strategy-a-v8-next.zip --directory models/v8-next` 重建。直接使用源码目录的新闻模式需安装项目依赖。
