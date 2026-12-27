# A 股新闻事件交易试验

## V9 新增盘中样本与采样延迟

[下载 V9 历史回放版](https://github.com/JosephDong/Stock-trading/releases/download/v0.9.0/strategy-a-v9.zip) · [下载 V9 追加重训版](https://github.com/JosephDong/Stock-trading/releases/download/v0.9.0/strategy-a-v9-next.zip) · [历次版本](https://github.com/JosephDong/Stock-trading/releases)

解压后进入包内文件夹，运行 `python -B -I -S score.py example_news.json --features`。独立包只需 Python 3.9 及以上版本的标准库。模型仅供离线评分，不下单。输入和时间要求见[回放版说明](models/v9/README.md)和[追加版说明](models/v9-next/README.md)。

新增 2,476 页快讯，保留 18,452 条。107 条候选新闻对应 108 个可用的新闻与股票组合。逐段更新权重，并检验是否有采样记录、采样距离发布时间多久这两个因子。回放版含 2,824 个训练组合，追加版含 3,307 个组合，均有 36 个因子。追加版尚未独立验证。

2026 年两个阶段分别从 10 万元起步，按扣费后平仓金额相加。重亏指单笔亏损达到投入本金的 5%。

| 方案 | 平仓 | 重亏 | 净盈亏元 | 双倍滑点元 |
|---|---:|---:|---:|---:|
| V8 时段模型 | 30 | 4 | −2,421.45 | −2,915.86 |
| 只增加训练样本 | 33 | 1 | +231.40 | −279.72 |
| 加样并引入采样延迟 | 35 | 1 | +552.11 | −9.77 |

**未通过复核，保持空仓。** 延迟方案第一段只成交 11 笔，第二段净亏 503.26 元。两段时间与既往研究重合。历史页面采样不能证明实际推送时间。上表为各阶段开始前的模型在同一批候选上的模拟，不能用来评价追加重训版。

从采样后至少等 5 分钟，再用完整的五分钟区间确认成交。模拟账户遵守 T+1，单事件预算 1 万元，最多同时持有 5 只。止盈 3%，止损 2%，持有上限 144 自然小时，遇到无法成交的情况会延期。单边滑点按 0.1% 和 0.2% 分别回放。

公开源码包含程序、配置、合成测试、样例和模型。完整回放另需私有的历史快讯、行情及前序训练凭据。具备上述档案时，先执行 `python -m scripts.v9_collect --verify`，再按顺序运行 `scripts.v9_data`、`scripts.v9_cycle`、`scripts.v9_audit`、`scripts.v9_report` 模块。可用 `python -B -I -S scripts/build_v9_release.py strategy-a-v9.zip --directory models/v9` 从源码重建独立包。

## V8 盘中新闻与时段重训

[下载 V8 历史回放版](https://github.com/JosephDong/Stock-trading/releases/download/v0.8.0/strategy-a-v8.zip) · [下载 V8 追加重训版](https://github.com/JosephDong/Stock-trading/releases/download/v0.8.0/strategy-a-v8-next.zip) · [查看历次发布](https://github.com/JosephDong/Stock-trading/releases)

解压并进入包内目录，运行 `python score.py example_news.json --features`。独立包只需 Python 3.8 或以上的标准库。模型只供离线研究，不下单。**本轮未通过预设的收益和样本量要求，模拟策略仍保持空仓。**

| 版本 | 事件 | 新闻与股票组合 | 新增盘中组合 | 入模因子 | 用途 |
|---|---:|---:|---:|---:|---|
| [回放版](models/v8/README.md) | 2,757 | 2,759 | 67 | 34 | 2026 年 6 月 22 日前已成熟的标签，用于第二段复核 |
| [追加重训版](models/v8-next/README.md) | 3,197 | 3,199 | 94 | 34 | 纳入第二段后的研究权重，尚未独立检验 |

从 704 个交易日的 1,408 页历史快讯中，排除旧稿、重复和时间不合格记录后，保留 26,879 条。新旧规则独立筛选后共 104 条候选，其中 10 条位于分段末尾的 14 天结算缓冲期。其余 94 条取得可用标签。模型逐段重训，比较只加入新样本及进一步加入上午、午休、下午发布标记的效果。严格主体规则在 2026 年两段中没有产生信号。

| 2026 年时段模型 | 信号 | 成交 | 重亏 | 扣费后模拟净盈亏 |
|---|---:|---:|---:|---:|
| 1 月 1 日至 6 月 21 日 | 8 | 4 | 0 | −283.60 元 |
| 6 月 22 日至 12 月 18 日 | 8 | 5 | 0 | −18.58 元 |

每段单独以 10 万元启动，单事件预算 1 万元，最多持仓 5 只。采样时点后至少等待 5 分钟，再用完整的五分钟区间确认成交。T+1，止盈 3%，止损 2%，持有上限 144 自然小时，受限无法卖出时如实延期。单笔损失达到投入的 5% 计为重亏。历史采样时刻不能证明当时已经收到消息，市场日期与旧研究重叠。成交数低于每段 15 个事件的门槛，零重亏不能证明安全。

### V7 退出时间复核

对已有样本比较开盘等待与计划退出时点，并按多种退出规则重算策略 A 的训练目标。未发现跨期稳定改善。额外检查发现，把计划时限缩至 96 小时并筛除缺乏退出余量的信号，2026 年少亏 6,216.11 元，2024 至 2025 年却多亏 1,346.38 元。该规则没有启用。

### 复核与下载范围

源码含 V7、V8 实验程序、设计参数、测试、模型和示例。原始新闻、行情、使用档案与逐笔记录留在本地。完整回放需要相应的历史档案和前代实验凭据。具备这些文件时，依次运行 `python -m scripts.v8_collect --cached-only`、`python -m scripts.v8_data`、`python -m scripts.v8_cycle`、`python -m scripts.v8_audit`、`python -m scripts.v8_report`。独立包的评分无需这些私有数据。

## V6 历史版本

[下载 V6 历史回放版](https://github.com/JosephDong/Stock-trading/releases/download/v0.7.0/strategy-a-v6.zip) · [下载 V6 追加重训版](https://github.com/JosephDong/Stock-trading/releases/download/v0.7.0/strategy-a-v6-next.zip)

解压进入对应文件夹，运行 `python score.py example_news.json --features`。评分器只需 Python 3.8 及以上版本的标准库。两个版本都仅供历史研究，均不下单。V6 在新增新闻的回放中没有通过风险条件，研究账户继续空仓。

| 版本 | 训练事件数 | 新闻和股票组合 | 因子数 | 使用边界 |
|---|---:|---:|---:|---|
| [V6 历史回放版](models/v6/README.md) | 2,690 | 2,692 | 30 | 截至 2026 年 6 月 22 日前已成熟的标签 |
| [V6 追加重训版](models/v6-next/README.md) | 3,103 | 3,105 | 31 | 后续复核结束后纳入 413 个组合，尚未独立检验 |

## 第六版 · 扩样与重亏风险

补充不同采样时段的财联社快讯，跨批去重，并记录采样与修订时间。新增新闻对应已观察的市场时期。即使文章、正文和事件编号无重合，也不能将这次复核当作独立的未来检验。

三轮分别评估扩大样本、加入经营披露与交易前行情、单独预测成交后的净收益和重亏概率。最后一种方案降低同日集中成交的训练权重。五段滚动比较结束后，按预设条件保留第一轮的岭回归方案。两份发布权重都使用该方案。新增的十个经营披露特征供第二、三轮研究使用。样本增大后，通过最低支持度的既有因子也会增加。

历史模拟按发布后至少 180 自然分钟、五分钟区间成交确认、T+1、3% 止盈、2% 止损和 144 自然小时上限执行。受阻卖出可延期。区间均价和复权等价份额无法还原实盘排队、分红和税务。模型分数不代表获利概率。

已有项目源码时可执行以下命令重建独立包。输出文件需要使用空闲路径。

```powershell
python scripts/build_v6_release.py strategy-a-v6.zip
python scripts/build_v6_release.py strategy-a-v6-next.zip --directory models/v6-next
```

完整研究依赖本地新闻与行情快照、旧版标签、关系表及校验档案。具备输入后，设置 `PYTHONPATH` 包含项目根目录和 `src`，按顺序运行以下命令。重复执行已结束的实验时只核对或重放现有阶段。

```powershell
python -m scripts.v6_collect
python -m scripts.v6_cycle all
python -m scripts.v6_update
python -m scripts.v6_report
```

## V5 历史版本

[下载策略 A V5 离线模型](https://github.com/JosephDong/Stock-trading/releases/download/v0.6.0/strategy-a-v5.zip) · [中文说明](models/v5/README.md) · [权重 JSON](models/v5/model.json)

解压后进入 `strategy-a-v5` 目录，执行 `python score.py example_news.json --features`。独立包只用 Python 3.8 及以上版本的标准库，提供虚构样例。评分器没有实盘下单功能。研究账户保持空仓，不能据此判断策略能稳定盈利。

**V5 在新增的时间外检验中表现逊于 V4。** 发布包用于复核研究过程。请按训练截止期区分以下两个版本。

| 包 | 训练事件数 | 样本边界 |
|---|---:|---|
| [V5 检验版](models/v5/README.md) | 1,620 | 2026 年 5 月底以前的新闻，用后续新样本做一次历史检验 |
| [V5 追加重训包](https://github.com/JosephDong/Stock-trading/releases/download/v0.6.0/strategy-a-v5-next.zip) · [参数](models/v5-next/model.json) | 1,868 | 检验归档后纳入 248 条新标签，重新估计 29 个权重，尚无独立成绩 |

追加重训包解压后进入 `strategy-a-v5-next` 目录，执行相同命令。项目源码中的 `models/v5-next` 只保存其权重及说明，可运行 `python scripts/build_v5_release.py strategy-a-v5-next.zip --directory models/v5-next` 重建独立包。

## 第五版 · 开盘等待与滚动重训

将已观察过的历史样本纳入开发。先在五个时间段上滚动比较三轮方案，另用同样信号诊断延迟入场的影响。2026 年 1 至 5 月只参与开发复核和选模后的最终重训。6 月 22 日至 11 月 30 日的新批次只在锁定模型后检验，原始快讯、行情和逐笔账本均保留在本地。

| 方案 | 入场限制 | 训练内容 |
|---|---|---|
| R1，本版发布 | 新闻发布至少 180 自然分钟后 | 1,620 个事件、1,621 个组合，重新拟合 29 个因子、均值、尺度及门槛 |
| R2 | 同上，且开盘后至少等 30 分钟 | 根据实际可交易时段重新生成盈亏和风险标签 |
| R3 | 同 R2 | 增加开盘跳空、开盘至今涨幅、距已见高点回撤、相对成交均价涨幅、振幅及缺失标记 |

三轮均采用按事件加权的岭回归，惩罚参数 10，保留达到训练得分第 75 百分位的候选。五分钟区间完成后才确认模拟成交。沿用 T+1、3% 止盈、2% 止损和 144 自然小时持有上限，遇无法卖出的交易日记录延期。五分钟均价无法还原排队与真实成交。定时采样覆盖有限，历史简称可能被回填，同股 30 天新闻计数在各批次首月存在截断。

从源码重建离线包可执行 `python scripts/build_v5_release.py strategy-a-v5.zip`。研究管线另外依赖未公开的历史快照、行情清单、旧版参数和关系档案。具备这些输入时，在项目根目录将 `src` 和项目根目录加入 `PYTHONPATH` 后，依次运行以下命令。训练和行情访问均检查实验状态，复用已打开的盲测只能重放。

```powershell
python -m scripts.v5_collect
python -m scripts.v5_train
python -m scripts.v5_test all
python -m scripts.v5_report
```

如需复核额外的正分门槛，可在锁定后运行 `python -m scripts.v5_abstain`。该诊断只使用旧开发阶段。运行 `python -m scripts.v5_update` 前必须先完成独立检验，程序会另存追加重训结果。此后该批样本只能作为已观察数据使用。

交易时段和风险警示股票的价格限制按交易日处理，参见[上交所 2026 年交易规则修订说明](https://star.sse.com.cn/aboutus/mediacenter/hotandd/c/c_20260424_10816474.shtml)和[深交所风险警示板通知](https://www.szse.cn/lawrules/service/member/t20260630_621404.html)。历史实验的严格源码校验需使用对应版本及原始本地快照。

## 上一版离线模型

[下载策略 A V4 离线模型](https://github.com/JosephDong/Stock-trading/releases/download/v0.5.0/strategy-a-v4.zip) · [中文说明](models/v4/README.md) · [权重 JSON](models/v4/model.json)

解压后在 `strategy-a-v4` 目录执行 `python score.py example_news.json --features`。独立包使用 Python 3.8 及以上版本的标准库。它包含已训练的 29 因子模型、新闻解析与评分代码、虚构示例和校验文件，无需获取历史训练库。模型供离线研究，验证期账户决定为现金，未启用交易。

## 第四版 · 增量训练、入场等待和模拟成交复核

研究配置见 `configs/research_v4.json`。原窗口沿用 2023-12-10 至 2025-12-10。财联社原始电报缓存与新增定时页面合并后，按发布时间和当时的证券简称识别公司，排除超时改稿、重复与身份冲突。验证与检验均排除原先筛过的新闻。额外的 2026 年 1 至 5 月样本只做一次时间外检验。样本偏向特定时段，不代表市场全量。

程序在 25 个原有因子上增加 20 个候选因子，覆盖净利变化、合同和回购金额、兑现、同股既往报道、前一交易日及更早的行情。滚动拟合只使用此前已经结束的标签。三组模型各自比较 5／30／180 分钟等待、三档岭惩罚与三档分数分位。验证期选定主模型，另做样本、因子、同信号不同入场时间对照和双倍滑点回放。验证期交易启用决定与模型更新分别记录。

V4 模拟账户在五分钟区间结束时按该段成交额除以成交量确认，以相邻两段较小成交量限制成交，现金和持仓按区间开始时的状态预留。保留原版开盘价近似，供旧实验复现。所有回放都有排队成交和复权误差，不接入券商。

在包含原始新闻及行情缓存、筛选与使用库、旧证券快照、关系和 V3 权重的本机研究目录中，按以下阶段运行。采集与行情阶段会访问免费数据源，下载可续传。实验数据和锁定结果放在本机 `runs/20261219-v4/`，完整批次不能覆盖重训。只读报告和单元测试可重复运行。

```powershell
./run.ps1 optimize-a -Stage collect
./run.ps1 optimize-a -Stage pool
./run.ps1 optimize-a -Stage extra
./run.ps1 optimize-a -Stage cache-train
./run.ps1 optimize-a -Stage cache-validation
./run.ps1 optimize-a -Stage train
./run.ps1 optimize-a -Stage freeze
./run.ps1 optimize-a -Stage test
./run.ps1 optimize-a -Stage forward
./run.ps1 optimize-a -Stage report
./run.ps1 test
```

其中 `test` 和 `forward` 使用同一份锁定文件。收益指标来自各自独立的模拟账户，外推前需考虑历史样本选择、事件重叠与市场环境变化。公开版本提供源码、配置和测试，复现上述实证数据还需要本机归档。

查看 [项目资料索引](资料索引.md)，可按用途查找新闻样本、复评表、模型、交易明细与源码。`data/`、`runs/` 和 `reports/` 中的实验材料可在原实验目录查看。GitHub 上的源码归档包含运行入口、配置、测试和说明。

从 2023-12-10 至 2025-12-10 的财联社历史电报中，按配置白名单采样 1000 条。固定规则 A 识别主体与有证据的 A 股业务联系，选取 100 条高分事件，按时间约 60／20／20 学习、验证和检验参数化策略 B。DID 仅作为研究思想。

## 运行

当前独立环境位于 `D:/PythonEnvs/ashare-news-event`，Python 3.8。安装依赖只修改该环境。

```powershell
python -m venv D:/PythonEnvs/ashare-news-event
D:/PythonEnvs/ashare-news-event/Scripts/python.exe -m pip install -r requirements.txt
./run.ps1 test
./run.ps1 collect
./run.ps1 run
```

完整运行会先复用已缓存的原始响应。每轮输出位于 `runs/<时间>/`，`manifest.json` 记录完成、失败和实际数量，`report.md` 汇总结果。`data/` 与 `runs/` 保留在本机并由 Git 忽略。

```powershell
# 重新加载冻结策略，为已经过策略 A 评分的历史新闻输出建议
./run.ps1 recommend -Model runs/<时间>/model.json -News runs/<时间>/selected_news.json
```

`--limit` 是采集或流程探测选项，小样本可能不足以划分学习集合。完整目标使用默认 1000 条新闻与 100 条高分事件。运行期间请保留终端，进度会显示已接受新闻数和已处理事件数。

## 参数和输入

- `configs/default.json` 保存日期、数量、新闻白名单、评分权重、27 套买卖规则、尾部风险惩罚和费用假设。
- `configs/relations.json` 保存带公开日期、适用产品和原文来源的业务关系。直接上市主体识别使用 BaoStock 历史证券名称快照，当前新闻接口附带的关联股票与热度字段均不进入评分。
- 五分钟时间戳按区间结束处理，消息后 3、24、72、168 小时按自然时间计算，休市目标顺延到后续可观测价格。
- 标签涨幅使用“目标时刻价格 ÷ 新闻出现时基准价 − 1”。盘中以该时点之前最近一根已完成五分钟 K 线的收盘价近似当时价格，开盘后前五分钟使用开盘价；午休、盘后和休市期间采用最近一次交易时段的收盘价。分子与分母使用一致复权口径，复核记录保留原始基准价及实际取价时间。
- 策略 B 的最长持有期从真实模拟入场起算。止盈止损由已完成区间触发，下一可交易区间执行，遵守 T+1，延迟退出使用实际可用价格。
- 入场有效期按交易所日历计算。目标时刻休市则顺延至下一市场开市时点，再最多等待 24 个自然小时，个股停牌不会将入场延迟到数周后的复牌日。该期限由 `entry_expiry_hours` 配置。
- 27 套规则在训练集比较，只留下 3 套供验证选择，再冻结规则评价测试集。默认风险目标为平均净收益减去两倍最差 20% 事件平均亏损。

## 结果解释

评分属于可解释的排序规则。规则可能漏掉隐含供应链、误判同句中的业务方向，必须结合逐条证据和错误案例判断。涉及未来修订正文的新闻保留在采集数据中，并排除严格历史回放评分。当前上市公司识别覆盖沪深 A 股，北交所尚未覆盖。证券清单按历史日期查询，供应商名称字段的完整更名历史仍需额外核验。

全窗口 Top 100 形成事后高分研究样本。测试集检验策略 B 在该样本上的条件表现，实时策略 A 的筛选收益仍需后续滚动验证。原始收益表反映事件后的观测变化，不能单凭该表确认因果贡献。

每个事件独立使用 1 万元模拟资金，最多 3 股。缺失任何候选股票行情时，该事件退出策略 B 评价，缺失记录保留。跨划分边界预留下载窗口，防止延迟退出观测跨入后续集合，因此实际数量可少于 60／20／20。

公司行为采用复权总回报近似。五分钟 OHLCV 无法复原逐笔排队，涨跌停成交采用保守近似。单股参与率上限使用前一根已完成 K 线的成交量。交易费用、单边千分之一滑点及最低佣金五元是可调整假设，止损阈值不保证成交损失上限。

## 数据与研究来源

- [财联社历史消息示例](https://www.cls.cn/detail/1540172)
- [BaoStock 官方包](https://pypi.org/project/baostock/)
- [TradeTheEvent 研究代码](https://github.com/Zhihan1996/TradeTheEvent)
- [Economic Links and Predictable Returns](https://doi.org/10.1111/j.1540-6261.2008.01379.x)
- [旧闻反应研究](https://doi.org/10.1093/rfs/hhq141)

本项目用上述研究作为事件识别、业务传导与重复消息处理的依据，初始权重和交易阈值均为首轮可配置假设。

## 策略 A 第二版：经营事件因子与权重学习

本地的 `reports/news_returns_108.md` 保存了完整的 108 行新闻—股票涨幅表，保留原关联及实际涨幅，便于复核。
本轮因子、学习系数、案例及时间留出表现见本地的 `reports/strategy_a_v2_experiment.md`。验证风险目标仍为负，学习权重未优于固定专家规则，尚不能据此验证实盘盈利。

新版按“新闻—公司”提取 22 个因子，区分否定与商业化障碍、供应方与采购方、定点与有约束订单、临床试验与商业生产、相对营收比例与名义金额、地方合作与可量化经营义务。历史市值、整体营收利润和一致预期尚未接入，缺失数据不会按公司名气补造。

```powershell
# 先探测流程，再使用原 1000 条新闻及原有 108 对价格标签训练
./run.ps1 train-a -Smoke
./run.ps1 train-a

# 使用冻结的第二版模型，对本地新闻重新评分（不抓新闻或行情）
./run.ps1 score-a -StrategyAModel runs/<训练目录>/model.json -News data/news_1000.json -Output runs/<训练目录>/rescored_reload.json

# 完整价格／交易试验可显式接入新 A；未传该参数时保留原 A 以复现首轮
./run.ps1 run -StrategyAModel runs/<训练目录>/model.json

# 按原口径重新导出 Markdown 表格
./run.ps1 export-table
```

训练使用事件等权、仅在训练集拟合的标准化与 L2 线性回归；验证选择收缩程度及筛选阈值，冻结后评价时间留出。另对训练事件重采样 100 次，保存权重稳定性诊断。本轮保留原事件名单和划分，不按新分数重排拆分。1000 条全部重新评分，但权重拟合只使用原训练部分已有价格标签，不将未标注新闻当作训练数据。

每轮 `runs/*-strategy-a-v2/` 保存 `report.md`、`model.json`、`factor_weights.csv`、`dataset.json`、`predictions.csv`、`validation_search.json`、`scored_news.json` 及源码快照。模型分数是排序量，非上涨概率；价格标签为新闻出现时点起的观测变化，非可执行交易净收益。本轮旧测试数据已被查看，后续迭代均属于回顾性试验，不能继续当作独立检验。

## 短期波动与可执行退出复评

```powershell
./run.ps1 evaluate-short -Smoke
./run.ps1 evaluate-short
```

该命令离线复用原 100 条新闻、108 个股票组合的行情缓存，并保持 V1、V2 专家、V2 学习权重及门槛不变。输出自然时间 30 分钟、1／3／6 小时、1／2／3／5／7 天窗口的冲高、终点、首次启动与回吐记录；休市窗口内没有交易则标无观测，不向未来取价。此口径独立于原八列表格，原表的休市顺延约定仍保留。

每版 A 的退出规则从预设 84 套中仅以训练、验证集选择，再冻结用于回顾性时间留出。规则包含固定持有、止盈止损和用已完成 K 线计算的峰值回撤退出，遵守 T+1、费用及成交限制。未被筛选的事件按零收益纳入共同分母，同时另存入选事件条件统计；窗口最高价只作诊断，不当成可实现盈利。

完整报告与全部108行表分别位于每轮 `runs/*-short-windows/report.md` 和 `short_window_news_108.md`，另有路径、交易、选参、冻结模型及数据与源码指纹。本轮留出样本已多次被查看，无法作为全新独立检验。

本地的 `reports/short_window_comparison.md` 保存三版策略 A 的短期复评，`reports/short_window_news_108.md` 保存 108 行逐条复评表。等待时间均从新闻发布起按自然时间计，休市时可能顺延到同一个开盘时点；规则参数中的止损百分比为亏损幅度。

## 按可执行净收益重训 A：144 小时上限

```powershell
./run.ps1 train-a-executable -Smoke
./run.ps1 train-a-executable
```

该命令复用原新闻、22 个新闻因子和时间划分，实际重新拟合 V2 回归系数与筛选阈值。标签来自固定 V2 入场及退出规则产生的扣费净收益，并惩罚超过5%的实际亏损和持仓最大不利变动。验证按筛选后重分配资金、重新成交的净收益和最差20%事件损失选参，不使用事后最高价。

三版统一从真实买入起最多144个自然小时；V1仍等待30分钟、止盈5%／止损3%，V2专家和重训版仍等待180分钟、止盈3%／止损2%。最早下一交易日卖出。上限落在休市时根据交易所日历提前退出，跌停或停牌造成的被动超时如实保留。旧的`maximum_event_hours`不会缩短本轮从买入起算的144小时上限，另有独立的七天入场信号有效期。

每轮输出在 `runs/*-a-executable-144h/`，包括模型、训练标签、108对复核表、1000条新闻重评分、九组验证结果及三版比较。附加使用相同V2交易规则的控制组，以隔离 A 筛选与交易参数的差异；原模型、旧表和旧回测保持不变。原测试数据已被查看，本轮仍为回顾性时间留出。

本地的 `reports/executable_a_144h_comparison.md` 保存 144 小时重训比较与权重，`reports/executable_a_144h_news_108.md` 保存 108 行可执行目标复核。重训版验证风险表现仍未优于专家规则，三版冻结动作为现金；留出候选回放结果不作为实际部署收益。

## 增量大轮与共享资金账户

本机研究目录具有原始 `data/` 和 `runs/` 时，可用以下命令执行 `configs/incremental_cycle.json` 中固定的首批方案。`-Output` 可指定审查用的独立目录。默认输出位于 `runs/20261211-incremental-cycle-01/`。

```powershell
./run.ps1 cycle -Stage prepare
./run.ps1 cycle -Stage develop
./run.ps1 cycle -Stage freeze
./run.ps1 cycle -Stage evaluate
```

先登记日期边界、旧来源和三轮假设。正式候选来自财联社免费历史接口，正文压缩存于 `data/screened/news.sqlite`，使用和暴露记录写入 `data/used/usage.sqlite`。验证期以同一份新闻流和共享十万元账户比较三版策略。三轮依次测试增量等权拟合、按已知纳入概率加权、训练周块符号稳定性收缩。另保留旧样本同引擎重标注对照和分层随机对照。

`freeze` 核对原数据指纹、训练标签时间、账户现金和持仓，并写出冻结记录。`evaluate` 依记录开放最后时间块的行情，已完成的回放直接返回保存结果。此次留出属于回顾性评价，价格日期保护由本地程序实现。逐笔成交使用五分钟行情近似，费用和流动性按配置处理。

本地的 `模拟投资结果.md` 汇总账户比较，`留出期入选新闻与模拟交易.csv` 保存候选动作及逐笔盈亏，`新增训练入选新闻.csv` 保存新入训练的新闻。源码 Release 可从 GitHub 下载相应标签，完整复现还需本机原数据、行情缓存、模型和实验目录。

## 策略 A 补样重训与新因子检查

新批次运行 `cycle -Stage develop` 时，程序在 `research/` 中独立保存三轮 V3 参数。原三轮 V2 继续作为对照。V3 在原有 22 个因子上增加公司公告、投资者互动披露和周末发布三项。它们仅使用当时的新闻正文与发布时间，属于待检验的候选因子。具体定义见 `configs/strategy_a_v3.json`。

每轮在训练期内滚动拟合，仅纳入预测日前已完成标注的事件。三个预测时段共用模拟账户，按扣费后的日均收益和最差 20% 交易日损失选择岭回归惩罚系数和分数分位，再用完整训练集重估权重和门槛。等权为主模型，另存概率加权、稳定性收缩两轮。新模型始终参与候选回放，账户是否启用交易单独记录。时间分割无法消除历史筛选带来的偏差。

已有本机归档时可离线复盘。以下示例的输出目录必须尚未创建。

```powershell
./run.ps1 refresh-a -SourceRun runs/20261211-incremental-cycle-01 -Output runs/研究复盘
./run.ps1 score-a -StrategyAModel runs/研究复盘/model.json -News data/news_1000.json -Output runs/研究复盘/新闻重评分.json
```

`refresh-a` 读取已完成批次和已登记行情缓存，核对原交易后另存结果。查看 `研究结果.md`、`参数对照.csv` 和 `新闻与交易变化.csv`，可分别核对账户、因子系数与逐条入选差异。三轮参数保存在 `model.json`、`model_r2.json`、`model_r3.json`，各自的滚动选参记录为 `forward_search*.json`。`factor_checks.json` 在训练期逐项去掉新因子，记录信号和风险变化。复用已查看的时期只能分析历史差异，不能充当新的独立检验。
