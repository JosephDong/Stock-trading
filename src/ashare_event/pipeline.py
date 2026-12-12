from __future__ import annotations

import argparse
import collections
import importlib.metadata
import platform
import hashlib
import subprocess
import sys
from datetime import datetime

from .backtest import learn, recommend, simulate
from .common import CHINA, ROOT, digest, log_event, read_json, write_csv, write_json
from .labels import build_samples
from .market import MarketClient
from .news import collect
from .strategy_a import score_news, select_and_split


def environment():
    packages = {}
    for package in ["requests", "baostock", "pandas", "numpy"]:
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = "not installed"
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), stderr=subprocess.DEVNULL).decode().strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        revision = "uncommitted"
    source_hashes = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted((ROOT / "src").rglob("*.py"))}
    return {"python": sys.version, "executable": sys.executable, "platform": platform.platform(), "packages": packages, "git_commit": revision, "source_hashes": source_hashes}


def percent(value):
    return "缺失" if value is None else "%.2f%%" % (value * 100)


def write_report(directory, config, news, scored, selected, labels, coverage, model, report, baseline):
    lines = ["# A 股新闻事件交易模型首次试验", "", "## 数据与方法", "",
             "新闻窗口为 %s 至 %s，来源为财联社历史电报，行情为 BaoStock 五分钟与日线。" % (config["start"], config["end"]),
             "", "采集 %s 条白名单新闻，严格历史正文可用 %s 条，有正向上市公司映射 %s 条，最终选取 %s 个去重事件。" % (len(news), sum(row["historical_text_safe"] for row in news), sum(row["score"] > 0 for row in scored), len(selected)),
             "", "划分为 " + json_counts(collections.Counter(row["split"] for row in selected)) + "。价格覆盖为 " + json_counts(collections.Counter(row["status"] for row in coverage)) + "。",
             "", "全窗口高分筛选形成固定研究样本，策略 B 的测试结果反映该样本上的条件表现。各事件使用独立 1 万元模拟资金，收益在事件层面统计。",
             "", "## 冻结策略", "", "建议动作为 " + ("保持现金" if model["decision"] == "cash" else "按冻结规则交易") + "。",
             "", "候选中的获选规则为消息后等待 %s 分钟，实际成交后最长持有 %s 个自然日，止盈 %s，止损 %s。" % (model["rule"]["entry_minutes"], model["rule"]["holding_days"], "未设置" if model["rule"]["take_profit"] is None else percent(model["rule"]["take_profit"]), "未设置" if model["rule"]["stop_loss"] is None else percent(model["rule"]["stop_loss"])),
             "", "规则以最差 20% 事件平均亏损作为风险项，风险惩罚系数为 " + str(config["risk_penalty"]) + "。",
             "", "| 数据划分 | 可评价事件 | 成交事件 | 平均净收益 | 最差事件 | 尾部平均收益 | 风险惩罚后目标 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for split in ["train", "validation", "test"]:
        result = report[split]
        lines.append("| %s | %s | %s | %s | %s | %s | %s |" % (split, result.get("completed_events", 0), result.get("filled_events", 0), percent(result.get("mean_net_return")), percent(result.get("worst_return")), percent(result.get("tail_mean_return")), percent(result.get("objective"))))
    lines.extend(["", "以上是候选获选规则的事件级表现。若模型选择保持现金，部署动作的收益为零，仍保留候选表现用于诊断。",
                  "", "## 价格反应", "", "| 自然小时窗口 | 新闻—股票标签数 | 上涨比例 | 平均价格涨幅 |", "|---|---:|---:|---:|"])
    for hours in config["horizons_hours"]:
        window = [row for row in labels if row["horizon_hours"] == hours and row["return"] is not None]
        lines.append("| %s | %s | %s | %s |" % (hours, len(window), percent(sum(row["rose"] for row in window) / len(window)) if window else "缺失", percent(sum(row["return"] for row in window) / len(window)) if window else "缺失"))
    lines.extend(["", "价格反应表按新闻—股票对描述，包含训练、验证及测试样本，用于历史走势概览。策略选择只使用训练和验证数据。",
                  "", "## 假设与实际限制", "",
                  "- 规则 A 使用固定词表、同句公司识别和三条有历史来源的业务关系边，仍可能误判商业方向或漏掉隐含供应链。逐条依据保存在 scored_news.json。",
                  "- 历史正文在决策时刻之后修订的消息排除严格回放。首次公开时间仅代表可观察来源，默认处理延迟为五分钟。",
                  "- 五分钟时间戳已按区间结束处理。目标时刻休市则使用后续可观测价格，窗口内最高价仅用于描述。",
                  "- 交易触发使用已完成区间，下一可交易区间尝试成交。T+1、跳空和涨跌停会使实际亏损超过止损阈值。成交与排队采用保守近似。",
                  "- 入场委托从目标之后首个交易所开市时点起，最多等待 " + str(config["entry_expiry_hours"]) + " 个自然小时。个股停牌不会延长消息的入场有效期。",
                  "- 佣金率 %.4f、最低佣金 %.2f 元、卖出印花税 %.4f、双边过户费 %.5f、单边滑点 %.4f，均可配置。" % (config["commission_rate"], config["minimum_commission"], config["sell_stamp_duty"], config["transfer_fee_rate"], config["slippage"]),
                  "- 公司行为采用复权总回报近似，未逐项重建现金分红到账与股份变动。每次下单按照预算及申报单位取整，未成交资金保留。",
                  "- 小样本尾部指标由少量事件构成。缺失行情、未完成交易和实际划分数量必须与 coverage.csv、event_results.csv 核对。",
                  "- 首版上市公司识别覆盖沪深 A 股。证券清单按历史日期查询，名称字段的完整更名历史仍需核验。新股前五个交易日与复权因子变化日保守暂停成交模拟。",
                  "", "## 文件", "", "- news_1000.json 位于 data 目录，包含新闻和月度采样明细。",
                  "- scored_news.json、selected_news.json、price_labels.csv 保存评分、关联股票与价格路径摘要。",
                  "- training_rules.json、validation_rules.json、model.json、metrics.json 保存选参及冻结结果。",
                  "- trades.csv、event_results.csv、recommendations.json、coverage.csv 保存每笔交易与建议。",
                  "- manifest.json 关联环境、配置、代码版本与数据指纹。"])
    (directory / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def json_counts(counter):
    return "，".join(str(key) + " " + str(value) for key, value in sorted(counter.items()))


def run(config, limit=None):
    if not config["commission_includes_exchange_fees"]:
        raise ValueError("This version requires commission_includes_exchange_fees=true; all-in broker commission is configured explicitly")
    directory = ROOT / "runs" / datetime.now(CHINA).strftime("%Y%m%d-%H%M%S")
    directory.mkdir(parents=True)
    manifest = {"status": "running", "started_at": datetime.now(CHINA).isoformat(), "environment": environment(), "config": config, "config_hash": digest(config)}
    write_json(directory / "manifest.json", manifest)
    client = MarketClient()
    try:
        news = collect(config, limit)
        universe = client.universe()
        write_json(directory / "historical_universe.json", universe)
        relations = read_json(ROOT / "configs/relations.json")
        write_json(directory / "relations_snapshot.json", relations)
        scored = score_news(news, universe, relations, config)
        write_json(directory / "scored_news.json", scored)
        selected = select_and_split(scored, min(config["selected_count"], len(news)), max_hours=(config["market_buffer_days"] + 1) * 24)
        # All available exit observations, including delayed exits, precede the next split.
        if len(selected) < min(config["selected_count"], len(news)):
            raise RuntimeError("Only %s eligible independent events; inspect scored_news.json before changing whitelist" % len(selected))
        write_json(directory / "selected_news.json", selected)
        samples, labels, coverage = build_samples(selected, client, config)
        write_csv(directory / "price_labels.csv", labels)
        write_csv(directory / "coverage.csv", coverage)
        model, training, validation, trades, events, report, baseline = learn(samples, config)
        model["data_hash"] = digest(selected)
        model["relations_hash"] = digest(relations)
        write_json(directory / "training_rules.json", training)
        write_json(directory / "validation_rules.json", validation)
        write_json(directory / "model.json", model)
        reloaded = read_json(directory / "model.json")
        suggestions = [recommend(row, reloaded) for row in selected]
        if suggestions != [recommend(row, model) for row in selected]:
            raise AssertionError("Model reload changed recommendations")
        write_json(directory / "recommendations.json", suggestions)
        write_csv(directory / "trades.csv", trades)
        write_csv(directory / "event_results.csv", events)
        write_json(directory / "metrics.json", {"selected_rule": report, "earliest_entry_hold_3days": baseline, "deployed_action": model["decision"], "cash_baseline": 0})
        write_report(directory, config, news, scored, selected, labels, coverage, model, report, baseline)
        manifest.update(status="complete", finished_at=datetime.now(CHINA).isoformat(), news_count=len(news), selected_count=len(selected), usable_pairs=len(samples), data_hash=digest(news), selected_hash=digest(selected), model_hash=digest(model), reload_verified=True)
        print("COMPLETE", directory, flush=True)
        print("DECISION", model["decision"], "TEST", report["test"], flush=True)
    except Exception as exc:
        manifest.update(status="failed", finished_at=datetime.now(CHINA).isoformat(), error=str(exc))
        log_event(directory / "errors.jsonl", error=str(exc))
        raise
    finally:
        manifest["market_cache_hashes"] = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(client.used_files) if path.exists()}
        manifest["news_raw_cache_hashes"] = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted((ROOT / "data/raw/news").glob("*.json"))}
        write_json(directory / "manifest.json", manifest)
        client.close()
    return directory


def main():
    parser = argparse.ArgumentParser(description="A-share news event research")
    parser.add_argument("command", choices=["collect", "run", "recommend", "train-a", "score-a", "export-table", "evaluate-short", "train-a-executable", "refresh-a"])
    parser.add_argument("--config", default=str(ROOT / "configs/default.json"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--model")
    parser.add_argument("--news")
    parser.add_argument("--strategy-a-model")
    parser.add_argument("--source-run")
    parser.add_argument("--output")
    parser.add_argument("--smoke", action="store_true")
    arguments = parser.parse_args()
    config = read_json(arguments.config)
    if arguments.strategy_a_model:
        config['strategy_a_model'] = arguments.strategy_a_model
    if arguments.command == 'refresh-a':
        from pathlib import Path
        from .research_a import replay_research
        source = Path(arguments.source_run) if arguments.source_run else ROOT / 'runs/20261211-incremental-cycle-01'
        destination = Path(arguments.output) if arguments.output else ROOT / 'runs' / (datetime.now(CHINA).strftime('%Y%m%d-%H%M%S') + '-research-a-v3')
        print(replay_research(source, destination))
    elif arguments.command == 'train-a-executable':
        from .train_executable_a import run as train_executable
        print(train_executable(arguments.output, arguments.smoke))
    elif arguments.command == 'evaluate-short':
        from .short_windows import run_short_windows
        print(run_short_windows(arguments.output, arguments.smoke))
    elif arguments.command == 'export-table':
        from pathlib import Path
        from .export_table import export_table
        print(export_table(output=Path(arguments.output) if arguments.output else None))
    elif arguments.command == 'train-a':
        from .train_strategy_a import train_strategy_a
        train_strategy_a(arguments.source_run, arguments.output, arguments.smoke)
    elif arguments.command == 'score-a':
        from .strategy_a_v2 import score_news_v2
        if not arguments.strategy_a_model or not arguments.news or not arguments.output:
            parser.error('score-a requires --strategy-a-model, --news and --output')
        rows = read_json(arguments.news)
        rows = rows.get('news', rows) if isinstance(rows, dict) else rows
        source = ROOT / 'runs/20261210-215347' if not arguments.source_run else arguments.source_run
        from pathlib import Path
        scored = score_news_v2(rows, read_json(Path(source) / 'historical_universe.json'),
                               read_json(Path(source) / 'relations_snapshot.json'), config, arguments.strategy_a_model)
        write_json(arguments.output, scored)
        print('SCORED', len(scored))
    elif arguments.command == "collect":
        rows = collect(config, arguments.limit)
        print("COLLECTED", len(rows), flush=True)
    elif arguments.command == "recommend":
        if not arguments.model or not arguments.news:
            parser.error("recommend requires --model and --news")
        rows = read_json(arguments.news)
        rows = rows.get("news", rows) if isinstance(rows, dict) else rows
        model = read_json(arguments.model)
        for row in rows:
            print(recommend(row, model))
    else:
        run(config, arguments.limit)
