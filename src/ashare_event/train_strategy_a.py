"""Train and audit Strategy A on the existing, fixed historical news sample."""
from __future__ import annotations

import collections
import hashlib
import math
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from .common import CHINA, ROOT, digest, read_json, write_csv, write_json
from .export_table import export_table
from .strategy_a_v2 import annotate_news, apply_model, pair_features, predict_candidate


def training_rows(selected, annotated, labels, feature_config):
    lookup = {r['id']: r for r in annotated}
    grouped = collections.defaultdict(dict)
    for label in labels:
        grouped[(label['news_id'], label['code'])][label['horizon_hours']] = label
    rows = []
    for news in selected:
        annotated_row = lookup[news['id']]
        candidates = {c['code']: c for c in annotated_row['candidate_audit']}
        for old in news['candidates']:
            window = grouped[(news['id'], old['code'])]
            if not all(h in window and window[h]['return'] is not None for h in [3, 24, 72, 168]):
                continue
            candidate = candidates.get(old['code'])
            if candidate is None:
                candidate = {**old, **pair_features(news, old, feature_config, 1 - annotated_row['novelty_similarity'])}
            returns = {str(h): window[h]['return'] for h in [3, 24, 72, 168]}
            # Natural-time endpoint changes and adverse moves are response labels, not execution profits.
            downside = max(0.0, -min(list(returns.values()) + [window[168].get('max_fall') or 0.0]))
            target = float(np.mean(list(returns.values())) - feature_config['target_downside_penalty'] * downside)
            rows.append({'news_id': news['id'], 'title': news['title'], 'published_at': news['published_at'],
                         'event_group': news['event_group'], 'split': news['split'], 'code': old['code'],
                         'name': old['name'], 'old_score': old['score'], **candidate,
                         'target': target, 'returns': returns, 'downside': downside})
    return rows


def event_weights(rows):
    counts = collections.Counter(r['news_id'] for r in rows)
    return np.array([1.0 / counts[r['news_id']] for r in rows])


def fit_ridge(rows, feature_names, alpha, sample_weights=None):
    if not rows or any(r['split'] != 'train' for r in rows):
        raise ValueError('Fitting requires training rows only')
    x = np.array([[r['features'][k] for k in feature_names] for r in rows], dtype=float)
    y = np.array([r['target'] for r in rows])
    w = event_weights(rows) if sample_weights is None else np.asarray(sample_weights, dtype=float)
    if w.shape != (len(rows),) or not np.all(np.isfinite(w) & (w > 0)):
        raise ValueError('Each training row requires a finite positive weight')
    mean = np.average(x, axis=0, weights=w)
    scale = np.sqrt(np.average((x - mean) ** 2, axis=0, weights=w))
    active = scale > 1e-9
    scale[~active] = 1.0
    z = (x - mean) / scale
    intercept = float(np.average(y, weights=w))
    # alpha is in effective-event sum-of-squares units. Constant columns get exactly zero.
    weights = np.linalg.solve(z.T @ (w[:, None] * z) + alpha * np.eye(len(feature_names)),
                              z.T @ (w * (y - intercept)))
    weights[~active] = 0.0
    return {'features': feature_names, 'mean': mean.tolist(), 'scale': scale.tolist(),
            'weights': weights.tolist(), 'intercept': intercept, 'alpha': alpha,
            'constant_in_train': [k for k, a in zip(feature_names, active) if not a]}


def bootstrap_weights(rows, model, config):
    """Training-event resampling diagnoses coefficient instability; never tunes selection."""
    grouped = collections.defaultdict(list)
    for row in rows:
        grouped[row['news_id']].append(row)
    keys = sorted(grouped)
    random = np.random.RandomState(config['seed'])
    draws = []
    for _ in range(config['bootstrap_repeats']):
        sample = []
        for index, key in enumerate(random.choice(keys, len(keys), replace=True)):
            sample.extend({**r, 'news_id': str(index)} for r in grouped[key])
        fit = fit_ridge(sample, model['features'], model['alpha'])
        # Express resampled coefficients in the original train-set standard-deviation units.
        draws.append(np.array(fit['weights']) / np.array(fit['scale']) * np.array(model['scale']))
    draws = np.array(draws)
    return {name: {'p_positive': float(np.mean(draws[:, i] > 1e-10)),
                   'p_zero': float(np.mean(abs(draws[:, i]) <= 1e-10)),
                   'lower_95': float(np.quantile(draws[:, i], .025)),
                   'upper_95': float(np.quantile(draws[:, i], .975))}
            for i, name in enumerate(model['features'])}


def rank_values(values):
    values = np.array(values)
    order = values.argsort(kind='stable')
    result = np.empty(len(values), dtype=float)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[j]] == values[order[i]]:
            j += 1
        result[order[i:j]] = (i + j - 1) / 2
        i = j
    return result


def evaluate(rows, scores, accepts, config, calibrated=True):
    if not rows:
        return {'events': 0, 'pairs': 0, 'accepted_events': 0, 'accepted_pairs': 0, 'coverage': 0.0,
                'response_utility_mean': None, 'mean_7d_return': None, 'win_rate_7d': None,
                'worst_7d_return': None, 'tail_mean_7d_return': None, 'risk_objective': None,
                'spearman_response_utility': None, 'mse_response_utility': None, 'accepted_ids': []}
    grouped = collections.defaultdict(list)
    all_groups = collections.defaultdict(list)
    for row, score, accept in zip(rows, scores, accepts):
        all_groups[row['news_id']].append(row)
        if accept:
            grouped[row['news_id']].append(row)
    chosen = [{'news_id': key, 'target': float(np.mean([r['target'] for r in values])),
               'r7': float(np.mean([r['returns']['168'] for r in values])),
               'downside': max(r['downside'] for r in values)} for key, values in sorted(grouped.items())]
    targets = [r['target'] for r in chosen]
    r7 = sorted(r['r7'] for r in chosen)
    tail = r7[:max(1, math.ceil(len(r7) * config['tail_fraction']))]
    event_mean = float(np.mean(r7)) if r7 else 0.0
    tail_mean = float(np.mean(tail)) if tail else 0.0
    actual = np.array([r['target'] for r in rows])
    prediction = np.array(scores)
    ic = None
    if np.std(prediction) > 1e-12 and np.std(actual) > 1e-12:
        ic = float(np.corrcoef(rank_values(prediction), rank_values(actual))[0, 1])
    w = event_weights(rows)
    return {'events': len(all_groups), 'pairs': len(rows), 'accepted_events': len(chosen),
            'accepted_pairs': sum(accepts), 'coverage': len(chosen) / len(all_groups),
            'response_utility_mean': float(np.mean(targets)) if targets else None,
            'mean_7d_return': event_mean if chosen else None,
            'win_rate_7d': sum(v > 0 for v in r7) / len(r7) if r7 else None,
            'worst_7d_return': min(r7) if r7 else None, 'tail_mean_7d_return': tail_mean if chosen else None,
            'risk_objective': event_mean - config['evaluation_tail_penalty'] * max(0.0, -tail_mean) if chosen else None,
            'spearman_response_utility': ic,
            'mse_response_utility': float(np.average((actual - prediction) ** 2, weights=w)) if calibrated else None,
            'accepted_ids': [r['news_id'] for r in chosen]}


def score_rows(rows, model):
    scores = [predict_candidate(r, model) for r in rows]
    accepts = [bool(r['eligible'] and score >= model['threshold']) for r, score in zip(rows, scores)]
    return scores, accepts


def percent(value):
    return '—' if value is None else '%+.2f%%' % (value * 100)


def make_report(directory, model, metrics, rows, scored):
    lines = ['# 策略 A 第二版：经营事实与公司受益路径', '',
             '继续使用原先抓取的 1000 条新闻，不追加采集。原 100 条新闻、108 个股票组合的价格标签用于本轮权重实验；其余新闻重新评分，但没有补行情，不能冒充已标注训练样本。', '',
             '保留原事件时间划分及清除边界：训练、验证、测试名单不随新分数变化。用户已查看全部涨幅并提出例子，因此本轮测试是回顾性时间留出，不能当作全新独立检验。', '',
             '本轮学习策略 A 的因子系数，策略 B 的旧结果与现金建议未被改写。评分不包含舆情、情绪、美股行情或测试时刻之后的输入。', '',
             '## 判定流程', '',
             '先判断具体上市法人及经营方向，再按公司分别描述供应商、客户、实施主体或间接联系。明确商业化障碍、否认交易、影响有限、主体不符和没有收益证据的采购方会被排除。地方战略合作没有量化经营义务也被排除；普通框架协议只作弱证据。', '',
             '“尚不具备产业化条件”不代表该公司所有业务无法盈利；它说明该项目尚无近期规模化收益依据，不能按产业化利好计分。客户定点可提高供应商的收入机会，但定点并不等于有保证的订单；采购方也不能自动获得同等利好。', '',
             '公司相对重要性优先读取新闻明确披露的合同／营收或利润比例。未接入历史市值、营收报表和一致预期，不用公司名气伪造规模比例，也无法严格测量超预期。角色不对称和阶段判断只是可解释的近似。', '',
             '## 权重训练', '',
             '22 个因子以训练集的事件权重均值和标准差标准化。每个事件总权重为 1，多股票不重复扩大事件权重。用带 L2 收缩的线性回归拟合，验证集只在预先固定的 3 个收缩参数 × 3 个筛选分位中选择。', '',
             '标签 U = 四个自然时间窗口涨幅的平均值 − max(0, 四窗口最大跌幅、七天窗口内相对新闻基准的最大下跌)。标签不代表交易净收益，也不能识别新闻的独立因果贡献。', '',
             '验证目标 = 入选事件平均七天涨幅 − 2 × 最差 20% 事件平均涨幅的亏损部分；至少需要 5 个验证事件。阈值从训练分数分位产生，测试集不参与选系数、收缩参数或阈值。', '',
             '冻结参数：alpha=%s，训练分数分位=%s，效用阈值=%.6f。' % (model['alpha'], model['selection_quantile'], model['threshold']), '',
             '验证阶段结论：%s。学习权重版本保留为研究候选，不因测试表现而替换验证选择。' % model['validation_conclusion'], '',
             '## 可比结果', '',
             '下表是新闻时点起的观测涨幅，未计费用、T+1 与进出场成交约束，不应解释为可实现盈利。V1 保留全部原样本；V2 专家规则固定 60 分；训练版使用冻结模型。覆盖率不同，须同时看入选数量。', '',
             '| 划分 | 方法 | 总事件 | 入选事件／股票组合 | 平均七天涨幅 | 七天上涨比例 | 最差事件 | 尾部均值 | 风险目标 |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for split in ['train', 'validation', 'test']:
        for name, m in metrics[split].items():
            lines.append('| %s | %s | %s | %s／%s | %s | %s | %s | %s | %s |' %
                         (split, name, m['events'], m['accepted_events'], m['accepted_pairs'], percent(m['mean_7d_return']),
                          percent(m['win_rate_7d']), percent(m['worst_7d_return']), percent(m['tail_mean_7d_return']), percent(m['risk_objective'])))
    lines.extend(['', '## 因子及学习结果', '',
                  '系数表示因子增加一个训练标准差时，预测反应效用改变多少个百分点。它是小样本条件关联，正负号不是经济学因果判断。训练内没有变化的因子不能估计，其权重固定为零；语义排除仍独立生效。', '',
                  '对训练事件固定随机种子重采样 100 次，另存系数区间和正号比例，诊断权重稳定性；它不参与选参，也不是考虑所有时间相关性的严格统计置信区间。', '',
                  '| 因子 | 解释 | 每标准差效用变化（百分点） | 重采样区间跨零 | 状态 |', '|---|---|---:|---|---|'])
    for name, weight in zip(model['features'], model['weights']):
        stability = model['weight_stability'][name]
        lines.append('| %s | %s | %+.4f | %s | %s |' % (name, model['feature_config']['factors'][name], weight * 100,
                                                    '是' if stability['lower_95'] <= 0 <= stability['upper_95'] else '否',
                                                    '训练内无变化，未估计' if name in model['constant_in_train'] else '训练拟合'))
    lines.extend(['', '## 用户案例与排除记录', '', '| 新闻 | 股票 | 角色 | 是否具备正向经营证据 | 原因或限制 |', '|---|---|---|---|---|'])
    terms = ['蔚蓝生物', '安利股份', '南京市政府', '上海临港', '航天科技集团']
    for news in scored:
        if not any(term in news['title'] for term in terms):
            continue
        for c in news['candidate_audit']:
            reason = '；'.join(c['exclusion_reasons']) or '存在收入路径；仍需核验金额、利润率与实际兑现'
            lines.append('| %s | %s | %s | %s | %s |' % (news['title'], c['name'], c['role'], '是' if c['eligible'] else '否', reason))
    lines.extend(['', '## 边界与后续因子', '',
                  '- 全窗口 V1 高分样本存在选择偏差，不能据本轮留出声称新版在全部新闻上有效。所有旧测试新闻已经被查看，新数据才可提供真正独立检验。',
                  '- 字词与句式规则仍可能误判主体、否定作用范围或买卖方向；逐条保留原文、特征、角色、缺失输入和排除理由。并未训练中文语言模型。',
                  '- 已接入的标题新颖度仅比较已采集且当时正文可用的前 30 天新闻，历史采样不全，无法证明市场首次得知。',
                  '- 未来可补的因子：历史合同额／收入／利润比例，客户收入占比，产品毛利和供需缺口，独家资格及竞争格局，订单兑现概率，历史预期差，公告前已有涨幅，同行与行业同期变化。缺数据的因子本轮不伪造。',
                  '- 当前分数是排序量，并非上涨概率。本轮没有证明实时买入后能获利，策略 B 仍需另做遵守交易规则的验证。', '',
                  '## 研究参考', '',
                  '- [Economic Links and Predictable Returns](https://www.aqr.com/Insights/Research/Journal-Article/Economic-Links-and-Predictable-Returns)：支持核验客户—供应商经济联系；原研究的市场、期限和交易方式不同，不直接作为 A 股七天有效性的证据。',
                  '- [Trade the Event](https://aclanthology.org/2021.findings-acl.186/) 与 [代码](https://github.com/Zhihan1996/TradeTheEvent)：参考企业事件分类与新闻—企业识别，不使用其美股数据或情绪模块。',
                  '- [Tetlock 旧闻研究稿](https://columbia.edu/~pt2238/papers/Tetlock_SSRN_Fit_to_Reprint.pdf)：支持区分新增事实与重复新闻；本轮采样无法完整复原全市场旧闻。', '',
                  '## 产物', '',
                  '`model.json` 保存系数、训练标准化参数、阈值和特征规则；`dataset.json` 保存 108 个有价标签组合；`scored_news.json` 保存全部 1000 条重评分及候选审计；`predictions.csv`、`factor_weights.csv`、`metrics.json` 与 `validation_search.json` 保存逐项结果；`manifest.json` 和源码快照关联运行证据。', ''])
    (directory / 'report.md').write_text('\n'.join(lines), encoding='utf-8')


def train_strategy_a(source_run=None, output=None, smoke=False):
    source = Path(source_run) if source_run else ROOT / 'runs/20261210-215347'
    directory = Path(output) if output else ROOT / 'runs' / (datetime.now(CHINA).strftime('%Y%m%d-%H%M%S') + '-strategy-a-v2')
    directory.mkdir(parents=True, exist_ok=False)
    config = read_json(ROOT / 'configs/strategy_a_v2.json')
    manifest = {'status': 'running', 'started_at': datetime.now(CHINA).isoformat(), 'source_run': str(source),
                'python': platform.python_version(), 'python_executable': sys.executable,
                'platform': platform.platform(), 'numpy': np.__version__, 'device': 'CPU', 'cost': 0,
                'mode': 'smoke' if smoke else 'full', 'config': config,
                'git_commit_before_run': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=str(ROOT), text=True).strip(),
                'test_status': 'retrospective temporal holdout; already inspected by user', 'network_calls': 0}
    write_json(directory / 'manifest.json', manifest)
    try:
        news = read_json(ROOT / 'data/news_1000.json')['news']
        selected = read_json(source / 'selected_news.json')
        audit_path = ROOT / 'runs/20261211-publication-baseline/publication_baseline_review.json'
        audit = read_json(audit_path)
        if audit['checks']['source_run'].replace('\\', '/').lower() != str(source.resolve()).replace('\\', '/').lower():
            raise ValueError('Baseline label audit belongs to another source run')
        universe = read_json(source / 'historical_universe.json')
        relations = read_json(source / 'relations_snapshot.json')
        base_config = read_json(ROOT / 'configs/default.json')
        manifest.update(news_hash=digest(news), selected_hash=digest(selected),
                        universe_hash=digest(universe), relations_hash=digest(relations),
                        base_config_hash=digest(base_config), baseline_audit_hash=digest(audit))
        annotated = annotate_news(news, universe, relations, base_config, config)
        rows = training_rows(selected, annotated, audit['labels'], config)
        write_json(directory / 'dataset.json', rows)
        splits = {s: [r for r in rows if r['split'] == s] for s in ['train', 'validation', 'test', 'purged']}
        if smoke:
            splits = {s: r[:12] if s == 'train' else r if s == 'validation' else [] for s, r in splits.items()}
        for s in ['train', 'validation']:
            if not splits[s]:
                raise ValueError('Empty ' + s)
        # Shared event identities cannot appear across the fitted/selected/evaluated sets.
        ids = {s: {r['event_group'] for r in v} for s, v in splits.items() if s != 'purged'}
        assert not (ids['train'] & ids['validation'] or ids['train'] & ids['test'] or ids['validation'] & ids['test'])
        feature_names = list(config['factors'])
        searches, candidates = [], []
        for alpha in config['ridge_alphas']:
            fitted = fit_ridge(splits['train'], feature_names, alpha)
            train_scores = [predict_candidate(r, fitted) for r in splits['train'] if r['eligible']]
            for q in config['selection_quantiles']:
                threshold = float(np.quantile(train_scores, q))
                model = {**fitted, 'threshold': threshold, 'selection_quantile': q, 'feature_config': config}
                scores, accepted = score_rows(splits['validation'], model)
                metric = evaluate(splits['validation'], scores, accepted, config)
                record = {'alpha': alpha, 'selection_quantile': q, 'threshold': threshold, 'validation': metric}
                searches.append(record)
                if metric['accepted_events'] >= config['minimum_validation_events']:
                    candidates.append((metric['risk_objective'], -metric['mse_response_utility'], -alpha, -q, model))
        write_json(directory / 'validation_search.json', searches)
        if not candidates:
            raise ValueError('No candidate has minimum validation coverage; inspect validation_search.json')
        model = max(candidates, key=lambda v: v[:4])[-1]
        val_scores, val_accepts = score_rows(splits['validation'], model)
        learned_validation = evaluate(splits['validation'], val_scores, val_accepts, config)
        expert_validation = evaluate(splits['validation'], [r['expert_score'] for r in splits['validation']],
                                     [r['eligible'] and r['expert_score'] >= 60 for r in splits['validation']], config, calibrated=False)
        validation_objectives = [m['risk_objective'] for m in [learned_validation, expert_validation]
                                 if m['risk_objective'] is not None]
        model['validation_conclusion'] = ('两种新版筛选的验证风险目标均未通过零收益门槛'
                                          if max(validation_objectives) <= 0 else '至少一个新版筛选的验证风险目标为正') + '，继续研究，未获实盘验证'
        if expert_validation['risk_objective'] is not None and expert_validation['risk_objective'] > learned_validation['risk_objective']:
            model['validation_conclusion'] += '；学习权重未优于固定专家规则'
        model['weight_stability'] = bootstrap_weights(splits['train'], model, config)
        model.update(version=config['version'], target='mean_endpoint_return_minus_max_adverse',
                     training_ids=sorted(ids['train']), validation_ids=sorted(ids['validation']),
                     source_selected_hash=digest(selected), feature_input='publication-time text and dated business edges only',
                     source_universe_hash=digest(universe), source_relations_hash=digest(relations),
                     forecast_scope='conditional on V1 selected historical sample', live_deployment='not_validated')
        # Persist the frozen selection before any test-set metrics are computed.
        write_json(directory / 'model.json', model)
        reloaded = read_json(directory / 'model.json')
        for row in rows:
            assert predict_candidate(row, reloaded) == predict_candidate(row, model)
        metrics, predictions = {}, []
        for split in ['train', 'validation', 'test']:
            part = splits[split]
            scores, accepts = score_rows(part, reloaded)
            metrics[split] = {
                'V1原规则': evaluate(part, [r['old_score'] for r in part], [True] * len(part), config, calibrated=False),
                'V2专家规则': evaluate(part, [r['expert_score'] for r in part], [r['eligible'] and r['expert_score'] >= 60 for r in part], config, calibrated=False),
                'V2学习权重': evaluate(part, scores, accepts, config)}
            for row, prediction, accepted in zip(part, scores, accepts):
                predictions.append({**{k: row[k] for k in ['news_id', 'title', 'code', 'name', 'split', 'target', 'returns', 'eligible', 'role', 'exclusion_reasons', 'features']},
                                    'prediction': prediction, 'accepted': accepted})
        scored = apply_model(annotated, reloaded)
        write_json(directory / 'scored_news.json', scored)
        write_json(directory / 'metrics.json', metrics)
        write_csv(directory / 'predictions.csv', predictions)
        write_csv(directory / 'factor_weights.csv', [{'factor': k, 'description': config['factors'][k], 'weight_per_train_sd': w,
                                                       'train_mean': m, 'train_sd': sd, 'estimated': k not in model['constant_in_train'], **model['weight_stability'][k]}
                                                      for k, w, m, sd in zip(feature_names, model['weights'], model['mean'], model['scale'])])
        make_report(directory, model, metrics, rows, scored)
        table = export_table()
        manifest.update(status='complete', finished_at=datetime.now(CHINA).isoformat(), news_count=len(news),
                        labelled_pairs=len(rows), split_pair_counts={s: len(r) for s, r in splits.items()},
                        split_event_counts={s: len({r['news_id'] for r in v}) for s, v in splits.items()},
                        baseline_audit_hash=digest(audit), selected_hash=digest(selected), news_hash=digest(news),
                        model_hash=digest(model), reload_verified=True, table_path=str(table),
                        rescored_accepted_events=sum(bool(r['candidates']) for r in scored),
                        semantic_eligible_events=sum(any(c['eligible'] for c in r['candidate_audit']) for r in scored),
                        git_dirty_before_run=bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=str(ROOT), text=True)))
        print('COMPLETE', directory, flush=True)
        print('SPLITS', manifest['split_event_counts'], flush=True)
        print('VALIDATION', metrics['validation']['V2学习权重'], flush=True)
        print('TEST', metrics['test']['V2学习权重'], flush=True)
    except Exception as exc:
        manifest.update(status='failed', finished_at=datetime.now(CHINA).isoformat(), error=str(exc))
        raise
    finally:
        snapshot = directory / 'source_snapshot'
        snapshot.mkdir()
        paths = list((ROOT / 'src/ashare_event').glob('*.py')) + [ROOT / 'configs/strategy_a_v2.json', ROOT / 'run.ps1']
        manifest['source_hashes'] = {}
        for path in paths:
            raw = path.read_bytes()
            manifest['source_hashes'][str(path.relative_to(ROOT))] = hashlib.sha256(raw).hexdigest()
            (snapshot / path.name).write_bytes(raw)
        write_json(directory / 'manifest.json', manifest)
    return directory
