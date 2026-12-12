"""Company-specific economic event features; no sentiment or future prices as inputs."""
from __future__ import annotations

import re
from datetime import timedelta
from difflib import SequenceMatcher

import numpy as np

from .common import ROOT, parse_time, read_json
from .strategy_a import matching_issuers


def any_term(text, terms):
    return any(term in text for term in terms)


def disclosure_features(news, candidate):
    """Price-free disclosure cues available at the news decision time."""
    body = news['content']
    published = parse_time(news['published_at'])
    weekend = published.weekday() >= 5 or (published.weekday() == 4 and published.hour >= 15)
    announcement = re.search(re.escape(candidate['name']) + r'[^，。；：]{0,12}公告', body)
    interaction = re.search(r'互动平台|互动易|上证[eE]互动|投资者(?:关系|提问|调研)|接受调研|投资者问答|回复投资者', body)
    return {'issuer_announcement': float(bool(announcement)), 'investor_qa': float(bool(interaction)),
            'weekend_release': float(weekend)}


def pair_features(news, candidate, config, novelty=1.0):
    title, body, name = news['title'], news['content'], candidate['name']
    full = title + '。' + body
    actor = bool(re.match(r'^(?:中国)?' + re.escape(name), title))
    sentences = re.split(r'[。；;！!\n]', full)
    local = full if actor or candidate.get('indirect') else '。'.join(s for s in sentences if name in s)
    identity = any_term(full, config['identity_conflicts'].get(candidate['code'], []))
    if identity and re.search(re.escape(name) + r'[：:](公司|本公司)', title):
        identity = False
    binding = any_term(local, ['中标', '订单', '采购合同', '销售合同', '经营重大合同', '供货合同'])
    access = any_term(local, ['定点', '客户导入', '新客户', '订单', '供应商', '供应链体系'])
    seller_event = any_term(full, ['定点', '采购合同', '采购合作协议', '采购项目', '销售金额', '采购协议', '订单', '中标'])
    # A procurement headline alone cannot prove that the counterparty earns new revenue.
    customer = bool(not actor and seller_event and not candidate.get('indirect'))
    if not actor and re.search(re.escape(name) + r'(?:公告|宣布|表示|公司|：|:)?(?:已|成功|近期)?(?:获得订单|取得订单|中标)', local):
        customer = False
    supplier = bool(seller_event and (actor or access) and not customer)
    negated = any_term(local, config['negation_terms'])
    limited = any_term(local, config['limited_terms'])
    framework = any_term(local, ['战略合作', '框架协议', '合作框架', '合作备忘录', '意向协议']) and not binding
    government = any_term(full, ['市政府', '省政府', '管委会', '行动方案', '鼓励依法', '支持政策'])
    uncertainty_hits = [t for t in config['conditional_terms'] if t in local]
    if any_term(local, ['里程碑付款', '累计不超过', '尚需审批', '审批后']):
        uncertainty_hits.append('conditional_payment_or_approval')
    early = any_term(local, ['研发阶段', '研究开发', '临床试验', 'Ⅱ期', 'I期', 'II期', '客户验证', '送样', '试生产', '打样', '中试'])
    commercial = .15 if early else 0.0
    if any_term(local, ['试生产', '中试', '小批量', '定点']):
        commercial = .4
    if any_term(local, ['注册证书', '药品注册证', '量产', '投产', '批量订单', '批量生产', '生产交付', '交付及生产', '出货']):
        commercial = 1.0
    if negated:
        commercial = 0.0
    financial = any_term(local, ['净利预增', '净利润同比增长', '净利润增长', '扭亏为盈', '价格上调', '提价', '价格上涨'])
    operating = binding or access or commercial > 0 or financial
    capital = any_term(local, ['回购', '增持']) and not any_term(local, ['质押式回购', '逆回购'])
    approval = any_term(local, ['获批', '获得药物临床', '批准通知', '获得药品', '通过认证'])
    positive = bool((operating or capital or approval or framework) and not negated and not limited)
    # Explicit ratios only: a large nominal contract is not automatically material to a large issuer.
    ratios = re.findall(r'(?:占(?:本公司|公司)?(?:上年度|最近一年|年度|同期|合并口径|经审计)*[^。；%]{0,18}(?:营收|营业收入|净利润)[^。；%]{0,12}?)(\d+(?:\.\d+)?)\s*%', local)
    materiality = min(float(ratios[0]) / 20.0, 1.0) if ratios else 0.0
    quantified = bool(re.search(r'(?:金额|销售额|合同额|收入|净利润|净利)[^。；]{0,15}\d+(?:\.\d+)?\s*(?:亿元|万元|亿美元|%)', local))
    quantified = quantified or bool(re.search(r'\d+(?:\.\d+)?\s*(?:亿元|万元|亿美元).{0,6}(?:销售合同|采购合同|经营合同)', local))
    if financial and re.search(r'\d+(?:\.\d+)?%', local):
        quantified = True
    revenue = 1.0 if supplier and binding or financial else (.6 if supplier and access else (.55 if commercial >= .4 else (.25 if approval else 0.0)))
    if capital:
        revenue = max(revenue, .4)
    if customer:
        revenue = .1
    near = 1.0 if any_term(local, ['已投产', '已实现量产', '已开始批量', '已交付', '已取得批量', '已获得批量', '在手订单', '已出货', '净利润同比增长', '扭亏为盈']) else .3 if binding else .1
    if any_term(local, ['明年', '未来三年', '未来五年', '远期', '研发阶段']):
        near *= .25
    f = dict(positive_delta=float(positive), actor=float(actor), binding_order=float(binding and not negated),
             commercialization=commercial, revenue_channel=revenue, supplier_role=float(supplier),
             customer_role=float(customer), customer_access=float(access and not customer),
             quantified_business=float(quantified), relative_materiality=materiality,
             materiality_missing=float(not ratios), near_term=near, novelty=novelty,
             evidence=float(candidate.get('strength', .85)), framework_only=float(framework),
             government_scope=float(government), uncertainty=min(len(uncertainty_hits) / 3.0, 1.0),
             cash_commitment=float(any_term(local, ['拟投', '拟投资', '拟建设', '土地预购', '新建工厂'])),
             early_stage=float(early), negated=float(negated), limited_impact=float(limited),
             identity_mismatch=float(identity))
    if 'issuer_announcement' in config['factors']:
        f.update(disclosure_features(news, candidate))
    reasons = []
    if not news.get('historical_text_safe', False):
        reasons.append('正文在决策时点后修订')
    if identity:
        reasons.append('地区或集团与上市法人身份不符')
    if negated:
        reasons.append('否认、负向事件或商业化障碍')
    if limited:
        reasons.append('明确影响有限或经营没有新增变化')
    if any_term(title, config['review_terms']):
        reasons.append('行情复述、研报或日程摘要')
    if not positive:
        reasons.append('缺少可识别的新增正向经营事实')
    if customer and revenue <= .1:
        reasons.append('仅为采购客户，缺少对其新增收益的证据')
    if not actor and not candidate.get('indirect') and not customer and not re.search(re.escape(name) + r'.{0,8}(公告|宣布|中标|签署|获批|获得)', local):
        reasons.append('仅被提及，未确认该公司承担事件')
    if candidate.get('indirect'):
        if not any_term(full, ['昇腾', '鲲鹏', '海光']) or not any_term(full, ['中标', '订单', '采购', '部署', '交付', '净利润增长']):
            reasons.append('生态关联缺少产品需求或经营增量证据')
    if framework and government and not quantified:
        reasons.append('地方战略合作尚无可量化公司经营义务')
    expert = (14 * f['positive_delta'] + 8 * f['actor'] + 14 * f['binding_order'] + 10 * commercial
              + 14 * revenue + 4 * f['customer_access'] + 5 * f['quantified_business']
              + 10 * materiality + 5 * near + 8 * novelty + 8 * f['evidence']
              - 14 * f['framework_only'] - 8 * f['government_scope'] - 12 * f['uncertainty']
              - 8 * f['cash_commitment'] - 5 * f['early_stage'])
    return {'features': {k: float(f[k]) for k in config['factors']}, 'eligible': not reasons,
            'exclusion_reasons': list(dict.fromkeys(reasons)), 'expert_score': round(max(0.0, expert), 6),
            'role': 'supplier' if supplier else 'customer' if customer else 'actor' if actor else 'indirect' if candidate.get('indirect') else 'mentioned',
            'evidence_text': local[:1600], 'uncertainty_evidence': uncertainty_hits,
            'relative_materiality_evidence': ratios,
            'missing_inputs': ['历史市值、公司整体营收利润及市场一致预期未接入；不据此推断相对规模'] if not ratios else []}


def annotate_news(news, universe, relations, base_config, feature_config):
    history, result = [], []
    prepared = [{**r, '_known_at': parse_time(r['known_from'])} for r in universe]
    for row in sorted(news, key=lambda r: (r['published_at'], r['id'])):
        when = parse_time(row['published_at'])
        key = re.sub(r'[\W\d_]', '', row['title']).lower()
        recent = [r for r in history if when - timedelta(days=30) <= r['when'] <= when]
        similarity, prior = max(((SequenceMatcher(None, key, r['key']).ratio(), r) for r in recent), key=lambda v: v[0], default=(0.0, None))
        group = prior['group'] if similarity >= .82 else row['id']
        # Never use a subsequently revised old title as a historical novelty observation.
        if row.get('historical_text_safe'):
            history.append({'when': when, 'key': key, 'group': group})
        candidates = {r['code']: {'code': r['code'], 'name': r['name'], 'strength': .85,
                                  'source': row['url'], 'evidence_known_at': row['published_at']} for r in matching_issuers(row, prepared)}
        full = row['title'] + ' ' + row['content']
        for edge in relations['edges']:
            if parse_time(edge['known_from']) <= when and any_term(full, edge['subjects']) and any_term(full, edge['products']):
                candidates.setdefault(edge['code'], {**edge, 'indirect': True})
        annotated = []
        for candidate in candidates.values():
            detail = pair_features(row, candidate, feature_config, max(0.0, 1 - similarity))
            if any_term(row['title'], base_config.get('distinct_entities', {}).get(candidate['code'], [])):
                detail['eligible'] = False
                detail['exclusion_reasons'].append('新闻主体是不同的法人实体')
            if candidate['name'] in base_config.get('ambiguous_company_names', []) and not re.search(re.escape(candidate['name']) + r'[：:]', row['title']):
                detail['eligible'] = False
                detail['exclusion_reasons'].append('名称歧义未得到上市主体确认')
            annotated.append({**candidate, **detail})
        result.append({**row, 'event_group': group, 'novelty_similarity': similarity, 'candidate_audit': annotated})
    return result


def predict_candidate(candidate, model):
    x = np.array([candidate['features'][k] for k in model['features']], dtype=float)
    z = (x - np.array(model['mean'])) / np.array(model['scale'])
    return float(model['intercept'] + z @ np.array(model['weights']))


def apply_model(annotated, model, max_stocks=3):
    output = []
    for row in annotated:
        audit = []
        for c in row['candidate_audit']:
            prediction = predict_candidate(c, model)
            accepted = bool(c['eligible'] and prediction >= model['threshold'])
            # Compatibility score is a rank transformation, not an estimated probability.
            score = float(100.0 / (1.0 + np.exp(-np.clip(prediction * 20, -30, 30)))) if accepted else 0.0
            audit.append({**c, 'predicted_response_utility': prediction, 'accepted': accepted, 'score': score,
                          'path': c['role'], 'components': c['features'], 'evidence': c['evidence_text']})
        ranked = sorted([c for c in audit if c['accepted']], key=lambda c: (-c['score'], c['code']))[:max_stocks]
        output.append({**row, 'candidate_audit': audit, 'candidates': ranked,
                       'score': ranked[0]['score'] if ranked else 0.0,
                       'exclusion': '' if ranked else 'v2_no_accepted_positive_mapping'})
    return output


def score_news_v2(news, universe, relations, config, model_path):
    model = read_json(model_path)
    annotated = annotate_news(news, universe, relations, config, model['feature_config'])
    return apply_model(annotated, model, config['max_stocks_per_news'])
