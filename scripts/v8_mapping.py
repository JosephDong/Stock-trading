"""Price-free issuer matching. The caller enforces calendar and observation cutoffs.

evidence labels attribution in the supplied text, never independent verification.
intraday_route='legacy' means an eligible direct V4 pair survived the same guards.
"""
import re

from ashare_event.common import parse_time
from ashare_event.strategy_a_v2 import pair_features
from ashare_event.v4_data import map_event


_CHATTER = re.compile(
    r'股价|股指|股市|沪指|港股|美股|异动|拉升|跳水|涨跌|[涨跌](?:超|逾|幅|停|近|\d)|'
    r'反弹|大[涨跌]|冲高|走[强高低]|市值|板块|成交[额量]|盘前|早评|午评|收评|复盘|涨价|价格上涨|商品价格|'
    r'机构调研纪要|[早晚]间公告|公告(?:速递|精选|一览)|研报|评级|交易提示|价格上调|提价|报价')
_DENIAL = re.compile(
    r'辟谣|不实|否认|传闻|传言|网传|据悉|据传|不涉及|终止|取消|尚无|暂无|没有|'
    r'不属实|(?:事实|实际情况)不符|不符合(?:事实|实际情况)|仅(?:为|是)假设|'
    r'(?:有待|尚待|未经|未(?:得到|获)?|无法)(?:核实|确认|证实)|'
    r'未(?:曾|能|获|有|签|收|通过|完成|实现|达|形成|开始|中标|投产|量产|交付)|'
    r'无.{0,12}(?:订单|交付|合作)|中标候选|预中标|意向订单|订单取消|订单减少|尚未|未获批|已撤回|并非|洽谈')
_FUTURE = re.compile(r'拟|或将|计划|意向|预计|有望|将|可能|明年|未来|预期|争取|目标|力争|待批准|待审批')
_FINANCE = re.compile(r'净利(?:润)?.{0,18}(?:增长|增幅|预增|同比增|同比上升|扭亏)|扭亏为盈|增持|回购')
_FINANCE_ACTION = re.compile(r'净利|盈利|扭亏|增持|回购')
_NUMBER = re.compile(r'\d[\d.,]*(?:%|％|倍|[亿万]?(?:元|股))')
_ORDER = re.compile(
    r'中标|(?:获[得取]?|取得|收到|签下|拿下|签订|签署|形成).{0,20}(?:订单|定点|销售合同|供货合同)|'
    r'订单已(?:排入|签订)|签订.{0,12}重大合同')
_DELIVERY = re.compile(
    r'(?:批量|顺利|成功|完成|已).{0,10}(?:供应|供货|出货|交付)(?!能力|商|链|计划|意向|准备|条件)|量产(?:上市|应用)|'
    r'(?:投入|实现|正式|顺利|成功|已).{0,5}(?:量产|投产)(?!能力|条件|准备|计划|意向)|量产.{0,8}配套|'
    r'通过.{0,10}(?:客户|用户)验收|客户验收通过|已投入生产')
_APPROVAL = re.compile(
    r'获(?:批|准).{0,15}(?:上市|注册|生产|临床)|(?:上市|注册|生产|临床(?:试验)?)获批|'
    r'(?:取得|收到|获得|获发|获).{0,20}(?:注册证|批准通知书|上市许可)|批准.{0,20}上市')
_QA = r'互动平台|互动易|上证[eE]互动|投资者(?:关系|提问|调研|问答)|回复投资者|(?:接受)?机构.{0,3}调研'
_CHANNEL = r'(?:官微|公众号|官网|官方微信)(?:消息|发布|披露)?'
_AFFILIATE = re.compile(
    r'(?:旗下(?:的)?(?:控股|全资)?(?:子公司)?|子公司)\s*'
    r'([\w·-]{0,20}?)(?=获|中标|通过|完成|签[订署下]|取得|收到|拿下|实现|成功|首台|首批|已|正式|批量|投入)')
_OTHER_ACTOR = re.compile(
    r'合作方|供应商|采购方|客户(?!验收)|母公司|参股公司|控股股东|子公司|旗下|'
    r'(?:科技|集团|股份|实业|有限公司|企业)(?:近日|已|成功|宣布|正式|预计|拟|计划)*$')


def _claims(body, name, affiliate):
    """Keep the source and its first factual clause together, including ownership."""
    issuer = re.escape(name)
    owner = (issuer + r'(?:公告(?:称)?[，,](?:本)?公司)?(?:的|旗下|间接)*(?:控股|全资)子公司'
             + '(' + re.escape(affiliate[1]) + ')') if affiliate else None
    speaker = issuer + r'(?:近日|今日|昨日|日前|近期|\d{1,2}月\d{1,2}日)?(?:在|于|通过)?'
    sources = (
        ('investor_briefing', speaker + r'[^，。；]{0,8}业绩说明会(?:上|中)?(?:表示|称|透露)'),
        ('investor_qa', speaker + r'(?:' + _QA + r')[^，。；]{0,8}?(?:表示|称|透露|回复)'),
        ('announcement', issuer + r'(?:近日|今日|发布|晚间|午间)*(?:公告|披露)(?:称)?'),
        ('issuer', issuer + r'(?:' + _CHANNEL + r'|宣布|发布消息|消息)'),
        ('reporter', r'记者.{0,8}从' + issuer + r'(?:处|方面)?获悉|' + issuer + r'向.{0,10}记者表示'),
    )
    for sentence in re.split(r'[。；;！？!?\n]', body):
        if name not in sentence:
            continue
        owned = re.search(owner, sentence) if owner else None
        if owner and not owned:
            continue
        if owned:
            # A short title name may be expanded in the body. A cited subsidiary
            # channel must name that same controlled company, not a third party.
            channel = re.search(r'据([\w·-]{2,20}?)' + _CHANNEL, sentence)
            direct = re.match(r'[\w·-]{0,10}?' + _CHANNEL, sentence[owned.end():])
            if direct and not _OTHER_ACTOR.search(direct[0]):
                yield 'issuer', _clause(sentence[owned.end() + direct.end():])
                continue
            if (channel and channel.end() <= owned.start()
                    and (channel[1] == name or sentence.startswith(channel[1], owned.start(1)))):
                yield 'issuer', _clause(sentence[owned.end():])
                continue
        else:
            regulator = re.search(r'(?:国家药监局|国家药品监督管理局|FDA|药品监督管理局)(?:正式)?'
                                  r'(?=批准' + issuer + r')', sentence)
            if regulator:
                yield 'regulator', _clause(sentence[regulator.end():])
                continue
        for evidence, pattern in sources:
            source = re.search(pattern, sentence)
            if source and (not owned or source.end() <= owned.end()):
                yield evidence, _clause(sentence[owned.end() if owned else source.end():])
                break


def _clause(text):
    return re.split(r'[，：:]|(?<!\d),|,(?!\d)', text.lstrip(' ，,：:“"'), maxsplit=1)[0]


def _route(headline, body, evidence, subsidiary, legacy, name, others):
    def other_actor(prefix):
        prefix = prefix.replace(name, '')
        return _OTHER_ACTOR.search(prefix) or any(n in prefix for n in others)

    finance, statement = _FINANCE.search(headline), _FINANCE_ACTION.search(body)
    if (legacy and finance and statement and _NUMBER.search(headline)
            and not re.search(r'贷款|承诺函|质押|逆回购|注销|提议|建议|减持|下滑|亏损|下调|同比下降', headline + body)
            and (evidence == 'announcement' or not _FUTURE.search(headline))):
        action = finance[0] if finance[0] in ('增持', '回购') else 'earnings'
        fact = statement[0] if statement[0] in ('增持', '回购') else 'earnings'
        actor = body[:statement.start()]
        if action == '增持' and '控股股东' in headline:
            actor = actor.replace('控股股东', '')
        if action == fact and not other_actor(actor):
            return 'legacy'
    if re.search(r'合作方|供应商中标|向.{0,12}采购|采购方|客户中标|客户获|供应商获|授予.{0,10}订单|参股|母公司|控股股东', headline):
        return None
    for event, route in ((_APPROVAL, 'regulatory'), (_ORDER, 'commercial'), (_DELIVERY, 'commercial')):
        hit = event.search(headline)
        if not hit or _FUTURE.search(headline[:hit.end()]):
            continue
        if route == 'regulatory' and evidence not in ('announcement', 'regulator', 'issuer'):
            continue
        action = event.search(body)
        if not action or _FUTURE.search(body[:action.end()]):
            continue
        # A customer receiving an order is different from an order from a customer.
        if other_actor(body[:action.start()]) or (not subsidiary and other_actor(headline[:hit.start()])):
            continue
        return 'legacy' if legacy else 'subsidiary' if subsidiary else route
    return None


def map_intraday(article, base, feature_config, edges):
    """Return direct, point-in-time pairs. A theme or dated relation alone is insufficient."""
    title, full = article['title'], article['title'] + ' ' + article['content']
    if (not article['historical_text_safe'] or _CHATTER.search(title) or _DENIAL.search(full)
            or any(w in full[:140] for w in base['excluded_news_terms'])
            or any(w in title for w in feature_config['review_terms'])):
        return []
    pub = parse_time(article['published_at'])
    matches = [c for c in article['issuer_matches'] if parse_time(c['known_from']) <= pub]
    head = re.sub(r'^财联社\d{1,2}月\d{1,2}日电[，,]\s*', '', title)
    actors = [c for c in matches if head.startswith(c['name'])]
    if len(actors) != 1:
        return []
    c = actors[0]
    name, code = c['name'], c['code']
    rest = head[len(name):]
    if (len(name) < 3 or sum(x['code'] == code for x in matches) != 1
            or (name in base['ambiguous_company_names'] and not rest.startswith(('：', ':')))
            or any(x['code'] != code and x['name'] not in base['ambiguous_company_names']
                   and re.search(re.escape(x['name']) + r'(?:已|成功|宣布)?(?:中标|获|签订|取得|完成|通过)', rest)
                   for x in matches)
            or any(w in full for w in base.get('distinct_entities', {}).get(code, []))
            or any(w in full for w in feature_config['identity_conflicts'].get(code, []))
            or re.match(r'(?:集团|协会|行业协会|联合会|控股股东|母公司|(?:工业|行业).{0,4}协会)', rest)):
        return []
    body = re.sub(r'^\s*[【\[].*?[】\]]', '', article['content'])
    # CLS often inserts a ticker between issuer name and source verb.
    # Only remove a ticker that matches both the name and dated issuer code.
    market, number = code.split('.')
    body = re.sub(re.escape(name) + r'[（(]' + re.escape(number)
                  + r'(?:\.' + re.escape(market) + r')?[）)]', lambda _: name, body, flags=re.I)
    subsidiary = bool(re.search(r'子公司|旗下', rest))
    affiliate = _AFFILIATE.search(rest)
    if subsidiary and (not affiliate or re.search(r'客户|供应商|合作方|采购方|参股', affiliate[1])):
        return []
    others = {x['name'] for x in matches if x['code'] != code and x['name'] not in base['ambiguous_company_names']}
    old = next((r for r in map_event({**article, 'issuer_matches': matches}, base, feature_config, edges)
                if r['code'] == code and r['route'] == 'direct'), None)
    legacy = bool(old and old['eligible'])
    for evidence, claim in _claims(body, name, affiliate):
        route = _route(rest, claim, evidence, subsidiary, legacy, name, others)
        if route:
            break
    else:
        return []
    if not legacy:
        info = pair_features(article, c, feature_config, 1 - article['novelty_similarity'])
        if any(info['features'][k] for k in ('negated', 'limited_impact', 'identity_mismatch', 'customer_role')):
            return []
        old = dict(code=code, name=name, known_from=c['known_from'], features=info['features'],
                   role=info['role'], expert_score=info['expert_score'], eligible=True,
                   v3_eligible=bool(old and old['v3_eligible']), route='direct')
    return [{**old, 'intraday_route': route, 'evidence': evidence}]

