"""Issuer disclosure evidence using only the current article and past news."""
from __future__ import annotations

from datetime import timedelta
from math import isfinite, log1p
import re

from ashare_event.common import parse_time
from ashare_event.v4_factors import _DASH, _NUM, _issuer_text


DESCRIPTIONS = {
    'equity_execution': '本公司股票回购或股东增持，已交易为 1，拟实施为 -0.5，仅提议为 -1，单独融资为 0',
    'holder_change': '标题明确股东增持或拟增持为 1，减持或拟减持为 -1，不含公司回购',
    'repurchase_use': '回购用于注销减资为 1，用于持股或股权激励为 -1，混合或不明为 0',
    'profit_release': '净利披露阶段，定期报告为 1，业绩快报为 0.5，预告或预计为 -1',
    'profit_floor_log': '发行人披露的本期正净利润金额下限，人民币百万元加一取自然对数，非市值',
    'sales_yoy': '业绩新闻披露的营业收入同比增减，按小数计，限于正负 1',
    'profit_driver': '净利润新闻提及经营改善为 1，提及非经常性损益影响或扣非下滑为 -1，混合为 0',
    'award_status': '明确中标、取得订单或签销售合同为 1，候选、定点或有条件为 -0.5，否认或取消为 -1',
    'award_amount_log': '明确中标或订单人民币金额下限，百万元加一取自然对数，排除联合体总额',
    'prior_topic_30d': '此前 30 日同公司同类披露为 1，标题金额、股数或百分比序列一致为 2，无匹配为 0',
}

# The two ends can have different units. A percentage, currency conversion,
# or the number of shares must never stand in for a CNY profit or order value.
_MONEY = rf'(?:人民币)?({_NUM})([亿万])?元?{_DASH}(?:人民币)?({_NUM})([亿万])元|(?:人民币)?({_NUM})([亿万]?)元'
_PROFIT = re.compile(r'净利(?:润)?(?:预计|约为|约|达到|达|为|盈利|将为|区间为|在){0,3}(?:' + _MONEY + ')')
_AWARD = re.compile(r'(?:中标(?:总金额|金额|价格|价)?|订单(?:总金额|金额)?|销售合同(?:金额)?|签[订署])'
                    r'(?:约|为|合计|达|总计|:)*(?:' + _MONEY + r')(?!/|每|一股)')
_SALES = re.compile(r'(?:营业总?收入|营收)(?:为|约为|达)?(?:人民币)?(?:' + _NUM + r'[亿万]?元(?:人民币)?)?'
                    r',?(?:同比|比上年同期|较上年同期)(增长|增加|上升|增|下降|下滑|降低|减少|降|减)'
                    r'(?:约|为)?(' + _NUM + r')%(?!点)')
_EARNINGS = re.compile(r'净利|扭亏|业绩预告|业绩快报|预盈|预亏')
_YEAR = re.compile(r'20\d\d年')
_RELEASE = re.compile(r'(?P<forecast>业绩预告|预[增盈亏减降]|预计[^。;]{0,24}(?:净利|扭亏|盈利)|净利(?:润)?预计)'
                      r'|(?P<flash>业绩快报)|(?P<report>年报|季报|(?:年度|季度)报告)')
_PERIOD = re.compile(r'前三季度|上半年|半年(?:度|报)|[一二三四1234]季(?:度|报)|全年|年度|年报')
_NON_ISSUER = re.compile(r'客户|合作方|对方|供应商|参股公司|标的公司|子公司|上年同期|去年同期|扣除|扣非')
_NON_CORE = re.compile(r'政府补助|公允价值变动|处置(?:资产|股权|收益)|非(?:经常|经营)性损益对|'
                       r'投资收益.{0,6}非经常|(?:扣非|扣除非经常性损益)[^。;]{0,50}(?:下滑|下降|减少|亏损)')
_CORE = re.compile(r'(?:销量|销售量|销售收入|订单|毛利率|主营业务|主营产品|产销量|产能利用率|产品价格|'
                   r'扣非净利|扣除非经常性损益后的净利润)[^,。;未无不没]{0,12}(?:增长|上升|增加|提高|提升|改善|上涨)')
_ACTION = re.compile(r'回购|增持|减持')
_PLAN = re.compile(r'拟|提议|建议|计划|将|预计|有望|不超过|不低于|含首次|不多于|不少于')
_TRADED = re.compile(r'(?:累计|已|首次|完成|斥资|耗资)[^,。;]{0,14}(?:回购|增持)(?!贷款|借款|计划|数量|方案)|'
                     r'(?:回购|增持)(?:了|合计|公司|本行|股份|金额|达|约|股票)*' + _NUM + r'(?:万股|亿股|%|万元|亿元)')
_ORDER = re.compile(r'中标|订单|定点|销售合同|供货合同|日常经营合同')
_DENIED = re.compile(r'(?:尚未|暂未|未能|未|没有|并无|尚无)(?:(?:收到|取得|形成|获|拿到|达成)[^,。;]{0,10}'
                     r'(?:订单|定点|销售合同|中标通知)|中标|订单)|(?:否认|取消|终止)[^,。;]{0,12}(?:中标|订单|定点|销售合同)|'
                     r'不属实|不构成实质性订单|(?:订单|合同)(?:已)?(?:取消|终止)')
_PENDING = re.compile(r'预中标|中标候选|意向|框架|(?:尚未|暂未|未能|未|拟|计划|有望|预计)'
                      r'[^,。;]{0,8}(?:签[署订约]|取得订单|获得订单|中标)|尚需.{0,8}(?:审批|批准)')
_WON = re.compile(r'中标|新签订单|(?:已获|获得|取得|拿到|收到|已签|签约|已产生)[^。;]{0,12}订单|'
                  r'订单已生效|签[署订][^。;]{0,24}(?:销售合同|供货合同|日常经营合同)')


def _log_amount(match):
    if not match:
        return 0.
    a, unit, b, unit_b, single, unit_single = match.groups()
    scale = {'': 1e-6, '万': .01, '亿': 100.}
    value = float(single) * scale[unit_single] if single else float(a) * scale[unit or unit_b]
    if b:
        value = min(value, float(b) * scale[unit_b])
    return log1p(value) if isfinite(value) else 0.


def _equity(title, text):
    if not _ACTION.search(title) or re.search(
            r'逆回购|质押|回购协议|增持评级|被动增持|不减持|[未不无](?:再|曾)?(?:回购|增持|减持)|'
            r'取消|终止|暂停|[HB]股|港元|美元|增持.{0,12}子公司', title):
        return 0, 0, 0
    holder = int('增持' in title) - int('减持' in title)
    if re.search(r'贷款|借款', title) and not re.search(r'拟.{0,20}(?:增持|回购)|已增持|已回购', title):
        return 0, 0, 0
    if holder < 0:
        return 0, holder, 0
    intent = 0
    if '回购' in title:
        retire = bool(re.search(r'注销|减少(?:公司)?注册资本', text))
        incentive = bool(re.search(r'持股计划|股权激励', text))
        intent = int(retire) - int(incentive)
    # A loan commitment, price adjustment or use change by itself is not a purchase.
    for clause in re.split('[,。;]', text):
        if not re.search(r'回购|增持', clause) or re.search(r'贷款|借款|用途|注销|否认|尚未|暂未|未能', clause):
            continue
        evidence = clause == title or re.search(r'\d日|累计|已|首次|完成|斥资|耗资', clause)
        if evidence and not _PLAN.search(clause) and _TRADED.search(clause):
            return 1, holder, intent
    stage = 0
    if re.search(r'提议|建议', title):
        stage = -1
    elif re.search(r'拟|计划', title):
        stage = -.5
    return stage, holder, intent


def _period(text):
    periods = _PERIOD.findall(text)
    if not periods:
        return None
    # e.g. “发布第三季度报告，前三季度实现营业收入…” refers to nine months.
    period = periods[-1]
    if '半年' in period:
        return 'H1'
    if period == '前三季度':
        return '9M'
    return period[0].translate(str.maketrans('一二三四', '1234')) if '季' in period else 'FY'


def _metric(pattern, title, text):
    target, years = _period(title), _YEAR.findall(title)
    period, year = None, None
    for clause in re.split('[。;]', text):
        for match in pattern.finditer(clause):
            before = clause[:match.start()]
            current = _period(before) or period
            if target and current and current != target:
                continue
            disclosed = _YEAR.findall(before)
            current_year = disclosed[-1] if disclosed else year
            if years and current_year and current_year != years[0]:
                continue
            if not _NON_ISSUER.search(before):
                return match
        period = _period(clause) or period
        dates = _YEAR.findall(clause)
        year = dates[-1] if dates else year
    return None


def _profit(title, text):
    if not _EARNINGS.search(title):
        return 0, 0., 0., 0
    # A report can recall an earlier forecast. Use the first disclosure cue.
    release = _RELEASE.search(text)
    stage = {'forecast': -1, 'flash': .5, 'report': 1}[release.lastgroup] if release else 0
    amount = _metric(_PROFIT, title, text)
    sales = _metric(_SALES, title, text)
    yoy = 0.
    if sales:
        sign = 1 if sales[1] in ('增长', '增加', '上升', '增') else -1
        yoy = sign * min(float(sales[2]) / 100, 1.)
    driver = int(bool(_CORE.search(text))) - int(bool(_NON_CORE.search(text)))
    return stage, _log_amount(amount), yoy, driver


def _award(title, text):
    if not _ORDER.search(title) or re.search(
            r'作为采购方|作为购买方|公司向.{1,15}下单|公司为买方|客户中标|向供应商采购', text):
        return 0, 0.
    if _DENIED.search(text):
        return -1, 0.
    # New, signed orders can coexist with a separate unsigned backlog.
    scope = title if '新签订单' in title else text
    if '定点' in title or _PENDING.search(scope):
        return -.5, 0.
    if not _WON.search(title):
        return 0, 0.
    shared = re.search(r'联合体|联合中标|共同中标|投标联合|美元|港元|欧元', text)
    return 1, 0. if shared else _log_amount(_AWARD.search(text))


_TOPICS = (r'回购', r'增持', r'减持', r'净利|业绩快报|业绩预告|扭亏', r'中标|订单|销售合同|供货合同',
           r'定点', r'量产|批量供货|批量交付', r'临床试验', r'药品注册|批准上市')
_FACT = re.compile(_NUM + r'(?:万元|亿元|万股|亿股|%)')


def _topic(title):
    return next((p for p in _TOPICS if re.search(p, title)), None)


def _prior(when, candidate, title, previous):
    topic = _topic(title)
    if not topic:
        return 0
    facts, score = _FACT.findall(title), 0
    for row in previous:
        published = parse_time(row['published_at'])
        if not when - timedelta(days=30) <= published < when:
            continue
        if (not row.get('historical_text_safe', True)
                or row.get('modified_at') and parse_time(row['modified_at']) >= when
                or row.get('code', candidate.get('code')) != candidate.get('code')):
            continue
        if candidate.get('code') and 'issuer_matches' in row and not any(
                issuer.get('code') == candidate['code'] for issuer in row['issuer_matches']):
            continue
        prior, _ = _issuer_text(row, candidate)
        if _topic(prior) == topic:
            if facts and facts == _FACT.findall(prior):
                return 2
            score = 1
    return score


def v6_features(article, candidate, previous=()) -> dict[str, float]:
    """Use only direct issuer news. Zero means no clear or unambiguous evidence."""
    if not article.get('historical_text_safe', True):
        raise ValueError('Revised article is not safe at the decision time')
    when = parse_time(article['published_at'])
    title, body = _issuer_text(article, candidate)
    if not title or candidate.get('route') == 'dated_relation':
        return dict.fromkeys(DESCRIPTIONS, 0.)
    text = title + '。' + body
    stage, holder, purpose = _equity(title, text)
    release, floor, sales, driver = _profit(title, text)
    status, amount = _award(title, text)
    return dict(equity_execution=float(stage), holder_change=float(holder), repurchase_use=float(purpose),
                profit_release=float(release), profit_floor_log=floor, sales_yoy=sales,
                profit_driver=float(driver), award_status=float(status), award_amount_log=amount,
                prior_topic_30d=float(_prior(when, candidate, title, previous)))
