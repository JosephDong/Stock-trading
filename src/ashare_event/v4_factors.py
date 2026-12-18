"""Point-in-time A-share features. No outcome, price after publication or fitted state."""
from __future__ import annotations

from datetime import timedelta
from math import isfinite, log1p, prod
import re
from statistics import pstdev
from unicodedata import normalize

from .common import parse_time


GROUPS = {
    'earnings': ['profit_yoy_floor', 'profit_yoy_missing', 'profit_forecast'],
    'commitment': ['order_revenue_ratio', 'order_revenue_missing', 'buying_days', 'buying_days_missing'],
    'delivery': ['confirmed_delivery', 'pending_execution', 'cashflow_warning'],
    'history': ['issuer_news_30d', 'issuer_repeat_30d'],
    'market': ['last_change', 'momentum_5d', 'returns_5d_missing', 'volatility_10d',
               'volatility_10d_missing', 'turnover_log_5d', 'turnover_surge', 'turnover_5d_missing'],
}
DESCRIPTIONS = {
    'profit_yoy_floor': '公司净利润同比变动的保守端，按小数计，上下限为正负 5',
    'profit_yoy_missing': '无可核对的公司净利润同比百分比',
    'profit_forecast': '净利变动数字来自预告或预计',
    'order_revenue_ratio': '明确披露的订单或中标金额占公司营收比，按小数计，上限为 3',
    'order_revenue_missing': '无明确的订单对本公司营收占比',
    'buying_days': '拟回购或增持的人民币金额下限除以前 5 个交易日日均成交额，上限为 10',
    'buying_days_missing': '缺少回购或增持的金额下限或日均成交额',
    'confirmed_delivery': '已获正式中标通知、订单、签约或实际量产交付的明确证据',
    'pending_execution': '预中标、待签约审批、提议或将来才具备量产条件',
    'cashflow_warning': '尚无销售收入、业绩贡献不足或公司风险提示',
    'issuer_news_30d': '样本内同股此前 30 个自然日新闻篇数加一取自然对数',
    'issuer_repeat_30d': '同股此前 30 个自然日标题去掉公司名后的最高双字组相似度',
    'last_change': '发布日之前最后一个有效交易日涨跌幅，按小数计，需有 5 日记录',
    'momentum_5d': '发布日之前 5 个有效交易日复合涨跌幅，按小数计',
    'returns_5d_missing': '缺少 5 个有效交易日的涨跌幅',
    'volatility_10d': '发布日之前 10 个有效交易日涨跌幅的总体标准差，按小数计',
    'volatility_10d_missing': '缺少 10 个有效交易日的涨跌幅',
    'turnover_log_5d': '发布日之前 5 个有效交易日日均成交额，以亿元为单位加一取自然对数',
    'turnover_surge': '前一有效交易日成交额相对前 5 个有效交易日日均成交额的增幅',
    'turnover_5d_missing': '缺少 5 个有效交易日的成交额',
}

# Only take percentages attached to net profit. A revenue growth rate elsewhere
# in a report, or an unrelated dividend per share, must not fill this field.
_NUM = r'\d+(?:\.\d+)?'
_DASH = r'(?:至|到|[-~—–])'
_PROFIT = re.compile(
    rf'净利(?:润)?(?:为|约为|约|达|为人民币)?(?:{_NUM}(?:亿|万)?元?(?:{_DASH}{_NUM}(?:亿|万)?元?)?)?'
    rf'(?:人民币)?[,、]?(?:预计)?(?:较上年同期|同比|比上年同期)?(?:预计|预)?(增长|增加|上升|增|下降|减少|下滑|降低|降|减)'
    rf'(?:约|为)?({_NUM})(?:%?{_DASH}({_NUM}))?%(?!点)'
)
_ORDER_RATIO = re.compile(
    rf'(?:中标|订单|合同|服务费|签约|签订金额|公司承担的工程量)[^。;,%]{{0,24}}(?:,约?)?占(?:本公司|公司|我司)?'
    rf'(?:中国会计准则下)?(?:(?:20\d{{2}}|上|本|上一)年(?:度)?|最近一年|最近一期|最近一个会计年度|'
    rf'经审计(?:的)?|合并口径|年度|的){{0,5}}'
    rf'(?:营业总收入|营业收入|主营业务收入|营收)的?(?:比例|比重)?(?:为|约为|约)?({_NUM})%'
)
_AMOUNT = rf'({_NUM})(万元|亿元|万|亿)?(?:{_DASH}({_NUM})(万元|亿元)|(?<=元))'
_PLAN = r'(?:拟|提议|计划)(?:以|合计|再次|继续|使用|自有资金|人民币|不低于|不少于|至少)*'
_BUYING = (
    re.compile(_PLAN + r'(?:回购|增持)(?:公司|股票|股份|金额|为|合计|人民币|不低于|不少于|至少)*' + _AMOUNT),
    re.compile(_PLAN + _AMOUNT + r'(?:的|自有资金|人民币|再次|继续)*(?:回购|增持)'),
)
_PENDING = re.compile(r'预中标|中标候选人|尚(?:未|需|待).{0,8}(?:签约|签署|签订|审批|批准|量产)|'
                      r'提议.{0,22}(?:增持|回购)|(?:预计|计划|有望|力争).{0,16}(?:量产|交付|投产)')
_DELIVERED = re.compile(r'(?:收到|取得|获得).{0,30}中标通知书|'
                        r'(?:已经|已|正式|近日)(?:经|成功|开始|实现|进入|稳定|批量|大批量|正式|完成)*'
                        r'(?:供货|出货|交付|量产|投产|取得.{0,8}订单|获.{0,8}订单|签[署订].{0,20}合同)|'
                        r'(?:中标价|中标金额)(?:合计|总计|约|为)*\d')
_WARNING = re.compile(r'异常波动公告|风险提示公告|(?:尚未|未能|未|无|没有|尚无).{0,7}(?:销售收入|业务收入|产生收入|'
                      r'贡献收入|形成收入|形成销售|实现销售|确认收入|大批量交付)|(?:业绩|收入|营收|利润|销售).{0,9}'
                      r'(?:较小|很小|较低|微小|不确定|无重大影响|不构成影响)|无重大影响|无实质性影响')
_LOSS = re.compile(r'净亏损|净利(?:润)?(?:预计)?亏损|同比转亏|预亏|由盈转亏')


def _clean(text):
    text = normalize('NFKC', text or '')
    return re.sub(r'\s+|(?<=\d),(?=\d{3}(?!\d))', '', text)


def _issuer_text(news, candidate):
    """Attribute first-person amounts only to an unambiguous issuer."""
    title, body, name = (_clean(x) for x in (news.get('title'), news.get('content'), candidate['name']))
    if not name or candidate.get('role') in ('customer', 'indirect') or candidate.get('indirect'):
        return '', ''
    body = re.sub(r'^【[^】]*】', '', body)
    if title.startswith(name + ':'):
        return title[len(name) + 1:], body
    # Allow a direct disclosure with no colon. Do not assign a named partner's
    # numbers or a multi-company news digest to a second issuer.
    if ':' not in title and re.match(re.escape(name) + r'(?:公告|发布|披露|表示|中标|签订|签署)', title):
        return title[len(name):], body
    return '', ''


def _buying_floor(text):
    for clause in re.split(r'[。;!]', text):
        if re.search(r'逆回购|借款|贷款|质押|终止|暂停|取消|不再|港元|美元|[Hh]股|减持', clause):
            continue
        match = _BUYING[0].search(clause) or _BUYING[1].search(clause)
        if not match:
            continue
        a, unit, b, unit_b = match.groups()
        units = {'万': 1e4, '亿': 1e8}
        amount = float(a) * units[(unit or unit_b)[0]]
        if b:
            amount = min(amount, float(b) * units[unit_b[0]])
        if amount > 0 and isfinite(amount):
            return amount
    return None


def _event(news, candidate, turnover):
    title, body = _issuer_text(news, candidate)
    text = title + '。' + body
    profit = _PROFIT.search(text)
    floor = None
    if profit:
        sign = 1 if profit[1] in ('增', '增长', '增加', '上升') else -1
        floor = max(-5., min(5., min(sign * float(n) / 100 for n in profit.groups()[1:] if n)))
    ratio = _ORDER_RATIO.search(text) if not re.search(r'终止|取消|未中标|未签订', title) else None
    amount = _buying_floor(title) or _buying_floor(body)
    days = min(amount / turnover, 10.) if amount and turnover else None
    confirmed = any(_DELIVERED.search(c) and not re.search(
        r'尚未|暂未|并未|未收|未获|否认|不属实|预计|拟|有望|尚需|预中标|候选人|终止|取消|框架|未能|尚无|无法|没有', c)
                    for c in re.split(r'[。;,!]', text))
    return {'profit_yoy_floor': floor or 0., 'profit_yoy_missing': floor is None,
            'profit_forecast': bool(profit and re.search(r'预计|预告|预增|预降|预减', text[:profit.end()])),
            'order_revenue_ratio': min(float(ratio[1]) / 100, 3.) if ratio else 0.,
            'order_revenue_missing': ratio is None, 'buying_days': days or 0., 'buying_days_missing': days is None,
            'confirmed_delivery': confirmed, 'pending_execution': bool(_PENDING.search(text)),
            'cashflow_warning': bool(_WARNING.search(text) or _LOSS.search(title))}


def _history(news, candidate, when, history):
    def pairs(row):
        text = _clean(row.get('title')).replace(_clean(candidate['name']), '')
        text = re.sub(r'[\W\d_]', '', text).lower()
        return set(zip(text, text[1:]))

    current = pairs(news)
    similarity, count = 0., 0
    for previous in history:
        published = parse_time(previous['published_at'])
        if published >= when or previous.get('code', candidate['code']) != candidate['code']:
            raise ValueError('History must refer to this stock and strictly earlier news')
        if (published < when - timedelta(days=30) or not previous.get('historical_text_safe', True)
                or previous.get('modified_at') and parse_time(previous['modified_at']) >= when):
            continue
        other = pairs(previous)
        if current and other:
            similarity = max(similarity, len(current & other) / len(current | other))
        count += 1
    return {'issuer_news_30d': log1p(count), 'issuer_repeat_30d': similarity}


def _number(value):
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if isfinite(value) else None


def _change(row):
    pct = _number(row.get('pctChg'))
    if pct is not None:
        return pct / 100 if pct > -100 else None
    previous, close = _number(row.get('preclose')), _number(row.get('close'))
    if previous and previous > 0 and close and close > 0:
        return close / previous - 1
    return None


def _market(past_daily, code, when):
    days = []
    previous = None
    for row in past_daily:
        day = parse_time(row['date']).date()
        if day >= when.date() or previous and day <= previous:
            raise ValueError('Daily dates must increase strictly and precede the local publication day')
        previous = day
        if row.get('code', code) != code or str(row.get('adjustflag', '3')) != '3':
            raise ValueError('Use unadjusted daily rows for this stock only')
        if str(row.get('tradestatus', '1')) != '0' and _number(row.get('volume')) != 0:
            days.append(row)
    changes = [_change(row) for row in days[-10:]]
    amounts = [_number(row.get('amount')) for row in days[-5:]]
    valid_5 = len(changes) >= 5 and None not in changes[-5:]
    valid_10 = len(changes) == 10 and None not in changes
    turnover = sum(amounts) / 5 if len(amounts) == 5 and all(a and a > 0 for a in amounts) else None
    return {'last_change': changes[-1] if valid_5 else 0.,
            'momentum_5d': prod(1 + r for r in changes[-5:]) - 1 if valid_5 else 0.,
            'returns_5d_missing': not valid_5, 'volatility_10d': pstdev(changes) if valid_10 else 0.,
            'volatility_10d_missing': not valid_10, 'turnover_log_5d': log1p(turnover / 1e8) if turnover else 0.,
            'turnover_surge': amounts[-1] / turnover - 1 if turnover else 0.,
            'turnover_5d_missing': turnover is None}, turnover


def v4_features(news, candidate, past_daily, history=()) -> dict[str, float]:
    """Return only V4 additions. Use raw, ascending daily rows and earlier same-stock news."""
    if not news.get('historical_text_safe', True):
        raise ValueError('Revised current article is not safe at the decision time')
    when = parse_time(news['published_at'])
    market, turnover = _market(past_daily, candidate['code'], when)
    result = {**_event(news, candidate, turnover), **_history(news, candidate, when, history), **market}
    return {name: float(value) for name, value in result.items()}
