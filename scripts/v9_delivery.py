"""Evidence and attribution for completed deliveries. This module reads no prices."""
import re
from datetime import timedelta

from ashare_event.common import parse_time


COMMENT = re.compile(r'行情|涨停|跌停|震荡|领涨|板块|概念股|盘中拉升|开盘|涨超|跌超|异动|研报|强烈推荐|发布的?数据显示')
DENIAL = re.compile(r'尚未|并未|未曾|未能|没有|并无|无此|否认|辟谣|传言|传闻|不实|不属实|未供货|未交付|未实现|尚无|暂无|'
                    r'尚不|未形成|不涉及|网传|不符|取消|暂停|终止|停止|未确认|有待核实|澄清|未量产|未经证实|未向')
FUTURE = re.compile(r'预计|预期|计划|拟|即将|将于|将向|或将|可能|有望|待|目标|争取|力争|若|假设|有能力|可实现|'
                    r'明年|下一步|届时|未来|尚需|有条件|此前|去年|曾经|回顾|上年|早在|如果|将实现|将完成|可批量')
ACTION = re.compile(r'(?P<bulk>(?:(?:已经?|实现了?|进入|开始|正式|成功|完成|持续|稳定|顺利|小|大)*批量|规模化)'
                    r'(?:向[^，。；]{1,12})?(?:供货|供应|交付|出货))'
                    r'|(?P<single>(?:已经?|顺利|成功|正式|完成了?|实现了?)(?:向[^，。；]{1,16})?'
                    r'(?:交付|供货|出货)|供货(?:已经?|正式)?落地|交付(?:已)?完成|交付(?:给)?客户后)')
OTHER = re.compile(r'采购自|向(?:本)?公司(?:交付|供货)|由供应商|客户(?:已|完成|实现|正在)|供应商(?:已|完成|实现)|'
                   r'合作方|参股|控股股东|母公司|购买|获供货|从.{1,14}采购|收到.{0,14}(?:产品|设备)|'
                   r'购买方|作为买方|被交付|转述|业内人士|据报道|另据|其他企业')
RAW_CODE = re.compile(r'[（(](\d{6})(?:\.([A-Za-z]{2}))?[）)]')
AMOUNT = re.compile(r'\d+(?:\.\d+)?(?:亿|万)?(?:美元|欧元|元)')
PRODUCT = re.compile(r'(?<![A-Za-z0-9])(?=[A-Za-z0-9-]{0,20}\d)(?=[A-Za-z0-9-]{0,20}[A-Za-z])'
                     r'[A-Za-z0-9-]{2,18}(?:钢|芯片|组件|设备|材料|电池|模组|产品|型)?'
                     r'|[A-Za-z]{2,10}-[A-Za-z]{1,6}\s+[A-Za-z0-9]{2,16}'
                     r'|[“《]([^“”《》]{2,30})[”》]')
CUSTOMER = re.compile(r'(?:向|交付给|供应给)([^，。；]{2,15}?)(?=批量|供货|交付|供应|客户|提供)'
                      r'|成为([^，。；]{2,16}?(?:公司|集团|汽车))(?=[^，。；]{0,16}(?:供货商|供应商))')


def _sources(sentence, issuer):
    name = re.escape(issuer)
    speaker = name + r'(?:近日|日前|今日|昨日|\d+月\d+日)?'
    options = [
        ('announcement',speaker+r'(?:午间|晚间|发布)?(?:公告|披露)(?:称)?'),
        ('official',r'(?:据)?'+speaker+r'(?:官微|官方微信|公众号|官网)(?:\d+月\d+日)?(?:消息|披露|发布|称)?'),
        ('reporter',r'记者(?:今日|独家)?从'+name+r'(?:方面|处)?获悉'),
        ('investor',speaker+r'(?:在|通过|于)?(?:互动平台|互动易|上证[eE]互动|业绩说明会|投资者关系活动|接受机构调研)'
                    r'(?:中|上|时)?(?:表示|透露|称|回复)'),
        ('statement',speaker+r'(?:宣布|向记者表示|向财联社记者表示|回应称|表示)')]
    for source, pattern in options:
        hit = re.search(pattern,sentence)
        if hit:
            yield source, sentence[hit.end():].lstrip(' ：:，,称')


def attribution(e, issuer):
    """Single-pair diagnostic. A match asserts what the text says, not a verified sale."""
    pub = parse_time(e['published_at'])
    if not e.get('historical_text_safe') or parse_time(issuer['known_from']) > pub:
        return 'unavailable', None
    name, code, title = issuer['name'], issuer['code'], e['title']
    if len(name)<3 or COMMENT.search(title):
        return 'commentary', None
    if DENIAL.search(title):
        return 'denied', None
    body = re.sub(r'^\s*【[^】]*】','',e['content'])
    if not ACTION.search(body):
        return 'no_delivery', None
    ticker = RAW_CODE.search(body,body.find(name)+len(name)) if name in body else None
    if ticker and body[:ticker.start()].endswith(name):
        if (code.split('.')[1]!=ticker[1] or ticker[2] and ticker[2].lower()!=code.split('.')[0]):
            return 'ticker_mismatch',None
        body = body[:ticker.start()]+body[ticker.end():]
    if re.search(re.escape(name)+r'(?:间市场|行业协会|集团公司|资产管理公司|资产公司|证券分析师)',title+body):
        return 'prefix_collision',None
    others = [a['name'] for a in e['issuer_matches'] if a['code']!=code and a['name']!=name]
    if re.search(r'澄清|不属实|否认|与事实不符|传闻|辟谣|并非事实|未获证实',body):
        return 'denied', None
    reason = 'source_missing'
    for sentence in re.split('[。！？；;\n]',body):
        if not ACTION.search(sentence) or name not in sentence:
            continue
        for source, statement in _sources(sentence,name):
            hit = ACTION.search(statement)
            if not hit:
                continue
            prefix = statement[:hit.start()]
            if (DENIAL.search(statement) or FUTURE.search(prefix) or prefix.endswith(('将','可','未','能','欲','拟','有望'))
                    or re.match(r'能力|条件|可能|准备|计划|目标|前景|意向|的说法|的传言|商|方|链|权',statement[hit.end():])):
                reason = 'non_realized'
                continue
            actor = prefix.split('，')[-1]
            affiliate = None
            if re.search(r'子公司|旗下',title+prefix):
                affiliate = re.search(r'(?:控股|全资)子公司([\w·]{2,20}?)(?=已|正式|实现|开始|完成|成功|批量|于|向)',statement)
                if not affiliate or affiliate[1] not in title:
                    reason = 'subsidiary_unconfirmed'
                    continue
                actor = actor.replace(affiliate[1],'')
            if (OTHER.search(statement[:hit.end()]) or
                    any(n in actor and not re.search(r'向'+re.escape(n),actor) for n in others) or
                    re.search(r'(?:科技|集团|股份|实业|银行|有限公司)(?:已|正式|成功|开始|实现)*$', actor.replace(name,''))):
                reason = 'other_actor'
                continue
            if '，' in prefix and not (name in prefix or '公司' in actor or
                    re.search(r'客户|产品|设备|组件|材料|品种',actor) or PRODUCT.search(actor)):
                reason = 'unclear_subject'
                continue
            product = PRODUCT.search(statement)
            client = CUSTOMER.search(statement)
            amount = AMOUNT.search(statement)
            return 'confirmed',dict(code=code,name=name,source=source,evidence=statement,
                    milestone=hit.lastgroup,product=(product[1] or product[0]) if product else None,
                    customer=(client[1] or client[2]) if client else None,amount=amount[0] if amount else None)
    return reason,None


class PriorDeliveries:
    """Process confirmed pairs in order of first observation. No future text enters the decision."""
    def __init__(self):
        self.seen = {}
        self.last = None

    def accept(self, uid, anchor, claim):
        at = parse_time(anchor)
        if self.last and at < self.last:
            raise ValueError('Delivery records are out of observation order')
        self.last = at
        if not claim.get('product'):
            return uid
        product = re.sub(r'[\s-]+','',claim['product']).upper()
        key = claim['code'],product,claim['milestone']
        history = self.seen.setdefault(key,[])
        history[:] = [(t,n,a) for t,n,a in history if at - t <= timedelta(hours=72)]
        value = claim.get('amount')
        for _,n,a in history:
            if not value or a == value:
                return n
        history.append((at,uid,value))
        return uid
