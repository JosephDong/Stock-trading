"""Supplement to the locked single-sentence rule, developed on the early text audit.

This diagnostic asks if a documented issuer statement carries through the next
two sentences. It must never be merged into the original rule's results.
"""
import re

from scripts.v9_delivery import (ACTION, AMOUNT, COMMENT, CUSTOMER, DENIAL, FUTURE,
                                 OTHER, PRODUCT, attribution)

SOURCE = (r'(?:今日|近日|昨日|\d+月\d+日)?(?:在|于)?(?:接受)?'
          r'(?:机构调研|业绩说明会|投资者调研|投资者关系活动|互动平台|互动易|上证[eE]互动)'
          r'(?:上|中|时)?(?:称|透露|表示|回复|介绍)')
BREAK = re.compile(r'另据|资料显示|记者(?:从|获悉)|据悉|公告称|人士(?:透露|指出)|消息称|第三方|外界|研究员|'
                   r'其他公司|供应商|合作伙伴|子公司|集团旗下|同行|客户方面|下游厂商|客户自身|业内|(?:指出|称|表示)[，,]')
UNBOUND = re.compile(r'(?:科技|实业|集团|股份|有限责任公司|有限公司|企业|客户)(?:目前|现已|已|实现|开始|将|率先|也|成功)*$')


def extended(e, issuer):
    why, base = attribution(e,issuer)
    if base or why not in ('source_missing','unclear_subject','non_realized'):
        return why,base
    title,name,code = e['title'],issuer['name'],issuer['code']
    if not re.match(re.escape(name)+r'[:：]',title) or COMMENT.search(title):
        return 'title_not_issuer',None
    text = re.sub(r'^\s*【[^】]*】','',e['content'])
    source = re.search(re.escape(name)+SOURCE,text)
    if not source or DENIAL.search(text):
        return 'no_clear_source',None
    sentences = re.split(r'[。；;\n！？]',text[source.end():].strip('，,:： '))[:3]
    others = [x['name'] for x in e['issuer_matches'] if x['code']!=code and len(x['name'])>=3]
    for i,sentence in enumerate(sentences):
        if BREAK.search(sentence) or any(x in sentence for x in others):
            return 'subject_changed',None
        if not i:  # keep the original requirement for same-sentence claims
            continue
        hit = ACTION.search(sentence)
        if not hit:
            continue
        prefix = sentence[:hit.start()]
        if (FUTURE.search(prefix) or OTHER.search(sentence[:hit.end()]) or
                UNBOUND.search(prefix.replace(name,'')) or prefix.endswith(('将','可','未','能','欲','拟')) or
                re.match(r'条件|能力|前景|意向|准备|计划|预计|目标|商|方|链',sentence[hit.end():])):
            continue
        if not ('公司' in prefix or name in prefix or (hit.lastgroup=='bulk' and '批量' in title
                and any(w in title and w in hit[0] for w in ('交付','出货','供应','供货')))):
            continue
        product,customer,amount=PRODUCT.search(sentence),CUSTOMER.search(sentence),AMOUNT.search(sentence)
        return 'attributed_context',dict(code=code,name=name,source='earlier_statement',
                   evidence=sentence,source_text=source[0],sentence_distance=i,milestone=hit.lastgroup,
                   product=(product[1] or product[0]) if product else None,
                   customer=(customer[1] or customer[2]) if customer else None,
                   amount=amount[0] if amount else None)
    return 'no_attributable_followup',None
