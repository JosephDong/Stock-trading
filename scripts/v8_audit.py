"""Offline reconciliation of the V8 timeline, fitted inputs, receipts and news inventory."""
from collections import Counter
from datetime import timedelta

from ashare_event.common import digest, parse_time, read_json, write_csv
from ashare_event.incremental_cycle import account_audit, fingerprint
from ashare_event.v4_news import load_news
from scripts.v8_cycle import check, lock
from scripts.v8_data import BATCH, OUT, PLAN, SPLITS, access, bounds, inputs, verify
from scripts.v8_training import refit


def same(path, data):
    if digest(read_json(path)) != digest(data):
        raise ValueError('Unreproduced result '+path.name)


def check_time(event, record, slow, fills):
    pub, at = map(parse_time,(event['published_at'],event['anchor']))
    decision = pub + timedelta(minutes=180) if slow else at + timedelta(minutes=5)
    if record['source_published_at'] != event['published_at'] or record['anchor'] != event['anchor']:
        raise ValueError('Mismatched source and archive timestamps')
    if (not pub <= at <= decision or parse_time(record['entry_order_at']) < decision or
            parse_time(record['entry_at']) - parse_time(record['entry_order_at']) != timedelta(minutes=5)):
        raise ValueError('Decision, observation or order clock violated')
    if record['status']=='closed' and len(fills)!=record['exit_fills']:
        raise ValueError('Missing sell fill')
    for fill in fills:
        if parse_time(fill['order_at']).date() <= parse_time(record['entry_at']).date():
            raise ValueError('T+1 violated')


def vector_change(before, after):
    def coefficients(m):
        return {k:w/s for k,w,s in zip(m['features'],m['weights'],m['scale'])}
    old, new = coefficients(before), coefficients(after)
    return [dict(因子=k, 原系数=old.get(k), 新系数=new.get(k), 系数变化=new.get(k,0.)-old.get(k,0.))
            for k in sorted(set(old) | set(new))]


def validate(split):
    folder = OUT/split
    receipt = read_json(folder/'receipt.json')
    for key, expected in receipt['files'].items():
        if fingerprint(folder/(key+'.json')) != expected:
            raise PermissionError('Stage receipt mismatch '+split+' '+key)
    state = access(split)
    if state != read_json(folder/'access.json')['state'] or state != read_json(folder/'market.json')['state']:
        raise ValueError('Market access gate mismatch')
    events = {e['id']:e for e in inputs(split)}
    expected = {(uid,c['code']) for uid,e in events.items() for c in e['candidates']}
    rows = read_json(folder/'labels.json')
    if {(r['news_id'],r['code']) for r in rows} != expected or len(rows) != len(expected):
        raise ValueError('Target set differs from full admitted news')
    for r in rows:
        e = events[r['news_id']]
        if e['anchor'] != r['published_at'] or e['published_at'] != r['source_published_at']:
            raise ValueError('Wrong label observation time')
        if r['status'] == 'mature' and parse_time(r['observed_until']) >= bounds(split)[1]:
            raise ValueError('Outcome crosses period')
    if split != 'train':
        same(folder/'models.json',refit(split))
        orders = {}
        for name in PLAN['models']:
            for suffix in ('','_stress'):
                key = name+suffix
                account = read_json(folder/(key+'.json'))
                account_audit(account)
                if account['metrics'] != receipt['metrics'][key]:
                    raise ValueError('Account differs from result table')
                orders[key] = account['selected']
                if suffix and orders[key] != orders[name]:
                    raise ValueError('Stress modified signals')
                for t in account['trades']:
                    if [t['news_id'], t['code']] not in orders[key]:
                        raise ValueError('Trade without signal')
                    fills = [r for r in account['ledger'] if r['action']=='sell'
                             and r['news_id']==t['news_id'] and r['code']==t['code']]
                    check_time(events[t['news_id']], t, name.endswith('_slow'), fills)
        if any(orders[k+'_fast'] != orders[k+'_slow'] for k in ('old','all')):
            raise ValueError('Entry time comparison changed signals')
    return receipt['metrics'], rows


def inventory(labels):
    news = {e['id']:e for e in load_news(BATCH)}
    rows = []
    for a in read_json(OUT/'mapping.json'):
        e = news[a['id']]
        lag = (parse_time(a['anchor'])-parse_time(e['published_at'])).total_seconds()/60
        names = {m['code']:m['name'] for m in e['issuer_matches']}
        for code in sorted(set(a['legacy']+a['direct'])):
            r = labels.get((e['id'],code))
            if bool(r) == a['reserve']:
                raise ValueError('Reserve/label contradiction')
            r = r or {}
            rows.append(dict(新闻名称=e['title'], 来源=e['source'], 新闻出现时间=e['published_at'],
                  采样时间=a['anchor'], 采样滞后分钟=round(lag,2), 股票名称=r.get('name',names.get(code,'')),
                  股票代码=code, 新闻编号=e['id'], 分段=a['split'], 旧筛选=code in a['legacy'],
                  严格主体=code in a['direct'], 状态=r.get('status','预留结算'),
                  单独模拟=r.get('label_status'), 单独买入=r.get('label_entry_at'), 单独卖出=r.get('label_exit_at'),
                  单独投入元=r.get('entry_cash'), 单独投入收益率=r.get('deployed_return'),
                  单独重亏=r.get('severe'), 惩罚后训练目标=r.get('target'), 链接=e.get('url')))
    return rows


def main():
    verify()
    lock()
    labels, reviews, changes = {}, {}, []
    for split in SPLITS:
        metrics, outcomes = validate(split)
        labels.update({(r['news_id'],r['code']):r for r in outcomes})
        if split in PLAN['review']:
            reviews[split] = check(metrics)
        if split != 'train':
            models = read_json(OUT/split/'models.json')
            for old,new in [('old','pooled'),('pooled','clock')]:
                changes.extend(dict(分段=split,参照=old,方案=new,**r) for r in vector_change(models[old],models[new]))
    same(OUT/'decision.json',dict(by_split=reviews,passed=all(all(d.values()) for d in reviews.values())))
    same(OUT/'next_models.json',refit('next'))
    rows = inventory(labels)
    write_csv(OUT/'全部候选及单独模拟标签.csv',rows)
    write_csv(OUT/'因子权重变化.csv',changes)
    print('Verified all fitted vintages and ledgers', len(rows), dict(Counter(r['状态'] for r in rows)))


if __name__ == '__main__':
    main()
