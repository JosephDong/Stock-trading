"""Acquire an additional chronological sample. No prices or returns are loaded here."""
from collections import Counter
from datetime import datetime

from .common import CHINA, ROOT, parse_time, read_json, write_json
from .market import MarketClient
from .news import fetch_page
from .v4_collect import schedule
from .v4_data import CFG, POOL, EXTRA
from .v4_news import prepare_rows, load_news, _write_lines, sha


def prepare():
    if (EXTRA / 'manifest.json').exists():
        return len(load_news(EXTRA))
    cfg = read_json(CFG)
    base = {**read_json(ROOT/'configs/default.json'), 'start': cfg['extra_start'], 'end':cfg['extra_news_end']}
    client = MarketClient()
    universe = []
    try:
        dates = client.cached('calendar','2025-12-01_2026-06-30','query_trade_dates',
                              start_date='2025-12-01',end_date='2026-06-30')
        for day in cfg['extra_issuer_snapshots']:
            issuers = client.cached('universe',day,'query_all_stock',day=day)
            universe.extend({'code': r['code'],'name':r['code_name'],'known_from':day+'T00:00:00+08:00'}
                            for r in issuers if r['code'].startswith(('sh.600','sh.601','sh.603','sh.605','sh.688',
                              'sz.000','sz.001','sz.002','sz.003','sz.300','sz.301')))
    finally:
        client.close()
    days = [r['calendar_date'] for r in dates if r['is_trading_day']=='1' and base['start'] <= r['calendar_date'] <= base['end'][:10]]
    times = sorted(list(schedule(days,cfg)) + [parse_time(d+'T'+cfg['extra_intraday']) for d in days])
    if len(days)<85 or len(universe)<9000 or len(set(times))!=len(times):
        raise ValueError('Incomplete calendar, symbol history or duplicate schedule')
    path = ROOT / 'data/raw/v4_forward'
    extra = []
    sources = list(client.used_files) + [POOL/'news.jsonl',CFG]
    for i, moment in enumerate(times,1):
        cursor = int(moment.timestamp())
        extra.extend(fetch_page(cursor,cfg['page_size'],base,cache_dir=path))
        sources.append(path / ('%d_%d.json'%(cursor,cfg['page_size'])))
        if i%50==0:
            print('extra dates',i,len(times),flush=True)
    old = load_news(POOL)
    prior = {'screened_ids': {r['id'] for r in old}, 'screened_hashes':{r['content_hash'] for r in old}}
    history = [r for r in old if r['published_at'][:10] >= '2025-12-01']
    audit = []
    events = prepare_rows(extra,universe,base,read_json(ROOT/'configs/incremental_cycle.json'),prior,history,audit)
    if not events or len(events)+len(audit) != len(extra):
        raise ValueError('Inconsistent supplemental news count')
    for r in events:
        r['split']='forward'
    EXTRA.mkdir(parents=True,exist_ok=False)
    _write_lines(EXTRA/'news.jsonl',events)
    _write_lines(EXTRA/'exclusions.jsonl',audit)
    write_json(EXTRA/'manifest.json',{'status':'complete','completed':datetime.now(CHINA).isoformat(),
               'news_sha256':sha(EXTRA/'news.jsonl'), 'schedule':[m.isoformat() for m in times],
               'source':'财联社历史电报，每个交易日定时样本与盘中样本各一页',
               'raw':len(extra),'retained':len(events),'reasons':dict(Counter(r['reason'] for r in audit)),
               'pages':len(times),'inputs':{p.relative_to(ROOT).as_posix():sha(p) for p in sources}})
    return len(load_news(EXTRA))


if __name__ == '__main__':
    print(prepare())
