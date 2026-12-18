"""One pre-scheduled history page per session. The API response can span earlier days."""
import random
from collections import Counter
from datetime import datetime

from .common import CHINA, ROOT, digest, parse_time, read_json, write_json
from .news import fetch_page


def schedule(days, config):
    times = config['anchors']
    rng = random.Random(config['seed'])
    pool = []
    for day in sorted(set(days)):
        if not pool:
            pool = list(times)
            rng.shuffle(pool)
        yield parse_time(day + 'T' + pool.pop())


def collect():
    config = read_json(ROOT / 'configs/research_v4.json')
    base = read_json(ROOT / 'configs/default.json')
    calendar = ROOT / 'data/raw/market/calendar/2023-11-28_2026-01-20.json'
    if not calendar.is_file():
        from .market import MarketClient
        client = MarketClient()
        try:
            client.cached('calendar', calendar.stem, 'query_trade_dates', start_date='2023-11-28', end_date='2026-01-20')
        finally:
            client.close()
    days = [r['calendar_date'] for r in read_json(calendar)['rows'] if r['is_trading_day'] == '1'
            and base['start'][:10] <= r['calendar_date'] <= base['end'][:10]]
    plan = list(schedule(days, config))
    path = ROOT / 'data/batches/v4_schedule.json'
    dest = ROOT / 'data/raw/v4_bulletins'
    expected = {'schedule': [t.isoformat() for t in plan], 'page_size': config['page_size'],
                'calendar': digest(days), 'seed': config['seed']}
    if path.exists() and read_json(path)['plan'] != expected:
        raise ValueError('A different acquisition plan already exists')
    counts, errors, ids = Counter(), [], set()
    def save():
        write_json(path, {'plan': expected, 'unique_ids': len(ids), 'counts': dict(counts),
                          'errors': errors, 'updated_at': datetime.now(CHINA).isoformat()})
    save()
    for i, anchor in enumerate(plan, 1):
        try:
            raw = fetch_page(int(anchor.timestamp()), config['page_size'], base, cache_dir=dest)
            counts['received'] += len(raw)
            counts['empty_pages'] += int(not raw)
            counts['pages'] += 1
            ids.update(str(r['id']) for r in raw)
        except RuntimeError as exc:
            errors.append([anchor.isoformat(), str(exc)])
            if len(errors) >= 5:
                save()
                raise
        if i % 50 == 0 or i == len(plan):
            save()
            print(i, '/', len(plan), len(ids), 'unique', dict(counts), flush=True)


if __name__ == '__main__':
    collect()
