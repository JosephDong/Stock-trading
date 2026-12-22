"""Bounded market-data access for the incremental experiment."""
from datetime import time, timedelta
from hashlib import sha256

from .common import ROOT, parse_time
from .labels import news_baseline
from .market import MarketClient, adjusted_bars


_BAR = timedelta(minutes=5)
_SESSION_STARTS = frozenset(time(minute // 60, minute % 60)
                            for opening in (9 * 60 + 30, 13 * 60)
                            for minute in range(opening, opening + 120, 5))


def _session_bars(rows):
    """Keep one observation per regular five-minute slot, including the closing auction.

    Filter before adjustment, coverage checks and volume caps so a post-close
    print can neither replace a missing slot nor size the next opening order.
    """
    slots = {}
    for row in rows:
        start = row['start']
        if start.time() not in _SESSION_STARTS or row['end'] - start != _BAR:
            continue
        if start in slots and slots[start] != row:
            raise ValueError('Conflicting five-minute observations at ' + start.isoformat())
        slots[start] = row
    return [slots[start] for start in sorted(slots)]


class SplitMarketClient(MarketClient):
    def __init__(self, end_exclusive, cache_manifest=None):
        super().__init__()
        self.end_exclusive = end_exclusive.date().isoformat()
        self.requests = 0
        self.cache_manifest = cache_manifest

    def cached(self, category, key, method, **kwargs):
        right = kwargs.get('end_date')
        if method == 'query_history_k_data_plus':
            if not right or right >= self.end_exclusive:
                raise PermissionError('Price request would cross the authorized split')
        path = ROOT / 'data/raw/market' / category / (key + '.json')
        if self.cache_manifest is not None:
            expected = self.cache_manifest.get(str(path.relative_to(ROOT)))
            if not path.is_file() or sha256(path.read_bytes()).hexdigest() != expected:
                raise PermissionError('Unregistered or altered replay input: ' + path.name)
        self.requests += int(not path.exists())
        rows = super().cached(category, key, method, **kwargs)
        if method == 'query_history_k_data_plus':
            if any(row['date'] >= self.end_exclusive for row in rows):
                raise PermissionError('Price response crossed the authorized split')
        return rows


def load_calendar(client, start, end):
    left, right = start.date().isoformat(), end.date().isoformat()
    rows = client.cached('calendar', left + '_' + right, 'query_trade_dates', start_date=left, end_date=right)
    days = sorted(parse_time(row['calendar_date']).date() for row in rows if row['is_trading_day'] == '1')
    if not days:
        raise RuntimeError('No trading calendar for the requested window')
    return days


def price_windows(news, market_end, buffer_days):
    by_code = {}
    for row in news:
        published = parse_time(row['published_at'])
        left = published - timedelta(days=10)
        right = min(published + timedelta(days=buffer_days), market_end - timedelta(seconds=1))
        for candidate in row['candidates']:
            by_code.setdefault(candidate['code'], []).append((left, right, row, candidate))
    for code in sorted(by_code):
        windows = []
        for left, right, row, candidate in sorted(by_code[code], key=lambda p: (p[0], p[2]['id'])):
            if windows and left <= windows[-1][1] and right - windows[-1][0] <= timedelta(days=56):
                start, previous_right, pairs = windows[-1]
                windows[-1] = start, max(right, previous_right), pairs + [(left, right, row, candidate)]
            else:
                windows.append((left, right, [(left, right, row, candidate)]))
        for left, right, pairs in windows:
            yield code, left, right, pairs


def load_price_data(client, code, start, end):
    raw = _session_bars(client.bars(code, start, end))
    daily = client.daily(code, start, end)
    adjusted = client.daily(code, start, end, '1')
    basic = client.cached('basic', code, 'query_stock_basic', code=code)
    ipo = basic[0].get('ipoDate') if basic else None
    if not ipo:
        raise ValueError('missing_ipo_metadata')
    if getattr(client, 'adjust_on_open', False):
        # Use only opening prices for the day's adjustment factor. Day-end prices
        # remain in daily_map for the closing mark, never as a fill prerequisite.
        bars = adjusted_bars(raw, [{**r, 'close': r['open']} for r in daily],
                             [{**r, 'close': r['open']} for r in adjusted])
    else:
        bars = adjusted_bars(raw, daily, adjusted)
    daily_map = {row['date']: row for row in daily}
    unsupported = set()
    if ipo >= start.date().isoformat():
        unsupported.update(sorted(day for day, row in daily_map.items() if day >= ipo and row.get('tradestatus') == '1')[:5])
    factors, count = {}, {}
    for bar in bars:
        day = bar['start'].date().isoformat()
        factors[day] = bar['adjustment_factor']
        count[day] = count.get(day, 0) + 1
    factor_days = sorted(factors)
    for before, after in zip(factor_days, factor_days[1:]):
        if abs(factors[after] / factors[before] - 1) > .00001:
            unsupported.add(after)
    return raw, bars, daily_map, unsupported, count


def covered_samples(news, client, market_days, upper, execution):
    samples, coverage = [], []
    windows = list(price_windows(news, upper, execution['market_buffer_days']))
    for index, (code, start, end, pairs) in enumerate(windows, 1):
        try:
            raw, adjusted, daily, unsupported, count = load_price_data(client, code, start, end)
            error = None
        except PermissionError:
            raise
        except (RuntimeError, ValueError, OSError) as exc:
            error = str(exc)
        for left, right, row, candidate in pairs:
            base = {'news_id': row['id'], 'code': code}
            if error:
                coverage.append({**base, 'status': 'missing', 'reason': error})
                continue
            published = parse_time(row['published_at'])
            left_date, right_date = left.date(), right.date()
            bars = [bar for bar in adjusted if left_date <= bar['start'].date() <= right_date]
            if not bars:
                coverage.append({**base, 'status': 'missing', 'reason': 'no_usable_bars'})
                continue
            try:
                baseline, method = news_baseline(bars, published)
            except ValueError:
                baseline, method = None, None
            gaps = []
            for day in market_days:
                if not published.date() <= day <= right_date:
                    continue
                name = day.isoformat()
                meta = daily.get(name)
                if not meta or (meta.get('tradestatus') == '1' and count.get(name, 0) != len(_SESSION_STARTS)):
                    gaps.append(name)
            events = {**base, 'status': 'partial' if gaps else 'available', 'reason': '',
                      'bars': len(bars), 'gap_days': gaps, 'price_through': right_date.isoformat()}
            coverage.append(events)
            samples.append({'news': row, 'candidate': candidate, 'bars': bars,
                            'raw_bars': [bar for bar in raw if left_date <= bar['start'].date() <= right_date],
                            'daily': {day: meta for day, meta in daily.items() if left_date.isoformat() <= day <= right_date.isoformat()},
                            'unsupported_trade_days': unsupported, 'baseline': baseline, 'baseline_method': method,
                            'market_days': market_days, 'coverage': events})
        if index % 20 == 0 or index == len(windows):
            print('market windows', index, '/', len(windows), 'samples', len(samples), flush=True)
    return samples, coverage
