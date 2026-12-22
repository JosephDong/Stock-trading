"""Exchange order starts and observable opening conditions for V5."""
from __future__ import annotations

from datetime import datetime, time, timedelta
from math import isfinite

from ashare_event.account import _days, _valid_candle
from ashare_event.backtest import first_market_open
from ashare_event.common import CHINA, parse_time


DESCRIPTIONS = {
    'open_gap': '当日首根五分钟线开盘价相对当日前收参考价的涨跌幅',
    'open_return': '截至下单时最后一根已完成五分钟线的收盘价相对开盘价的涨跌幅',
    'open_drawdown': '该收盘价相对当日已见最高价的回撤，按非正数计',
    'open_vwap_return': '该收盘价相对当日已完成区间累计成交均价的涨跌幅',
    'open_range': '当日已见最高价与最低价之差除以开盘价',
    'open_missing': '尚无完整五分钟线、停牌、除权等排除日或已见行情不全时为 1，前五项填零',
}
_BAR = timedelta(minutes=5)


def decision_time(published, calendar, delay, wait) -> datetime:
    """First exchange order start satisfying both clocks, in China local time.

    Delay runs continuously from publication. Wait runs from 09:30 on the
    eligible date, including after a weekend or holiday. No stock data enters
    this clock. In confirmed mode the earliest fill is five minutes later.
    """
    if not (isfinite(delay) and isfinite(wait) and delay >= 0 and 0 <= wait <= 325):
        raise ValueError('Invalid delay or opening wait')
    target = parse_time(published) + timedelta(minutes=delay)
    for day in _days(calendar):
        if day < target.date():
            continue
        floor = datetime.combine(day, time(9, 30), tzinfo=CHINA) + timedelta(minutes=wait)
        slot = first_market_open(max(target, floor), [day])
        if slot is not None:
            return slot
    raise ValueError('No eligible order start in the exchange calendar')


def _completed_bars(sample, decision):
    """Require every completed slot since 09:30, skipping the lunch break."""
    morning = decision.replace(hour=9, minute=30, second=0, microsecond=0)
    starts = [base + i * _BAR for base in (morning, morning.replace(hour=13, minute=0))
              for i in range(24) if base + (i + 1) * _BAR <= decision]
    if not starts:
        return []
    bars = sorted((b for b in sample.get('raw_bars', ())
                   if isinstance(b.get('end'), datetime) and morning < b['end'] <= decision),
                  key=lambda b: b['start'])
    if [b['start'] for b in bars] != starts:
        return []
    return bars


def opening_features(sample, decision) -> dict[str, float]:
    """Return decimal ratios from a complete prefix of raw five-minute bars.

    The only daily price used is today's reference preclose. A single day's
    raw prices share a unit with amount / shares. Mixing adjusted OHLC into
    that ratio would introduce a spurious jump. V4's IPO and corporate action
    exclusions use the opening adjustment factor and apply after the first bar.
    Neither end-of-day coverage nor the pending execution candle is a feature.
    """
    missing = dict.fromkeys(DESCRIPTIONS, 0.)
    missing['open_missing'] = 1.
    at = parse_time(decision)
    if not sample or at.time() < time(9, 35):
        return missing
    date = at.date().isoformat()
    day = sample.get('daily', {}).get(date)
    code = sample.get('candidate', {}).get('code')
    if (not day or day.get('tradestatus') != '1' or str(day.get('adjustflag', '3')) != '3'
            or day.get('date', date) != date or code and day.get('code', code) != code
            or date in sample.get('unsupported_trade_days', ())):
        return missing
    try:
        previous = float(day['preclose'])
        bars = _completed_bars(sample, at)
        if not isfinite(previous) or previous <= 0 or not bars:
            return missing
        amount = shares = 0.
        for bar in bars:
            if (str(bar.get('adjustflag', '3')) != '3' or bar.get('adjustment_factor', 1.) != 1.
                    or code and bar.get('code', code) != code
                    or not _valid_candle(bar, day)):
                return missing
            turnover = float(bar['amount'])
            if not bar['low'] - 1e-6 <= turnover / bar['volume'] <= bar['high'] + 1e-6:
                return missing
            amount += turnover
            shares += bar['volume']
        opening, close = bars[0]['open'], bars[-1]['close']
        high, low = max(b['high'] for b in bars), min(b['low'] for b in bars)
        result = {'open_gap': opening / previous - 1.,
                  'open_return': close / opening - 1.,
                  'open_drawdown': close / high - 1.,
                  'open_vwap_return': close / (amount / shares) - 1.,
                  'open_range': (high - low) / opening,
                  'open_missing': 0.}
        return result if all(map(isfinite, result.values())) else missing
    except (KeyError, TypeError, ValueError, ArithmeticError):
        return missing
