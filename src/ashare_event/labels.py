from __future__ import annotations

from datetime import timedelta

from .common import ROOT, log_event, parse_time
from .market import adjusted_bars, aligned_price


def news_baseline(bars, published):
    completed = [bar for bar in bars if bar["end"] <= published and bar["volume"] > 0]
    opening = next((bar for bar in bars if bar["start"].date() == published.date()
                    and bar["start"].strftime("%H:%M") == "09:30"
                    and bar["start"] <= published < bar["end"] and bar["volume"] > 0), None)
    if opening and (not completed or completed[-1]["end"] < opening["start"]):
        return {**opening, "close": opening["open"], "end": opening["start"]}, "opening_price_first_five_minutes"
    if not completed:
        raise ValueError("missing_price_at_news_publication")
    latest = completed[-1]
    method = "latest_session_close" if latest["end"].strftime("%H:%M") in ["11:30", "15:00"] else "last_completed_five_minute_close"
    return latest, method


def build_samples(selected, client, config):
    samples, labels, coverage = [], [], []
    calendar_start = min(parse_time(news["published_at"]) for news in selected).strftime("%Y-%m-%d")
    calendar_end = (max(parse_time(news["published_at"]) for news in selected) + timedelta(days=config["market_buffer_days"] + 1)).strftime("%Y-%m-%d")
    calendar_rows = client.cached("calendar", calendar_start + "_" + calendar_end, "query_trade_dates", start_date=calendar_start, end_date=calendar_end)
    market_days = sorted(parse_time(row["calendar_date"]).date() for row in calendar_rows if row["is_trading_day"] == "1")
    for index, news in enumerate(selected):
        published = parse_time(news["published_at"])
        start = published - timedelta(days=10)
        end = published + timedelta(days=config["market_buffer_days"])
        for candidate in news["candidates"]:
            code = candidate["code"]
            try:
                raw_bars = client.bars(code, start, end)
                daily = client.daily(code, start, end)
                adjusted = client.daily(code, start, end, "1")
                bars = adjusted_bars(raw_bars, daily, adjusted)
                basic = client.cached("basic", code, "query_stock_basic", code=code)
                ipo_date = basic[0].get("ipoDate") if basic else None
                if not ipo_date:
                    raise ValueError("missing_ipo_metadata")
                trading_days = sorted({row["date"] for row in daily if row.get("tradestatus") == "1"})
                unsupported_days = set()
                if ipo_date >= start.strftime("%Y-%m-%d"):
                    unsupported_days.update([day for day in trading_days if day >= ipo_date][:5])
                factors = {}
                for candle in bars:
                    factors[candle["start"].strftime("%Y-%m-%d")] = candle["adjustment_factor"]
                factor_days = sorted(factors)
                for previous_day, current_day in zip(factor_days, factor_days[1:]):
                    if abs(factors[current_day] / factors[previous_day] - 1) > 0.00001:
                        unsupported_days.add(current_day)
                baseline, baseline_method = news_baseline(bars, published)
                sample = {"news": news, "candidate": candidate, "bars": bars, "raw_bars": raw_bars,
                          "daily": {row["date"]: row for row in daily}, "baseline": baseline,
                          "baseline_method": baseline_method,
                          "ipo_date": ipo_date, "unsupported_trade_days": unsupported_days, "market_days": market_days}
                sample_labels = label_sample(sample, config)
                if not all(label["observed_at"] for label in sample_labels):
                    raise ValueError("incomplete_horizon_prices")
                samples.append(sample)
                labels.extend(sample_labels)
                coverage.append({"news_id": news["id"], "code": code, "status": "available", "bars": len(bars),
                                 "unsupported_trade_days": sorted(unsupported_days)})
            except Exception as exc:
                coverage.append({"news_id": news["id"], "code": code, "status": "missing", "reason": str(exc)})
                log_event(ROOT / "data/failures.jsonl", stage="labels", news_id=news["id"], code=code, error=str(exc))
        available = [sample for sample in samples if sample["news"]["id"] == news["id"]]
        complete = len(available) == len(news["candidates"])
        for row in coverage:
            if row["news_id"] == news["id"]:
                row["used_for_strategy_b"] = complete
        if not complete:
            samples = [sample for sample in samples if sample["news"]["id"] != news["id"]]
        print("prices", index + 1, "/", len(selected), "usable pairs", len(samples), flush=True)
    return samples, labels, coverage


def label_sample(sample, config):
    news, candidate, bars = sample["news"], sample["candidate"], sample["bars"]
    published = parse_time(news["published_at"])
    base_price = sample["baseline"]["close"]
    output = []
    for hours in config["horizons_hours"]:
        target = published + timedelta(hours=hours)
        observed = aligned_price(bars, target)
        window = [bar for bar in bars if bar["start"] >= published and bar["end"] <= target]
        peak = max(window, key=lambda bar: bar["high"]) if window else None
        low = min([bar["low"] for bar in window] or [base_price])
        first_up = next((bar for bar in window if bar["high"] >= base_price * (1 + config["reaction_threshold"])), None)
        returned = next((bar for bar in window if first_up and bar["start"] > first_up["start"] and bar["low"] <= base_price), None)
        output.append({
            "news_id": news["id"], "title": news["title"], "code": candidate["code"], "name": candidate["name"], "split": news["split"],
            "published_at": news["published_at"], "horizon_hours": hours, "target_at": target.isoformat(),
            "baseline_at": sample["baseline"]["end"].isoformat(), "baseline_adjusted_close": base_price,
            "baseline_method": sample.get("baseline_method", "last_completed_five_minute_close"),
            "baseline_raw_price": base_price / sample["baseline"].get("adjustment_factor", 1),
            "observed_at": observed["start"].isoformat() if observed else None,
            "observed_raw_price": observed["open"] / observed.get("adjustment_factor", 1) if observed else None,
            "observation_delay_hours": (observed["start"] - target).total_seconds() / 3600 if observed else None,
            "return": observed["open"] / base_price - 1 if observed else None,
            "rose": observed["open"] > base_price if observed else None,
            "max_rise": peak["high"] / base_price - 1 if peak else None,
            "max_fall": low / base_price - 1 if window else None,
            "peak_bar_end": peak["end"].isoformat() if peak else None,
            "hours_to_peak": (peak["end"] - published).total_seconds() / 3600 if peak else None,
            "first_threshold_at": first_up["end"].isoformat() if first_up else None,
            "reaction_duration_hours": (returned["end"] - first_up["end"]).total_seconds() / 3600 if returned else None,
            "reaction_right_censored": bool(first_up and not returned),
            "window_bar_count": len(window), "peak_precision": "5-minute interval; intrabar sequence unknown"
        })
    return output
