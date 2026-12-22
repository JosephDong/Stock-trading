from __future__ import annotations

import itertools
import math
from datetime import datetime, time, timedelta
from decimal import Decimal, ROUND_HALF_UP
from statistics import mean

from .common import CHINA, digest, parse_time


def rule_grid(config):
    result = []
    for delay, days, pair in itertools.product(config["entry_minutes"], config["holding_days"], config["exit_pairs"]):
        rule = {"entry_minutes": delay, "holding_days": days, "take_profit": pair[0], "stop_loss": pair[1]}
        rule["id"] = digest(rule)[:12]
        result.append(rule)
    return result


def price_limit(code, day, trade_date=None):
    if code.startswith(("sh.688", "sz.300", "sz.301")):
        return 0.20
    # The revised Shanghai and Shenzhen main-board ST limit took effect
    # on 2026-07-06. Some historical daily maps store the date only as a key.
    if day.get("isST") == "1":
        when = str(trade_date or day.get("date") or "")
        if not code.startswith(("sh.60", "sz.00")) or when < "2026-07-06":
            return 0.05
    return 0.10


def limit_price(previous_close, ratio):
    return float((Decimal(str(previous_close)) * Decimal(str(ratio))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def can_trade(sample, index, side):
    bar = sample["raw_bars"][index]
    day = sample["daily"].get(bar["start"].strftime("%Y-%m-%d"))
    if bar["start"].strftime("%Y-%m-%d") in sample.get("unsupported_trade_days", set()):
        return False
    if not day or day.get("tradestatus") != "1" or bar["volume"] <= 0:
        return False
    previous = float(day.get("preclose") or 0)
    if previous <= 0:
        return False
    ratio = price_limit(sample["candidate"]["code"], day, bar["start"].date())
    bound = limit_price(previous, 1 + ratio if side == "buy" else 1 - ratio)
    return bar["open"] < bound - 0.001 if side == "buy" else bar["open"] > bound + 0.001


def commission(amount, config):
    return max(config["minimum_commission"], amount * config["commission_rate"])


def execution_price(sample, index, side, config):
    bar = sample["raw_bars"][index]
    day = sample["daily"][bar["start"].strftime("%Y-%m-%d")]
    ratio = price_limit(sample["candidate"]["code"], day, bar["start"].date())
    previous = float(day["preclose"])
    if side == "buy":
        return min(bar["open"] * (1 + config["slippage"]), limit_price(previous, 1 + ratio))
    return max(bar["open"] * (1 - config["slippage"]), limit_price(previous, 1 - ratio))


def order_quantity(maximum, code):
    if code.startswith("sh.688"):
        return math.floor(maximum) if maximum >= 200 else 0
    return math.floor(maximum / 100) * 100


def first_market_open(target, market_days):
    for day in market_days:
        if day < target.date():
            continue
        for session_time in [time(9, 30), time(13, 0)]:
            session = datetime.combine(day, session_time, tzinfo=CHINA)
            offset = max(0, math.ceil((target - session).total_seconds() / 300))
            if offset < 24:
                return session + timedelta(minutes=5 * offset)
    return None


def last_market_open_before(target, market_days):
    """Last five-minute execution slot at/before target, using only exchange dates."""
    for day in reversed(sorted(market_days)):
        if day > target.date():
            continue
        for session_time in [time(13, 0), time(9, 30)]:
            session = datetime.combine(day, session_time, tzinfo=CHINA)
            offset = min(23, math.floor((target - session).total_seconds() / 300))
            if offset >= 0:
                return session + timedelta(minutes=5 * offset)
    return None


def simulate(sample, rule, config):
    news, candidate = sample["news"], sample["candidate"]
    published = parse_time(news["published_at"])
    total_delay = max(config["processing_minutes"], rule["entry_minutes"])
    entry_target = published + timedelta(minutes=total_delay)
    bars, raw_bars = sample["bars"], sample["raw_bars"]
    market_days = sample.get("market_days", sorted(parse_time(day).date() for day in sample["daily"]))
    first_open = first_market_open(entry_target, market_days)
    # Adjusted and raw lists must have exactly the same time grid.
    raw_lookup = {bar["start"]: index for index, bar in enumerate(raw_bars)}
    budget = config["event_capital"] / len(news["candidates"])
    base = {"news_id": news["id"], "event_group": news["event_group"], "title": news["title"], "code": candidate["code"],
            "name": candidate["name"], "split": news["split"], "rule_id": rule["id"], "budget": budget,
            "total_delay_minutes": total_delay}
    entry_index, quantity, entry_cost = None, 0, 0.0
    for index, bar in enumerate(bars):
        if bar["start"] < entry_target:
            continue
        signal_hours = rule.get('entry_signal_hours', rule.get('maximum_event_hours'))
        if signal_hours is not None and bar['start'] >= published + timedelta(hours=signal_hours):
            break
        if first_open is None or bar["start"] > first_open + timedelta(hours=config.get("entry_expiry_hours", 24)):
            break
        raw_index = raw_lookup[bar["start"]]
        if not can_trade(sample, raw_index, "buy") or index == 0:
            continue
        opening = execution_price(sample, raw_index, "buy", config)
        desired = order_quantity((budget - config["minimum_commission"]) / (opening * (1 + config["commission_rate"] + config["transfer_fee_rate"])), candidate["code"])
        liquid = order_quantity(bars[index - 1]["volume"] * config["participation_limit"], candidate["code"])
        quantity = min(desired, liquid)
        if quantity <= 0:
            continue
        entry_cost = quantity * opening
        entry_fee = commission(entry_cost, config) + entry_cost * config["transfer_fee_rate"]
        if entry_cost + entry_fee > budget:
            continue
        entry_index = index
        break
    if entry_index is None:
        return {**base, "status": "unfilled", "net_return": 0.0, "reason": "entry_not_executable_within_24h_after_first_market_open", "quantity": 0}
    entry = bars[entry_index]
    raw_entry = raw_bars[raw_lookup[entry["start"]]]
    deadline = entry["start"] + timedelta(hours=rule['holding_hours']) if 'holding_hours' in rule else entry["start"] + timedelta(days=rule["holding_days"])
    if rule.get('maximum_event_hours') is not None:
        deadline = min(deadline, published + timedelta(hours=rule['maximum_event_hours']))
    scheduled_deadline = last_market_open_before(deadline, market_days) if rule.get('exit_before_closed_deadline') else deadline
    if scheduled_deadline is None:
        scheduled_deadline = deadline
    actual_entry_price = entry_cost / quantity
    adjusted_entry = entry["open"] * actual_entry_price / raw_entry["open"]
    pending, trigger_time, ambiguous = None, None, False
    worst = 0.0
    completed_peak = adjusted_entry
    blocked_sell_observations = 0
    first_blocked_sell_at = None
    for index in range(entry_index, len(bars)):
        bar = bars[index]
        worst = min(worst, bar["open"] / adjusted_entry - 1)
        legal = bar["start"].date() > entry["start"].date()
        if bar["start"] >= scheduled_deadline and pending is None:
            pending, trigger_time = "holding_deadline", bar["start"]
        if pending and legal and not can_trade(sample, raw_lookup[bar['start']], 'sell'):
            blocked_sell_observations += 1
            if first_blocked_sell_at is None:
                first_blocked_sell_at = bar['start'].isoformat()
        if pending and legal and can_trade(sample, raw_lookup[bar["start"]], "sell"):
            raw_index = raw_lookup[bar["start"]]
            actual_exit_price = execution_price(sample, raw_index, "sell", config)
            adjusted_exit = bar["open"] * actual_exit_price / raw_bars[raw_index]["open"]
            gross_value = quantity * raw_entry["open"] * (adjusted_exit / entry["open"])
            sell_fee = commission(gross_value, config) + gross_value * (config["sell_stamp_duty"] + config["transfer_fee_rate"])
            profit = gross_value - entry_cost - entry_fee - sell_fee
            return {**base, "status": "closed", "entry_at": entry["start"].isoformat(), "exit_at": bar["start"].isoformat(),
                    "earliest_sell_date": next((day.isoformat() for day in market_days if day > entry["start"].date()), None),
                    "entry_price": actual_entry_price,
                    "exit_price": actual_exit_price,
                    "quantity": quantity, "net_profit": profit, "net_return": profit / budget,
                    "return_on_deployed_cash": profit / (entry_cost + entry_fee), "fees": entry_fee + sell_fee,
                    "max_adverse_return": worst, "exit_reason": pending, "trigger_at": trigger_time.isoformat(),
                    "ambiguous_intrabar": ambiguous, "holding_hours": (bar["start"] - entry["start"]).total_seconds() / 3600,
                    "exit_deadline": deadline.isoformat(),
                    "scheduled_exit_at": scheduled_deadline.isoformat(),
                    "deadline_delay_hours": max(0.0, (bar['start'] - deadline).total_seconds() / 3600),
                    "exit_delayed_beyond_holding_limit": bar['start'] > deadline,
                    "blocked_sell_observations": blocked_sell_observations,
                    "first_blocked_sell_at": first_blocked_sell_at,
                    "exit_after_event_window": bool(rule.get('maximum_event_hours') is not None and bar['start'] > published + timedelta(hours=rule['maximum_event_hours'])),
                    "corporate_actions_method": "adjusted-price total-return approximation"}
        worst = min(worst, bar["low"] / adjusted_entry - 1)
        if pending:
            continue
        stop = rule["stop_loss"] is not None and bar["low"] / adjusted_entry - 1 <= -rule["stop_loss"]
        take = rule["take_profit"] is not None and bar["high"] / adjusted_entry - 1 >= rule["take_profit"]
        # The current bar's new high is unavailable until it has completed. It cannot
        # retrospectively raise the trailing threshold applied to this bar's low.
        trailing = bool(rule.get('trailing_activation') is not None
                        and completed_peak / adjusted_entry - 1 >= rule['trailing_activation']
                        and bar['low'] <= completed_peak * (1 - rule['trailing_drawdown']))
        if stop or take or trailing:
            pending = "stop_loss" if stop else "trailing_drawdown" if trailing else "take_profit"
            trigger_time = bar["end"]
            ambiguous = bool(sum([stop, take, trailing]) > 1)
        completed_peak = max(completed_peak, bar['high'])
    return {**base, "status": "open_at_data_end", "net_return": None, "quantity": quantity,
            "entry_at": entry["start"].isoformat(), "exit_deadline": deadline.isoformat(),
            "scheduled_exit_at": scheduled_deadline.isoformat(),
            "blocked_sell_observations": blocked_sell_observations, "first_blocked_sell_at": first_blocked_sell_at,
            "max_adverse_return": worst, "reason": "no_executable_exit_in_downloaded_data"}


def aggregate_events(trades):
    events = {}
    for trade in trades:
        events.setdefault(trade["news_id"], []).append(trade)
    result = []
    for news_id, group in events.items():
        completed = [trade for trade in group if trade["net_return"] is not None]
        result.append({"news_id": news_id, "split": group[0]["split"], "title": group[0]["title"],
                       "net_return": mean(trade["net_return"] for trade in completed) if len(completed) == len(group) else None,
                       "filled": any(trade["status"] == "closed" for trade in group),
                       "incomplete": len(completed) != len(group),
                       "max_adverse_return": min([trade.get("max_adverse_return", 0) for trade in group] or [0])})
    return result


def metrics(events, config):
    returns = [event["net_return"] for event in events if event["net_return"] is not None]
    if not returns:
        return {"events": len(events), "completed_events": 0, "objective": None}
    tail_count = max(1, math.ceil(len(returns) * config["tail_fraction"]))
    tail_mean = mean(sorted(returns)[:tail_count])
    tail_loss = max(0, -tail_mean)
    return {"events": len(events), "completed_events": len(returns), "filled_events": sum(event["filled"] for event in events),
            "mean_net_return": mean(returns), "median_net_return": sorted(returns)[len(returns) // 2],
            "win_rate": sum(value > 0 for value in returns) / len(returns), "worst_return": min(returns),
            "tail_count": tail_count, "tail_mean_return": tail_mean, "tail_loss": tail_loss,
            "worst_intraholding_return": min(event["max_adverse_return"] for event in events),
            "objective": mean(returns) - config["risk_penalty"] * tail_loss if len(returns) == len(events) else None,
            "filled_fraction": sum(event["filled"] for event in events) / len(events)}


def learn(samples, config):
    rules = rule_grid(config)
    cache, training = {}, []
    for rule in rules:
        trades = [simulate(sample, rule, config) for sample in samples if sample["news"]["split"] == "train"]
        events = aggregate_events(trades)
        cache[rule["id"]] = (trades, events)
        result = metrics([event for event in events if event["split"] == "train"], config)
        training.append({"rule": rule, "metrics": result})
    eligible = [row for row in training if row["metrics"].get("objective") is not None]
    ranked = sorted(eligible, key=lambda row: row["metrics"]["objective"], reverse=True)
    finalists = ranked[:config["validation_candidates"]]
    validation = []
    for row in finalists:
        validation_trades = [simulate(sample, row["rule"], config) for sample in samples if sample["news"]["split"] == "validation"]
        events = aggregate_events(validation_trades)
        previous_trades, previous_events = cache[row["rule"]["id"]]
        cache[row["rule"]["id"]] = (previous_trades + validation_trades, previous_events + events)
        validation.append({"rule": row["rule"], "metrics": metrics([event for event in events if event["split"] == "validation"], config)})
    valid = [row for row in validation if row["metrics"].get("objective") is not None]
    if not valid:
        raise RuntimeError("No training/validation events with complete market coverage")
    winner = max(valid, key=lambda row: row["metrics"]["objective"])
    decision = "trade" if winner["metrics"]["objective"] > 0 and winner["metrics"]["filled_events"] > 0 else "cash"
    rule = winner["rule"]
    trades, events = cache[rule["id"]]
    # The winner and deployed cash/trade decision are frozen before test paths are simulated.
    test_trades = [simulate(sample, rule, config) for sample in samples if sample["news"]["split"] == "test"]
    trades = trades + test_trades
    events = events + aggregate_events(test_trades)
    report = {split: metrics([event for event in events if event["split"] == split], config) for split in ["train", "validation", "test"]}
    model = {"schema_version": 1, "strategy": "B_parameter_search", "decision": decision, "rule": rule,
             "selection_scope": "conditional on ex-post full-window top-100 news sample",
             "risk_penalty": config["risk_penalty"], "tail_fraction": config["tail_fraction"],
             "validation_objective": winner["metrics"]["objective"], "test_used_for_selection": False,
             "execution_config": {key: config[key] for key in ["processing_minutes", "entry_expiry_hours", "event_capital", "commission_rate", "minimum_commission", "sell_stamp_duty", "transfer_fee_rate", "slippage", "participation_limit"]}}
    baseline_rule = next(rule for rule in rules if rule["entry_minutes"] == min(config["entry_minutes"]) and rule["holding_days"] == 3 and rule["take_profit"] is None)
    baseline_events = aggregate_events([simulate(sample, baseline_rule, config) for sample in samples if sample["news"]["split"] != "purged"])
    baselines = {split: metrics([event for event in baseline_events if event["split"] == split], config) for split in ["train", "validation", "test"]}
    return model, training, validation, trades, events, report, baselines


def recommend(news, model):
    rule = model["rule"]
    return {"news_id": news["id"], "title": news["title"], "published_at": news["published_at"],
            "split": news["split"], "decision": model["decision"], "wait_minutes_from_publication": rule["entry_minutes"],
            "entry_expiry_hours_after_market_open": model["execution_config"].get("entry_expiry_hours", 24),
            "holding_limit_natural_days_from_fill": rule["holding_days"], "take_profit": rule["take_profit"], "stop_loss": rule["stop_loss"],
            "candidates": news["candidates"], "historical_example": True,
            "reason": "验证集风险惩罚后目标为正" if model["decision"] == "trade" else "验证集未支持承担该交易风险，建议保持现金"}
