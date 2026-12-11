import copy
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
from datetime import timedelta

from ashare_event.backtest import simulate, execution_price, order_quantity
from ashare_event.common import ROOT, parse_time, read_json
from ashare_event.labels import label_sample, news_baseline
from ashare_event.market import aligned_price
from ashare_event.strategy_a import score_news, select_and_split
from ashare_event.news import collect
from ashare_event.market import bounded_send
from ashare_event.pipeline import write_report


def bar(start, opening=10, high=10.1, low=9.9, close=10):
    moment = parse_time(start)
    return {"start": moment, "end": moment + timedelta(minutes=5), "open": opening, "high": high,
            "low": low, "close": close, "volume": 1000000, "amount": 10000000, "adjustment_factor": 1}


def sample():
    news = {"id": "one", "event_group": "one", "title": "test", "published_at": "2024-01-05T09:50:00+08:00", "split": "test",
            "candidates": [{"code": "sh.600000", "name": "test"}]}
    bars = [bar("2024-01-05T09:45:00+08:00"), bar("2024-01-05T09:55:00+08:00", low=9.5),
            bar("2024-01-05T10:00:00+08:00"), bar("2024-01-08T09:30:00+08:00", opening=9.4, high=9.5, low=9.3, close=9.4)]
    return {"news": news, "candidate": news["candidates"][0], "bars": bars, "raw_bars": bars,
            "baseline": bars[0], "daily": {"2024-01-05": {"tradestatus": "1", "preclose": "10", "isST": "0"},
                                            "2024-01-08": {"tradestatus": "1", "preclose": "10", "isST": "0"}}}


class TemporalRules(unittest.TestCase):
    def setUp(self):
        self.config = read_json(ROOT / "configs/default.json")

    def test_end_timestamp_does_not_admit_earlier_open(self):
        bars = [bar("2024-01-02T10:00:00+08:00"), bar("2024-01-02T10:05:00+08:00")]
        chosen = aligned_price(bars, parse_time("2024-01-02T10:02:00+08:00"))
        self.assertEqual(chosen["start"].minute, 5)

    def test_news_time_baseline_uses_latest_price_and_includes_exact_close(self):
        bars = [bar("2024-01-02T09:30:00+08:00", opening=10, close=10.5),
                bar("2024-01-02T10:10:00+08:00", opening=11, close=12)]
        baseline, method = news_baseline(bars, parse_time("2024-01-02T10:15:00+08:00"))
        self.assertEqual(baseline["close"], 12)
        self.assertEqual(method, "last_completed_five_minute_close")

    def test_nontrading_news_baseline_uses_latest_session_close(self):
        bars = [bar("2024-01-02T09:30:00+08:00", opening=10, close=10.5),
                bar("2024-01-02T11:25:00+08:00", close=12),
                bar("2024-01-02T14:55:00+08:00", close=15)]
        noon, _ = news_baseline(bars, parse_time("2024-01-02T12:20:00+08:00"))
        evening, _ = news_baseline(bars, parse_time("2024-01-02T20:20:00+08:00"))
        self.assertEqual(noon["close"], 12)
        self.assertEqual(evening["close"], 15)

    def test_first_five_minutes_use_open_without_future_close(self):
        bars = [bar("2024-01-02T14:55:00+08:00", close=10),
                bar("2024-01-03T09:30:00+08:00", opening=11, close=12)]
        baseline, method = news_baseline(bars, parse_time("2024-01-03T09:32:00+08:00"))
        self.assertEqual(baseline["close"], 11)
        self.assertEqual(method, "opening_price_first_five_minutes")

    def test_natural_hours_do_not_skip_weekend(self):
        data = sample()
        self.config["horizons_hours"] = [3, 24]
        labels = label_sample(data, self.config)
        self.assertEqual(parse_time(labels[0]["target_at"]).hour, 12)
        self.assertEqual(parse_time(labels[1]["target_at"]).day, 6)
        self.assertEqual(parse_time(labels[1]["observed_at"]).day, 8)

    def test_t_plus_one_stop_waits_for_next_trading_day(self):
        rule = {"id": "stop", "entry_minutes": 5, "holding_days": 7, "take_profit": 0.05, "stop_loss": 0.03}
        result = simulate(sample(), rule, self.config)
        self.assertEqual(result["exit_reason"], "stop_loss")
        self.assertEqual(parse_time(result["exit_at"]).day, 8)
        self.assertEqual(result["earliest_sell_date"], "2024-01-08")
        self.assertLess(result["return_on_deployed_cash"], -0.03)
        self.assertAlmostEqual(result["max_adverse_return"], 9.4 / 10.01 - 1, places=12)

    def test_locked_limit_up_does_not_fill(self):
        data = sample()
        for candle in data["bars"][1:]:
            candle.update(open=11, high=11, low=11, close=11)
        result = simulate(data, {"id": "limit", "entry_minutes": 5, "holding_days": 1, "take_profit": None, "stop_loss": None}, self.config)
        self.assertEqual(result["status"], "unfilled")

    def test_friday_after_close_entry_rolls_to_monday(self):
        data = sample()
        data["news"]["published_at"] = "2024-01-05T16:00:00+08:00"
        data["bars"].append(bar("2024-01-09T09:30:00+08:00", opening=9.5, high=9.6, low=9.4, close=9.5))
        data["daily"]["2024-01-09"] = {"tradestatus": "1", "preclose": "9.4", "isST": "0"}
        result = simulate(data, {"id": "weekend", "entry_minutes": 5, "holding_days": 1, "take_profit": None, "stop_loss": None}, self.config)
        self.assertEqual(result["status"], "closed")
        self.assertEqual(parse_time(result["entry_at"]).day, 8)

    def test_suspension_does_not_extend_entry_deadline_until_resumption(self):
        data = sample()
        data["news"]["published_at"] = "2024-01-03T09:30:00+08:00"
        data["market_days"] = [parse_time(day).date() for day in ["2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08"]]
        result = simulate(data, {"id": "halt", "entry_minutes": 5, "holding_days": 1, "take_profit": None, "stop_loss": None}, self.config)
        self.assertEqual(result["status"], "unfilled")

    def test_processing_latency_is_a_lower_bound(self):
        data = sample()
        self.config["processing_minutes"] = 30
        result = simulate(data, {"id": "latency", "entry_minutes": 5, "holding_days": 7, "take_profit": None, "stop_loss": None}, self.config)
        self.assertEqual(result["total_delay_minutes"], 30)
        self.assertEqual(result["status"], "unfilled")

    def test_slippage_stays_within_price_limits(self):
        data = sample()
        data["raw_bars"][1]["open"] = 10.999
        self.assertLessEqual(execution_price(data, 1, "buy", self.config), 11)
        data["raw_bars"][1]["open"] = 9.001
        self.assertGreaterEqual(execution_price(data, 1, "sell", self.config), 9)

    def test_star_board_minimum_and_one_share_increment(self):
        self.assertEqual(order_quantity(199, "sh.688041"), 0)
        self.assertEqual(order_quantity(255.7, "sh.688041"), 255)
        self.assertEqual(order_quantity(255.7, "sz.000034"), 200)

    def test_ambiguous_stop_take_has_explicit_flag(self):
        data = sample()
        data["bars"][1].update(high=11, low=9)
        result = simulate(data, {"id": "ambiguous", "entry_minutes": 5, "holding_days": 7, "take_profit": 0.05, "stop_loss": 0.03}, self.config)
        self.assertTrue(result["ambiguous_intrabar"])
        self.assertEqual(result["exit_reason"], "stop_loss")

    def test_future_relation_is_not_used(self):
        news = {"id": "n", "title": "华为昇腾服务器正式发布", "content": "华为昇腾服务器正式发布", "published_at": "2024-01-01T10:00:00+08:00", "historical_text_safe": True}
        relations = read_json(ROOT / "configs/relations.json")
        for edge in relations["edges"]:
            edge["known_from"] = "2025-01-01T00:00:00+08:00"
        self.assertEqual(score_news([news], [], relations, self.config)[0]["candidates"], [])

    def test_modified_text_cannot_receive_positive_score(self):
        news = {"id": "n", "title": "华为昇腾服务器正式发布", "content": "华为昇腾服务器正式发布", "published_at": "2024-01-01T10:00:00+08:00", "historical_text_safe": False}
        self.assertEqual(score_news([news], [], read_json(ROOT / "configs/relations.json"), self.config)[0]["score"], 0)

    def test_generic_word_is_not_an_issuer_mention(self):
        news = {"id": "n", "title": "国务院发布多元食物供应实施方案", "content": "国务院发布实施方案，支持农产品供给。", "published_at": "2024-01-01T10:00:00+08:00", "historical_text_safe": True}
        universe = [{"code": "sz.000061", "name": "农产品", "known_from": "2023-01-01T00:00:00+08:00"}]
        self.assertEqual(score_news([news], universe, {"edges": []}, self.config)[0]["candidates"], [])

    def test_distinct_subsidiary_name_is_not_direct_parent_identity(self):
        news = {"id": "n", "title": "比亚迪电子项目正式投产", "content": "比亚迪电子项目正式投产", "published_at": "2024-01-01T10:00:00+08:00", "historical_text_safe": True}
        universe = [{"code": "sz.002594", "name": "比亚迪", "known_from": "2023-01-01T00:00:00+08:00"}]
        self.assertEqual(score_news([news], universe, {"edges": []}, self.config)[0]["candidates"], [])

    def test_closed_socket_raises_instead_of_spinning(self):
        class ClosedSocket:
            def settimeout(self, timeout):
                pass

            def sendall(self, payload):
                pass

            def recv(self, count):
                return b""

        with patch("ashare_event.market.connection_context.default_socket", ClosedSocket(), create=True):
            with self.assertRaises(ConnectionError):
                bounded_send("request")

    def test_report_renders_percentage_text(self):
        model = {"decision": "cash", "rule": {"entry_minutes": 5, "holding_days": 3, "take_profit": None, "stop_loss": None}}
        metrics = {split: {"completed_events": 0} for split in ["train", "validation", "test"]}
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            write_report(directory, self.config, [], [], [], [], [], model, metrics, {})
            self.assertIn("20%", (directory / "report.md").read_text(encoding="utf-8"))

    def test_broker_commentary_is_not_broker_operating_news(self):
        news = {"id": "n", "title": "算力产业发布技术产品", "content": "国金证券研报指出，其他公司订单增长。", "published_at": "2024-01-01T10:00:00+08:00", "historical_text_safe": True}
        universe = [{"code": "sh.600109", "name": "国金证券", "known_from": "2023-01-01T00:00:00+08:00"}]
        self.assertEqual(score_news([news], universe, {"edges": []}, self.config)[0]["candidates"], [])

    def test_same_second_expanded_page_is_processed(self):
        config = copy.deepcopy(self.config)
        config.update(start="2024-01-01T00:00:00+08:00", end="2024-01-01T00:59:59+08:00", news_count=1)

        def fake_page(cursor, count, unused):
            bad = {"id": 1, "ctime": cursor, "title": "天气", "content": "天气"}
            good = {"id": 2, "ctime": cursor - 10, "title": "华为正式发布服务器", "content": "华为正式发布服务器"}
            return [bad] if count == config["page_size"] else [bad, good]

        with tempfile.TemporaryDirectory() as temporary, patch("ashare_event.news.ROOT", Path(temporary)), patch("ashare_event.news.fetch_page", side_effect=fake_page):
            rows = collect(config)
            self.assertEqual(rows[0]["id"], "2")

    def test_sampling_config_change_invalidates_complete_dataset(self):
        config = copy.deepcopy(self.config)
        config.update(start="2024-01-01T00:00:00+08:00", end="2024-01-01T00:59:59+08:00", news_count=1)

        def fake_page(cursor, count, settings):
            return [{"id": settings["max_pages_per_anchor"], "ctime": cursor - 10,
                     "title": "华为正式发布服务器", "content": "华为正式发布服务器"}]

        with tempfile.TemporaryDirectory() as temporary, patch("ashare_event.news.ROOT", Path(temporary)), patch("ashare_event.news.fetch_page", side_effect=fake_page):
            first = collect(config)
            config["max_pages_per_anchor"] += 1
            second = collect(config)
            self.assertNotEqual(first[0]["id"], second[0]["id"])


if __name__ == "__main__":
    unittest.main()
