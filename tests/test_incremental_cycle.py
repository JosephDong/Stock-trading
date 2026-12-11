import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ashare_event.common import parse_time
from ashare_event.cycle_market import SplitMarketClient
from ashare_event.cycle_training import label_pairs, training_weights
from ashare_event.incremental_cycle import account_audit, load_split
from test_account import make_sample


class CycleBoundaries(unittest.TestCase):
    def test_holdout_read_is_denied_prior_to_freeze(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(PermissionError):
                load_split(Path(tmp), 'holdout', {}, {})

    def test_price_boundary_guards_request_and_response(self):
        client = SplitMarketClient(parse_time('2025-09-15'))
        with patch('ashare_event.cycle_market.MarketClient.cached') as loader:
            with self.assertRaises(PermissionError):
                client.cached('daily', 'bad', 'query_history_k_data_plus', end_date='2025-09-15')
            loader.assert_not_called()
            loader.return_value = [{'date': '2025-09-15'}]
            with self.assertRaises(PermissionError):
                client.cached('daily', 'bad_response', 'query_history_k_data_plus', end_date='2025-09-14')
        client.close()

    def test_inverse_probability_weights_are_normalized_per_event(self):
        rows = [{'event_group': 'a', 'origin': 'legacy'}, {'event_group': 'a', 'origin': 'legacy'},
                {'event_group': 'b', 'origin': 'incremental', 'pi': .25}]
        weights = training_weights(rows)
        self.assertAlmostEqual(sum(weights), 2.)
        self.assertAlmostEqual(weights[2] / sum(weights[:2]), 4.)

    def test_label_waits_for_legal_exit_and_cutoff(self):
        sample = make_sample()
        sample['coverage'] = {'price_through': '2024-01-03', 'gap_days': []}
        row = {**sample['news'], 'split': 'train', 'probability': 1.}
        prices = {(row['id'], sample['candidate']['code']): sample}
        rule = {'id': 'test', 'entry_minutes': 30, 'take_profit': .05, 'stop_loss': .03,
                'holding_hours': 144, 'entry_signal_hours': 168, 'exit_before_closed_deadline': True}
        execution = {'processing_minutes': 5, 'entry_expiry_hours': 24, 'event_capital': 10000}
        penalties = {'severe_loss_threshold': .05, 'realized_excess_loss_penalty': 2, 'adverse_excess_loss_penalty': 1}
        _, early = label_pairs([row], prices, sample['market_days'], parse_time('2024-01-03'), rule, execution, penalties)
        self.assertEqual(early[0]['status'], 'pending_or_boundary')
        mature, _ = label_pairs([row], prices, sample['market_days'], parse_time('2024-01-04'), rule, execution, penalties)
        self.assertEqual(mature[0]['label_exit_at'], '2024-01-03T09:30:00+08:00')

    def test_independent_ledger_check_rejects_oversell(self):
        buy = {'cash': 900., 'equity': 1000., 'market_value': 100., 'gross': 100., 'fee': 0.,
               'news_id': 'x', 'code': 'sh.600001', 'action': 'buy', 'equivalent_units': 10., 'at': '2024-01-02 09:30'}
        sell = {**buy, 'action': 'sell', 'equivalent_units': 11., 'remaining_equivalent_units': 0., 'at': '2024-01-03 09:30'}
        with self.assertRaisesRegex(ValueError, 'Sell quantity'):
            account_audit({'ledger': [buy, sell], 'metrics': {'initial_cash': 1000.}})
