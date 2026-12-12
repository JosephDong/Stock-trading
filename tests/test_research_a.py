import unittest
from unittest.mock import patch

from ashare_event.common import ROOT, parse_time, read_json
from ashare_event.cycle_market import SplitMarketClient
from ashare_event.research_a import ready_rows, walk_forward
from ashare_event.strategy_a_v2 import disclosure_features, pair_features


class ResearchModelTests(unittest.TestCase):
    def test_extra_factors_do_not_change_v2(self):
        old = read_json(ROOT / 'configs/strategy_a_v2.json')
        extra = read_json(ROOT / 'configs/strategy_a_v3.json')['extra_factors']
        new = {**old, 'factors': {**old['factors'], **extra}}
        news = dict(title='示例股份：中标供货合同', content='示例股份发布公告，公司在互动易回复投资者。',
                    published_at='2024-06-07T07:00:00Z', historical_text_safe=True)
        candidate = dict(name='示例股份', code='sz.000001')
        before = pair_features(news, candidate, old)
        after = pair_features(news, candidate, new)
        self.assertEqual({**before['features'], **dict.fromkeys(extra, 1.0)}, after['features'])
        self.assertEqual(before['eligible'], after['eligible'])
        self.assertEqual(before['expert_score'], after['expert_score'])
        early = disclosure_features({**news, 'published_at': '2024-06-07 14:59:59'}, {'name': '其他股份'})
        self.assertEqual(early['weekend_release'], 0)
        self.assertEqual(early['issuer_announcement'], 0)

    def test_cutoff_excludes_the_whole_group(self):
        row = dict(event_group='a', split='train', published_at='2024-05-01',
                   observed_until='2024-05-20', status='mature')
        other = {**row, 'event_group': 'b'}
        for invalid in [dict(observed_until='2024-06-01'), dict(split='validation'),
                        dict(observed_until=None), dict(status='pending_or_boundary')]:
            actual = ready_rows([row, {**row, **invalid}, other], parse_time('2024-06-01'))
            self.assertEqual(actual, [other])

    def test_folds_share_one_account_and_use_earlier_labels(self):
        events = [dict(id=i, event_group=i, published_at='2024-0%d-02' % i) for i in range(1, 4)]
        rows = [{**e, 'split': 'train', 'status': 'mature', 'observed_until': e['published_at']} for e in events]
        division = (events, {}, [], parse_time('2024-01-01'), parse_time('2024-04-01'))
        def grid(known, *_):
            return {(1, 0): len(known), (10, .75): -len(known)}
        def account(data, *args, fold_models):
            self.assertEqual([e['id'] for e in data[0]], [2, 3])
            sign = fold_models[2]
            self.assertEqual(fold_models, {2: sign, 3: 2 * sign})
            return {'metrics': dict(objective=-sign, filled_events=5 if sign > 0 else 1,
                                    missing_signal_pairs=0, partial_signal_pairs=0, severe_loss_trades=0,
                                    severe_open_losses=0, max_drawdown=0)}
        with patch('ashare_event.research_a.model_grid', side_effect=grid), patch(
                'ashare_event.incremental_cycle.account_result', side_effect=account) as accounts:
            search, _ = walk_forward(rows, division, ['2024-02-01', '2024-03-01'], {}, {}, {},
                                     {'minimum_validation_filled_events': 5})
        self.assertEqual(accounts.call_count, 2)
        self.assertEqual(search['chosen']['alpha'], 1)
        self.assertEqual([fold['fit_events'] for fold in search['folds']], [1, 2])

    def test_replay_cannot_fetch_unregistered_prices(self):
        client = SplitMarketClient(parse_time('2025-01-01'), {})
        try:
            with patch.object(client, 'query') as query, self.assertRaises(PermissionError):
                client.cached('daily', 'never-registered', 'query_history_k_data_plus', end_date='2024-12-01')
            query.assert_not_called()
            self.assertEqual(client.requests, 0)
        finally:
            client.close()
