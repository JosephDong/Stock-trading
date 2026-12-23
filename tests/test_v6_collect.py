"""Offline checks for V6 sampling, replay and cross-cohort exclusions."""
import unittest
from datetime import timedelta

from ashare_event.common import digest, parse_time
from scripts import v6_collect as v6


def article(uid, at, text, edit=0):
    stamp = int(at.timestamp())
    return dict(id=uid, ctime=stamp, modified_time=stamp+edit, content=text,
                title='示例股份签订战略合作协议')


class SupplementalNews(unittest.TestCase):
    anchor = parse_time('2025-02-21T14:05:00')
    config = dict(processing_minutes=5, subject_terms=['示例股份'],
                  events=[dict(name='order', keywords=['订单'])])

    def build(self, items, *, prior=(), hashes=(), history=(), universe=()):
        return v6._build_rows([(self.anchor, items)], universe, self.config, (prior, hashes, history))

    def test_balanced_frozen_schedule(self):
        days = [(self.anchor + timedelta(days=i)).date().isoformat() for i in range(18)]
        planned = v6.schedule(days)
        self.assertEqual([m[:10] for m in planned], days)
        for start in (0, 6, 12):
            self.assertEqual(sorted(t[11:19] for t in planned[start:start+6]), list(v6.ANCHORS))
        self.assertEqual(v6.schedule(days[:12]), planned[:12])
        with self.assertRaises(ValueError):
            v6.schedule(days[::-1])

    def test_revision_and_age_boundaries(self):
        items = [article(i, self.anchor - timedelta(seconds=age), str(i), lag)
                 for i, (age, lag) in enumerate([(10800, 300), (10801, 0), (301, 301), (10, 10),
                                                  (10, 11), (10, -1), (10, 0)])]
        items[-1].pop('modified_time')
        events, audit, sources = self.build(items[::-1])
        self.assertEqual([e['id'] for e in events], ['0', '3'])
        self.assertEqual([r['index'] for r in sources], [6, 3])
        self.assertEqual(dict(v6.Counter(r['reason'] for r in audit)),
                         dict(stale_at_anchor=1, late_revision=1, revision_after_anchor=1,
                              unverified_revision_time=2))
        self.assertTrue(all(r['prior_status'] == 'unseen' for r in events))

    def test_published_time_split(self):
        for (end, previous), current in zip(v6.SPLITS, ('validation', 'holdout', 'forward', 'repeat')):
            at = parse_time(end)
            self.assertEqual(v6._split(at-timedelta(seconds=1)), previous)
            self.assertEqual(v6._split(at), current)

    def test_exclusions_cover_archive_and_current_page(self):
        items = [article(i, self.anchor, text) for i, text in
                 [(1, 'new text'), (2, 'old text'), (3, 'fine'), (3, 'repeated'), (4, 'fine')]]
        events, audit, _ = self.build(items, prior={'1'}, hashes={digest('old text')})
        self.assertEqual([r['id'] for r in events], ['3'])
        self.assertEqual({r['reason'] for r in audit},
                         {'archive_id', 'archive_content', 'duplicate_id', 'duplicate_content'})

    def test_old_text_only_after_observation_and_within_window(self):
        at = self.anchor - timedelta(minutes=30)
        body = '示例股份签订供货合同总金额为5亿元，预计为公司未来经营业绩产生积极影响。'
        first = v6.news.normalize(article('old', at - timedelta(minutes=10), body), self.config)
        newer = [article('new', at, '财联社2月21日电，' + body)]
        for cutoff in (at, self.anchor, at - timedelta(days=31)):
            events, _, _ = self.build(newer, history=[(cutoff, first)])
            self.assertEqual(events[0]['novelty_similarity'], 0)
        events, audit, _ = self.build(newer, history=[(at-timedelta(seconds=1), first)])
        self.assertFalse(events)
        self.assertEqual(audit[0]['reason'], 'near_duplicate')

    def test_past_issuer_names_and_replacement(self):
        stocks = [dict(code='a', name='旧名企业', known_from='2024-01-01'),
                  dict(code='b', name='退市企业', known_from='2024-01-01'),
                  dict(code='a', name='更名企业', known_from='2025-02-22')]
        events, _, _ = self.build([article(1, self.anchor, '旧名企业、退市企业、更名企业')], universe=stocks)
        self.assertEqual([s['name'] for s in events[0]['issuer_matches']], ['旧名企业', '退市企业'])


if __name__ == '__main__':
    unittest.main()
