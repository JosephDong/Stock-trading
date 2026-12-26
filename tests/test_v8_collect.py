"""Offline tests for the independent V8 intraday cohort."""
import io
import unittest
from collections import Counter
from contextlib import redirect_stdout
from datetime import timedelta
from unittest.mock import patch

from ashare_event.common import digest, parse_time
from scripts import v8_collect as v8


def article(uid, at, text, edit=0):
    stamp = int(at.timestamp())
    return dict(id=uid, ctime=stamp, modified_time=stamp + edit, content=text,
                title='示例股份签订战略合作协议')


class IntradayNews(unittest.TestCase):
    am = parse_time('2025-02-21T10:35:00')
    pm = parse_time('2025-02-21T13:30:00')
    config = dict(processing_minutes=5, subject_terms=['示例股份'],
                  events=[dict(name='order', keywords=['订单'])])
    body = '示例股份本次签订供货合同总金额为5亿元，预计为公司未来经营业绩产生积极影响。'

    def build(self, pages, *, prior=(), hashes=(), history=(), universe=()):
        return v8._build_rows(pages, universe, self.config, (prior, hashes, history))

    def test_balanced_independent_schedule(self):
        days = [(self.am + timedelta(days=i)).date().isoformat() for i in range(704)]
        planned = v8.schedule(days)
        self.assertEqual(len(planned), 1408)
        self.assertEqual(planned, sorted(set(planned)))
        self.assertEqual([t[:10] for t in planned], [d for d in days for _ in range(2)])
        for part, clocks in ((planned[::2], v8.MORNING), (planned[1::2], v8.AFTERNOON)):
            counts = Counter(t[11:19] for t in part)
            self.assertEqual(sorted(counts), list(clocks))
            self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)
        self.assertEqual(v8.schedule(days[:20]), planned[:40])
        with self.assertRaises(ValueError):
            v8.schedule(days[::-1])

    def test_three_probes_then_only_remaining_pages(self):
        times = v8.schedule(['2025-02-21', '2025-02-24', '2025-02-25'])
        plan = dict(schedule=times, probe=[times[0], times[3], times[-1]])
        def fetch(moment, _):
            return [article(moment, parse_time(moment), '新稿')]
        with patch.object(v8, '_plan', return_value=(plan, [])), \
                patch.object(v8, '_fetch', side_effect=fetch) as calls, redirect_stdout(io.StringIO()):
            v8.collect()
            order = [call.args[0] for call in calls.call_args_list]
            self.assertEqual(order[:3], plan['probe'])
            self.assertEqual(sorted(order), times)
            calls.reset_mock()
            calls.side_effect = RuntimeError('source unavailable')
            with self.assertRaises(RuntimeError):
                v8.collect()
            self.assertEqual(calls.call_count, 1)

    def test_same_day_inclusive_open_lunch_age_and_close(self):
        for cutoff, stamp, reason in (
                ('10:15:00', '09:29:59', 'outside_intraday'), ('10:15:00', '09:30:00', None),
                ('13:30:00', '11:59:59', 'stale_at_anchor'), ('13:30:00', '12:00:00', None),
                ('14:50:00', '14:50:00', None), ('14:51:00', '14:50:01', 'outside_intraday')):
            anchor = parse_time('2025-02-21T' + cutoff)
            item = article('a', parse_time('2025-02-21T' + stamp), '正文')
            self.assertEqual(v8._timing(item, anchor, self.config), reason)
        earlier = article('old', self.am - timedelta(days=1), '正文')
        self.assertEqual(v8._timing(earlier, self.am, self.config), 'outside_intraday')

    def test_edits_and_page_provenance(self):
        items = [article(i, self.am - timedelta(seconds=age), str(i), lag)
                 for i, (age, lag) in enumerate([(300, 300), (301, 301), (10, 10),
                                                  (10, 11), (10, -1), (10, 0)])]
        items[-1].pop('modified_time')
        events, audit, sources = self.build([(self.am, items[::-1])])
        self.assertEqual([e['id'] for e in events], ['0', '2'])
        self.assertEqual([r['index'] for r in sources], [5, 3])
        self.assertEqual(dict(Counter(r['reason'] for r in audit)),
                         dict(late_revision=1, revision_after_anchor=1, unverified_revision_time=2))
        self.assertTrue(all(r['prior_status'] == 'unseen' for r in events))

    def test_prior_and_within_page_exact_duplicates(self):
        items = [article(i, self.am, text) for i, text in
                 [(1, 'new text'), (2, 'old text'), (3, 'fine'), (3, 'repeated'), (4, 'fine')]]
        events, audit, _ = self.build([(self.am, items)], prior={'1'}, hashes={digest('old text')})
        self.assertEqual([r['id'] for r in events], ['3'])
        self.assertEqual({r['reason'] for r in audit},
                         {'archive_id', 'archive_content', 'duplicate_id', 'duplicate_content'})

    def test_previous_text_only_after_cutoff(self):
        at = self.am - timedelta(minutes=30)
        first = v8.news.normalize(article('old', at - timedelta(minutes=10), self.body), self.config)
        pages = [(self.am, [article('new', at, '财联社2月21日电，' + self.body)])]
        for cutoff in (at, self.am, at - timedelta(days=31)):
            events, _, _ = self.build(pages, history=[(cutoff, first)])
            self.assertEqual(events[0]['novelty_similarity'], 0)
        events, audit, _ = self.build(pages, history=[(at - timedelta(seconds=1), first)])
        self.assertFalse(events)
        self.assertEqual(audit[0]['reason'], 'near_duplicate')

    def test_same_page_suppression_without_future_similarity(self):
        at = self.am - timedelta(minutes=15)
        first = article('a', at, self.body, edit=180)
        changed = article('b', at + timedelta(seconds=1), self.body.replace('5亿', '6亿'))
        retold = article('c', at + timedelta(seconds=2), '财联社2月21日电，' + self.body)
        last = article('d', self.pm, self.body.replace('5亿', '7亿'))
        events, audit, _ = self.build([(self.pm, [last]), (self.am, [changed, retold, first])])
        self.assertEqual([e['id'] for e in events], ['a', 'b', 'd'])
        self.assertEqual([e['novelty_similarity'] for e in events[:2]], [0, 0])
        self.assertGreater(events[-1]['novelty_similarity'], 0.5)
        self.assertEqual((audit[0]['reason'], audit[0]['event_group']), ('near_duplicate', 'a'))

    def test_source_index_and_raw_text_verification(self):
        items = [article(i + 1, self.am, str(i)) for i in range(v8.PAGE_SIZE)]
        events, audit, sources = self.build([(self.am, items)])
        plan = dict(schedule=[self.am.isoformat()])
        payload = dict(url='https://www.cls.cn/v1/roll/get_roll_list?rn=50&last_time=%d' % self.am.timestamp(),
                       response=dict(errno=0, data=dict(roll_data=items)))
        with patch.object(v8, 'read_json', return_value=payload):
            self.assertEqual(v8._verify_pages(events, audit, sources, plan, self.config), 50)
            items[0]['content'] = 'changed'
            with self.assertRaises(ValueError):
                v8._verify_pages(events, audit, sources, plan, self.config)

    def test_snapshot_and_split_boundaries(self):
        for (end, previous), current in zip(v8.SPLITS, ('validation', 'holdout', 'forward', 'repeat')):
            at = parse_time(end)
            self.assertEqual(v8._split(at - timedelta(seconds=1)), previous)
            self.assertEqual(v8._split(at), current)
        stocks = [dict(code='a', name='旧名企业', known_from='2024-01-01'),
                  dict(code='a', name='更名企业', known_from='2025-02-22')]
        items = [article(1, self.am, '旧名企业、更名企业')]
        events, _, _ = self.build([(self.am, items)], universe=stocks)
        self.assertEqual([s['name'] for s in events[0]['issuer_matches']], ['旧名企业'])


if __name__ == '__main__':
    unittest.main()
