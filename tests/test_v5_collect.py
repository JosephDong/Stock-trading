"""Offline tests for prescheduled CLS snapshots and point-in-time news only."""
import unittest
from datetime import timedelta
from unittest.mock import patch

from ashare_event.common import parse_time
from scripts import v5_collect as v5


def article(uid, when, text, delay=0):
    at = int(parse_time(when).timestamp())
    return dict(id=uid, title='示例股份签订重大合作合同', content=text, ctime=at,
                modified_time=at + delay, tags=['future'], stock_list=[dict(code='unused')])


class BlindNews(unittest.TestCase):
    config = dict(start=v5.FIRST, end=v5.LAST + 'T23:59:59+08:00', processing_minutes=5,
                  events=[dict(name='order', keywords=['订单'])], subject_terms=['示例股份'])
    cycle = dict(training_end_exclusive='2025-02-21', validation_end_exclusive='2025-09-15')
    cutoff = parse_time('2026-06-22T14:50:00+08:00')

    def test_sessions_prior_open_fallback_and_gap(self):
        start, end = parse_time(v5.CAL_START), parse_time(v5.CAL_END)
        rows = []
        for i in range((end - start).days + 1):
            day = (start + timedelta(days=i)).date().isoformat()
            rows.append(dict(calendar_date=day, is_trading_day='0' if day in v5.SNAPSHOTS else '1'))
        days, snapshots = v5._sessions(rows)
        self.assertEqual((days[0], days[-1]), (v5.FIRST, v5.LAST))
        self.assertEqual(snapshots, ['2026-06-17', '2026-09-29'])
        with self.assertRaises(ValueError):
            v5._sessions(rows[:10] + rows[11:])

    def test_frozen_plan_two_windows_and_no_drift(self):
        days = ['2026-06-22', '2026-06-23']
        with patch.object(v5, 'PLAN') as path, patch.object(v5, 'write_json') as writer:
            path.exists.return_value = False
            plan = v5._freeze(days, list(v5.SNAPSHOTS), [])
            self.assertEqual(plan['page_size'], 50)
            self.assertEqual(len(set(plan['schedule'])), 2 * len(days))
            for day in days:
                self.assertIn(day + 'T14:50:00+08:00', plan['schedule'])
                self.assertEqual(sum(t[:10] == day for t in plan['schedule']), 2)
            frozen = writer.call_args.args[1]
            path.exists.return_value = True
            original_reader = v5.read_json
            with patch.object(v5, 'read_json', side_effect=lambda p: frozen if p is path else original_reader(p)):
                self.assertEqual(v5._freeze(days, list(v5.SNAPSHOTS), []), plan)
                with self.assertRaises(ValueError):
                    v5._freeze(days[:1], list(v5.SNAPSHOTS), [])
            writer.assert_called_once()

    def test_page_metadata_and_forbidden_enrichment(self):
        row = article('one', v5.FIRST, '示例股份')
        payload = dict(url='https://www.cls.cn/v1/roll/get_roll_list?rn=1&last_time=%d' % self.cutoff.timestamp(),
                       response=dict(errno=0, data=dict(roll_data=[row])))
        [clean] = v5._page(payload, self.cutoff, 1)
        self.assertEqual(set(clean), {'id', 'title', 'content', 'ctime', 'modified_time'})
        with self.assertRaises(ValueError):
            v5._page(payload, self.cutoff, 50)
        with self.assertRaises(ValueError):
            v5._page(payload, self.cutoff + timedelta(seconds=1), 1)
        row['ctime'] = int(self.cutoff.timestamp()) + 1
        with self.assertRaises(ValueError):
            v5._page(payload, self.cutoff, 1)

    def test_revisions_at_decision_and_sampling_boundaries(self):
        reports = [article(i, '2026-06-22T14:40:00', str(i), delay)
                   for i, delay in enumerate([0, 300, 301, -1, 0])]
        del reports[-1]['modified_time']
        reports.extend([article(5, '2026-06-22T14:49:00', 'a', 60),
                        article(6, '2026-06-22T14:49:00', 'b', 61),
                        article(7, '2026-06-21T23:59:59', 'c')])
        pages = [(self.cutoff, reports)]
        events, audit = v5._build_rows(pages, [], [], self.config, self.cycle)
        self.assertEqual([r['id'] for r in events], ['0', '1', '5'])
        self.assertTrue(all(r['split'] == 'blind' and r['historical_text_safe'] for r in events))
        self.assertEqual(dict(v5.Counter(r['reason'] for r in audit)),
                         dict(unverified_revision_time=2, late_revision=1, revision_after_anchor=1, out_of_bounds=1))
        self.assertEqual([r['index'] for r in v5._provenance(events, pages)], [0, 1, 5])
        # The same edit can be admitted on a later planned page if it is then observable.
        pages.append((self.cutoff + timedelta(hours=3), [reports[6]]))
        events, _ = v5._build_rows(pages, [], [], self.config, self.cycle)
        self.assertEqual(v5._provenance(events, pages)[-1]['anchor'], pages[-1][0].isoformat())

    def test_cross_batch_deduplication_and_history_overlap(self):
        text = '示例股份本次签订供货合同总金额为5亿元，预计为公司未来经营业绩产生积极影响。'
        first = article('old', '2026-05-29', text)
        history = v5.prepare_rows([first], [], dict(self.config, start='2026-05-01'), self.cycle)
        reports = [article('old', v5.FIRST, 'same id'),
                   article('repeat', v5.FIRST, text),
                   article('retold', v5.FIRST, '财联社6月22日电，' + text),
                   article('new', v5.FIRST, text.replace('5亿', '6亿'))]
        pages = [(self.cutoff, reports)]
        events, audit = v5._build_rows(pages, [], history, self.config, self.cycle)
        self.assertEqual([r['id'] for r in events], ['new'])
        self.assertEqual({r['reason'] for r in audit}, {'duplicate_id', 'duplicate_content', 'near_duplicate'})
        with self.assertRaises(ValueError):
            v5._build_rows(pages, [], events, self.config, self.cycle)

    def test_snapshot_replaces_disappeared_codes_and_changes_names(self):
        universe = [dict(code='a', name='原名企业', known_from='2026-06-19'),
                    dict(code='b', name='退出企业', known_from='2026-06-19'),
                    dict(code='a', name='新名企业', known_from='2026-10-01'),
                    dict(code='c', name='新增企业', known_from='2026-10-01')]
        text = '原名企业、退出企业、新名企业、新增企业'
        before = article(1, '2026-09-30T23:59:59', '一' + text)
        after = article(2, '2026-10-01T00:00:00', '二' + text)
        events, _ = v5._build_rows([(parse_time('2026-10-09'), [after, before])],
                                    universe, [], self.config, self.cycle)
        self.assertEqual([[m['name'] for m in r['issuer_matches']] for r in events],
                         [['原名企业', '退出企业'], ['新名企业', '新增企业']])


if __name__ == '__main__':
    unittest.main()
