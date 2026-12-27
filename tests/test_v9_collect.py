"""Offline V9 acquisition tests. Every page, disclosure and issuer is synthetic."""
import io
import unittest
from contextlib import redirect_stdout
from datetime import timedelta
from pathlib import Path
from unittest.mock import Mock, patch

from ashare_event.common import digest, parse_time
from scripts import v9_collect as v9


def article(uid, at, content=None, *, title=None, edit=0):
    stamp = int(at.timestamp())
    return dict(id=uid, ctime=stamp, modified_time=stamp + edit,
                title=title or f'标题{uid}', content=content or f'示例正文{uid}')


class IntradaySupplement(unittest.TestCase):
    am = parse_time('2025-02-21T09:59:59')
    pm = parse_time('2025-02-21T14:50:00')
    config = dict(processing_minutes=5, subject_terms=['示例股份'],
                  events=[dict(name='order', keywords=['订单'])])
    body = '示例股份签订一项设备供货合同，总金额为5亿元，预计将对公司未来一年的经营业绩产生积极影响。'

    def build(self, pages, *, ids=(), hashes=(), titles=(), history=(), universe=()):
        archive = (set(ids), set(hashes), set(titles), list(history))
        return v9._build_rows(pages, universe, self.config, archive)

    def test_schedule_excludes_only_the_previously_sampled_instants(self):
        days = ['2025-02-21', '2025-02-24']
        expected = [f'{day}T{clock}+08:00' for day in days
                    for clock in ('09:59:59', '11:30:00', '13:19:59', '14:50:00')]
        self.assertEqual(v9.schedule(days), expected)
        self.assertEqual(v9.schedule(days, skipped=[expected[1], expected[-1]]),
                         expected[:1] + expected[2:-1])
        for invalid in (days[::-1], days + [days[-1]]):
            with self.assertRaises(ValueError):
                v9.schedule(invalid)

    def test_full_plan_skips_old_cutoffs_even_with_different_page_sizes(self):
        days = [(parse_time(v9.FIRST) + timedelta(days=i)).date().isoformat() for i in range(703)]
        days.append(v9.LAST)
        old = dict(inputs={}, sessions=days, snapshots=list(v9.SNAPSHOTS), split_end_exclusive={})
        all_times = v9.schedule(days)
        skipped = all_times[1::4][:135] + all_times[3::4][:205]
        pages = [Path(f'{int(parse_time(t).timestamp())}_150.json') for t in skipped]
        with patch.object(v9, 'read_json', return_value={'plan': old}), \
                patch.object(v9, '_archives', return_value=([], [], pages)), \
                patch.object(v9, '_hashes', return_value={}):
            plan = v9._plan()
        self.assertEqual(plan['skipped'], sorted(skipped))
        self.assertEqual(len(plan['schedule']), 2476)
        self.assertEqual(sorted(plan['schedule'] + skipped), all_times)

    def test_collect_only_fetches_missing_pages_in_order_with_pause(self):
        moments = v9.schedule(['2025-02-21'])
        missing = moments[::2]

        def path(moment):
            stub = Mock()
            stub.exists.return_value = moment not in missing
            return stub

        with patch.object(v9, '_registered', return_value=dict(schedule=moments)), \
                patch.object(v9, 'read_json', return_value=dict(request_pause_seconds=.01)), \
                patch.object(v9, '_path', side_effect=path), patch.object(v9, '_read_page'), \
                patch.object(v9.news, 'fetch_page') as fetch, redirect_stdout(io.StringIO()):
            v9.collect()
        self.assertEqual([c.args[0] for c in fetch.call_args_list],
                         [int(parse_time(moment).timestamp()) for moment in missing])
        for request in fetch.call_args_list:
            self.assertEqual(request.args[1], 50)
            self.assertGreaterEqual(request.args[2]['request_pause_seconds'], 1)
            self.assertEqual(request.kwargs['cache_dir'], v9.RAW)

    def test_plan_drift_never_refreshes_exposure_or_starts_download(self):
        with patch.object(v9, 'PLAN') as plan, patch.object(v9, 'read_json', return_value={'plan': {}}), \
                patch.object(v9, '_plan', return_value={'inputs': {'old.json': 'changed'}}), \
                patch.object(v9, 'prior_exposure') as export, patch.object(v9, 'write_json') as write, \
                patch.object(v9.news, 'fetch_page') as fetch:
            plan.exists.return_value = True
            for operation in (v9.register, v9.collect):
                with self.assertRaisesRegex(ValueError, 'Frozen V9'):
                    operation()
            export.assert_not_called()
            write.assert_not_called()
            fetch.assert_not_called()

    def test_offline_mode_rejects_missing_or_unscheduled_files(self):
        moment = self.am.isoformat()
        plan = dict(schedule=[moment], inputs={})
        with patch.object(v9, 'RAW') as raw, patch.object(v9, '_path', return_value=Path('page.json')), \
                patch.object(v9.news, 'fetch_page') as fetch:
            raw.glob.return_value = []
            with self.assertRaises(FileNotFoundError):
                v9._cached_inputs(plan)
            raw.glob.return_value = [Path('page.json'), Path('extra.json')]
            with self.assertRaisesRegex(ValueError, 'unscheduled'):
                v9._cached_inputs(plan)
            fetch.assert_not_called()

    def test_old_v8_exclusions_and_frozen_exposure_are_preserved(self):
        old = self.pm - timedelta(minutes=100)
        filename = f'{int(self.pm.timestamp())}_50.json'
        pages = [Path(name) / filename for name in ('v6_bulletins', 'v8_bulletins')]
        data = {}
        for source, uid in ((v9.v6.EXPOSURE, 'p6'), (v9.v8.EXPOSURE, 'p8'), (v9.EXPOSURE, 'p9')):
            data[source] = dict(exposure=dict(used_ids=[uid], used_hashes=[], screened_ids=[],
                                             screened_hashes=[uid + '-hash']))
        for path, uid in zip(pages, ('valid', 'too_old')):
            data[path] = dict(response=dict(data=dict(roll_data=[article(uid, old)])))
        with patch.object(v9, '_archives', return_value=([], [], pages)), \
                patch.object(v9, 'read_json', side_effect=data.__getitem__):
            ids, hashes, titles, history = v9._archive(self.config)
        self.assertEqual(ids, {'p6', 'p8', 'p9', 'valid', 'too_old'})
        self.assertIn('p9-hash', hashes)
        self.assertIn('标题too_old', titles)
        self.assertIn(digest('示例正文too_old'), hashes)
        self.assertEqual([(seen, row['id']) for seen, row in history], [(self.pm, 'valid')])

    def test_same_day_window_and_ninety_minute_boundary(self):
        for cutoff, stamp, allowed in (
                ('09:59:59', '09:29:59', False), ('09:59:59', '09:30:00', True),
                ('11:30:00', '09:59:59', False), ('11:30:00', '10:00:00', True),
                ('13:19:59', '11:49:58', False), ('13:19:59', '11:49:59', True),
                ('14:50:00', '13:19:59', False), ('14:50:00', '13:20:00', True),
                ('14:50:00', '14:50:00', True), ('14:50:01', '14:50:01', False)):
            with self.subTest(cutoff=cutoff, stamp=stamp):
                anchor = parse_time('2025-02-21T' + cutoff)
                item = article('a', parse_time('2025-02-21T' + stamp))
                events, audit, _ = self.build([(anchor, [item])])
                self.assertEqual((len(events), len(audit)), (int(allowed), int(not allowed)))
        previous = article('a', self.am - timedelta(days=1))
        self.assertFalse(self.build([(self.am, [previous])])[0])

    def test_revision_deadlines_and_original_indices(self):
        ages_and_edits = [(300, 300), (301, 301), (10, 10), (10, 11), (10, -1), (10, 0)]
        items = [article(i, self.am - timedelta(seconds=age), edit=edit)
                 for i, (age, edit) in enumerate(ages_and_edits, 1)]
        items[-1].pop('modified_time')
        events, audit, sources = self.build([(self.am, items[::-1])])
        self.assertEqual([e['id'] for e in events], ['1', '3'])
        self.assertEqual([s['index'] for s in sources], [5, 3])
        self.assertCountEqual([e['reason'] for e in audit],
                              ['late_revision', 'revision_after_anchor',
                               'unverified_revision_time', 'unverified_revision_time'])

    def test_id_body_and_title_exclusions_across_archive_and_batch(self):
        items = [article('1', self.am), article('2', self.am, '旧正文'),
                 article('3', self.am, title='旧标题'), article('4', self.am),
                 article('4', self.am, '其他正文', title='其他标题'),
                 article('5', self.am, '示例正文4'), article('6', self.am, title='标题4')]
        later = article('7', self.pm, title='标题4')
        events, audit, _ = self.build([(self.am, items), (self.pm, [later])],
                                      ids=['1'], hashes=[digest('旧正文')], titles=['旧标题'])
        self.assertEqual([row['id'] for row in events], ['4'])
        self.assertCountEqual([row['id'] for row in audit], list('1234567'))
        self.assertEqual(events[0]['prior_status'], 'unseen')

    def test_history_visible_only_strictly_before_publication(self):
        at = self.am - timedelta(minutes=10)
        previous = article('a', at - timedelta(minutes=5), self.body)
        past = v9.news.normalize(previous, self.config)
        pages = [(self.am, [article('b', at, '财联社2月21日电，' + self.body)])]
        for observed in (at, self.am):
            events, _, _ = self.build(pages, history=[(observed, past)])
            self.assertEqual(events[0]['novelty_similarity'], 0)
        events, audit, _ = self.build(pages, history=[(at - timedelta(seconds=1), past)])
        self.assertFalse(events)
        self.assertEqual(audit[0]['reason'], 'near_duplicate')

    def test_same_page_deduplication_does_not_feed_novelty(self):
        at = self.am - timedelta(minutes=5)
        first = article('a', at, self.body, edit=180)
        changed = article('b', at + timedelta(seconds=1), self.body.replace('5亿', '6亿'))
        retold = article('c', at + timedelta(seconds=2), '财联社2月21日电，' + self.body)
        later = article('d', self.pm, self.body.replace('5亿', '7亿'))
        pages = [(self.am, [retold, changed, first]), (self.pm, [later])]
        events, audit, _ = self.build(pages)
        self.assertEqual([r['id'] for r in events], ['a', 'b', 'd'])
        self.assertEqual([r['novelty_similarity'] for r in events[:2]], [0, 0])
        self.assertGreater(events[-1]['novelty_similarity'], .5)
        self.assertEqual((audit[0]['reason'], audit[0]['event_group']), ('near_duplicate', 'a'))

    def test_issuer_snapshot_at_publication(self):
        stocks = [dict(code='a', name='旧名企业', known_from='2024-01-01'),
                  dict(code='a', name='更名企业', known_from='2025-02-21T09:58:00+08:00')]
        item = article('a', self.am - timedelta(minutes=5), '旧名企业、更名企业')
        events, _, _ = self.build([(self.am, [item])], universe=stocks)
        self.assertEqual([i['name'] for i in events[0]['issuer_matches']], ['旧名企业'])
        self.assertEqual(events[0]['split'], 'validation')

    def test_provenance_covers_every_page_slot_exactly_once(self):
        items = [article(i, self.am) for i in range(1, 51)]
        events, audit, sources = self.build([(self.am, items)], ids=['1'])
        self.assertEqual((len(events), len(audit)), (49, 1))
        plan = dict(schedule=[self.am.isoformat()])
        screening = [dict(id=e['id'], split=e['split'], codes=[], mapped=False,
                          eligible=False, reason='no_positive_mapping') for e in events]
        v9._check(events, audit, sources, screening, plan, self.config)
        for invalid in ([], [dict(audit[0], index=sources[0]['index'])],
                        [dict(audit[0], page='wrong.json')]):
            with self.assertRaises(ValueError):
                v9._check(events, invalid, sources, screening, plan, self.config)

    def test_raw_page_binds_excluded_id_and_retained_content(self):
        items = [article(i, self.am) for i in range(1, 51)]
        rows = self.build([(self.am, items)], ids=['1'])
        plan = dict(schedule=[self.am.isoformat()])
        payload = dict(url='https://www.cls.cn/v1/roll/get_roll_list?rn=50&last_time=%d' % self.am.timestamp(),
                       response=dict(errno=0, data=dict(roll_data=items)))
        with patch.object(v9, 'read_json', return_value=payload):
            self.assertEqual(v9._verify_pages(*rows, plan, self.config), 50)
            items[0]['id'] = 'changed'
            with self.assertRaisesRegex(ValueError, 'source ID'):
                v9._verify_pages(*rows, plan, self.config)
            items[0]['id'] = 1
            items[1]['content'] = '改写'
            with self.assertRaisesRegex(ValueError, 'retained text'):
                v9._verify_pages(*rows, plan, self.config)

    def test_complete_cached_run_and_manifest_verification_in_memory(self):
        day = self.am.date().isoformat()
        plan = dict(sessions=[day], schedule=[self.am.isoformat()], skipped=[], split_end_exclusive={},
                    maximum_anchor_lag_minutes=90)
        data = {v9.CONFIG: self.config}
        lines = {}

        def save(name, records):
            lines[name] = records
            return digest(records)

        def screen(records, *_):
            return [dict(id=r['id'], split=r['split'], codes=[], eligible=False,
                         mapped=False, reason='no_positive_mapping') for r in records]

        manifest = Mock()
        manifest.exists.return_value = False
        memory = patch.multiple(
            v9, MANIFEST=manifest, _registered=lambda: plan, _cached_inputs=lambda _: {}, _code=lambda: {},
            read_json=data.__getitem__, write_json=data.__setitem__, _universe=lambda: [],
            _archive=lambda _: ({'1'}, set(), set(), []),
            _read_page=lambda _: [article(i, self.am) for i in range(1, 51)],
            _save=save, _lines=lines.__getitem__, load_news=lambda _: lines['news'],
            sha=lambda path: digest(lines[path.stem]))
        with memory, patch.object(v9.v6, '_screen', side_effect=screen), \
                patch.object(v9.news, 'fetch_page') as fetch, redirect_stdout(io.StringIO()):
            self.assertEqual(v9.prepare()['retained'], 49)
            self.assertEqual(data[manifest]['raw'], 50)
            self.assertEqual(data[manifest]['pages'], 1)
            data[manifest]['raw'] = 49
            with self.assertRaisesRegex(ValueError, 'manifest mismatch'):
                v9.verify()
            lines['provenance'][0]['id'] = 'tampered'
            with self.assertRaisesRegex(ValueError, 'Altered V9 provenance'):
                v9.verify()
            fetch.assert_not_called()


if __name__ == '__main__':
    unittest.main()
