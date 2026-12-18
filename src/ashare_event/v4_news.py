"""Chronological, price-free cohorts from archived CLS pages. No market access."""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
import unicodedata
from bisect import bisect_right
from collections import Counter, defaultdict, deque
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path

from .common import CHINA, ROOT, parse_time, read_json, write_json
from .cycle_selection import split_of
from .news import normalize, whitelisted


DEFAULT_DIR = ROOT / 'data/batches/v4_history'
WINDOW = timedelta(days=30)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class SnapshotIndex:
    """Use the last complete snapshot at publication, including removals and renames."""
    def __init__(self, universe):
        snapshots = defaultdict(dict)
        for item in universe:
            at = parse_time(item['known_from'])
            value = {k: item[k] for k in ('code', 'name', 'known_from')}
            if snapshots[at].setdefault(item['code'], value) != value:
                raise ValueError('Conflicting names for a code at a single snapshot')
        self.dates = sorted(snapshots)
        self.tables = []
        for at in self.dates:
            table = defaultdict(list)
            for value in snapshots[at].values():
                if len(value['name']) >= 3:
                    table[value['name'][:3]].append(value)
            self.tables.append(dict(table))

    def matches(self, row):
        idx = bisect_right(self.dates, parse_time(row['published_at'])) - 1
        if idx < 0:
            return []
        names = self.tables[idx]
        text = row['title'] + ' ' + row['content']
        hits = {}
        for i in range(len(text) - 2):
            for issuer in names.get(text[i:i+3], ()):
                if text.startswith(issuer['name'], i):
                    hits[issuer['code']] = issuer
        return [hits[code] for code in sorted(hits)]


def prior_exposure(root=ROOT):
    """Conservatively include earlier mapped events that fed rolling evaluation."""
    screened = root / 'data/screened/news.sqlite'
    usage = root / 'data/used/usage.sqlite'
    with closing(sqlite3.connect(usage.as_uri() + '?mode=ro', uri=True)) as db:
        used = {r[0] for r in db.execute('SELECT DISTINCT news_id FROM usage')}
    with closing(sqlite3.connect(screened.as_uri() + '?mode=ro', uri=True)) as db:
        used.update(r[0] for r in db.execute("SELECT DISTINCT news_id FROM decisions WHERE reason='mapped'"))
        pairs = list(db.execute('SELECT DISTINCT id,hash FROM screenings'))
    return {'used_ids': used, 'used_hashes': {h for i, h in pairs if i in used},
            'screened_ids': {i for i, _ in pairs}, 'screened_hashes': {h for _, h in pairs}}


def _exposure(row, prior):
    for level in ('used', 'screened'):
        if row['id'] in prior.get(level + '_ids', ()) or row['content_hash'] in prior.get(level + '_hashes', ()):
            return level
    return 'unseen'


def _key(text):
    text = unicodedata.normalize('NFKC', text).lower()
    text = re.sub(r'财联社\d{1,2}月\d{1,2}日电', '', text)
    return re.sub(r'[^\w%+-]|_', '', text)


def _grams(text, n):
    return {text[i:i+n] for i in range(len(text) - n + 1)}


def _facts(row):
    # Preserve new amounts, direction changes and terminations even in boilerplate reports.
    title = unicodedata.normalize('NFKC', row['title'])
    body = unicodedata.normalize('NFKC', row['content'])
    return (tuple(re.findall(r'[-+]?\d+(?:\.\d+)?%?', title)),
            tuple(re.findall(r'[-+]?\d[\d,]*(?:\.\d+)?(?:%|[万亿]?(?:美元|元|股|吨|台|套))', body)),
            frozenset(re.findall(r'终止|取消|否认|不属实|未获|尚未|预减|下调|下降|亏损|减持', title + body)))


class _Recent:
    """Inverted index over past titles and bodies. No global vocabulary or future frequency."""
    def __init__(self):
        self.records = deque()
        self.postings = defaultdict(set)
        self.by_id = {}

    def observe(self, row):
        at = parse_time(row['published_at'])
        while self.records and self.records[0][0] < at - WINDOW:
            _, key = self.records.popleft()
            title, body, *_ = self.by_id.pop(key)
            for gram in title | body:
                self.postings[gram].remove(key)
                if not self.postings[gram]:
                    del self.postings[gram]
        headline = _key(row['title'])
        article = _key(re.sub(r'^\s*[【\[].*?[】\]]', '', row['content']))
        title = _grams(headline, 3)
        body = _grams(article, 5)
        issuers = frozenset(r['code'] for r in row['issuer_matches'])
        facts = _facts(row)
        candidates = Counter()
        for gram in title | body:
            if gram in self.postings:
                candidates.update(self.postings[gram])
        duplicate, nearest = None, 0.0
        for key, overlap in candidates.items():
            previous_title, previous_body, codes, previous_facts, group = self.by_id[key]
            if issuers != codes:
                continue
            total = len(title) + len(previous_title) + len(body) + len(previous_body)
            similarity = 2.0 * overlap / total
            nearest = max(nearest, similarity)
            if facts != previous_facts or similarity < .72:
                continue
            t = 2 * len(title & previous_title) / max(1, len(title) + len(previous_title))
            b = 2 * len(body & previous_body) / max(1, len(body) + len(previous_body))
            if (len(body) >= 16 and b >= .92) or (len(title) >= 8 and t >= .90 and b >= .70):
                pair = (-similarity, group)
                duplicate = min(duplicate, pair) if duplicate else pair
        key = row['id']
        group = duplicate[1] if duplicate else key
        self.by_id[key] = (title, body, issuers, facts, group)
        self.records.append((at, key))
        for gram in title | body:
            self.postings[gram].add(key)
        return group, nearest


def prepare_rows(items, universe, config, cycle, prior=None, history=(), audit=None):
    """Normalize raw CLS items. Optional previously retained history must precede the batch."""
    start, end = map(parse_time, (config['start'], config['end']))
    pool, recent = SnapshotIndex(universe), _Recent()
    prior = prior or {}
    ids, hashes, output = {}, {}, []
    if audit is None:
        audit = []
    last = None
    for row in history:
        at = parse_time(row['published_at'])
        if not row['historical_text_safe'] or (last and last > at):
            raise ValueError('Expected safe, chronological history')
        last = at
        ids[row['id']] = hashes[row['content_hash']] = row['event_group']
        recent.observe(row)
    for item in sorted(items, key=lambda r: (parse_time(r['ctime']), str(r['id']),
                                            parse_time(r.get('modified_time') or r['ctime']))):
        when, uid = parse_time(item['ctime']), str(item['id'])
        if last and when < last:
            raise ValueError('The historical warm-up must not overlap earlier batch timestamps')
        group = None
        if not start <= when <= end:
            reason = 'out_of_bounds'
        elif not item.get('modified_time') or parse_time(item['modified_time']) < when:
            reason = 'unverified_revision_time'
        else:
            row = normalize(item, config)
            if not row['historical_text_safe']:
                reason = 'late_revision'
            elif not row['content']:
                reason = 'empty'
            elif uid in ids:
                reason, group = 'duplicate_id', ids[uid]
            elif row['content_hash'] in hashes:
                reason, group = 'duplicate_content', hashes[row['content_hash']]
                ids[uid] = group
            else:
                row['issuer_matches'] = pool.matches(row)
                group, similarity = recent.observe(row)
                ids[uid] = hashes[row['content_hash']] = group
                if group == uid:
                    row.update(event_group=group, novelty_similarity=round(similarity, 8),
                               prior_status=_exposure(row, prior), split=split_of(row['published_at'], cycle),
                               whitelist_eligible=whitelisted(row['title'] + ' ' + row['content'], config))
                    output.append(row)
                    continue
                reason = 'near_duplicate'
        audit.append({'id': uid, 'published_at': when.isoformat(), 'reason': reason, 'event_group': group})
    # Retrospective exposure metadata must never be used as a predictor or to choose a representative.
    for level in ('screened', 'used'):
        groups = {ids[uid] for uid in prior.get(level + '_ids', ()) if uid in ids}
        groups.update(hashes[h] for h in prior.get(level + '_hashes', ()) if h in hashes)
        for row in output:
            if row['event_group'] in groups and row['prior_status'] != 'used':
                row['prior_status'] = level
    return output


def _write_lines(path, records):
    with path.open('x', encoding='utf-8', newline='\n') as fp:
        for row in records:
            fp.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')


def load_news(directory=DEFAULT_DIR):
    directory = Path(directory)
    manifest = read_json(directory / 'manifest.json')
    path = directory / 'news.jsonl'
    if manifest['status'] != 'complete' or manifest['news_sha256'] != sha(path):
        raise ValueError('Unfinished or altered V4 news batch')
    with path.open(encoding='utf-8') as fp:
        return [json.loads(line) for line in fp]


def build(directory=DEFAULT_DIR, root=ROOT, *, include_extra=False):
    directory = Path(directory)
    start = time.monotonic()
    config_path, cycle_path = root / 'configs/default.json', root / 'configs/incremental_cycle.json'
    config, cycle = read_json(config_path), read_json(cycle_path)
    universe = root / cycle['legacy_run'] / 'historical_universe.json'
    sources = [config_path, cycle_path, universe, root / 'data/screened/news.sqlite', root / 'data/used/usage.sqlite']
    paths = sorted((root / 'data/raw/news').glob('*.json'))
    if not paths:
        raise ValueError('No archived CLS pages')
    extra = []
    if include_extra:
        extra = sorted((root / 'data/raw/v4_bulletins').glob('*.json'))
        if not extra:
            raise ValueError('The supplemental CLS cache is empty')
        paths.extend(extra)
        schedule = root / 'data/batches/v4_schedule.json'
        if schedule.exists():
            sources.append(schedule)
    manifest = {'status': 'running', 'started_at': datetime.now(CHINA).isoformat(),
                'source': '财联社历史电报缓存，采集锚点周围的不连续样本，覆盖概率未知。',
                'processing_minutes': config['processing_minutes'], 'start': config['start'], 'end': config['end'],
                'training_end_exclusive': cycle['training_end_exclusive'],
                'validation_end_exclusive': cycle['validation_end_exclusive'],
                'prior_status': 'used = usage or earlier mapped decisions, screened = other archive entries including probes',
                'universe': 'latest full snapshot on or before publication, names of at least three characters',
                'dedup': 'first eligible ID, normalized content hash, prior 30 days of similar articles',
                'raw_pages': len(paths), 'extra_pages': len(extra), 'network_calls': 0,
                'inputs_sha256': {p.relative_to(root).as_posix(): sha(p) for p in sources + paths},
                'source_sha256': {name: sha(Path(__file__).with_name(name)) for name in (
                    'v4_news.py', 'news.py', 'common.py', 'cycle_selection.py')}}
    directory.mkdir(parents=True, exist_ok=False)
    write_json(directory / 'manifest.json', manifest)
    try:
        items = []
        for p in paths:
            payload = p.read_bytes()
            if hashlib.sha256(payload).hexdigest() != manifest['inputs_sha256'][p.relative_to(root).as_posix()]:
                raise ValueError('Input changed during processing: ' + p.name)
            items.extend(json.loads(payload)['response']['data']['roll_data'])
        audit = []
        rows = prepare_rows(items, read_json(universe), config, cycle, prior_exposure(root), audit=audit)
        if not rows or len(rows) + len(audit) != len(items):
            raise ValueError('Incomplete news processing')
        for name, records in (('news', rows), ('exclusions', audit)):
            path = directory / (name + '.jsonl')
            _write_lines(path, records)
            manifest[name + '_sha256'] = sha(path)
        manifest.update(status='complete', raw_rows=len(items), raw_ids=len({str(item['id']) for item in items}),
                        retained=len(rows),
                        exclusions=dict(Counter(r['reason'] for r in audit)),
                        sampled_days=len({r['published_at'][:10] for r in rows}),
                        counts_by_month=dict(Counter(r['published_at'][:7] for r in rows)),
                        counts_by_prior_status=dict(Counter(r['prior_status'] for r in rows)),
                        unmodified=sum(r['modified_at'] == r['published_at'] for r in rows),
                        whitelist_count=sum(r['whitelist_eligible'] for r in rows),
                        matches=sum(bool(r['issuer_matches']) for r in rows),
                        by_split={s: dict(Counter(r['prior_status'] for r in rows if r['split'] == s))
                                  for s in ('train', 'validation', 'holdout')})
    except Exception as exc:
        manifest.update(status='failed', error=str(exc))
        raise
    finally:
        manifest.update(finished_at=datetime.now(CHINA).isoformat(), seconds=time.monotonic() - start)
        write_json(directory / 'manifest.json', manifest)
    return manifest


def build_batch(*, include_extra=True, destination=ROOT / 'data/batches/v4_pool'):
    """Build a new immutable pool with optional independently scheduled pages."""
    return build(destination, include_extra=include_extra)


if __name__ == '__main__':
    result = build()
    print({k: result[k] for k in ('raw_rows', 'retained', 'exclusions', 'counts_by_prior_status',
                                  'whitelist_count', 'matches', 'by_split', 'seconds')})
