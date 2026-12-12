"""Incremental historical sampling and compact, append-only research archives.

Article bodies live once (zlib compressed) in screened/news.sqlite. Batch files
and used/usage.sqlite contain references only; collect_incremental returns the
usual hydrated news dictionaries for the existing pipeline.
"""
from __future__ import annotations

import json
import random
import sqlite3
import zlib
from datetime import datetime
from pathlib import Path

from .common import CHINA, ROOT, digest, parse_time, read_json, write_json
from .news import clean_text, fetch_page, month_ranges, normalize, whitelisted


def _connect(root=None):
    root = Path(root or ROOT)
    path = root / 'data/screened/news.sqlite'
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(str(path))
    db.executescript('''
      CREATE TABLE IF NOT EXISTS bodies(hash TEXT PRIMARY KEY, body BLOB NOT NULL);
      CREATE TABLE IF NOT EXISTS articles(
        id TEXT NOT NULL, hash TEXT NOT NULL, metadata TEXT NOT NULL,
        PRIMARY KEY(id,hash));
      CREATE INDEX IF NOT EXISTS article_hash ON articles(hash);
      CREATE TABLE IF NOT EXISTS screenings(
        id TEXT NOT NULL, hash TEXT NOT NULL, origin TEXT NOT NULL,
        batch_id TEXT NOT NULL, screened_at TEXT NOT NULL,
        PRIMARY KEY(id,hash,origin,batch_id));
    ''')
    return db


def _archive(db, row, origin, batch_id):
    row = dict(row)
    body = clean_text(row.pop('content', ''))
    key = digest(body)
    row['content_hash'] = key
    row['id'] = str(row['id'])
    db.execute('INSERT OR IGNORE INTO bodies VALUES (?,?)',
               (key, sqlite3.Binary(zlib.compress(body.encode('utf-8'), 9))))
    db.execute('INSERT OR IGNORE INTO articles VALUES (?,?,?)',
               (row['id'], key, json.dumps(row, ensure_ascii=False)))
    db.execute('INSERT OR IGNORE INTO screenings VALUES (?,?,?,?,?)',
               (row['id'], key, origin, batch_id, datetime.now(CHINA).isoformat()))
    return {'id': row['id'], 'content_hash': key}


def _load(db, references):
    rows = []
    for ref in references:
        found = db.execute('SELECT a.metadata,b.body FROM articles a JOIN bodies b ON a.hash=b.hash WHERE a.id=? AND a.hash=?',
                           (str(ref['id']), ref['content_hash'])).fetchone()
        if found is None:
            raise ValueError('Missing screened article: ' + str(ref['id']))
        row = json.loads(found[0])
        row['content'] = zlib.decompress(found[1]).decode('utf-8')
        rows.append(row)
    return rows


def screened_articles(references):
    """Read exactly the referenced revisions without updating the screening archive."""
    path = ROOT / 'data/screened/news.sqlite'
    db = sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)
    try:
        rows = _load(db, references)
        if any(digest(row['content']) != row['content_hash'] for row in rows):
            raise ValueError('Archived article content differs from the registered hash')
        return rows
    finally:
        db.close()


def _import_history(db, root):
    paths = sorted(set(list((root / 'data').glob('news_*.json')) +
                       list((root / 'data/snapshots').glob('*.json'))))
    counts = {}
    for path in paths:
        value = read_json(path)
        rows = value.get('news', []) if isinstance(value, dict) else value
        if not isinstance(rows, list):
            continue
        accepted = 0
        for row in rows:
            if isinstance(row, dict) and 'id' in row and 'content' in row:
                _archive(db, row, str(path.relative_to(root)), 'legacy')
                accepted += 1
        counts[str(path.relative_to(root))] = accepted
    db.commit()
    return counts


def _cached_rows(root):
    # Raw responses were retrieved, but are not automatically screened samples.
    rows = {}
    for path in sorted((root / 'data/raw/news').glob('*.json')):
        value = read_json(path)
        for row in value.get('response', {}).get('data', {}).get('roll_data', []):
            rows.setdefault(str(row['id']), row)
    return sorted(rows.values(), key=lambda item: (-int(item['ctime']), str(item['id'])))


def collect_incremental(config, batch_id, count=1000):
    """Collect unseen unique articles, stratified by month and four time segments.

    Quotas apply before whitelist filtering. Inclusion probabilities are unknown:
    this is a systematic historical cache/API sample, not a random market census.
    A completed batch is immutable and can be resumed without fetching again.
    """
    if Path(batch_id).name != batch_id or batch_id in ('.', '..'):
        raise ValueError('batch_id must be a single directory name')
    root = Path(ROOT)
    destination = root / 'data/batches' / batch_id
    destination.mkdir(parents=True, exist_ok=True)
    refs_path, manifest_path = destination / 'candidates.json', destination / 'manifest.json'
    fingerprint = digest({'version': 2, 'config': config, 'count': count})
    db = _connect(root)
    try:
        imported = _import_history(db, root)
        if manifest_path.exists():
            saved = read_json(manifest_path)
            if saved['config_hash'] != fingerprint:
                raise ValueError('Existing batch has different configuration')
            if saved['status'] == 'complete':
                return _load(db, read_json(refs_path)['news_refs'])
        previous = read_json(refs_path)['news_refs'] if refs_path.exists() else []
        results = _load(db, previous)
        ids = {str(row[0]) for row in db.execute("SELECT DISTINCT id FROM screenings WHERE batch_id NOT LIKE 'probe_%'")}
        hashes = {row[0] for row in db.execute("SELECT DISTINCT hash FROM screenings WHERE batch_id NOT LIKE 'probe_%'")}
        legacy_ids = {str(row[0]) for row in db.execute("SELECT DISTINCT id FROM screenings WHERE batch_id='legacy'")}
        legacy_hashes = {row[0] for row in db.execute("SELECT DISTINCT hash FROM screenings WHERE batch_id='legacy'")}
        cached = _cached_rows(root)
        universe = read_json(root / 'data/universe.json')
        universe = universe.get('issuers', universe.get('universe', [])) if isinstance(universe, dict) else universe
        issuer_names = [r['name'] for r in universe if len(r['name']) >= 3]
        rng = random.Random(config['seed'])
        months = list(month_ranges(parse_time(config['start']), parse_time(config['end'])))
        if count < len(months):
            months = [months[i] for i in sorted(random.Random(config['seed']).sample(range(len(months)), count))]
        sampling = []
        status = {'batch_id': batch_id, 'config_hash': fingerprint, 'status': 'running',
                  'requested': count, 'imported_sources': imported,
                  'legacy_unique_ids': len(legacy_ids), 'legacy_unique_hashes': len(legacy_hashes),
                  'sampling_design': 'month x four calendar segments; seeded internal anchor; 40% title-identified issuer stratum, 60% unrestricted',
                  'selection_probability': None, 'sampling_bias': 'not uniform random; anchor proximity and predeclared issuer oversampling',
                  'source': '财联社 official free historical roll API / preserved raw responses',
                  'started_at': datetime.now(CHINA).isoformat()}

        def save():
            db.commit()
            ordered = sorted(results, key=lambda row: (row['published_at'], row['id']))
            write_json(refs_path, {'batch_id': batch_id, 'screened_store': 'data/screened/news.sqlite',
                                  'news_refs': [{'id': r['id'], 'content_hash': r['content_hash']} for r in ordered]})
            status.update(accepted=len(results), sampling=sampling,
                          whitelist_count=sum(r['whitelist_eligible'] for r in results),
                          historical_text_safe_count=sum(r['historical_text_safe'] for r in results))
            write_json(manifest_path, status)

        def accept(item, left, right, month_index, segment, stratum):
            published = parse_time(item['ctime'])
            if not left <= published <= right:
                return False
            row = normalize(item, config)
            if not row['content'] or row['id'] in ids or row['content_hash'] in hashes:
                return False
            corporate = any(name in row['title'] for name in issuer_names)
            if stratum == 'issuer' and not corporate:
                return False
            row.update(whitelist_eligible=whitelisted(row['title'] + ' ' + row['content'], config),
                       batch_id=batch_id, sample_month=month_index, sample_segment=segment,
                       selection_probability=None, screening_status='candidate_before_strategy_a',
                       sampling_stratum=stratum, title_identified_issuer=corporate)
            _archive(db, row, 'incremental_candidate', batch_id)
            results.append(row)
            ids.add(row['id'])
            hashes.add(row['content_hash'])
            return True

        try:
            save()
            for month_index, (left, right) in enumerate(months):
                quota = count // len(months) + int(month_index < count % len(months))
                for segment in range(4):
                    lo = left + (right - left) * (segment / 4)
                    hi = left + (right - left) * ((segment + 1) / 4)
                    needed = quota // 4 + int(segment < quota % 4)
                    anchor = lo + (hi - lo) * rng.uniform(.2, .8)
                    accepted = sum(r.get('sample_month') == month_index and r.get('sample_segment') == segment for r in results)
                    issuer_needed = int(needed * .4)
                    issuer_accepted = sum(r.get('sample_month') == month_index and r.get('sample_segment') == segment and r.get('sampling_stratum') == 'issuer' for r in results)
                    pool = [item for item in cached if lo <= parse_time(item['ctime']) <= anchor]
                    cursor = int(anchor.timestamp())
                    for page_index in range(config.get('max_pages_per_anchor', 20) + 1):
                        for item in pool:
                            if issuer_accepted >= issuer_needed:
                                break
                            if accept(item, lo, anchor, month_index, segment, 'issuer'):
                                issuer_accepted += 1
                                accepted += 1
                        if issuer_accepted >= issuer_needed:
                            for item in pool:
                                if accepted >= needed:
                                    break
                                accepted += int(accept(item, lo, anchor, month_index, segment, 'unrestricted'))
                        if accepted >= needed:
                            break
                        if page_index >= config.get('max_pages_per_anchor', 20):
                            break
                        page = fetch_page(cursor, config['page_size'], config)
                        if not page:
                            break
                        next_cursor = min(int(item['ctime']) for item in page)
                        if next_cursor >= cursor:
                            page = fetch_page(cursor, config['page_size'] * 3, config)
                            if not page or min(int(item['ctime']) for item in page) >= cursor:
                                raise RuntimeError('Cannot exhaust same-second boundary: ' + str(cursor))
                            next_cursor = min(int(item['ctime']) for item in page)
                        pool.extend(page)
                        if next_cursor < lo.timestamp():
                            break
                        cursor = next_cursor
                    if accepted != needed:
                        raise RuntimeError('Incomplete month %s segment %s: %s/%s' % (month_index, segment, accepted, needed))
                sampling.append({'start': left.isoformat(), 'end': right.isoformat(), 'accepted': quota})
                save()
                print('incremental month %s/%s accepted %s' % (month_index + 1, len(months), len(results)), flush=True)
            if len(results) != count:
                raise RuntimeError('Incomplete candidate count')
            status.update(status='complete', completed_at=datetime.now(CHINA).isoformat(),
                          legacy_id_overlap=len(legacy_ids.intersection(r['id'] for r in results)),
                          legacy_hash_overlap=len(legacy_hashes.intersection(r['content_hash'] for r in results)))
            save()
            return sorted(results, key=lambda row: (row['published_at'], row['id']))
        except Exception as exc:
            status.update(status='failed', error=type(exc).__name__ + ': ' + str(exc))
            save()
            raise
    finally:
        db.close()


def archive_usage(records, batch_id, run_id):
    """Append idempotent per-run exposure/partition/label references, no bodies.

    Each input record requires news_id or id. Remaining structured fields may
    describe purpose, split, label, features and exposure. Body fields are refused.
    """
    path = Path(ROOT) / 'data/used/usage.sqlite'
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(path)) as db:
        db.execute('CREATE TABLE IF NOT EXISTS usage (key TEXT PRIMARY KEY, batch_id TEXT NOT NULL, run_id TEXT NOT NULL, news_id TEXT NOT NULL, record TEXT NOT NULL, logged_at TEXT NOT NULL)')
        added = 0
        for value in records:
            row = dict(value)
            if any(key in row for key in ('content', 'body', 'article_body')):
                raise ValueError('used archive accepts references only, not article bodies')
            news_id = str(row.get('news_id', row.get('id', '')))
            if not news_id:
                raise ValueError('usage record requires news_id or id')
            key = digest({'batch_id': batch_id, 'run_id': str(run_id), 'record': row})
            cursor = db.execute('INSERT OR IGNORE INTO usage VALUES (?,?,?,?,?,?)',
                                (key, batch_id, str(run_id), news_id, json.dumps(row, ensure_ascii=False), datetime.now(CHINA).isoformat()))
            added += cursor.rowcount
    return added


def archive_screening(records, batch_id, version):
    """Save structured decisions without copying bodies or overwriting history."""
    with _connect() as db:
        db.execute('''CREATE TABLE IF NOT EXISTS decisions(
          key TEXT PRIMARY KEY, batch_id TEXT NOT NULL, version TEXT NOT NULL,
          news_id TEXT NOT NULL, event_group TEXT, split TEXT, whitelist INTEGER,
          reason TEXT, sample_probability REAL, stratum TEXT, seed INTEGER,
          scores TEXT, record TEXT NOT NULL, logged_at TEXT NOT NULL)''')
        db.execute('CREATE INDEX IF NOT EXISTS decision_lookup ON decisions(batch_id,version,split)')
        added = 0
        for value in records:
            row = dict(value)
            if any(key in row for key in ('content', 'body', 'article_body')):
                raise ValueError('screening decisions accept references only')
            news_id = str(row.get('news_id', row.get('id', '')))
            if not news_id:
                raise ValueError('screening record requires news_id or id')
            key = digest({'batch_id': batch_id, 'version': str(version), 'record': row})
            added += db.execute('INSERT OR IGNORE INTO decisions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                                (key, batch_id, str(version), news_id, row.get('event_group'),
                                 row.get('split'), int(row['whitelist']) if 'whitelist' in row else None,
                                 row.get('reason'), row.get('sample_probability'), row.get('stratum'),
                                 row.get('seed'), json.dumps(row.get('scores', {}), ensure_ascii=False),
                                 json.dumps(row, ensure_ascii=False), datetime.now(CHINA).isoformat())).rowcount
    return added
