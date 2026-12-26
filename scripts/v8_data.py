"""Register V8 news, then acquire bounded price inputs with restartable checkpoints."""
from collections import defaultdict
from datetime import timedelta

from ashare_event.common import ROOT, digest, parse_time, read_json, write_json
from ashare_event.cycle_market import covered_samples, load_price_data, price_windows
from ashare_event.incremental_cycle import fingerprint, source_fingerprints
from ashare_event.incremental_data import archive_usage
from ashare_event.v4_data import V3, V4Client, map_event
from ashare_event.v4_factors import v4_features
from ashare_event.v4_news import load_news
from ashare_event.v4_pipeline import time_now
from scripts.v5_train import SETTINGS
from scripts.v6_data import EDGES, SPLITS, bounds, calendar, locked_write
from scripts.v6_cycle import immutable
from scripts.v8_collect import BATCH, _lines, verify
from scripts.v8_mapping import map_intraday

OUT = ROOT/'runs/20261226-v8'
DESIGN = ROOT/'scripts/v8_design.json'
PLAN = read_json(DESIGN)


def validate_anchor(article, source):
    when, edit, at = map(parse_time, [article['published_at'], article['modified_at'], source['anchor']])
    if (source['id'] != article['id'] or article['prior_status'] != 'unseen'
            or not when <= edit <= min(at, when + timedelta(minutes=5))
            or not when.date() == at.date() or at > when + timedelta(minutes=90)):
        raise ValueError('Article not observable at the scheduled cutoff')
    return at


def union(legacy, precision):
    old = {c['code']: c for c in legacy if c['eligible']}
    direct = {c['code']: c for c in precision if c['eligible']}
    rows = []
    for code in sorted(set(old) | set(direct)):
        c = old.get(code) or direct[code]
        evidence = direct.get(code, {})
        if evidence and evidence['name'] != c['name']:
            raise ValueError('Conflicting issuer identity')
        rows.append({**c, 'legacy': code in old, 'precision': code in direct,
                     'evidence_type': evidence.get('evidence'), 'match': evidence.get('intraday_route')})
    return rows


def map_all():
    events, sources, screen = load_news(BATCH), _lines('provenance'), _lines('screening')
    if not len(events) == len(sources) == len(screen):
        raise ValueError('Incomplete source index')
    args = SETTINGS[1], read_json(V3)['feature_config'], read_json(EDGES)['edges']
    rows, audit = {s: [] for s in SPLITS}, []
    for e, source, check in zip(events, sources, screen):
        anchor = validate_anchor(e, source)
        left, right = bounds(e['split'])
        if not left <= parse_time(e['published_at']) <= anchor < right:
            raise ValueError('Misdated news')
        legacy = map_event(e, *args)
        direct = map_intraday(e, *args)
        if check['id'] != e['id'] or check['codes'] != [c['code'] for c in legacy if c['eligible']]:
            raise ValueError('Historical mapping drift')
        stocks = union(legacy, direct)
        if not stocks:
            continue
        reserve = anchor >= right - timedelta(days=PLAN['reserve_days'])
        audit.append(dict(id=e['id'], split=e['split'], anchor=source['anchor'], reserve=reserve,
                          legacy=check['codes'], direct=[c['code'] for c in direct]))
        if not reserve:
            rows[e['split']].append({**e, 'anchor': source['anchor'], 'candidates': stocks,
                                     'probability': 1., 'origin': 'v8_intraday'})
    return rows, audit


def register():
    verify()
    if PLAN['splits'] != SPLITS:
        raise ValueError('Unexpected calendar')
    rows, audit = map_all()
    files = [DESIGN, BATCH/'manifest.json', V3, EDGES, ROOT/'scripts/v6_plan.json']
    files += [ROOT/'scripts'/name for name in ('v8_mapping.py','v8_data.py','v8_collect.py',
              'v6_data.py','v6_cycle.py','v5_train.py')]
    inputs = {**source_fingerprints(), **{p.relative_to(ROOT).as_posix(): fingerprint(p) for p in files}}
    locked_write(OUT/'plan.json', dict(design=PLAN, inputs=inputs, audit=digest(audit),
                 selections={s:digest(r) for s,r in rows.items()}))
    immutable(OUT/'mapping.json', audit)
    for split, batch in rows.items():
        immutable(OUT/split/'events.json', batch)
        print(split, len(batch), 'events', sum(len(e['candidates']) for e in batch),
              'pairs, direct', sum(c['precision'] for e in batch for c in e['candidates']), flush=True)


def inputs(split):
    plan = read_json(OUT/'plan.json')['state']
    for key, expected in plan['inputs'].items():
        if fingerprint(ROOT/key) != expected:
            raise PermissionError('Changed input '+key)
    rows = read_json(OUT/split/'events.json')
    if digest(rows) != plan['selections'][split] or digest(read_json(OUT/'mapping.json')) != plan['audit']:
        raise PermissionError('Changed investment universe')
    return rows


def access(split):
    keys = [OUT/'plan.json', OUT/'training_plan.json']
    if split != 'train':
        keys += [OUT/split/'models.json', OUT/SPLITS[SPLITS.index(split)-1]/'receipt.json']
    return {p.relative_to(OUT).as_posix():fingerprint(p) for p in keys}


def acquire(split):
    rows = inputs(split)
    stage = OUT/split
    end = bounds(split)[1]
    state = access(split)
    locked_write(stage/'access.json', state)
    if (stage/'market.json').exists():
        if read_json(stage/'market.json')['state'] != state:
            raise PermissionError('Market lock changed')
        return
    archive_usage([dict(news_id=e['id'], event_group=e['event_group'], split=split, code=c['code'],
                        return_exposed=True, purpose='v8_'+split) for e in rows for c in e['candidates']],
                  BATCH.name, OUT.name)
    windows = list(price_windows(rows, end, PLAN['buffer_days']))
    client = V4Client(end)
    try:
        calendar(split, client)
        for i, (code, start, stop, _) in enumerate(windows, 1):
            load_price_data(client, code, start, stop)
            if i % 10 == 0 or i == len(windows):
                print('prices', split, i, '/', len(windows), flush=True)
        write_json(stage/'market.json', dict(state=state, time=time_now(),
                   files={str(p.relative_to(ROOT)):fingerprint(p) for p in sorted(client.used_files)}))
    finally:
        client.close()


def enrich(rows, past):
    # An earlier publication in the same sampled page is not yet history.
    index = {e['id']:e for e in rows}
    history = defaultdict(list)
    for article, source in zip(load_news(BATCH), _lines('provenance')):
        pub = parse_time(article['published_at'])
        at = validate_anchor(article, source)
        for c in index.get(article['id'], {}).get('candidates', []):
            code = c['code']
            daily = past.get(code, {})
            prices = [daily[d] for d in sorted(daily) if
                      (pub - timedelta(days=45)).date().isoformat() <= d < pub.date().isoformat()]
            prior = [item for anchor,item in history[code] if anchor < pub]
            c['features'].update(v4_features(article, c, prices, prior))
        for issuer in article['issuer_matches']:
            history[issuer['code']].append((at,article))


def panel(split):
    rows, stage = inputs(split), OUT/split
    left, right = bounds(split)
    data = read_json(stage/'market.json')
    if data['state'] != access(split) or data['state'] != read_json(stage/'access.json')['state']:
        raise PermissionError('Model or market inputs changed')
    client = V4Client(right, data['files'])
    try:
        days = calendar(split, client)
        samples, coverage = covered_samples(rows, client, days, right,
                       {**SETTINGS[1], 'market_buffer_days':PLAN['buffer_days']})
    finally:
        client.close()
    immutable(stage/'coverage.json', coverage)
    enrich(rows, client.past)
    return rows, {(s['news']['id'],s['candidate']['code']):s for s in samples}, days, left, right


if __name__ == '__main__':
    register()
