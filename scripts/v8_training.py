"""Clock-specific labels, time-ordered refits and historical reference scores."""
from datetime import timedelta

from ashare_event.common import digest, parse_time, read_json
from ashare_event.cycle_training import label_pairs
from ashare_event.research_a import ready_rows
from ashare_event.v4_model import at_quantile, families, fit
from scripts.v6_data import CFG, V3
from scripts.v7_cycle import previous, stored_labels
from scripts.v7_rules import rule_for
from scripts.v7_training import same_predictor, targets
from scripts.v8_data import OUT, PLAN, SETTINGS, SPLITS, bounds, inputs


def rule(speed):
    base = rule_for()
    base.pop('id')
    base['entry_minutes'] = PLAN['timing'][speed]
    return {**base, 'id':digest(base)[:12]}


def clocks(published):
    dt = parse_time(published)
    hm = dt.strftime('%H:%M:%S') if dt.weekday() < 5 else ''
    return dict(morning_release=float('09:30:00' <= hm < '11:30:00'),
                lunch_release=float('11:30:00' <= hm < '13:00:00'),
                afternoon_release=float('13:00:00' <= hm < '15:00:00'))


def signal(e, speed):
    pub, at = map(parse_time, (e['published_at'], e['anchor']))
    if speed not in PLAN['timing'] or not pub <= at <= pub + timedelta(minutes=90):
        raise ValueError('Invalid replay timestamp')
    source = e['published_at']
    origin = source if speed == 'slow' else e['anchor']
    cs = [{**c, 'features':{**c['features'], **clocks(source)}} for c in e['candidates']]
    return {**e, 'published_at':origin, 'source_published_at':source, 'candidates':cs}


def labels(part):
    rows, prices, days, _, end = part
    signals = [signal(e,'observed') for e in rows]
    _, status = label_pairs(signals, prices, days, end, rule('observed'), SETTINGS[1],
                            {**SETTINGS[2], 'execution_mode':'interval_confirmed'})
    source = {e['id']:e['published_at'] for e in rows}
    if len(status) != sum(len(e['candidates']) for e in rows):
        raise ValueError('Missing outcome')
    return [{**r, 'source_published_at':source[r['news_id']]} for r in status]


def combine(old, new, cut, future):
    extra = ready_rows(new,cut)
    past = [{**r,'features':{**r['features'], **clocks(r['published_at'])}} for r in old]
    groups = {r['event_group'] for r in past}
    if groups.intersection(r['event_group'] for r in extra):
        raise ValueError('Reused old event')
    merged = past + extra
    if len({(r['news_id'],r['code']) for r in merged}) != len(merged):
        raise ValueError('Duplicate training pair')
    if {r['event_group'] for r in merged}.intersection(future):
        raise ValueError('Train/test group collision')
    if any(parse_time(r['observed_until']) >= cut or parse_time(r['published_at']) >= cut for r in merged):
        raise ValueError('Label not mature at cutoff')
    return merged


def refit(split):
    final = split == 'next'
    past = SPLITS if final else SPLITS[:SPLITS.index(split)]
    cut = bounds('repeat')[1] if final else bounds(split)[0]
    future = set() if final else {e['event_group'] for e in inputs(split)}
    old = targets([r for s in past for r in stored_labels(s)], cut, 'fixed', '0-144')
    extra = [r for s in past for r in read_json(OUT/s/'labels.json')]
    merged = combine(old, extra, cut, future)
    fields = families(read_json(V3)['features'])['news']
    def train(rows, factors, variant):
        score = at_quantile(fit(rows, factors, CFG['alpha'], SETTINGS[0]), CFG['included_quantile'])
        return {**score, 'fit_events':len({r['event_group'] for r in rows}),
                'intraday_pairs':len(rows)-len(old), 'family':variant,
                'cutoff':cut.isoformat(), 'rule':rule('observed'), 'purpose':'historical_research_only'}
    models = {}
    if not final:
        model = previous(split if split in PLAN['review'] else cut.date().isoformat())
        if not same_predictor(train(old, fields, 'old'), model):
            raise ValueError('Historical reference did not reproduce')
        models['old'] = model
    models['pooled'] = train(merged, fields, 'pooled')
    models['clock'] = train(merged, fields + PLAN['clock_features'], 'clock')
    return models
