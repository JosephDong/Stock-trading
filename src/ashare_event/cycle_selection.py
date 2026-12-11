"""Price-free event grouping, decision features and train-sample membership."""
from collections import Counter, defaultdict
from itertools import chain
import random
import re

from .common import digest, parse_time
from .news import whitelisted
from .strategy_a import score_news
from .strategy_a_v2 import annotate_news, pair_features, predict_candidate


def split_of(published, config):
    moment = parse_time(published)
    if moment < parse_time(config['training_end_exclusive']):
        return 'train'
    if moment < parse_time(config['validation_end_exclusive']):
        return 'validation'
    return 'holdout'


def supported(row, candidate, config):
    features = candidate['features']
    name = candidate['name']
    title = row['title']
    if features['identity_mismatch'] or any(name_part in title for name_part in config.get('distinct_entities', {}).get(candidate['code'], [])):
        return False
    if name in config['ambiguous_company_names'] and not re.search(re.escape(name) + '[：:]', title):
        return False
    return bool(candidate.get('indirect') or features['actor'] or (name in title and candidate['role'] in ('supplier', 'customer')))


def ranks(candidates, variant, model, expert_threshold, limit):
    def prediction(row):
        return predict_candidate(row, model)

    if variant == 'V1':
        scores = [(c['v1_score'], c) for c in candidates if c['v1_score'] > 0]
    elif variant == 'V2_expert':
        scores = [(c['expert_score'], c) for c in candidates if c['eligible'] and c['expert_score'] >= expert_threshold]
    else:
        scores = [(prediction(c), c) for c in candidates if c['eligible']]
        scores = [(score, c) for score, c in scores if score >= model['threshold']]
    return [c for _, c in sorted(scores, key=lambda pair: (-pair[0], pair[1]['code']))[:limit]]


def prepare_selection(news, legacy, exposed_ids, universe, relations, old_model, execution, config):
    feature_config = old_model['feature_config']
    history = list(chain(legacy, news))
    safe = [r for r in history if r['historical_text_safe']]
    scored = {r['id']: r for r in score_news(safe, universe, relations, execution)}
    audited = {r['id']: r for r in annotate_news(history, universe, relations, execution, feature_config)}
    exposed_groups = {audited[key]['event_group'] for key in exposed_ids if key in audited}
    used, splits, records = set(), defaultdict(list), []
    seed = config['seed']
    threshold = config['v2_expert_threshold']
    limit = execution['max_stocks_per_news']
    for row in sorted(news, key=lambda r: (r['published_at'], r['id'])):
        version = audited[row['id']]
        group = version['event_group']
        split = split_of(row['published_at'], config)
        wl = whitelisted(row['title'] + ' ' + row['content'], execution)
        record = {'id': row['id'], 'event_group': group, 'split': split, 'whitelist': wl,
                  'historical_text_safe': row['historical_text_safe'], 'event_types': row['event_types'], 'seed': seed,
                  'sample_probability': None, 'stratum': None, 'reason': None, 'scores': {}}
        records.append(record)
        if group in exposed_groups:
            record['reason'] = 'matches_previously_used_event'
        elif not wl:
            record['reason'] = 'outside_whitelist'
        elif not row['historical_text_safe']:
            record['reason'] = 'late_text_revision'
        elif group in used:
            record['reason'] = 'duplicate_event_group'
        if record['reason']:
            continue
        v1 = {c['code']: c for c in scored[row['id']]['candidates']}
        v2 = {c['code']: c for c in version['candidate_audit']}
        candidates = []
        for code in sorted(v1.keys() | v2.keys()):
            c = v2.get(code)
            if c is None:
                c = {**v1[code], **pair_features(row, v1[code], feature_config, 1 - version['novelty_similarity'])}
            if code not in v1 and not supported(row, c, execution):
                continue
            pair = {key: c.get(key) for key in ('code', 'name', 'eligible', 'expert_score', 'features', 'role',
                                                'exclusion_reasons', 'evidence_known_at', 'source', 'evidence_text')}
            pair.update(v1_score=v1.get(code, {}).get('score', 0.0), v2_old_prediction=predict_candidate(c, old_model))
            candidates.append(pair)
        record['scores'] = {key: max((c[key] for c in candidates), default=None) for key in ('v1_score', 'expert_score', 'v2_old_prediction')}
        if not candidates:
            record['reason'] = 'no_supported_ashare_mapping'
            continue
        used.add(group)
        baseline = {v: ranks(candidates, v, old_model, threshold, limit) for v in ('V1', 'V2_expert', 'V2_old')}
        hit = any(baseline.values())
        top = {c['code'] for stock_list in baseline.values() for c in stock_list}
        explorer = sorted(candidates, key=lambda c: (not c['eligible'], -c['expert_score'], c['code']))[:limit]
        training = [c for c in candidates if c['code'] in top or c in explorer]
        date = parse_time(row['published_at'])
        stratum = '%sQ%s/%s/%s' % (date.year, (date.month - 1) // 3 + 1, next(iter(row['event_types']), 'other'), 'trigger' if hit else 'below')
        probability = 1.0 if hit else config['explore_probability']
        draw = random.Random(int(digest([seed, stratum, group])[:16], 16)).random()
        record.update(stratum=stratum, sample_probability=probability if split == 'train' else None,
                      sample_draw=draw if split == 'train' else None, sampled=split == 'train' and draw < probability,
                      reason='mapped')
        info = {key: row[key] for key in ('id', 'title', 'source', 'url', 'published_at', 'content_hash')}
        info.update(event_group=group, split=split, candidates=candidates if split != 'train' else training)
        splits[split].append({**info, 'probability': record['sample_probability'], 'sampled': record['sampled'], 'stratum': stratum})
    return dict(splits), records


def proportional_random_pool(train, count, seed):
    groups = defaultdict(list)
    for row in train:
        # Below/trigger is permitted for logging, while the control uses only date/type.
        groups[row['stratum'].rsplit('/', 1)[0]].append(row)
    if not count or not train:
        return set()
    quota = {key: count * len(rows) / len(train) for key, rows in groups.items()}
    integers = {key: int(value) for key, value in quota.items()}
    for key in sorted(quota, key=lambda key: (integers[key] - quota[key], key))[:count - sum(integers.values())]:
        integers[key] += 1
    output = set()
    for key in sorted(groups):
        rows = sorted(groups[key], key=lambda r: digest([seed, 'random-control', r['id']]))
        output.update(r['id'] for r in rows[:integers[key]])
    return output


def selection_counts(records):
    return {split: dict(Counter(r['reason'] for r in records if r['split'] == split))
            for split in ('train', 'validation', 'holdout')}
