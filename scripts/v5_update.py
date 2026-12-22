"""Only after completion, retire the holdout and create a new, untested fit."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from shutil import copyfile

from ashare_event.common import digest, parse_time, read_json, write_csv, write_json
from ashare_event.cycle_training import label_pairs
from ashare_event.incremental_cycle import fingerprint
from ashare_event.incremental_data import archive_usage
from ashare_event.research_a import ready_rows
from ashare_event.strategy_a_v2 import predict_candidate
from ashare_event.v4_model import at_quantile, eligible_events, families, fit
from ashare_event.v4_pipeline import time_now
from scripts.v5_data import OUT, BLIND, PLAN, V3, division
from scripts.v5_open import DESCRIPTIONS
from scripts.v5_test import verify_access
from scripts.v5_train import SETTINGS, with_opening

NEXT = OUT.parent/'20261222-v5-next'


def retired_inputs():
    receipt = verify_access()
    if receipt['status'] != 'complete':
        raise PermissionError('The original blind evaluation must finish before training on its labels')
    return dict(receipt=fingerprint(OUT/'access.json'), model=fingerprint(OUT/'model.json'),
                evaluation=fingerprint(OUT/'evaluation.json'), retired_period='2026-06-22 to 2026-11-30',
                policy='refit the locked family, penalties and percentile unchanged, no reuse for testing')


def extend(previous, history, new_rows, cutoff):
    if previous['cutoff'] != parse_time(PLAN['blind_start']).isoformat():
        raise ValueError('Expected the pre-evaluation model')
    prior = ready_rows(history,parse_time(previous['cutoff']))
    if previous['fit_hash'] != digest([(r['news_id'],r['code'],r['target']) for r in prior]):
        raise ValueError('Previous labels do not reproduce the original fit')
    old_groups = {r['event_group'] for r in history}
    old_ids = {r['news_id'] for r in history}
    if not new_rows or any(r['news_id'] in old_ids or r['event_group'] in old_groups or
                           not parse_time(previous['cutoff']) <= parse_time(r['published_at']) < cutoff
                           for r in new_rows):
        raise ValueError('Overlapping or misdated incremental input')
    usable = ready_rows(history+new_rows,cutoff)
    if len(usable) <= len(prior):
        raise ValueError('No new mature outcomes')
    fields = families(read_json(V3)['features'])['news']
    if previous['family']=='R3':
        fields += list(DESCRIPTIONS)
    updated = at_quantile(fit(usable,fields,previous['alpha'],SETTINGS[0]),previous['selection_quantile'])
    return {**previous, **updated, 'fit_events':len({r['event_group'] for r in usable}),
            'cutoff':cutoff.isoformat(), 'evaluation_status':'awaiting_new_holdout'}


def main():
    sources = retired_inputs()
    path = NEXT/'model.json'
    if (NEXT/'receipt.json').exists():
        old = read_json(NEXT/'receipt.json')
        if old['sources'] != sources or fingerprint(path) != old['model_sha256']:
            raise PermissionError('New fit differs from the archived version')
        return
    previous = read_json(OUT/'model.json')
    wait = previous['rule']['open_wait']
    history = [r for s in PLAN['development'] for r in read_json(OUT/('labels_%s_%d.json'%(s,wait)))]
    # Reuse exactly the already acquired observations. Never request a later price.
    with TemporaryDirectory() as scratch:
        replay_dir = Path(scratch)
        for file in OUT.glob('*.json'):
            copyfile(file,replay_dir/file.name)
        part = division('blind', replay_dir)
        if fingerprint(replay_dir/'coverage_blind.json') != fingerprint(OUT/'coverage_blind.json'):
            raise ValueError('The post-test replay changed data coverage')
    rows, prices, days, start, end = with_opening(part,wait) if wait else part
    cfg, execution, training = SETTINGS
    _, status = label_pairs(eligible_events(rows),prices,days,end,previous['rule'],execution,
                            {**training,'execution_mode':cfg['account']['execution_mode']})
    status = [{**r,'source_period':'retired_blind'} for r in status]
    model = extend(previous, history, status, end)
    write_json(NEXT/'labels.json',status)
    write_json(path,model)
    stored = read_json(path)
    new = ready_rows(status,end)
    if model['weights'] == previous['weights'] or any(predict_candidate(r,stored)!=predict_candidate(r,model) for r in new):
        raise ValueError('Refit did not update or round-trip')
    archive_usage([dict(news_id=r['news_id'],code=r['code'],event_group=r['event_group'],status=r['status'],
                        purpose='retired_blind_fit',return_exposed=True) for r in status], BLIND.name,NEXT.name)
    left, right = [dict(zip(m['features'],m['weights'])) for m in [previous,model]]
    changes = [dict(因子=n,检验版权重=left.get(n),追加重训权重=right.get(n),变化=right.get(n,0)-left.get(n,0))
               for n in sorted(set(left)|set(right))]
    write_csv(NEXT/'新增样本前后权重.csv',sorted(changes,key=lambda x:-abs(x['变化'])))
    receipt = dict(sources=sources,completed=time_now(),model_sha256=fingerprint(path),new_pairs=len(new),
                   labels_sha256=fingerprint(NEXT/'labels.json'),status=dict(Counter(r['status'] for r in status)),
                   changed=sum(abs(r['变化'])>1e-12 for r in changes),fit_pairs=model['fit_pairs'],
                   fit_events=model['fit_events'],threshold=model['threshold'],last_outcome=model['last_outcome'],
                   tested=False)
    write_json(NEXT/'receipt.json',receipt)
    print({k:v for k,v in receipt.items() if k not in ('sources','model_sha256','labels_sha256')})


if __name__ == '__main__':
    main()
