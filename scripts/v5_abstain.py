"""Secondary research on exposed periods only. Does not change the V5 release."""
from datetime import timedelta

import numpy as np

from ashare_event.common import digest, parse_time, read_json, write_csv, write_json
from ashare_event.incremental_cycle import fingerprint
from ashare_event.research_a import ready_rows
from ashare_event.strategy_a_v2 import predict_candidate
from ashare_event.train_strategy_a import fit_ridge
from ashare_event.v4_pipeline import time_now
from scripts.v5_data import OUT, PLAN, division
from scripts.v5_train import SETTINGS, fit_one, measure, pooled, replay

FOLDER = OUT.parent / '20261222-v5-abstain'
SPEC = dict(variants=['reference','positive','stable'], training='same mature R1 examples and alpha',
            stability='strictly positive in at least 75 percent of 200 publication-week bootstrap refits',
            seed=20261222, repeats=200, minimum_fraction=.75,
            role='post-hoc diagnostics on previously exposed data, never used to select the primary')


def historical(rows, start):
    if any(r['source_period'] not in PLAN['development'] for r in rows):
        raise PermissionError('No blind records in this diagnostic')
    return ready_rows([r for r in rows if parse_time(r['published_at']) < start], start)


def resampled(known, model, rng, times):
    # One draw for an entire week. Keep all stock labels of the same event together.
    indices = {}
    for i, r in enumerate(known):
        day = parse_time(r['published_at']).date()
        indices.setdefault(day-timedelta(days=day.weekday()), []).append(i)
    weeks = sorted(indices)
    for _ in range(times):
        batch = []
        for number, choice in enumerate(rng.randint(len(weeks), size=len(weeks))):
            for index in indices[weeks[choice]]:
                r = known[index]
                batch.append({**r, 'news_id': (number, r['news_id'])})
        yield fit_ridge(batch, model['features'], model['alpha'])


def screens(events, model, refits):
    pairs = [(e['id'],c) for e in events for c in e['candidates'] if c['eligible']]
    features = np.array([[c['features'][name] for name in model['features']] for _,c in pairs])
    positive = np.zeros(len(pairs), dtype=int)
    count = 0
    for refit in refits:
        z = (features - np.asarray(refit['mean'])) / np.asarray(refit['scale'])
        positive += (refit['intercept'] + z @ np.asarray(refit['weights'])) > 0.
        count += 1
    if not count:
        raise ValueError('Missing stability fits')
    audit = {}
    for (news,c), n in zip(pairs,positive):
        score = predict_candidate(c, model)
        frac = float(n)/count
        allowed = score >= model['threshold']
        audit[news,c['code']] = dict(id=news,code=c['code'], score=score, positive_fraction=frac,
                                    reference=allowed, positive=allowed and score>0,
                                    stable=allowed and score>0 and frac >= SPEC['minimum_fraction'])
    return audit


def restrict(block, audit, key):
    rows, *rest = block
    return ([{**e, 'candidates': [
        {**c, 'eligible':bool(c['eligible'] and audit[e['id'],c['code']][key])}
        for c in e['candidates']]} for e in rows], *rest)


def period(split, history, results):
    if split not in PLAN['development']:
        raise PermissionError('Exposed periods only')
    data = division(split, FOLDER)
    events, prices, days, left, end = data
    history.extend(read_json(OUT/('labels_%s_0.json'%split)))
    starts = [parse_time(t) for t in SETTINGS[0]['development_folds']] if split=='train' else [left]
    for start, stop in zip(starts,starts[1:]+[end]):
        name = start.date().isoformat() if split=='train' else split
        part = [e for e in events if start <= parse_time(e['published_at']) < stop-timedelta(days=PLAN['reserve_days'])]
        model = read_json(OUT/'folds'/name/'R1_model.json')
        known = historical(history,start)
        if model != fit_one(history, start, 'R1', [e['event_group'] for e in part]):
            raise ValueError('Reference refit changed')
        rng = np.random.RandomState(SPEC['seed'] + len(results))
        audit = screens(part,model,resampled(known,model,rng,SPEC['repeats']))
        write_json(FOLDER/(name+'_scores.json'),list(audit.values()))
        block = part, prices, days, start, stop
        results[name] = {}
        for key in SPEC['variants']:
            screened = restrict(block,audit,key)
            result = replay(screened,model)
            if key=='reference' and digest(result['ledger']) != digest(read_json(OUT/'folds'/name/'R1.json')['ledger']):
                raise ValueError('Reference account mismatch')
            write_json(FOLDER/(name+'_'+key+'.json'),result)
            results[name][key] = measure(result)
            results[name][key+'_stress'] = measure(replay(screened,model,stress=True))
        print('diagnostic',name,'complete',flush=True)


def main():
    path = FOLDER/'design.json'
    config = dict(spec=SPEC, freeze=fingerprint(OUT/'freeze.json'))
    if not path.exists():
        write_json(path,dict(registered=time_now(),config=config))
    if read_json(path)['config'] != config:
        raise ValueError('Diagnostic plan changed')
    history, results = [], {}
    for split in PLAN['development']:
        period(split,history,results)
    stats = {k:pooled([r[k] for r in results.values()]) for k in next(iter(results.values()))}
    write_json(FOLDER/'metrics.json',dict(folds=results,pooled=stats))
    write_csv(FOLDER/'正分门槛分段复核.csv',[dict(阶段=name,策略=k,平仓=m['closed_trades'],净盈亏=m['closed_net_profit'],
              严重亏损=m['severe_loss_trades'],风险分=m['risk_value']) for name,fold in results.items() for k,m in fold.items()])
    text = ['# 正分门槛复核','','使用已看过的六段行情。只检验能否少做预期收益较差的交易，不改动 V5 权重或选模结论。',
            '各段都用当时已成熟的标签重新拟合，复核参考账户流水完全一致后，再独立重跑资金和仓位。各段账户独立启动，表中金额为六段合计。','',
            '| 约束 | 平仓 | 严重亏损 | 严重亏损率 | 净盈亏元 | 双倍滑点盈亏元 |',
            '|---|---:|---:|---:|---:|---:|']
    for key,title in zip(SPEC['variants'],['原分位门槛','再要求得分为正','再要求按周重抽 200 次时至少 75% 得分为正']):
        m = stats[key]
        text.append('| %s | %d | %d | %.2f%% | %.2f | %.2f |'%(title,m['trades'],m['severe'],
                    100*m['severe_rate'],m['profit'],stats[key+'_stress']['profit']))
    text += ['', '正分只表示模型估计的风险调整收益为正。重抽结果反映权重敏感性，不能解释为真实获利概率。新批次未用于这项追加检验。']
    (FOLDER/'正分门槛复核.md').write_text('\n'.join(text)+'\n',encoding='utf8')
    print('\n'.join(text[-5:]))


if __name__ == '__main__':
    main()
