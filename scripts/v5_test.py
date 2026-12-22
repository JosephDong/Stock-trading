"""Single dated evaluation, with resumable collection restricted to the locked plan."""
import argparse

from ashare_event.common import ROOT, parse_time, read_json, write_json
from ashare_event.cycle_market import load_calendar, load_price_data, price_windows
from ashare_event.incremental_cycle import fingerprint
from ashare_event.incremental_data import archive_usage
from ashare_event.v4_data import V4Client
from ashare_event.v4_pipeline import time_now
from ashare_event.v4_report import paired_intervals
from scripts.v5_collect import verify as verify_corpus
from scripts.v5_data import BLIND, OUT, PLAN, PREVIOUS, blind_mapping, division
from scripts.v5_train import (SETTINGS, VARIANTS, WAIT, choose, measure, provenance,
                              replay, with_opening)


def state(folder):
    plan = read_json(folder/'plan.json')
    if plan['inputs'] != provenance() or plan['design'] != PLAN:
        raise PermissionError('Training provenance mismatch')
    selection = read_json(folder/'selection.json')
    if choose(selection['folds'])['primary'] != selection['primary']:
        raise PermissionError('Primary does not match the registered selection')
    primary = selection['primary']
    model = read_json(folder/'model.json')
    if (model != read_json(folder/('model_'+primary+'.json')) or model['family'] != primary
            or parse_time(model['last_outcome']) >= parse_time(PLAN['blind_start'])):
        raise PermissionError('Invalid model or outcome cutoff')
    files = ['plan','selection','parity','forward','model','blind_mapping'] + ['model_'+v for v in VARIANTS]
    files += ['labels_%s_%d'%(s,w) for s in PLAN['development'] for w in (0,WAIT)]
    return dict(primary=primary, test_code=fingerprint(ROOT/'scripts/v5_test.py'),
                files={k: fingerprint(folder/(k+'.json')) for k in files})


def lock(folder=OUT):
    verify_corpus()
    current = state(folder)
    if (folder/'freeze.json').exists():
        if current != read_json(folder/'freeze.json')['state']:
            raise PermissionError('Lock already exists with different inputs')
        return
    if any((folder/f).exists() for f in ('access.json','market_blind.json','evaluation.json')):
        raise PermissionError('Blind outcomes already accessed')
    if read_json(folder/'blind_mapping.json') != blind_mapping()[1]:
        raise PermissionError('Blind mapping changed')
    write_json(folder/'freeze.json', dict(time=time_now(), state=current))
    print('Locked', current['primary'], flush=True)


def verify_access(folder=OUT):
    if read_json(folder/'freeze.json')['state'] != state(folder):
        raise PermissionError('Locked inputs changed')
    receipt = read_json(folder/'access.json')
    if receipt['freeze'] != fingerprint(folder/'freeze.json'):
        raise PermissionError('The blind data were opened under a different lock')
    if 'market' in receipt and receipt['market'] != fingerprint(folder/'market_blind.json'):
        raise PermissionError('Market manifest changed')
    if receipt['status'] == 'complete':
        for name, sha in receipt['results'].items():
            if fingerprint(folder/name) != sha:
                raise PermissionError('Stored result changed')
    return receipt


def acquire(folder=OUT):
    lock(folder)
    path = folder/'access.json'
    if not path.exists():
        write_json(path, dict(freeze=fingerprint(folder/'freeze.json'), status='running', started=time_now()))
    receipt = verify_access(folder)
    if 'market' in receipt:
        return
    rows, audit = blind_mapping()
    archive_usage([dict(news_id=e['id'], event_group=e['event_group'], code=c['code'], split='blind',
                        return_exposed=True, purpose='v5_registered_evaluation') for e in rows
                   for c in e['candidates']], BLIND.name, folder.name)
    upper = parse_time(PLAN['blind_end_exclusive'])
    requests = list(price_windows(rows, upper, PLAN['buffer_days']))
    client = V4Client(upper)
    errors = []
    try:
        load_calendar(client, parse_time(PLAN['calendar_start']), parse_time(PLAN['calendar_end']))
        for i, (code, start, end, _) in enumerate(requests,1):
            try:
                load_price_data(client, code, start, end)
            except PermissionError:
                raise
            except (ValueError, RuntimeError, OSError) as exc:
                errors.append(dict(code=code, start=start.isoformat(), error=str(exc)))
                write_json(folder/'acquisition_errors.json', errors)
                if len(errors) >= 5:
                    raise
            if i%20 == 0 or i == len(requests):
                print('blind', i, '/', len(requests), 'errors', len(errors), flush=True)
        if errors:
            raise RuntimeError('Resume to resolve market errors')
        market = dict(corpus=fingerprint(BLIND/'news.jsonl'), selection=audit, errors=[],
                      files={str(p.relative_to(ROOT)): fingerprint(p) for p in sorted(client.used_files)})
        write_json(folder/'market_blind.json', market)
        write_json(path, {**receipt, 'market': fingerprint(folder/'market_blind.json'), 'status':'downloaded'})
    finally:
        client.close()


def gate(primary, stress, reference, forward, intervals):
    return dict(coverage=all(m['marking_complete'] and not m['open_positions'] and not m['missing_or_partial']
                             for m in (primary,stress,reference)),
                size=all(m['filled_events'] >= PLAN['min_blind_fills'] for m in (primary, stress, reference)),
                risk=primary['risk_value'] > 0 and stress['risk_value'] > 0,
                forward=all(m['risk_value'] > 0 and m['marking_complete'] and not m['open_positions']
                            and not m['missing_or_partial'] for m in forward),
                severe=primary['severe_loss_trades']/max(1,primary['closed_trades']) <=
                       reference['severe_loss_trades']/max(1,reference['closed_trades']),
                paired=all(i['vs_matched'][0] > 0 for i in intervals))


def evaluate(folder=OUT):
    receipt = verify_access(folder)
    if receipt['status'] == 'complete':
        return read_json(folder/'evaluation.json')
    if receipt['status'] != 'downloaded':
        raise PermissionError('Finish price collection first')
    part = division('blind', folder)
    primary = read_json(folder/'freeze.json')['state']['primary']
    later = with_opening(part, WAIT)
    accounts = {}
    for key in ['V4', *VARIANTS]:
        model = read_json(PREVIOUS if key=='V4' else folder/('model_'+key+'.json'))
        data = later if model['rule'].get('open_wait') else part
        accounts[key] = replay(data, model)
        accounts[key+'_stress'] = replay(data, model, stress=True)
        if accounts[key]['selected'] != accounts[key+'_stress']['selected']:
            raise ValueError('Stress changed signals')
    for minutes in PLAN['same_signals_waits'][1:]:
        control = replay(with_opening(part, minutes), read_json(folder/'model_R1.json'), wait=minutes)
        if control['selected'] != accounts['R1']['selected']:
            raise ValueError('Timing control changed signals')
        accounts['wait_'+str(minutes)] = control
    intervals = [paired_intervals(accounts[primary], accounts['V4'], {**PLAN, 'bootstrap_blocks': width})
                 for width in PLAN['bootstrap_blocks']]
    metrics = {k: measure(acct) for k,acct in accounts.items()}
    forward = read_json(folder/'forward.json')
    checks = gate(metrics[primary], metrics[primary+'_stress'], metrics['V4'],
                  [forward[primary],forward[primary+'_stress']], intervals)
    result = dict(primary=primary, checks=checks, intervals=intervals, metrics=metrics,
                  decision='paper_only' if all(checks.values()) else 'cash')
    files = {'blind_'+key+'.json': acct for key,acct in accounts.items()}
    files['evaluation.json'] = result
    for name, data in files.items():
        write_json(folder/name, data)
    write_json(folder/'access.json', {**receipt, 'status':'complete', 'completed': time_now(),
               'results': {name:fingerprint(folder/name) for name in files}})
    print(primary, result['decision'], checks, flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['lock','acquire','evaluate','all'])
    action = parser.parse_args().action
    if action == 'lock':
        lock()
    if action in ('acquire','all'):
        acquire()
    if action in ('evaluate','all'):
        evaluate()
