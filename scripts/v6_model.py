"""Estimate deployed returns separately from severe-loss risk for V6."""
from collections import Counter
from datetime import timedelta

import numpy as np

from ashare_event.common import digest, parse_time, read_json
from ashare_event.cycle_training import label_pairs
from ashare_event.research_a import ready_rows
from ashare_event.strategy_a_v2 import predict_candidate
from ashare_event.train_strategy_a import fit_ridge
from ashare_event.v4_model import at_quantile, evaluate, families, fit
from scripts.v5_train import SETTINGS, measure, trading_rule
from scripts.v6_data import CFG, SPLITS, V3


def make_labels(part, split):
    rows,prices,days,left,end = part
    if split=='repeat' or any(r['split']!=split for r in rows):
        raise PermissionError('Review cohort is unavailable for this fit')
    _,status = label_pairs(rows,prices,days,end,trading_rule(0),SETTINGS[1],
                           {**SETTINGS[2],'execution_mode':'interval_confirmed'})
    return [{**r,'source_period':split,'origin':'v6_extra'} for r in status]


def permitted(rows, cut, future):
    if any(r['source_period'] not in SPLITS[:-1] or r['split']!='train' for r in rows):
        raise ValueError('Invalid fitting history')
    known = ready_rows([r for r in rows if parse_time(r['published_at'])<cut],cut)
    if not known or {r['event_group'] for r in known}.intersection(future):
        raise ValueError('Maturity or event overlap')
    return known


def weights(rows):
    """Bound the influence of stocks purchased together, preserving one vote per article."""
    n = Counter(r['event_group'] for r in rows)
    days = [parse_time(r['label_entry_at']).date() for r in rows]
    volume = Counter()
    for d,r in zip(days,rows):
        volume[d] += 1/n[r['event_group']]
    w = np.array([1/(n[r['event_group']]*np.sqrt(volume[d])) for d,r in zip(days,rows)])
    return w * len(n)/w.sum()


def logistic(z, y, w, alpha):
    """Weighted L2 logistic regression by damped Newton steps. Intercept is unpenalized."""
    if not np.all(np.isfinite(z)) or not np.all(w>0) or not 0<np.average(y,weights=w)<1 or alpha<=0:
        raise ValueError('Invalid logistic fit')
    x = np.column_stack((np.ones(len(y)),z))
    beta = np.zeros(x.shape[1])
    penalty = np.full(len(beta),float(alpha))
    penalty[0] = 0.
    probability = np.average(y,weights=w)
    beta[0] = np.log(probability/(1-probability))
    def loss(b):
        u = x@b
        return w@(np.logaddexp(0.,u)-u*y) + .5*(penalty*b)@b
    for step in range(60):
        p = 1./(1.+np.exp(-np.clip(x@beta,-40.,40.)))
        grad = x.T@(w*(p-y))+penalty*beta
        if np.max(np.abs(grad))<1e-6:
            return {'intercept':float(beta[0]),'weights':beta[1:].tolist(),'alpha':alpha,'steps':step}
        hessian = x.T@((w*p*(1-p))[:,None]*x)+np.diag(penalty)
        delta = np.linalg.solve(hessian,grad)
        scale = 1.
        while scale>1e-6 and loss(beta-scale*delta)>loss(beta)+1e-12:
            scale *= .5
        beta -= scale*delta
    raise ValueError('Risk regression failed to converge')


def predict(row,model):
    net = predict_candidate(row,model)
    if 'risk' not in model:
        return net,None
    risk = model['risk']
    z = (np.array([row['features'][n] for n in model['features']])-model['mean'])/model['scale']
    odds = risk['intercept']+z@risk['weights']
    p = float(1/(1+np.exp(-np.clip(odds,-40.,40.))))
    return net-model['severe_cost']*p,p


def hurdle(rows,features,settings):
    resolved = [r for r in rows if r['label_status']=='closed' and r['entry_cash']>0]
    y = np.array([r['severe'] for r in resolved],dtype=float)
    if y.sum()<settings['min_severe'] or len(y)-y.sum()<settings['min_severe']:
        raise ValueError('Insufficient severe or normal outcomes')
    supports = {n:len(resolved)-max(Counter(r['features'][n] for r in resolved).values()) for n in features}
    names = [n for n in features if supports[n]>=CFG['min_support']]
    w = weights(resolved)
    training = [{**r,'target':min(r['deployed_return'],settings['upper_return'])} for r in resolved]
    model = fit_ridge(training,names,settings['mean_alpha'],w)
    x = np.array([[r['features'][n] for n in names] for r in resolved])
    risk = logistic((x-model['mean'])/model['scale'],y,w,settings['logit_alpha'])
    model.update(risk=risk,support=supports,severe_cost=settings['severe_cost'],fit_pairs=len(resolved),
                 fit_hash=digest([(r['news_id'],r['code'],r['target'],r['severe']) for r in training]),
                 nonfills_omitted=len(rows)-len(resolved),severe_examples=int(y.sum()),
                 last_outcome=max(r['observed_until'] for r in resolved))
    model['selection_quantile'] = CFG['included_quantile']
    model['threshold'] = float(np.quantile([predict(r,model)[0] for r in resolved],model['selection_quantile']))
    return model


def train(old,extra,cut,events):
    from scripts.v6_factors import DESCRIPTIONS
    future = {e['event_group'] for e in events}
    prior = permitted(old,cut,future)
    all_known = permitted(old+extra,cut,future)
    if len({(r['news_id'],r['code']) for r in all_known})!=len(all_known):
        raise ValueError('Duplicate training pair')
    legacy = families(read_json(V3)['features'])
    additional = legacy['full']+list(DESCRIPTIONS)
    suite = {}
    for key in CFG['variants']:
        data = prior if key=='V5' else all_known
        fields = legacy['news'] if key in ('R1','V5') else additional
        if key=='R3':
            model = hurdle(data,fields,CFG['hurdle'])
            fitted = [r for r in data if r['label_status']=='closed' and r['entry_cash']>0]
        else:
            model = at_quantile(fit(data,fields,CFG['alpha'],SETTINGS[0]),CFG['included_quantile'])
            fitted = data
        suite[key] = {**model,'family':key,'cutoff':cut.isoformat(),'purpose':'historical_research_only',
                      'fit_events':len({r['event_group'] for r in fitted}),'rule':trading_rule(0)}
        if parse_time(model['last_outcome'])>=cut:
            raise PermissionError('Forward-looking fit')
    return suite


def replay(part,model,stress=False):
    rows,prices,calendar,start,stop = part
    scores,prepared = [],[]
    for e in rows:
        stocks = []
        for c in e['candidates']:
            score,risk = predict(c,model)
            if not np.isfinite(score):
                raise ValueError('Invalid prediction')
            scores.append(dict(id=e['id'],code=c['code'],score=score,threshold=model['threshold'],
                               eligible=c['eligible'],estimated_severe_probability=risk))
            stocks.append({**c,'features':{'score':score}})
        prepared.append({**e,'candidates':stocks})
    # Delegate ranking, sizing, commissions and all T+1 fills to the same verified engine.
    identity = dict(features=['score'],mean=[0.],scale=[1.],weights=[1.],intercept=0.,threshold=model['threshold'])
    account = evaluate((prepared,prices,calendar,start,stop),identity,'fitted',CFG['publication_delay'],
                       SETTINGS,stress,rule=model['rule'])
    if any(a['score']!=b['score'] for a,b in zip(account['scores'],scores)):
        raise ValueError('Account score mismatch')
    account['scores'] = scores
    return account


def segment(part,left,right):
    rows,prices,days,_,_ = part
    if not part[3]<=left<right<=part[4]:
        raise ValueError('Outside cohort')
    subset = [e for e in rows if left<=parse_time(e['published_at'])<right-timedelta(days=CFG['signal_reserve_days'])]
    keep = {(e['id'],c['code']) for e in subset for c in e['candidates']}
    bounded = {}
    for key in keep.intersection(prices):
        sample = prices[key]
        gaps = [d for d in sample['coverage']['gap_days'] if parse_time(d)<right]
        bounded[key] = {**sample,'coverage':{**sample['coverage'],'gap_days':gaps},
                        'bars':[b for b in sample['bars'] if b['end']<right],
                        'raw_bars':[b for b in sample['raw_bars'] if b['end']<right]}
    return subset,bounded,days,left,right
