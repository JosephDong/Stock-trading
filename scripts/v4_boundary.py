"""Validation-only diagnostic. Does censoring all late signals change the comparison?"""
from datetime import timedelta

from ashare_event.common import write_csv, write_json
from ashare_event.v4_data import RUN, partition
from ashare_event.v4_model import evaluate, inputs, safe
from ashare_event.v4_pipeline import verify


def main():
    state, settings = verify(RUN), inputs()
    events, prices, calendar, start, end = partition('validation')
    table = []
    for days in (0, 7, 14):
        last = (end-timedelta(days=days)).isoformat()
        division = ([r for r in events if r['published_at'] < last], prices, calendar, start, end)
        for name in ('old','matched','refit','news','full'):
            spec = state['suite'][name]
            replay = evaluate(division, spec['model'], spec['mode'], spec['delay'], settings)
            m = replay['metrics']
            if days == 0 and m != state['metrics'][name]:
                raise ValueError('Original validation could not be reproduced')
            table.append({'提前停止接收信号天数':days,'模型':name,'最后信号界限不含':last,
                          '净盈亏元':round(m['ending_equity']-m['initial_cash'],2),
                          '成交事件':m['filled_events'],'严重亏损':m['severe_loss_trades'],
                          '期末持仓':m['open_positions'],'风险得分':m['risk_value'],
                          '覆盖通过':safe(m,settings[0]['min_validation_fills']),
                          '原日收益风险目标':m['objective']})
    write_csv(RUN/'验证期末持仓敏感性.csv',table)
    write_json(RUN/'validation_sensitivity.json',{'purpose':'Post-selection validation diagnostic only',
               'fixed_primary':state['primary'],'fixed_action':state['action'],'rows':table})
    for r in table:
        if r['模型'] in ('refit','news','full'):
            print(r['提前停止接收信号天数'],r['模型'],r['净盈亏元'],r['严重亏损'],r['期末持仓'])


if __name__=='__main__':
    main()
