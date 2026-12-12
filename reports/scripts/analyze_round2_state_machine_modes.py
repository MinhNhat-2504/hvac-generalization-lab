"""Read completed V1 device/state traces; no causal fresh-air attribution."""
import csv,json
import energy_campaign_worker as b
ROOT=b.REPO/'experiments/round2/state_machine_20261205'
OUT=b.REPO/'experiments/round2/state_machine_v2_20261205'
def main():
    records=[]
    for c in b.read(ROOT/'intervention_plan.json')['screen']:
        t=dict(c,group='screen',arm='combined',steps=8640);stem=ROOT/'jobs'/b.key(t)
        if not stem.with_suffix('.states.json').exists():continue
        result=b.read(stem.with_suffix('.json'));assert result['trace_sha256']==b.sha(stem.with_suffix('.csv'))
        with stem.with_suffix('.csv').open() as f:rows=list(csv.DictReader(f))
        refpath=b.ROOT/'results/training'/(c['building']+'__'+c['weather']+'__V12.csv')
        with refpath.open() as f:ref=list(csv.DictReader(f))
        events=b.read(stem.with_suffix('.states.json'))['events'];assert len(events)==len(rows)==len(ref)==8640
        modes={};empty={k:0. for k in ('reference','candidate')}
        for i,(x,y,e) in enumerate(zip(rows,ref,events)):
            assert e['step']==i and float(x['epoch'])==float(y['epoch']) and float(x['occupancy'])==float(y['occupancy'])
            z=modes.setdefault(e['mode'],dict(steps=0,reference_energy_carbon=0.,candidate_energy_carbon=0.,candidate_gas_kwh=0.,candidate_fan_kwh=0.));z['steps']+=1
            z['reference_energy_carbon']+=float(y['energy'])+float(y['carbon']);z['candidate_energy_carbon']+=float(x['energy'])+float(x['carbon']);z['candidate_gas_kwh']+=float(x['boiler_gas_kwh']);z['candidate_fan_kwh']+=float(x['fan_kwh'])
            if float(x['occupancy'])<=0:empty['reference']+=float(y['energy'])+float(y['carbon']);empty['candidate']+=float(x['energy'])+float(x['carbon'])
        for z in modes.values():z['change_percent']=100*(z['candidate_energy_carbon']/z['reference_energy_carbon']-1) if z['reference_energy_carbon'] else None
        records.append(dict(case=c,modes=modes,empty_energy_carbon=empty,loss_change_percent=100*((-sum(float(x['reward']) for x in rows))/(-sum(float(x['reward']) for x in ref))-1),trace_sha256=result['trace_sha256']))
    b.write(OUT/'v1_mode_accounting.json',dict(status='completed_subset_only',completed=len(records),planned=10,cases=records,scope='V12 andcandidate compared at identical clock steps using candidate mode labels. Mode-conditioned accounting, NOT causal attribution or implementable savings bound. OFF includes safety episodes. Incomplete cases omitted explicitly; no zero-fill. Fresh-air overhead is source-informed hypothesis, not separately metered causal effect.'))
    for c in records:print(c['case']['weather'],round(c['loss_change_percent'],2),{k:round(v['change_percent'],1) if v['change_percent'] is not None else None for k,v in c['modes'].items()})
if __name__=='__main__':main()
