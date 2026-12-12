"""Fast full-horizon A/B, class/building guardrails and energy ledgers."""
import csv,json,statistics
from pathlib import Path
import numpy as np
from energy_campaign_worker import OUT,ROOT,REPO,read,write,verify,key,COMPONENTS
from review_round2_training import mornings,compare

def results(tasks):return [verify(t) for t in tasks]
def summarize(pairs):
    # Onecaseoneweight;pairedclocksandoccupancy;full8640step data only.
    raw=[];bybuilding={}
    for c,t in pairs:
        assert c['steps']==t['steps']==8640
        def rows(v):
            if 'cached_path' in v:p=Path(v['cached_path'])
            else:p=OUT/'jobs'/key(v['task']);p=p.with_suffix('.csv')
            with p.open() as f:return list(csv.DictReader(f))
        a,b=rows(c),rows(t);assert len(a)==len(b)==8640
        for x,y in zip(a,b):assert float(x['epoch'])==float(y['epoch']) and float(x['occupancy'])==float(y['occupancy'])
        morning=compare(mornings(a,t['naive_clock'],t['timezone']),mornings(b,t['naive_clock'],t['timezone']))
        label=t['task']['building'];record=dict(building=label,weather=t['task']['weather'],reference=c['means'],candidate=t['means'],morning_failures=sum(r['failed'] for r in morning),morning_days=len(morning),morning_details=morning)
        raw.append(record);bybuilding.setdefault(label,[]).append(record)
    means={n:{k:float(statistics.mean(r[n][k] for r in raw)) for k in ('loss','comfort','energy','carbon')} for n in ('reference','candidate')}
    change=float((means['candidate']['loss']/means['reference']['loss']-1)*100)
    buildings={b:dict(reference=float(statistics.mean(r['reference']['loss'] for r in rs)),candidate=float(statistics.mean(r['candidate']['loss'] for r in rs))) for b,rs in bybuilding.items()}
    gates=dict(mean_loss_1pct=change<=-1.,mean_comfort=means['candidate']['comfort']<=means['reference']['comfort']*1.02+1e-6,building_regression=all(v['candidate']<=v['reference']*1.02+1e-6 for v in buildings.values()))
    return dict(means=means,loss_change_percent=change,buildings=buildings,gates=gates,passed=all(gates.values()),cases=raw,morning_failures=sum(r['morning_failures'] for r in raw),morning_days=sum(r['morning_days'] for r in raw))

def screen():
    p=read(OUT/'plan.json');allresults={}
    for arm in ('setback','pump','combined'):
        pairs=[]
        for c in p['screen']:
            ref=verify(dict(c,group='screen',arm='V12',steps=8640));cand=verify(dict(c,group='screen',arm=arm,steps=8640));pairs.append((ref,cand))
        allresults[arm]=summarize(pairs)
    r=allresults['combined'];r['gates']['each_screen_case']=all(v['candidate']['loss']<=v['reference']['loss']*1.02+1e-6 for v in r['cases']);r['gates']['changed_commands']=any(verify(dict(c,group='screen',arm='combined',steps=8640))['policy_counts']['changed_steps']>0 for c in p['screen']);r['passed']=all(r['gates'].values())
    write(OUT/'screen_review.json',dict(status='complete_verified',primary='combined',primary_passed=r['passed'],arms=allresults,scope='Exposed2casefull-episode screening;componentablationsnotposthocwinnerselection;NOTnewbuildingvalidation.'))
    report();return r['passed']

def cached_reference(c,candidate):
    name=c['building']+'__'+c['weather']+'__V12';path=ROOT/'results/training'/(name+'.csv');meta=read(path.with_suffix('.json'))
    from energy_campaign_worker import sha
    assert sha(path)==meta['trace_sha256'] and meta['task']['steps']==8640 and meta['manifest_sha256']==sha(ROOT/'manifest.json')
    with path.open() as f:rows=list(csv.DictReader(f))
    assert len(rows)==8640
    return dict(steps=8640,cached_path=str(path),means=dict(loss=float(-np.mean([float(r['reward']) for r in rows])),**{n:float(np.mean([float(r[n]) for r in rows])) for n in ('comfort','energy','carbon')}))

def full():
    p=read(OUT/'plan.json');out={}
    for group,cases in [('A',p['training']),('B_exposed_regression',p['regression'])]:
        pairs=[]
        for c in cases:
            screen_case=c in p['screen'];g='screen' if screen_case else group
            candidate=verify(dict(c,group=g,arm='combined',steps=8640))
            ref=cached_reference(c,candidate) if group=='A' else verify(dict(c,group=g,arm='V12',steps=8640))
            pairs.append((ref,candidate))
        out[group]=summarize(pairs)
    write(OUT/'full_review.json',dict(status='complete_verified',groups=out,passed=all(v['passed'] for v in out.values()),scope='AtrainingandBexposednewgeometryregression,NOTfreshindependenttestC;noautomaticV13orKaggleexport.'))
    report()

def report():
    lines=['# Energy-first full-episode campaign','', 'Primarycombined; V12 unchanged; measurements8640steps. ScreenablationsareNOTwinnerselection. Bexposedregression; freshCneededbeforetransferclaim.','']
    for n in ('screen_review.json','full_review.json'):
        if (OUT/n).exists():
            d=read(OUT/n);lines+=['## '+n,'']
            arms=d.get('arms',d.get('groups',{}))
            for arm,v in arms.items():lines += [f"- {arm}: losschange{v['loss_change_percent']:.3f}%; passed={v['passed']}; morningregressions{v['morning_failures']}/{v['morning_days']}",json.dumps(v['means'])]
    # Allmeasuredtelemetryscopes retained, not inferdevicefractions fromold6columns.
    measured=[]
    for path in sorted((OUT/'jobs').glob('*.json')):
        d=read(path)
        if d.get('steps')!=8640:continue
        sums={c:{u:sum(z[c+'_'+u] for z in d['by_occupancy_hour'].values()) for u in ('kwh','cost_usd','carbon_kg','weighted_energy','weighted_carbon')} for c in COMPONENTS}
        measured.append(dict(task=d['task'],devices=sums,seconds=d['seconds']))
    write(OUT/'device_accounting.json',dict(status='partial' if not (OUT/'full_review.json').exists() else 'complete_measured_subset',cases=measured,scope='ONLYactualcompletedmeteredcases,notall30V12unlesscount30. Weighteddeviceledgersreconciledperstep;tariffsfromactualrewardobject.'))
    (REPO/'reports/ROUND2_ENERGY_CAMPAIGN_20261205.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

if __name__=='__main__':
    import sys
    full() if '--full' in sys.argv else screen()
