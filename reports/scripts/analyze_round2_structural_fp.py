"""Read-only post-confirmation error diagnosis. No fitting or simulator steps."""
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np
from round2_local_valves import public_features
from run_round2_structural_transfer import verify, OUT as PARENT, ROOT, REPO

OUT=REPO/'experiments/round2/analysis/structural_fp_20261205'
CAP=308.15
AIR_CAPACITY=1.2*1006.

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,d):Path(p).write_text(json.dumps(d,indent=2,allow_nan=False),encoding='utf-8')

def proxy(raw,candidate):
    q,v,s,w,p=map(float,raw)
    gap=max(w-s,0.);factor=.1*np.sqrt(p)*gap
    limit=min(q*gap,q*max(CAP-s,0.))
    heat=lambda z:min(factor*z,limit)/10
    return dict(contrast=float(heat(candidate)-heat(v)),turnover=None if factor==0 else float(limit/factor))

def confusion(y,p):
    return {n:int(sum(v)) for n,v in dict(tp=y&p,fn=y&~p,fp=~y&p,tn=~y&~p).items()}

def main():
    plan=verify();OUT.mkdir(parents=True,exist_ok=True)
    review=read(PARENT/'verified_review.json');audit=read(PARENT/'independent_audit.json')
    assert audit['review_sha256']==sha(PARENT/'verified_review.json')
    assert sha(PARENT/'public_labels.npz')==review['public_labels_sha256']
    inputs={n:sha(PARENT/n) for n in ('verified_review.json','independent_audit.json','public_labels.npz','prediction_lock.json','protocol.json')}
    data={}
    for item in plan['cases']:
        k=item['building']+'__'+item['weather'];path=PARENT/(k+'.json')
        assert sha(path)==review['inputs'][k];data[k]=read(path);inputs[path.name]=sha(path)
    constants=ROOT/'smart_buildings/smart_control/simulator/constants.py'
    assert 'AIR_DENSITY = 1.2' in constants.read_text() and 'AIR_HEAT_CAPACITY = 1006.0' in constants.read_text()
    a=np.load(PARENT/'public_labels.npz');dose_ids=a['dose_ids'].tolist()
    rowids=np.array([f'{c}@{o}@{arm}' for c,o,arm in zip(a['case'],a['origin'],a['arm'])])
    records=[]
    # All eight substitutions retained. These are privileged-input diagnostics,
    # NOT proposed public features, new fitted models or fresh validation.
    variants=[tuple(c) for k in range(4) for c in itertools.combinations(('flow','sat','water'),k)]
    for j,key in enumerate(dose_ids):
        case,origin,name=key.split('@');d=data[case];s=next(s for s in d['states'] if s['index']==int(origin))
        b=next(b for b in s['branches'] if b['name']==name);ref=s['branches'][0];target=s['target'];vav=s['vav']
        raw=list(s['public_origin']['raw_flow_valve_supply_water_pressure'][target]);vc=b['valve_fraction']
        x=public_features(s,d['public_prefix'],b);mask=rowids==key
        np.testing.assert_array_equal(x,a['x'][mask])
        y=np.array(b['public_received_temperature_K'])[1:7,target]-np.array(ref['public_received_temperature_K'])[1:7,target]
        np.testing.assert_array_equal(y,a['y'][mask])
        physical=np.array(b['private_physical_temperature_K'])[:,target]-np.array(ref['private_physical_temperature_K'])[:,target]
        bt=[t[vav] for t in b['private_telemetry']];rt=[t[vav] for t in ref['private_telemetry']]
        heat=np.array([t['heat_W'] for t in bt])-np.array([t['heat_W'] for t in rt])
        t=rt[0];pred=proxy(raw,vc);assert np.isclose(pred['contrast'],a['proxy_contrast'][j],rtol=0,atol=1e-15)
        substituted={}
        for fields in variants:
            z=raw.copy()
            for f in fields:z[{'flow':0,'sat':2,'water':3}[f]]=t[{'flow':'flow_m3s','sat':'supply_K','water':'entering_water_K'}[f]]
            substituted['+'.join(fields) or 'public']=proxy(z,vc)
        discharge=[u['supply_K']+u['heat_W']/(AIR_CAPACITY*u['flow_m3s']) if u['flow_m3s']>0 else None for u in rt]
        active=bool(max(abs(y))>1e-4);positive=bool(abs(pred['contrast'])>1e-12)
        rec=dict(id=key,case=case,origin=int(origin),window=s['window'],target=target,vav=vav,
                 direction='increase' if vc>raw[1] else 'decrease',public_raw=raw,candidate=vc,
                 public_curve_K=y.tolist(),physical_curve_K=physical.tolist(),coil_curve_W=heat.tolist(),
                 reference_private_first=t,reference_discharge_K=discharge,
                 reference_public_supply_bias_K=raw[2]-t['supply_K'],
                 all_target_physical_equal=bool(np.array_equal(physical,np.zeros(7))),
                 all_target_heat_equal=bool(np.array_equal(heat,np.zeros(7))),
                 full_telemetry_equal_except_command=all({k:v for k,v in u.items() if k!='valve_fraction'}=={k:v for k,v in z.items() if k!='valve_fraction'} for u,z in zip(bt,rt)),
                 label=active,primary=positive,frozen_nearest=bool(a['predicted_frozen_nearest'][j]),
                 substitutions=substituted)
        records.append(rec)
    y=np.array([r['label'] for r in records]);p=np.array([r['primary'] for r in records]);fps=[r for r in records if r['primary'] and not r['label']]
    assert len(fps)==4
    states=sorted(set((r['case'],r['origin']) for r in fps));details=[]
    for case,i in states:
        d=data[case];s=next(s for s in d['states'] if s['index']==i);target=s['target'];ref=s['branches'][0]
        negatives=[r for r in records if r['case']==case and r['origin']==i and r['direction']=='decrease']
        history=[dict(index=r['index'],headcount=r['headcount'],comfort_mode=r['comfort_mode'],raw=r['raw'][target],received_K=r['received_temperature_K'][target]) for r in d['public_prefix'][max(0,i-12):i+1]]
        # Observed plateau bracketing is private diagnostic evidence only.
        below=[b['valve_fraction'] for b in s['branches'] if b['valve_fraction']<ref['valve_fraction'] and b['private_telemetry'][0][s['vav']]['heat_W']<ref['private_telemetry'][0][s['vav']]['heat_W']]
        slopes=[]
        for b in s['branches']:
            t=b['private_telemetry'][0][s['vav']]
            if b['valve_fraction'] in below and b['valve_fraction']>0 and t['entering_water_K']>t['supply_K']:
                slopes.append(t['heat_W']/(AIR_CAPACITY*b['valve_fraction']*np.sqrt(s['public_origin']['raw_flow_valve_supply_water_pressure'][target][4])*(t['entering_water_K']-t['supply_K'])))
        details.append(dict(case=case,origin=i,window=s['window'],vav=s['vav'],history=history,
                            first_step_plateau_bracket=[max(below),ref['valve_fraction']] if below else None,
                            private_unsaturated_effective_alpha=slopes,
                            negative_arms=[r['id'] for r in negatives],negative_active=sum(r['label'] for r in negatives)))
    metric={n:confusion(y,np.array([abs(r['substitutions'][n]['contrast'])>1e-12 for r in records])) for n in records[0]['substitutions']}
    sources={n:sha(REPO/'reports/scripts'/n) for n in ('analyze_round2_structural_fp.py','test_round2_structural_fp.py')}
    result=dict(status='complete_verified',scope='Retrospective descriptive diagnosis on examined confirmation data; no fit, new rollout, threshold change, public-input qualification or controller export.',
                parent_review_sha256=sha(PARENT/'verified_review.json'),inputs=inputs,sources=sources,
                simulator_source_sha256={str(p.relative_to(REPO)):sha(p) for p in (constants,ROOT/'smart_buildings/smart_control/simulator/vav.py')},
                summary=dict(doses=len(records),false_positives=len(fps),false_positive_states=len(states),primary=confusion(y,p)),
                substitution_confusions=metric,states=details,false_positives=fps,all_doses=records,
                limitations='Private first-step substitutions are post-outcome oracle diagnostics, not causal interventions or accessible predictor inputs. Same initial state branches isolate valve commands, not independently estimate global equipment parameters. Seven stored physical steps, six age-aligned public horizons only; no claim beyond observed horizon.')
    write(OUT/'review.json',result)
    print('STRUCTURAL_FP_DIAGNOSIS',json.dumps(dict(summary=result['summary'],substitutions=metric,states=[{k:v for k,v in d.items() if k!='history'} for d in details])))

if __name__=='__main__':main()
