"""Audit labelled on/off events and signed forecast-response drift separately."""
import json
import numpy as np
from run_round2_schedule_diagnostic import OUT,OLD,CASES,plan,sha,write
from run_round2_schedule_forcing import ACTIVE
from round2_schedule_diagnostic import response_drift

CHANNELS=('air','reheat','outside','occupancy')


def stats(x):
    x=np.asarray(x);return dict(mean=float(x.mean()),mean_absolute=float(abs(x).mean()),median=float(np.median(x)),min=float(x.min()),max=float(x.max()),count=int(x.size))


def main():
    if json.loads((OUT/'protocol.json').read_text())!=json.loads(json.dumps(plan())):raise ValueError('Diagnostic source/input changed')
    cases=[];inputs={};pool={};events_pool={'on':[],'off':[]}
    for case in CASES:
        key='__'.join(case);p=OUT/(key+'.json');d=json.loads(p.read_text());inputs[key]=sha(p)
        if d['status']!='complete_exact_replay' or d['protocol_sha256']!=sha(OUT/'protocol.json') or not d['all_arrays_exact'] or d['original_json_sha256']!=sha(OLD/(key+'.json')) or d['original_arrays_sha256']!=sha(OLD/(key+'.npz')):raise ValueError('Replay verification missing')
        paths={(v['variant'],v['branch']):v for v in d['paths']};active=json.loads((ACTIVE/(key+'.json')).read_text())
        result={};eventrows=[]
        for event in d['events']:
            if event['direction']!=('on' if event['interval_mode']==1 else 'off'):raise ValueError('Wrong mode direction')
            eventrows.append(dict(label_index=event['label_index'],direction=event['direction'],available_at_checkpoint=event['label_index']<=865,
                amplitude=stats(event['signed_amplitude']),before=stats(event['before']),after=stats(event['after'])))
            if event['label_index']<=865:events_pool[event['direction']].append(np.asarray(event['signed_amplitude']))
        for j in (1,2):
            name=active['trials'][j]['name'];oldref=paths['anchor',0];newref=paths['schedule',0];old=paths['anchor',j];new=paths['schedule',j]
            gain=np.asarray(new['gain'])
            if any(not np.array_equal(gain,np.asarray(v['gain'])) for v in (oldref,newref,old)):raise ValueError('Gain changed across forecasts')
            split=response_drift(oldref,old,newref,new,gain)
            truth=np.asarray(active['trials'][j]['actual'])[-1]-np.asarray(active['trials'][0]['actual'])[-1]
            oldeffect=np.asarray(old['path'])[-1]-np.asarray(oldref['path'])[-1]
            neweffect=np.asarray(new['path'])[-1]-np.asarray(newref['path'])[-1]
            result[name]=dict(actual_effect=stats(truth),old_effect=stats(oldeffect),new_effect=stats(neweffect),
                old_error=stats(oldeffect-truth),new_error=stats(neweffect-truth),drift=stats(split['endpoint']),
                changed_proxy_sat_flags=int(np.sum(np.asarray(old['sat_limited'])!=np.asarray(new['sat_limited']))),
                channels={k:{ch:stats(v[:,z]) for z,ch in enumerate(CHANNELS)} for k,v in split.items() if k!='endpoint'})
            group=pool.setdefault(name,dict(old_error=[],new_error=[],drift=[],channels={},shifted_reference={},recursive_feedback={}))
            for n,v in (('old_error',oldeffect-truth),('new_error',neweffect-truth),('drift',split['endpoint'])):group[n].append(v)
            for n in ('channels','shifted_reference','recursive_feedback'):
                for z,ch in enumerate(CHANNELS):group[n].setdefault(ch,[]).append(split[n][:,z])
        cases.append(dict(case=key,events=eventrows,responses=result))
    summary={}
    for name,row in pool.items():
        summary[name]={n:({ch:stats(np.concatenate(v)) for ch,v in values.items()} if isinstance(values,dict) else stats(np.concatenate(values))) for n,values in row.items()}
    review=dict(status='complete_verified',source_sha256=sha(__file__),protocol_sha256=sha(OUT/'protocol.json'),inputs=inputs,
        cases=cases,responses=summary,pre_checkpoint_events={n:stats(np.concatenate(v)) for n,v in events_pool.items()},
        scope='Exact read-only posthoc diagnostic. Signed input-channel drift and reference/feedback parts close; absolute-error changes are reported separately, not additively attributed to physics or claimed as new prediction/control improvement.')
    write(OUT/'verified_review.json',review)
    print(json.dumps(dict(pre_checkpoint_events=review['pre_checkpoint_events'],responses=summary,events=[dict(case=c['case'],rows=[dict(index=e['label_index'],direction=e['direction'],amplitude=e['amplitude']['median'],after=e['after']['median']) for e in c['events']]) for c in cases]),indent=2))


if __name__=='__main__':main()
