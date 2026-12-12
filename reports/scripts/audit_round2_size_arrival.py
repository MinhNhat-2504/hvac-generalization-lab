"""Independent direct-sum audit of full-curve class accounting and 2x2 effects."""
import numpy as np
from analyze_round2_size_arrival import OUT,PARENT,REPO,read,sha,write

def main():
    plan=read(OUT/'protocol.json');r=read(OUT/'verified_review.json')
    for n,h in plan['sources'].items():assert sha(REPO/'reports/scripts'/n)==h
    for n,h in plan['inputs'].items():assert sha(REPO/n)==h
    assert sha(OUT/'protocol.json')==r['protocol_sha256']
    with np.load(PARENT/'predictions.npz',allow_pickle=False) as f:a={k:f[k] for k in f.files}
    ids=np.array([str(c)+'@'+str(o)+'@'+str(v) for c,o,v in zip(a['case'],a['origin'],a['arm'])]);states=np.array([str(c)+'@'+str(o) for c,o in zip(a['case'],a['origin'])])
    active=np.zeros(len(ids),bool)
    for k in set(ids):
        ix=ids==k;assert sum(ix)==6;active[ix]=max(abs(a['y'][ix]))>1e-4
    variants={'matched':('physical','ordinary'),'gate_only':('size','ordinary'),'amplitude_only':('physical','size'),'primary':('size','size')}
    cells={}
    for name,(g,amp) in variants.items():
        pos=a['score_'+g]>=.5;cells[name]=np.where(active,np.where(pos,'tp','fn'),np.where(pos,'fp','tn'))
        np.testing.assert_array_equal(a['prediction_'+name],np.where(pos,a['amplitude_'+amp],0.))
    delta=a['x'][:,8]-a['x'][:,2];assert np.min(abs(delta))>0
    labels={'direction':np.where(delta>0,'increase','decrease'),'dose_bin':np.array(['le025' if v<=.025+1e-12 else '025to05' if v<=.05+1e-12 else 'gt05' for v in abs(delta)]),'horizon':a['x'][:,9].astype(int).astype(str),'state':states}
    expected={'overall'}
    for field in ('building','window','climate','direction','dose_bin','horizon','state'):
        values=a[field] if field in a else labels[field]
        for value in set(values):
            expected.add(field+':'+str(value))
            if field!='window' and ((values==value)&(a['window']=='arrival')).any():expected.add('arrival|'+field+':'+str(value))
    assert set(r['groups'])==set(r['checkpoint_balanced'])==expected
    for key,row in r['groups'].items():
        key2=key.removeprefix('arrival|');mask=np.ones(len(ids),bool)
        if key2!='overall':
            field,value=key2.split(':',1);mask=(a[field] if field in a else labels[field])==value
        if key.startswith('arrival|'):mask&=a['window']=='arrival'
        for mode,actual in ((False,row),(True,r['checkpoint_balanced'][key])):
            weights=np.zeros(len(ids));bs=set(a['building'][mask])
            for b in bs:
                bm=mask&(a['building']==b)
                if mode:
                    ss=set(states[bm])
                    for s in ss:
                        ix=bm&(states==s);weights[ix]=1/(len(bs)*len(ss)*sum(ix))
                else:weights[bm]=1/(len(bs)*sum(bm))
            assert abs(sum(weights)-1)<1e-12 and actual['rows']==int(sum(mask))
            zero=float(np.sum(weights*abs(a['y'])));assert abs(zero-actual['zero_mae_K'])<1e-12
            errs={}
            for name,(g,amp) in variants.items():
                pred=a['prediction_'+name];err=abs(pred-a['y']);amplitude=a['amplitude_'+amp];truth=a['y'];v=actual['variants'][name];errs[name]=float(np.sum(weights*err))
                assert abs(errs[name]-v['mae_K'])<1e-12 and abs(v['excess_vs_zero_K']-(errs[name]-zero))<1e-12
                assert abs(v['weighted_signed_error_K']-np.sum(weights*(pred-truth)))<1e-12
                for c,rec in v['cells'].items():
                    ix=mask&(cells[name]==c);ce=float(np.sum(weights[ix]*err[ix]));cz=float(np.sum(weights[ix]*abs(truth[ix])))
                    for n,value in (('error_K',ce),('zero_K',cz),('excess_K',ce-cz)):assert abs(value-rec[n])<1e-12
                    if c in ('fn','tn'):assert abs(ce-cz)<1e-12
                tp=mask&(cells[name]=='tp')&(abs(truth)>1e-4)
                counts={'tp_active_horizon_rows':sum(tp),'tp_wrong_sign_rows':sum(tp&(amplitude*truth<0)),'tp_over_magnitude_rows':sum(tp&(abs(amplitude)>abs(truth)+1e-12)),'tp_under_magnitude_rows':sum(tp&(abs(amplitude)<abs(truth)-1e-12)),'active_horizon_rows':sum(mask&(abs(truth)>1e-4)),'positive_rows':sum(mask&(a['score_'+g]>=.5))}
                for n,vv in counts.items():assert v[n]==vv
            gate=(errs['gate_only']-errs['matched']+errs['primary']-errs['amplitude_only'])/2;am=(errs['amplitude_only']-errs['matched']+errs['primary']-errs['gate_only'])/2
            assert abs(gate-actual['symmetric_2x2_gate_effect_K'])<1e-12 and abs(am-actual['symmetric_2x2_amplitude_effect_K'])<1e-12
            assert abs(gate+am-actual['primary_minus_matched_K'])<1e-12
    assert len(r['doses'])==len(set(ids))==307 and set(r['profiles'])==set(states)
    for d in r['doses']:
        ix=np.flatnonzero(ids==d['dose']);ix=ix[np.argsort(a['x'][ix,9])];i=ix[0]
        assert d['area_m2']==a['area'][i] and d['delta']==delta[i] and d['estimated_flow']==a['x'][i,1]
        for k in ('reference_valve','candidate_valve','SAT_K','water_K','room_received_K'):
            j={'reference_valve':2,'candidate_valve':8,'SAT_K':3,'water_K':4,'room_received_K':0}[k];assert d[k]==a['x'][i,j]
        assert d['state']==states[i] and d['direction']==labels['direction'][i] and d['dose_bin']==labels['dose_bin'][i]
        np.testing.assert_array_equal(d['truth_K'],a['y'][ix]);np.testing.assert_array_equal(d['horizons'],a['x'][ix,9])
        for n in variants:np.testing.assert_array_equal(d['predictions_K'][n],a['prediction_'+n][ix]);assert d['cells'][n]==cells[n][i]
        for n in ('ordinary','size'):np.testing.assert_array_equal(d['amplitudes_K'][n],a['amplitude_'+n][ix])
        for n in ('physical','size'):assert d['scores'][n]==a['score_'+n][i]
    for s,d in r['profiles'].items():
        for subset,submask in (('all',states==s),('active',(states==s)&active)):
            for n,values in d['curves'][subset].items():
                target=a['y'] if n=='truth' else a['prediction_'+n]
                for j,h in enumerate((5,10,15,20,25,30)):
                    ix=submask&(a['x'][:,9]==h)
                    if ix.any():assert abs(values[j]-target[ix].mean())<1e-12
                    else:assert values[j] is None
    write(OUT/'independent_audit.json',dict(status='complete_verified',source_sha256=sha(__file__),review_sha256=sha(OUT/'verified_review.json'),groups=len(expected),weighting_schemes=2,doses=307,states=len(set(states)),checks='Immutable parents/models, allgroup coverage, fullcurve labels before horizon slicing, independent equalbuilding/checkpoint weights, common-denominator confusion accounting, exact2x2 effects, per-dose metadata/curves, sign/magnitude counts and allstate profiles. No fit or prediction change.'))
    print('SIZE_ARRIVAL_INDEPENDENT_AUDIT_PASS',len(expected))

if __name__=='__main__':main()
