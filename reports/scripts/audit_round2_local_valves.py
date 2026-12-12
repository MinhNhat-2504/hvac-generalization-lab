"""Independent reconstruction of delivered-dose counts and frozen predictions."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_round2_local_valves import REPO,OUT,MODELS,sha,write,verify_plan

def main():
    plan=verify_plan();review=json.loads((OUT/'verified_review.json').read_text())
    assert review['status']=='complete_verified' and review['source_sha256']==sha(REPO/'reports/scripts/review_round2_local_valves.py')
    assert review['protocol_sha256']==sha(OUT/'protocol.json')
    assert review['public_predictions_sha256']==sha(OUT/'public_local_predictions.npz')
    assert review['private_audit_sha256']==sha(OUT/'private_branch_audit.json')
    with np.load(OUT/'public_local_predictions.npz',allow_pickle=False) as f:a={k:f[k] for k in f.files}
    reconstructed={n:np.zeros(len(a['y'])) for n in ('zero','linear','saturating')}
    frozen=json.loads((MODELS/'verified_review.json').read_text());dose_count=0;aliases_count=0
    diagnostic=dict(public_flat_all_horizons=0,physical_flat_all_horizons=0,public_first_zero_but_physical_nonzero=0,max_sensor_physical_gap_K=0.)
    for key,digest in review['inputs'].items():
        assert sha(OUT/(key+'.json'))==digest
        data=json.loads((OUT/(key+'.json')).read_text())
        for state in data['states']:
            seen=set();ref=state['branches'][0];selected=[]
            for branch in state['branches']:
                command=tuple((name,tuple(values)) for name,values in sorted(branch['action'].items()))
                if command in seen:aliases_count+=1;continue
                seen.add(command)
                if abs(branch['delta_fraction'])<=1e-12:continue
                selected.append(branch['name']);dose_count+=1
                row=(a['case']==key)&(a['origin']==state['index'])&(a['arm']==branch['name'])
                assert int(row.sum())==6
                np.testing.assert_array_equal(a['x'][row,8],np.full(6,branch['valve_fraction']))
                np.testing.assert_array_equal(a['x'][row,9],[5,10,15,20,25,30])
                expected=np.asarray(branch['public_received_temperature_K'])[1:7,state['target']]-np.asarray(ref['public_received_temperature_K'])[1:7,state['target']]
                np.testing.assert_array_equal(a['y'][row],expected)
                # Read-only physical-label checks, never features, filtering,
                # fitting targets or qualification metrics.
                physical=np.asarray(branch['private_physical_temperature_K'])[:6,state['target']]-np.asarray(ref['private_physical_temperature_K'])[:6,state['target']]
                diagnostic['public_flat_all_horizons']+=int(np.max(abs(expected))<=1e-6)
                diagnostic['physical_flat_all_horizons']+=int(np.max(abs(physical))<=1e-10)
                diagnostic['public_first_zero_but_physical_nonzero']+=int(abs(expected[0])<=1e-6 and abs(physical[0])>1e-6)
                diagnostic['max_sensor_physical_gap_K']=max(diagnostic['max_sensor_physical_gap_K'],float(np.max(abs(expected-physical))))
                assert np.all(abs(a['actual_delta'][row])<=.1000001)
                # Actual features must match public origin and its past only.
                origin=state['public_origin'];target=state['target'];i=state['index'];t=origin['received_temperature_K'][target];raw=origin['raw_flow_valve_supply_water_pressure'][target]
                x=np.array([[t,*raw,origin['headcount'],origin['comfort_mode'],branch['valve_fraction'],h,t-data['public_prefix'][max(0,i-1)]['received_temperature_K'][target],t-data['public_prefix'][max(0,i-6)]['received_temperature_K'][target]] for h in (5,10,15,20,25,30)])
                np.testing.assert_array_equal(a['x'][row],x)
            assert len(selected)==len(set(a['arm'][(a['case']==key)&(a['origin']==state['index'])]))
    assert dose_count==review['summary']['unique_nonzero_doses'] and len(a['y'])==dose_count*6
    assert aliases_count==review['summary']['command_alias_branches']
    np.testing.assert_array_equal(a['label_available_after_minutes'],a['x'][:,9]+5)
    # Reconstruct the formula directly, without calling predict()/design().
    x=a['x']
    for fold in frozen['folds']:
        test=a['building']==fold['test'];assert fold['test'] not in fold['train']
        for name,model in fold['models'].items():
            z=np.column_stack([np.maximum(x[:,1],0)*np.maximum(x[:,4]-x[:,3],0)/50*(np.minimum(np.clip(x[:,8],0,1),k)-np.minimum(np.clip(x[:,2],0,1),k))/k for k in model['knots']])
            for j,h in enumerate((5,10,15,20,25,30)):
                mask=test&(x[:,9]==h);reconstructed[name][mask]=(z[mask]/np.array(model['scales'][j]))@np.array(model['weights'][j])
    for n in reconstructed:np.testing.assert_allclose(reconstructed[n],a['prediction_'+n],atol=1e-12,rtol=1e-12)
    for key,s in review['scores'].items():
        if key=='overall':mask=np.ones(len(x),bool)
        else:
            field,value=key.split(':')
            if field in ('building','window','climate'):mask=a[field]==value
            elif field=='horizon':mask=x[:,9]==int(value)
            elif field=='direction':mask=a['actual_delta']*int(value)>0
            elif field=='request':mask=abs(abs(a['requested_delta'])-float(value))<1e-12
            else:raise ValueError('Unknown group')
        assert s['rows']==int(mask.sum())
        for n in reconstructed:
            bmeans=[np.mean(abs(reconstructed[n][mask&(a['building']==b)]-a['y'][mask&(a['building']==b)])) for b in sorted(set(a['building'][mask]))]
            if bmeans:assert abs(np.mean(bmeans)-s['mae'][n])<1e-12
            else:assert s['mae'][n] is None
    per_state=review['state_scores'];regress_vs_zero=sum(s['scores']['mae']['saturating']>s['scores']['mae']['zero']+1e-12 for s in per_state)
    regress_vs_linear=sum(s['scores']['mae']['saturating']>s['scores']['mae']['linear']+1e-12 for s in per_state)
    figure,axs=plt.subplots(1,2,figsize=(10,3.6),layout='constrained')
    building_groups=['building:'+b for b in frozen['folds'][0]['train']+[frozen['folds'][0]['test']]]
    building_groups=sorted(building_groups,key=lambda k:int(k.rsplit('_',1)[1]))
    for ax,groups,labels in ((axs[0],building_groups,[k.replace('building:building_train_','B') for k in building_groups]),(axs[1],['overall','window:arrival','window:unoccupied','climate:phoenix'],['Overall','Arrival','Unoccupied','Phoenix'])):
        loc=np.arange(len(groups))
        for j,(n,color) in enumerate((('zero','#aaaaaa'),('linear','#e68613'),('saturating','#3274a1'))):ax.bar(loc+(j-1)*.25,[review['scores'][k]['mae'][n] for k in groups],width=.24,color=color,label=n)
        ax.set_xticks(loc,labels);ax.set_ylabel('Local contrast MAE (K)');ax.spines[['top','right']].set_visible(False)
    axs[0].legend(frameon=False,fontsize=8);axs[0].set_title('Frozen excluded-building models');axs[1].set_title('Unique delivered nonzero doses only')
    for ext in ('png','pdf'):figure.savefig(OUT/('local_response_errors.'+ext),dpi=170)
    plt.close(figure)
    audit=dict(status='complete_verified',source_sha256=sha(__file__),parent_review_sha256=sha(OUT/'verified_review.json'),protocol_sha256=sha(OUT/'protocol.json'),unique_nonzero_doses=dose_count,aliases=aliases_count,states_regressed_vs_zero=regress_vs_zero,states_regressed_vs_linear=regress_vs_linear,private_label_diagnostics=diagnostic,figure_sha256=sha(OUT/'local_response_errors.pdf'),checks='Public-origin features and delayed labels independently reconstructed; command-only dedup counts, all group MAEs and frozen prediction formula reconstructed. No fit or private features.',restrictions=plan['restrictions'])
    write(OUT/'independent_audit.json',audit)
    p=REPO/'reports/ROUND2_LOCAL_VALVE_RESPONSE_20261203.md'
    text=p.read_text(encoding='utf-8').split('## Independent audit')[0].rstrip()
    text+=f'\n\n## Independent audit\n\nAll public features, dose counts, delayed labels, group MAEs and frozen prediction formulas reproduce. Saturation regresses against zero effect at {regress_vs_zero}/29 states and against linear at {regress_vs_linear}/29. No labels were used to refit any model.\n'
    p.write_text(text,encoding='utf-8')
    print('LOCAL_VALVE_INDEPENDENT_AUDIT',json.dumps(dict(doses=dose_count,aliases=aliases_count,regress_vs_zero=regress_vs_zero,regress_vs_linear=regress_vs_linear)),flush=True)

if __name__=='__main__':main()
