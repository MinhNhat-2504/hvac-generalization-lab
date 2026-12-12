"""Verify the origin replay and report conditional arithmetic, not efficacy."""
import json
import numpy as np
from run_round2_origin_audit import OUT,OLD,CASE,ORIGINS,REPO,ROOT,sha,write
from round2_origin_audit import reanchor,residual_drift


def metric(x):
    x=np.asarray(x,dtype=float)
    if not x.size or not np.isfinite(x).all():raise ValueError('Invalid audit values')
    return dict(mean=float(x.mean()),mean_absolute=float(abs(x).mean()),
                minimum=float(x.min()),maximum=float(x.max()))


def main():
    p=OUT/'capture.json';data=json.loads(p.read_text());protocol=json.loads((OUT/'protocol.json').read_text())
    if data['status']!='complete_exact_replay' or not data['all_old_outputs_exact'] or data['protocol_sha256']!=sha(OUT/'protocol.json'):raise ValueError('Unverified capture')
    for name,digest in protocol['sources'].items():
        if sha(REPO/'reports/scripts'/name)!=digest:raise ValueError('Frozen audit source differs')
    if sha(OLD/'protocol.json')!=protocol['old_protocol_sha256'] or sha(OLD/'verified_review.json')!=protocol['old_review_sha256']:raise ValueError('Parent protocol differs')
    if sha(OLD/(CASE+'.json'))!=data['original_json_sha256'] or sha(OLD/(CASE+'.npz'))!=data['original_arrays_sha256']:raise ValueError('Parent trace differs')
    with np.load(OLD/(CASE+'.npz'),allow_pickle=False) as a,np.load(OUT/'replays'/(CASE+'.npz'),allow_pickle=False) as b:
        if a.files!=b.files or any(not np.array_equal(a[n],b[n]) for n in a.files):raise ValueError('Replay no longer exact')
    states=data['states'];by={s['origin']:s for s in states};swaps={(r['recipient_origin'],r['gain_origin']):r for r in data['gain_swaps']}
    old=json.loads((OLD/(CASE+'.json')).read_text());summaries=[]
    if tuple(by)!=ORIGINS or len(swaps)!=9:raise ValueError('Origin coverage differs')
    for s in states:
        t=np.asarray(s['temperature']);g=np.asarray(s['gain']);forcing=np.asarray(s['forcing']);previous=np.asarray(s['previous_u']);delta=np.asarray(s['delta'])
        tr=s['trace'];terms=np.asarray(tr['terms']);inputs=np.asarray(tr['inputs']);path=np.asarray(tr['path'])
        if not np.array_equal(reanchor(delta,g,previous),forcing):raise ValueError('Anchored forcing differs')
        if not np.array_equal(terms,inputs*g[None,:,:]):raise ValueError('Input contribution differs')
        reconstructed=t[None,:]+np.cumsum(forcing[None,:]+terms.sum(axis=2),axis=0)
        if not np.allclose(path,reconstructed,atol=3e-12,rtol=0):raise ValueError('Trajectory arithmetic differs')
        labels=[next(l for l in old['labels'] if l['origin']==s['origin'] and l['horizon']==h)['residual'] for h in range(1,8)]
        if not np.allclose(np.asarray(s['targets'])-path,labels,atol=3e-12,rtol=0):raise ValueError('Historical residual differs')
        native=swaps[(s['origin'],s['origin'])]
        if not np.array_equal(native['path'],s['trace']['path']):raise ValueError('Sham swap differs')
        mass=np.array(s['physical_diagnostic_only']['room_mass_K'],dtype=float)
        summaries.append(dict(origin=s['origin'],samples=s['gain_samples'],temperature=metric(t),
            received_trend=metric(delta),forcing=metric(forcing),gain={n:metric(g[:,j]) for j,n in enumerate(('air','reheat','outside','occupancy'))},
            excitation={n:metric(np.array(s['excitation'])[:,j]) for j,n in enumerate(('air','reheat','outside','occupancy'))},
            covariance_diagonal={n:metric(np.array(s['gain_cov'])[:,j,j]) for j,n in enumerate(('air','reheat','outside','occupancy'))},
            baseline_increment=metric(path[-1]-t),observed_increment=metric(np.array(s['target'])-t),residual=metric(s['residual']),
            physical_mass=metric(mass),mass_minus_physical_air=metric(mass-np.array(s['physical_diagnostic_only']['room_air_K'])),
            public_water=s['public']['water'],public_occupants=s['public']['occupants'],public_outside=metric(s['public']['outside'])))
        velocity=terms.sum(axis=0)-7*g*previous
        if not np.allclose(path[-1]-t,7*delta+velocity.sum(axis=1),atol=3e-12,rtol=0):raise ValueError('Velocity-form baseline differs')
    contrasts=[]
    for first,later in ((289,577),(289,865),(577,865)):
        drift=residual_drift(by[first],by[later]);a=np.array(swaps[(first,first)]['residual']);b=np.array(swaps[(first,later)]['residual'])
        c=np.array(swaps[(later,first)]['residual']);d=np.array(swaps[(later,later)]['residual'])
        gain=.5*((b-a)+(d-c));history=.5*((c-a)+(d-b))
        if not np.allclose(gain+history,drift['residual'],atol=3e-12,rtol=0):raise ValueError('Symmetric gain/history identity differs')
        first_state,later_state=by[first],by[later]
        velocity=[]
        for state in (first_state,later_state):
            velocity.append(np.asarray(state['trace']['terms']).sum(axis=0)-7*np.asarray(state['gain'])*state['previous_u'])
        anchored=dict(observed_change=(np.asarray(later_state['target'])-later_state['temperature'])-(np.asarray(first_state['target'])-first_state['temperature']),
            received_trend=-7*(np.asarray(later_state['delta'])-first_state['delta']))
        for j,name in enumerate(('air','reheat','outside','occupancy')):anchored[name]=-(velocity[1]-velocity[0])[:,j]
        if not np.allclose(sum(anchored.values()),drift['residual'],atol=3e-12,rtol=0):raise ValueError('Anchored drift identity differs')
        contrasts.append(dict(first=first,later=later,drift=metric(drift['residual']),
            components={k:metric(v) for k,v in drift['parts'].items()},
            anchored_components={k:metric(v) for k,v in anchored.items()},
            symmetric_gain=metric(gain),symmetric_history=metric(history),
            signed_by_region=dict(residual=drift['residual'].tolist(),gain=gain.tolist(),history=history.tolist())))
    ids=states[0]['vav_ids'];worst=('VAV_28','VAV_17','VAV_18','VAV_30','VAV_22')
    rooms=[]
    for v in worst:
        i=ids.index(v);items=[]
        for s in states:
            items.append(dict(origin=s['origin'],temperature_K=s['temperature'][i],delta_K=s['delta'][i],gain=s['gain'][i],forcing_K=s['forcing'][i],
                mass_K=s['physical_diagnostic_only']['room_mass_K'][i],physical_air_K=s['physical_diagnostic_only']['room_air_K'][i],
                baseline_change_K=s['trace']['path'][-1][i]-s['temperature'][i],observed_change_K=s['target'][i]-s['temperature'][i],residual_K=s['residual'][i]))
        rooms.append(dict(vav=v,index=i,origins=items))
    inputs={n:dict(path=str(x.relative_to(REPO)),sha256=sha(x)) for n,x in dict(capture=p,protocol=OUT/'protocol.json',
        parent=OLD/(CASE+'.json'),parent_arrays=OLD/(CASE+'.npz')).items()}
    result=dict(status='complete_verified',source_sha256=sha(__file__),inputs=inputs,origin_summary=summaries,contrasts=contrasts,rooms=rooms,
        gain_swap_residuals=[dict(recipient=r,gain_source=g,residual=metric(swaps[(r,g)]['residual'])) for r in ORIGINS for g in ORIGINS],
        scope='One exposed Denver exact replay, diagnostic only. Gain swaps reanchor recipient delta/previousinput and keep its temperature/context/realisedcommands. Later-source gains are hindsight, never training/control. Signed gain/history splits are symmetric arithmetic contrasts, not causal thermal attribution or additive MAE shares. Physical mass/air recorded only as simulator telemetry, not model inputs. No qualification/parameter/gate/controller change.')
    write(OUT/'verified_review.json',result)
    plot(result)
    print(json.dumps(dict(origins=summaries,contrasts=contrasts,rooms=rooms),indent=2))


def plot(result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
    first=[r['origins'][0] for r in result['rooms']];x=np.arange(len(first))
    axes[0].bar(x-.18,[r['baseline_change_K'] for r in first],.36,label='Baseline change')
    axes[0].bar(x+.18,[r['observed_change_K'] for r in first],.36,label='Received change')
    axes[0].set_xticks(x,[r['vav'] for r in result['rooms']],rotation=25)
    axes[0].set(ylabel='Temperature change over 7 intervals (K)',title='First onset: selected high-regression regions')
    axes[0].legend(fontsize=8)
    matrix=np.array([r['residual']['mean_absolute'] for r in result['gain_swap_residuals']]).reshape(3,3)
    im=axes[1].imshow(matrix,cmap='Blues',vmin=0,vmax=1)
    for i in range(3):
        for j in range(3):axes[1].text(j,i,f'{matrix[i,j]:.3f}',ha='center',va='center',color='white' if matrix[i,j]>.7 else 'black')
    axes[1].set_xticks(range(3),[289,577,865]);axes[1].set_yticks(range(3),[289,577,865])
    axes[1].set(xlabel='Gain source onset (later = hindsight)',ylabel='Recipient onset history',title='Baseline residual MAE (K), reanchored gain swap')
    fig.colorbar(im,ax=axes[1],shrink=.8,label='MAE (K)')
    axes[0].axhline(0,color='black',linewidth=.6);axes[0].grid(axis='y',alpha=.2);axes[0].set_axisbelow(True)
    fig.savefig(OUT/'origin_gain_history.png',dpi=180);fig.savefig(OUT/'origin_gain_history.pdf');plt.close(fig)


if __name__=='__main__':main()
