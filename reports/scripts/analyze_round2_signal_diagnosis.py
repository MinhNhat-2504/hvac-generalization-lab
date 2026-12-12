"""Post-hoc additive error diagnosis; no fitting, model selection or simulation."""
import json
import numpy as np
from analyze_round2_signal_experts import REPO, BASE, CASES, sha, write

OUT = BASE / 'signal_diagnosis'


def attribute(pred, baseline, target, components, weights):
    excess = abs(pred-target)-abs(baseline-target)
    delta = pred-baseline
    slope = np.divide(excess, delta, out=np.zeros_like(delta), where=abs(delta)>1e-12)
    parts = slope[..., None]*weights*(components-baseline[..., None])
    if np.max(abs(parts.sum(axis=-1)-excess)) > 1e-10:
        raise ValueError('Additive excess-error attribution does not close')
    return excess, parts


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    inputs = {}
    def read(folder, name):
        path = BASE/folder/name
        inputs[path.relative_to(REPO).as_posix()] = sha(path)
        with np.load(path, allow_pickle=False) as archive:
            return {key: archive[key] for key in archive.files}
    prior = BASE/'signal_experts/verified_review.json'
    if json.loads(prior.read_text())['status'] != 'complete_verified':
        raise ValueError('Parent scoring not verified')
    shared = []
    for case in CASES:
        key = '__'.join(case)
        online = read('online_reheat', key+'.npz')
        mix = read('signal_experts', key+'.npz')
        history = read('history_background', key+'.npz')
        schedule = read('schedule_forcing', key+'.npz')
        ix = online['index']; target = online['targets']
        if not np.array_equal(target[:881], schedule['targets']):
            raise ValueError('Shared targets differ')
        mode = schedule['mode'].astype(int)
        # Origins after each PUBLIC comfort-mode change; not physical HVAC mode.
        age = np.full(881, 9999); direction = np.full(881, -1)
        for k in range(1,881):
            if mode[k] != mode[k-1]: age[k] = 0; direction[k] = mode[k]
            else: age[k] = age[k-1]+1; direction[k] = direction[k-1]
        forecasts = dict(mixture=mix['prediction'][:881], aligned=history['predictions'][:,0],
                         mode=history['predictions'][:,1], history_mode=history['predictions'][:,3])
        for name, mask in dict(all=ix[:881]>=288,
                mode_on=(ix[:881]>=288)&(age<7)&(direction==1),
                mode_off=(ix[:881]>=288)&(age<7)&(direction==0),
                stable=(ix[:881]>=288)&(age>=7)).items():
            if mask.any():
                shared.append(dict(case=key, group=name, points=int(mask.sum()*target.shape[1]),
                    mae={n:float(np.mean(abs(p[mask]-target[:881][mask]))) for n,p in forecasts.items()}))
        if case != ('building_train_1','denver_7'): continue
        components = np.stack([online['predictions'][:,4],online['predictions'][:,1],online['predictions'][:,0]],axis=-1)
        baseline = online['predictions'][:,3]
        if np.max(abs((components*mix['weights']).sum(axis=-1)-mix['prediction']))>1e-10:
            raise ValueError('Saved mixture does not reconstruct')
        excess, parts = attribute(mix['prediction'],baseline,target,components,mix['weights'])
        trace = read('reheat_input_trace','public_trace.npz')
        if not np.array_equal(trace['index'],ix) or not np.array_equal(trace['temperature'],online['predictions'][:,0]):
            raise ValueError('Public trace alignment differs')
        eligible = np.broadcast_to((ix>=288)[:,None], target.shape)
        rows=[]
        masks=dict(all=eligible,occupied=eligible&online['occupied'][:,None],
                   unoccupied=eligible&~online['occupied'][:,None])
        for a in range(288,1152,144): masks[f'origins_{a}_{a+143}']=eligible&((ix>=a)&(ix<a+144))[:,None]
        for value in (0,1): masks[f'previous_fan_{value}']=eligible&(trace['stratum'][:,:,1]==value)
        for name,mask in masks.items():
            if not mask.any(): continue
            rows.append(dict(group=name,points=int(mask.sum()),
                baseline_mae=float(np.mean(abs(baseline-target)[mask])),
                mixture_mae=float(np.mean(abs(mix['prediction']-target)[mask])),
                excess_sum=float(excess[mask].sum()), excess_mae=float(excess[mask].mean()),
                weighted_secant_contribution=parts[mask].mean(axis=0).tolist(),
                component_mae=abs(components-target[...,None])[mask].mean(axis=0).tolist(),
                mean_weights=mix['weights'][mask].mean(axis=0).tolist()))
        room_excess=excess[eligible].reshape(-1,target.shape[1]).sum(axis=0)
        denver=dict(groups=rows,room_excess_sum=room_excess.tolist(),
            attribution_closure_max_K=float(np.max(abs(parts.sum(axis=-1)-excess))))
    result=dict(status='complete_verified',scope='Post-hoc exposed-prefix diagnosis only; secant attribution is algebraic bookkeeping, not causal or a new selection gate. No model, controller, simulation or notebook change.',
        source_sha256=sha(__file__),parent_review_sha256=sha(prior),inputs=inputs,
        component_order=['old_bank','trend','persistence'],denver7=denver,shared881=shared)
    write(OUT/'verified_review.json',result)
    print(json.dumps(dict(denver7=denver,shared881=shared),indent=2))


if __name__ == '__main__': main()
