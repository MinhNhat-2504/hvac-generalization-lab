"""Lock then evaluate six leave-one-building-out response folds; no rollout."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from round2_grouped_reheat import KNOTS,fit,predict,add_increment

REPO=Path(__file__).resolve().parents[2]
DATA=REPO/'experiments/round2/analysis/reheat_cohort/dataset'
OUT=REPO/'experiments/round2/analysis/grouped_reheat'
BUILDINGS=tuple(f'building_train_{i}' for i in (1,2,4,5,7,8))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):p.write_text(json.dumps(d,indent=2)+'\n',encoding='utf-8')

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    schema=json.loads((DATA/'schema_and_hashes.json').read_text())
    files={'schema_and_hashes.json':sha(DATA/'schema_and_hashes.json')}
    # Only the public partition is read; no private diagnostic file is opened.
    for name,digest in schema['artifacts'].items():
        if name.startswith('public/'):
            if sha(DATA/name)!=digest:raise ValueError('Public data changed')
            files[name]=digest
    plan=dict(status='locked_before_fit',buildings=BUILDINGS,folds=[dict(test=b,train=[a for a in BUILDINGS if a!=b]) for b in BUILDINGS],
        sources={p:sha(Path(__file__).parent/p) for p in ('round2_grouped_reheat.py','run_round2_grouped_reheat.py','test_round2_grouped_reheat.py')},inputs=files,
        models={'zero':'No action increment','linear':'Nonnegative ridge, knot 1 only','saturating':'Nonnegative ridge, fixed knots .05/.10/.25/.50/1'},
        alpha=.001,horizons=[5,10,15,20,25,30],
        fitting='Separate horizon heads; training-fold-only RMS column scaling; intervention rows only; all checkpoints equal size. No tuning, outcome filter, private input, geometry fit, early stopping or test-label fit.',
        primary='Equal-building mean public delayed contrast MAE; zero and linear comparators. Also window/climate/horizon and each building. No pooled row confidence interval.',
        gate='Saturating MAE <=0.90*linear overall, <=1.05*linear for every building, arrival/unoccupied and Phoenix; overall better than zero. All gates required. Fixed regardless of observed results.',
        background='Frozen stronger background is untouched. Predict only candidate-minus-reference valve increment; unchanged valve and zero q/water difference produce zero. This contrast study cannot test absolute background forecast accuracy.',
        scope='Offline counterfactual-supervised cross-validation on exposed training buildings; held-out fold is not new independent confirmation or online identifiability. Branch labels require simulator interventions unavailable to a deployed online controller. No controller/notebook export.')
    p=OUT/'protocol.json'
    if p.exists():
        if json.loads(p.read_text())!=json.loads(json.dumps(plan)):raise ValueError('Existing lock differs')
    else:write(p,plan)
    print('GROUPED_REHEAT_PROTOCOL_LOCKED',sha(p))

def run():
    plan=json.loads((OUT/'protocol.json').read_text())
    for p,d in plan['sources'].items():
        if sha(Path(__file__).parent/p)!=d:raise ValueError('Locked source differs')
    for p,d in plan['inputs'].items():
        if sha(DATA/p)!=d:raise ValueError('Locked public input differs')
    arrays=[]
    for p in sorted((DATA/'public').glob('*.npz')):
        with np.load(p,allow_pickle=False) as a:
            mask=a['intervention_row'];n=int(mask.sum())
            if n:
                if not np.array_equal(a['label_available_after_minutes'],a['public_features'][:,9]+5):raise ValueError('Label timing differs')
                arrays.append(dict(x=a['public_features'][mask],y=a['public_delayed_effect_label_K'][mask],window=a['window'][mask],building=np.full(n,p.stem.split('__')[0]),climate=np.full(n,p.stem.split('__')[1].split('_')[0]),origin=a['origin'][mask],case=np.full(n,p.stem)))
    data={k:np.concatenate([a[k] for a in arrays]) for k in arrays[0]};x=data['x'];y=data['y'];pred={'zero':np.zeros(len(y)),'linear':np.zeros(len(y)),'saturating':np.zeros(len(y))};folds=[]
    for fold in plan['folds']:
        test=data['building']==fold['test'];train=~test
        assert set(data['building'][train])==set(fold['train'])
        models={}
        for name,knots in (('linear',(1.,)),('saturating',KNOTS)):
            m=fit(x[train],y[train],knots,plan['alpha']);pred[name][test]=predict(m,x[test]);models[name]={k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in m.items()}
        folds.append(dict(test=fold['test'],train=fold['train'],training_rows=int(train.sum()),test_rows=int(test.sum()),models=models))
    def score(mask):
        return {name:float(np.mean([np.mean(abs(value[mask&(data['building']==b)]-y[mask&(data['building']==b)])) for b in BUILDINGS if np.any(mask&(data['building']==b))])) for name,value in pred.items()}
    scores={'overall':score(np.ones(len(y),bool))}
    for key in ('building','window','climate'):
        for value in sorted(set(data[key])):scores[key+':'+value]=score(data[key]==value)
    for h in plan['horizons']:scores['horizon:'+str(h)]=score(x[:,9]==h)
    checks={'overall_10pct':scores['overall']['saturating']<=.90*scores['overall']['linear'],'beats_zero':scores['overall']['saturating']<scores['overall']['zero']}
    for key in [*['building:'+b for b in BUILDINGS],'window:arrival','window:unoccupied','climate:phoenix']:
        checks[key]=scores[key]['saturating']<=1.05*scores[key]['linear']
    # Identity is tested at deployment-shaped readout without touching any old forecast.
    identity_x=x.copy();identity_x[:,8]=identity_x[:,2]
    for fold in folds:
        m=fold['models']['saturating'];m={k:np.asarray(v) if k in ('scales','weights') else v for k,v in m.items()}
        assert np.array_equal(predict(m,identity_x),np.zeros(len(x)))
    np.savez_compressed(OUT/'out_of_building_predictions.npz',**data,**{'prediction_'+k:v for k,v in pred.items()})
    result=dict(status='complete_verified',protocol_sha256=sha(OUT/'protocol.json'),rows=len(y),checkpoints=len(set(zip(data['case'],data['origin']))),folds=folds,scores=scores,gates=checks,passed=all(checks.values()),predictions_sha256=sha(OUT/'out_of_building_predictions.npz'),background_identity='Exact unchanged-valve identity in all six fitted folds; original background source/data untouched',limitations=plan['scope'])
    write(OUT/'verified_review.json',result)
    text=['# Reheat response: grouped predictive study','',plan['scope'],'',f"Rows: {len(y)}. Six leave-one-building-out folds. Qualification: {result['passed']}.",'','| Group | Zero MAE (K) | Linear MAE (K) | Saturating MAE (K) |','|---|---:|---:|---:|']
    for k,s in scores.items():text.append('| '+k+' | '+' | '.join(f'{s[n]:.6f}' for n in ('zero','linear','saturating'))+' |')
    text+=['',plan['background'],'',plan['gate'],'',str(checks),'','Next: diagnose any failed building/window before a separately locked validation cohort. Do not retune this protocol or export a controller based on cross-validation alone.']
    (REPO/'reports/ROUND2_GROUPED_REHEAT_20261203.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    print(json.dumps(dict(status=result['status'],passed=result['passed'],scores=scores,gates=checks),indent=2))

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('command',choices=['prepare','run']);args=a.parse_args()
    prepare() if args.command=='prepare' else run()
