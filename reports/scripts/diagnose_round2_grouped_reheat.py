"""Post-hoc local-action diagnosis of frozen excluded-building predictions."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_round2_grouped_reheat import REPO,OUT as PARENT,DATA,sha,write

OUT=REPO/'experiments/round2/analysis/grouped_reheat_diagnostic'
EPS=1e-12
NAMES=('zero','linear','saturating')

def checkpoint_ids(a):return np.array([f'{c}@{o}' for c,o in zip(a['case'],a['origin'])])

def action_masks(a):
    delta=a['x'][:,8]-a['x'][:,2];d=abs(delta);ids=checkpoint_ids(a)
    masks={'unchanged':d<=EPS,'step_0_to_005':(d>EPS)&(d<=.05+EPS),
           'step_005_to_010':(d>.05+EPS)&(d<=.10+EPS),
           'step_010_to_025':(d>.10+EPS)&(d<=.25+EPS),'step_above_025':d>.25+EPS,
           'local_nonzero':(d>EPS)&(d<=.10+EPS),'increase':delta>EPS,'decrease':delta<-EPS}
    nearest=np.zeros(len(d),bool)
    for state in sorted(set(ids)):
        match=ids==state;positive=d[match&(d>EPS)]
        if len(positive):nearest|=match&(abs(d-positive.min())<=EPS)
    masks['nearest_nonzero']=nearest
    return delta,masks

def score(a,mask):
    ids=checkpoint_ids(a);buildings=sorted(set(a['building'][mask]))
    result=dict(rows=int(mask.sum()),buildings=len(buildings),checkpoints=len(set(ids[mask])))
    if not np.any(mask):return dict(**result,mae=None,checkpoint_balanced_mae=None,bias=None)
    result['mae']={};result['checkpoint_balanced_mae']={};result['bias']={}
    for name in NAMES:
        error=a['prediction_'+name]-a['y']
        result['mae'][name]=float(np.mean([np.mean(abs(error[mask&(a['building']==b)])) for b in buildings]))
        result['bias'][name]=float(np.mean([np.mean(error[mask&(a['building']==b)]) for b in buildings]))
        result['checkpoint_balanced_mae'][name]=float(np.mean([np.mean([np.mean(abs(error[mask&(ids==s)])) for s in sorted(set(ids[mask&(a['building']==b)]))]) for b in buildings]))
    result['saturating_minus_linear_K']=result['mae']['saturating']-result['mae']['linear']
    return result

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    plan=dict(status='posthoc_diagnostic_locked_before_breakdown',sources={n:sha(Path(__file__).parent/n) for n in ('diagnose_round2_grouped_reheat.py','test_diagnose_round2_grouped_reheat.py')},
        inputs={n:sha(PARENT/n) for n in ('protocol.json','verified_review.json','independent_audit.json','out_of_building_predictions.npz')},
        scope='All 29 exposed checkpoints, with six regressions selected by the prior frozen audit. Post-hoc explanation, not a new predictive gate, model selection or independent validation.',
        action_bins='Absolute candidate minus reference fraction: unchanged <=1e-12; (0,.05],(.05,.10],(.10,.25],>.25. Local nonzero <=.10 = 10 percentage points. EPS=1e-12 for boundaries.',
        nearest='Smallest strictly positive absolute distance per checkpoint; retain all ties and all six horizons. A nearest point may be farther than 10 percentage points; absence is retained.',
        aggregations='Original equal-building row MAE and supplementary equal-checkpoint-within-building MAE. All/arrival/unoccupied/Phoenix, old six regressions, 5-minute and 10-30-minute, each checkpoint and dose.',
        reporting='Absolute K errors/bias, dose distance, counts, observed flatness <=1e-6 K. No causal attribution from error association, no threshold tuning, no fitting, no private diagnostic data, no background/controller changes.',
        figure='Six prior regressed checkpoints: observed/linear/saturating contrast at 5 and 30 minutes against candidate-minus-reference valve percentage points; shade +/-10 percentage points.')
    p=OUT/'protocol.json'
    if p.exists():
        if json.loads(p.read_text())!=plan:raise ValueError('Diagnostic lock differs')
    else:write(p,plan)
    print('LOCAL_DIAGNOSTIC_LOCKED',sha(p))

def run():
    plan=json.loads((OUT/'protocol.json').read_text())
    for n,d in plan['sources'].items():assert sha(Path(__file__).parent/n)==d
    for n,d in plan['inputs'].items():assert sha(PARENT/n)==d
    parent=json.loads((PARENT/'verified_review.json').read_text());oldplan=json.loads((PARENT/'protocol.json').read_text());audit=json.loads((PARENT/'independent_audit.json').read_text())
    assert parent['status']==audit['status']=='complete_verified'
    assert parent['protocol_sha256']==sha(PARENT/'protocol.json') and audit['review_sha256']==sha(PARENT/'verified_review.json')
    for n,d in oldplan['sources'].items():assert sha(REPO/'reports/scripts'/n)==d
    for n,d in oldplan['inputs'].items():assert sha(DATA/n)==d
    assert parent['predictions_sha256']==sha(PARENT/'out_of_building_predictions.npz')
    with np.load(PARENT/'out_of_building_predictions.npz',allow_pickle=False) as f:a={k:f[k] for k in f.files}
    delta,masks=action_masks(a);ids=checkpoint_ids(a);bad={f"{s['case']}@{s['origin']}" for s in audit['checkpoints'] if s['saturating']>s['linear']+EPS}
    assert len(bad)==6
    all_rows=np.ones(len(ids),bool);groups={'all':all_rows,'prior_six':np.isin(ids,sorted(bad)),'other_23':~np.isin(ids,sorted(bad)),'arrival':a['window']=='arrival','unoccupied':a['window']=='unoccupied','phoenix':a['climate']=='phoenix'}
    summaries={}
    for group,mask in groups.items():
        for bin_name,selection in {'all_doses':all_rows,**masks}.items():
            for horizon,select_h in {'all_horizons':all_rows,'5min':a['x'][:,9]==5,'10to30min':a['x'][:,9]>5}.items():
                summaries['/'.join((group,bin_name,horizon))]=score(a,mask&selection&select_h)
    states=[];doses=[]
    for state in sorted(set(ids)):
        mask=ids==state;first=np.flatnonzero(mask)[0];dist=abs(delta[mask&masks['nearest_nonzero']])
        row=dict(checkpoint=state,case=str(a['case'][first]),window=str(a['window'][first]),prior_regressed=state in bad,reference_valve=float(a['x'][first,2]),nearest_nonzero_distance=float(dist.min()) if len(dist) else None,
                 all_doses=score(a,mask),local=score(a,mask&masks['local_nonzero']),nearest=score(a,mask&masks['nearest_nonzero']))
        states.append(row)
        for v in sorted(set(a['x'][mask,8])):
            m=mask&(a['x'][:,8]==v);r=score(a,m)
            doses.append(dict(checkpoint=state,candidate=float(v),delta=float(delta[np.flatnonzero(m)[0]]),flat_all_horizons=bool(np.max(abs(a['y'][m]))<=1e-6),observed_5min=float(a['y'][m&(a['x'][:,9]==5)][0]),observed_30min=float(a['y'][m&(a['x'][:,9]==30)][0]),**r))
    # Verify original aggregation exactly, not just the six selected cases.
    for name in NAMES:assert abs(summaries['all/all_doses/all_horizons']['mae'][name]-parent['scores']['overall'][name])<1e-12
    local_states=[s for s in states if s['local']['rows']]
    local_regressed=[s['checkpoint'] for s in local_states if s['local']['saturating_minus_linear_K']>EPS]
    nearest_regressed=[s['checkpoint'] for s in states if s['nearest']['rows'] and s['nearest']['saturating_minus_linear_K']>EPS]
    fig,axs=plt.subplots(2,3,figsize=(12,6.7),layout='constrained')
    for ax,state in zip(axs.flat,sorted(bad)):
        mask=ids==state
        for h,style in ((5,'-'),(30,'--')):
            ix=np.flatnonzero(mask&(a['x'][:,9]==h));ix=ix[np.argsort(delta[ix])]
            for name,color in (('observed','black'),('linear','#e68613'),('saturating','#3274a1')):
                values=a['y'] if name=='observed' else a['prediction_'+name]
                ax.plot(delta[ix]*100,values[ix],style,color=color,marker='o',markersize=2,label=f'{name} {h}min')
        short=state.replace('building_train_','B').replace('__',' ');ax.set_title(short,fontsize=9)
        ax.axvspan(-10,10,alpha=.12,color='green');ax.axhline(0,color='gray',lw=.5);ax.set_xlabel('Valve change (percentage points)',fontsize=8);ax.set_ylabel('Temperature contrast (K)',fontsize=8)
    axs.flat[0].legend(fontsize=6,ncol=2,frameon=False)
    for ext in ('png','pdf'):fig.savefig(OUT/('six_regressions.'+ext),dpi=170)
    plt.close(fig)
    result=dict(status='complete_verified',source_sha256=sha(__file__),protocol_sha256=sha(OUT/'protocol.json'),parent_review_sha256=sha(PARENT/'verified_review.json'),summaries=summaries,checkpoints=states,doses=doses,
                local_supported_checkpoints=len(local_states),local_regressed_checkpoints=local_regressed,nearest_regressed_checkpoints=nearest_regressed,
                figure_sha256=sha(OUT/'six_regressions.pdf'),scope=plan['scope'])
    write(OUT/'verified_review.json',result)
    lines=['# Local valve-response error diagnosis','',plan['scope'],'',plan['action_bins'],'',plan['nearest'],'','| Group | Rows | States | Zero MAE K | Linear MAE K | Saturating MAE K |','|---|---:|---:|---:|---:|---:|']
    for g in groups:
        for b in ('all_doses','local_nonzero','nearest_nonzero'):
            s=summaries[f'{g}/{b}/all_horizons'];vals=' | '.join(f'{s["mae"][n]:.6f}' for n in NAMES) if s['mae'] else '-- | -- | --'
            lines.append(f'| {g}/{b} | {s["rows"]} | {s["checkpoints"]} | {vals} |')
    lines+=['','## All six prior regressions','','| Checkpoint | Window | Reference valve | Nearest distance | All-dose delta MAE | Local delta MAE | Nearest delta MAE |','|---|---|---:|---:|---:|---:|---:|']
    def fmt(s):return '--' if not s['rows'] else f'{s["saturating_minus_linear_K"]:+.6f}'
    for s in states:
        if s['prior_regressed']:lines.append(f'| {s["checkpoint"]} | {s["window"]} | {s["reference_valve"]:.6f} | {s["nearest_nonzero_distance"]:.6f} | {fmt(s["all_doses"])} | {fmt(s["local"])} | {fmt(s["nearest"])} |')
    lines+=['',f'Local support: {len(local_states)}/29 states; saturating regresses on {len(local_regressed)} supported states. Nearest-dose regressions: {len(nearest_regressed)}/29. Positive delta MAE means saturation is worse than linear. Full horizon/bias/checkpoint-balanced results and dose-level values are in verified_review.json.',
            '', 'No causal mechanism is established from these error patterns. A local grid gap is absence of evidence, not safety. Do not infer a deployment gate from post-hoc bins, train on diagnostic labels, retune the frozen models, or call these rows independent confirmation. No controller, notebook, fitting or simulator rollout in this batch.']
    (REPO/'reports/ROUND2_LOCAL_REHEAT_DIAGNOSTIC_20261203.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(dict(status=result['status'],local_supported=len(local_states),local_regressed=len(local_regressed),nearest_regressed=len(nearest_regressed),summary={k:v for k,v in summaries.items() if k in ('all/local_nonzero/all_horizons','prior_six/local_nonzero/all_horizons','phoenix/local_nonzero/all_horizons','all/nearest_nonzero/all_horizons')}),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','run']);args=p.parse_args();prepare() if args.command=='prepare' else run()
