"""Read-only error attribution with full-curve dose labels fixed before slicing."""
import numpy as np
from round2_gate_error_components import classify,row_weights

VARIANTS={'matched':('physical','ordinary'),'gate_only':('size','ordinary'),
          'amplitude_only':('physical','size'),'primary':('size','size')}

def annotations(a):
    ids=np.array([f'{c}@{o}@{v}' for c,o,v in zip(a['case'],a['origin'],a['arm'])])
    states=np.array([f'{c}@{o}' for c,o in zip(a['case'],a['origin'])])
    cells={n:classify(a['y'],a['score_'+g],ids)[2] for n,(g,_) in VARIANTS.items()}
    return ids,states,cells

def account(a,mask,cells,states=None):
    mask=np.asarray(mask,bool);y=a['y'][mask];w=row_weights(a['building'][mask],None if states is None else states[mask]);zero=float(w@abs(y));result={}
    for name,(gate,amp) in VARIANTS.items():
        p=a['prediction_'+name][mask];amplitude=a['amplitude_'+amp][mask];cs=cells[name][mask]
        contrib={c:dict(error_K=float(w@((cs==c)*abs(p-y))),zero_K=float(w@((cs==c)*abs(y)))) for c in ('tp','fn','fp','tn')}
        for c,v in contrib.items():v['excess_K']=v['error_K']-v['zero_K']
        error=float(w@abs(p-y));assert abs(sum(v['error_K'] for v in contrib.values())-error)<1e-12
        for c in ('fn','tn'):assert abs(contrib[c]['excess_K'])<1e-12
        real=abs(y)>1e-4;positive=a['score_'+gate][mask]>=.5;tp=(cs=='tp')&real
        result[name]=dict(mae_K=error,excess_vs_zero_K=error-zero,cells=contrib,
            tp_active_horizon_rows=int(sum(tp)),tp_wrong_sign_rows=int(sum(tp&(amplitude*y<0))),
            tp_over_magnitude_rows=int(sum(tp&(abs(amplitude)>abs(y)+1e-12))),tp_under_magnitude_rows=int(sum(tp&(abs(amplitude)<abs(y)-1e-12))),
            weighted_signed_error_K=float(w@(p-y)),active_horizon_rows=int(sum(real)),positive_rows=int(sum(positive)))
    errors={k:v['mae_K'] for k,v in result.items()}
    gate=.5*((errors['gate_only']-errors['matched'])+(errors['primary']-errors['amplitude_only']))
    amp=.5*((errors['amplitude_only']-errors['matched'])+(errors['primary']-errors['gate_only']))
    assert abs(gate+amp-(errors['primary']-errors['matched']))<1e-12
    return dict(rows=int(sum(mask)),zero_mae_K=zero,variants=result,primary_minus_matched_K=errors['primary']-errors['matched'],
                symmetric_2x2_gate_effect_K=gate,symmetric_2x2_amplitude_effect_K=amp)
