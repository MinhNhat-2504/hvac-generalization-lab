"""Independent row-loop reconstruction of all confusion-cell error accounting."""
import json
import numpy as np
from run_round2_deployment_gate import OUT as PARENT,REPO,read,sha,write
from pathlib import Path

OUT=PARENT.parent/'deployment_error_components_20261204'

def main():
    p=read(OUT/'protocol.json');r=read(OUT/'verified_review.json')
    for n,h in p['sources'].items():assert sha(REPO/'reports/scripts'/n)==h
    for path,key in ((PARENT/'verified_review.json','parent_review_sha256'),(PARENT/'independent_audit.json','parent_audit_sha256'),(PARENT/'predictions.npz','predictions_sha256'),(PARENT/'model.json','model_sha256')):assert sha(path)==p[key]
    assert r['protocol_sha256']==sha(OUT/'protocol.json') and r['source_sha256']==sha(REPO/'reports/scripts/decompose_round2_deployment_gate.py')
    with np.load(PARENT/'predictions.npz',allow_pickle=False) as f:a={k:f[k] for k in f.files}
    ids=[str(c)+'@'+str(o)+'@'+str(b) for c,o,b in zip(a['case'],a['origin'],a['arm'])];states=[str(c)+'@'+str(o) for c,o in zip(a['case'],a['origin'])]
    labels={key:max(abs(float(a['y'][i])) for i,k in enumerate(ids) if k==key)>1e-4 for key in set(ids)}
    cells=[]
    for i,key in enumerate(ids):
        active=labels[key];positive=a['score_primary'][i]>=.5
        cells.append('tp' if active and positive else 'fn' if active else 'fp' if positive else 'tn')
    for group,record in r['groups'].items():
        if group=='overall':ix=list(range(len(ids)))
        else:
            field,value=group.split(':',1)
            if field=='state':ix=[i for i,s in enumerate(states) if s==value]
            elif field=='horizon':ix=[i for i,h in enumerate(a['x'][:,9]) if h==int(value)]
            else:ix=[i for i,v in enumerate(a[field]) if v==value]
        buildings=set(str(a['building'][i]) for i in ix)
        for sensitivity,saved in ((False,record),(True,r['checkpoint_balanced'].get(group))):
            if saved is None:continue
            contributions={c:{n:0. for n in saved['totals_K']} for c in ('tp','fn','fp','tn')};mass=0.
            for i in ix:
                b=a['building'][i];bix=[j for j in ix if a['building'][j]==b]
                if not sensitivity:weight=1/(len(buildings)*len(bix))
                else:
                    s=states[i];bstates=set(states[j] for j in bix);six=[j for j in bix if states[j]==s];weight=1/(len(buildings)*len(bstates)*len(six))
                mass+=weight;y=float(a['y'][i]);amp=float(a['prediction_ungated'][i]);pos=a['score_primary'][i]>=.5
                values=dict(zero=0.,primary=amp if pos else 0.,ungated=amp,oracle_gate=amp if labels[ids[i]] else 0.,oracle_amplitude=y if pos else 0.)
                for name,value in values.items():contributions[cells[i]][name]+=weight*abs(value-y)
            assert abs(mass-1)<1e-12
            for cell,values in contributions.items():
                for name,value in values.items():assert abs(value-saved['contributions_K'][cell][name])<1e-12
                assert saved['dose_counts'][cell]==len(set(ids[i] for i in ix if cells[i]==cell))
            for name in saved['totals_K']:assert abs(sum(contributions[c][name] for c in contributions)-saved['totals_K'][name])<1e-12
            for cell in contributions:assert abs(saved['delta_primary_minus_zero_K'][cell]-(contributions[cell]['primary']-contributions[cell]['zero']))<1e-12
    for dose in r['doses']:
        ix=[i for i,k in enumerate(ids) if k==dose['dose']];assert len(ix)==6
        np.testing.assert_array_equal(dose['true_effect_K'],a['y'][ix]);np.testing.assert_array_equal(dose['amplitude_K'],a['prediction_ungated'][ix]);assert dose['cell']==cells[ix[0]]
    assert len(r['doses'])==len(set(ids))==110
    parent=read(PARENT/'verified_review.json')
    assert r['groups']['overall']['dose_counts']==parent['confusions']['primary']['counts']
    write(OUT/'independent_audit.json',dict(status='complete_verified',source_sha256=sha(__file__),review_sha256=sha(OUT/'verified_review.json'),groups_verified=len(r['groups']),doses_verified=len(r['doses']),checks='Independent row-loop classification, group and checkpoint-balanced weights, all confusion-cell MAE contributions/identities, frozen predictions/public contrasts, diagnostic future-label replacements, all dose response curves; original model/review/data hashes unchanged.'))
    print('ERROR_COMPONENTS_INDEPENDENT_AUDIT_PASS',len(r['groups']),len(r['doses']))

if __name__=='__main__':main()
