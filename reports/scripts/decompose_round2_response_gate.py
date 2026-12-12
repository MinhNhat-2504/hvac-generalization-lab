"""Post-test attribution of forecast errors to unique-dose confusion cells."""
import json
import numpy as np
from run_round2_response_gate import OUT,REPO,sha,write

def main():
    r=json.loads((OUT/'verified_review.json').read_text());assert r['predictions_sha256']==sha(OUT/'test_predictions.npz')
    with np.load(OUT/'test_predictions.npz',allow_pickle=False) as f:a={k:f[k] for k in f.files}
    ids=np.array([f'{c}@{o}@{arm}' for c,o,arm in zip(a['case'],a['origin'],a['arm'])]);labels=np.zeros(len(ids),bool);groups={k:np.zeros(len(ids),bool) for k in ('tp','fp','tn','fn')};doses=[]
    for key in sorted(set(ids)):
        m=ids==key;positive=a['probability'][m][0]>=.5;active=max(abs(a['y'][m]))>1e-4
        cell='tp' if active and positive else 'fn' if active else 'fp' if positive else 'tn';groups[cell]|=m;labels[m]=active
        doses.append(dict(dose=key,cell=cell,probability=float(a['probability'][m][0]),max_public_effect_K=float(max(abs(a['y'][m])))))
    buildings=sorted(set(a['building']));weight=np.zeros(len(ids))
    for b in buildings:weight[a['building']==b]=1/(len(buildings)*sum(a['building']==b))
    contribution={cell:{n:float(np.sum(weight[m]*abs(a['prediction_'+n][m]-a['y'][m]))) for n in ('zero','gated')} for cell,m in groups.items()}
    for n in ('zero','gated'):assert abs(sum(c[n] for c in contribution.values())-r['scores']['overall']['mae'][n])<1e-12
    active_states=sorted(set(f'{c}@{o}' for c,o in zip(a['case'][labels],a['origin'][labels])))
    result=dict(status='complete_verified',source_sha256=sha(__file__),parent_review_sha256=sha(OUT/'verified_review.json'),contribution_K=contribution,active_states=active_states,doses=doses,scope='Post-test error explanation only; no refit, classifier threshold change or new confirmation claim. Confusion cells are outcome-derived diagnostic groups, not deployed gates.')
    write(OUT/'error_decomposition.json',result)
    p=REPO/'reports/ROUND2_RESPONSE_GATE_20261204.md'
    with p.open('a',encoding='utf-8') as f:
        f.write('\n## Post-test error decomposition\n\n'+str(contribution)+'\n\nActive response states: '+str(active_states)+'. Four active actions share these state histories; do not treat 4/4 recall as four independent state successes.\n')
    print(json.dumps(dict(contribution_K=contribution,active_states=active_states),indent=2))

if __name__=='__main__':main()
