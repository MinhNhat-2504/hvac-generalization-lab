"""Plot the fixed reheat contrasts after delivery verification."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from run_round2_reheat_response import OUT,sha,write


def main():
    path=OUT/'verified_review.json';delivery=OUT/'delivery_audit/verified_review.json'
    result=json.loads(path.read_text());audit=json.loads(delivery.read_text())
    if result['status']!=audit['status'] or result['status']!='complete_verified':raise ValueError('Unverified reheat inputs')
    states=[(c['case'],s) for c in result['cases'] for s in c['states']]
    if len(states)!=4:raise ValueError('Unexpected figure cohort')
    fig,axes=plt.subplots(2,2,figsize=(9,6),layout='constrained')
    for ax,(case,s) in zip(axes.flat,states):
        closed=next(b for b in s['branches'] if b['name']=='closed');effect=closed['effect'];x=np.arange(1,7)*5
        ax.plot(x,effect['target_actual_K'],'o-',label='Physical closure effect')
        ax.plot(x,effect['target_predicted_K'],'s--',label='Frozen response head')
        label=case.replace('building_train_8__','B8 ').replace('building_train_1__','B1 ').replace('_',' ')
        ax.set(title=f'{label}, origin {s["index"]}, {s["vav"]}',xlabel='Forecast lead (min)',ylabel='Target temperature contrast (K)')
        ax.axhline(0,color='black',lw=.6);ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.savefig(OUT/'closure_response.png',dpi=180);fig.savefig(OUT/'closure_response.pdf');plt.close(fig)
    write(OUT/'figure_manifest.json',dict(status='complete_verified',source_sha256=sha(__file__),parent_review_sha256=sha(path),
        delivery_review_sha256=sha(delivery),figure_sha256=sha(OUT/'closure_response.pdf')))


if __name__=='__main__':main()
