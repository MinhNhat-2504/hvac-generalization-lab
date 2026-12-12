"""All-checkpoint first-interval valve curves, faceted by building."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_round2_reheat_cohort import OUT,sha,write


def main():
    path=OUT/'verified_review.json';review=json.loads(path.read_text())
    if review['status']!='complete_verified':raise ValueError('Full audit required')
    buildings=sorted({c['building'] for c in review['cases']},key=lambda s:int(s.rsplit('_',1)[1]))
    fig,axes=plt.subplots(2,3,figsize=(12,6.8),sharex=True,constrained_layout=True)
    colors=dict(denver='#0072b2',fairbanks='#d55e00',phoenix='#009e73')
    for ax,building in zip(axes.flat,buildings):
        selected=[s for s in review['states'] if s['building']==building]
        for state in selected:
            ladder=[r for r in state['branches'] if r['name'].startswith('valve_')]
            x=[r['valve_fraction'] for r in ladder];y=np.array([r['physical_effect_K'][0] for r in ladder]);y-=y[0]
            ax.plot(x,y,color=colors[state['climate']],linestyle='-' if state['window']=='unoccupied' else '--',marker='o',ms=3,alpha=.85)
        ax.set_title(building.replace('building_train_','Building ')+f' ({len(selected)} states)',fontsize=10)
        ax.grid(alpha=.2);ax.set_xlim(-.02,1.02)
        if not selected:ax.text(.5,.5,'No eligible public state',ha='center',va='center',transform=ax.transAxes)
    fig.supxlabel('Commanded valve fraction');fig.supylabel('First 5-min target temperature effect versus closed valve (K)')
    from matplotlib.lines import Line2D
    handles=[Line2D([0],[0],color=c,label=n.title()) for n,c in colors.items()]+[Line2D([0],[0],color='black',linestyle='-',label='Unoccupied'),Line2D([0],[0],color='black',linestyle='--',label='Arrival')]
    fig.legend(handles=handles,loc='outside upper center',ncol=5,frameon=False)
    files={}
    for suffix in ('pdf','png'):
        p=OUT/f'valve_response_by_building.{suffix}';fig.savefig(p,dpi=180);files[p.name]=sha(p)
    plt.close(fig)
    write(OUT/'figure_review.json',dict(status='rendered_for_visual_review',source_sha256=sha(__file__),parent_review_sha256=sha(path),files=files,
        scope='All selected states retained, six exposed training buildings; paired interventions. First-step physical labels, not comfort or model efficacy. Later mixed-air/water feedback excluded from this plot.'))
    print('REHEAT_COHORT_FIGURE_RENDERED')


if __name__=='__main__':main()
