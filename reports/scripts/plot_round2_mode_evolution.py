"""Matched-clock mode contributions for six frozen variants; no simulation."""
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm
import energy_campaign_worker as b
ROOT=b.REPO/'experiments/round2';ABC=ROOT/'morning_abc_20261205';OUT=ABC/'paper_mode_figure';MODES=('OFF','WEEKEND','RECOVERY','OCCUPIED')
def rows(p):
 with p.open() as f:return list(csv.DictReader(f))
def main():
 variants={'V1':ROOT/'state_machine_20261205','V2':ROOT/'state_machine_v2_20261205','V3':ROOT/'state_machine_v3_20261205',**{a:ABC/a for a in ('A','B','C')}};cases=b.read(ABC/'plan.json')['cases'];ledger=[];values=[];tail=[]
 for label,folder in variants.items():
  sums=np.zeros(4);denom=0.;phoenix=None
  for case in cases:
   stem=folder/'jobs'/b.key(dict(case,group='screen',arm='combined'));meta=b.read(stem.with_suffix('.json'));assert b.sha(stem.with_suffix('.csv'))==meta['trace_sha256'];x=rows(stem.with_suffix('.csv'));ref=rows(b.ROOT/'results/training'/(case['building']+'__'+case['weather']+'__V12.csv'));events=b.read(stem.with_suffix('.states.json'))['events'];assert len(x)==len(ref)==len(events)==8640
   base=-sum(float(y['reward']) for y in ref);d=np.zeros(4)
   for i,(a,z,e) in enumerate(zip(x,ref,events)):
    assert e['step']==i and float(a['epoch'])==float(z['epoch']) and float(a['occupancy'])==float(z['occupancy']);d[MODES.index(e['mode'])]+=-float(a['reward'])+float(z['reward'])
   sums+=d;denom+=base
   if case['weather']=='phoenix_4':phoenix=list(100*d/base)
   ledger.append(dict(variant=label,case=case,trace_sha256=meta['trace_sha256'],states_sha256=b.sha(stem.with_suffix('.states.json')),mode_loss_delta=d.tolist(),reference_loss=base))
  values.append(list(100*sums/denom));tail.append(phoenix)
 b.write(OUT/'data.json',dict(variants=list(variants),modes=MODES,all10_contribution_pp=values,phoenix4_contribution_pp=tail,ledger=ledger,scope='Each cell sums candidate-minus-V12 loss at SAME clocks labeled by candidate own mode, divided by V12 full-cohort (left) orcase(right) total. Columns sum to totalpercentagechange. Different variants have different mode clocks. Descriptive accounting, NOTcausalisolatedeffect. All60episode tracesverified; archive excluded.'))
 plt.rcParams.update({'font.size':9,'pdf.fonttype':42});fig,axes=plt.subplots(1,2,figsize=(9,3.0),layout='constrained');allvals=np.array(values+tail);limit=max(10,float(abs(allvals).max()));norm=SymLogNorm(linthresh=2,vmin=-limit,vmax=limit)
 for ax,data,title in zip(axes,[values,tail],['Ten exposed cases','Phoenix_4: tail failure']):
  a=np.array(data);im=ax.imshow(a,cmap='RdBu_r',norm=norm,aspect='auto');ax.set_xticks(range(4),MODES,rotation=20,ha='right');ax.set_yticks(range(6),list(variants));ax.set_title(title)
  for i in range(6):
   for j in range(4):ax.text(j,i,f'{a[i,j]:+.1f}',ha='center',va='center',fontsize=8,color='white' if abs(norm(a[i,j])-.5)>.32 else 'black')
 fig.colorbar(im,ax=axes,shrink=.85,label='Loss change contribution (percentage points)');fig.savefig(OUT/'mode_evolution.pdf');fig.savefig(OUT/'mode_evolution.png',dpi=170);plt.close(fig)
 print('MODE_FIGURE_60_TRACES_VERIFIED');print('AGG',[(v,round(sum(x),3)) for v,x in zip(variants,values)])
if __name__=='__main__':main()
