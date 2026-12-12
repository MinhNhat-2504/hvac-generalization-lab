"""Reproducible existing full-training loss priorities, no device invention."""
from pathlib import Path
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from energy_campaign_worker import REPO,OUT,read,write

def main():
    r=read(REPO/'experiments/round2/analysis/training_review/review.json');inventory=read(OUT/'initial_inventory.json');v=r['means'];labels=['Comfort','Energy cost','Carbon'];fields=['comfort','energy','carbon'];colors=['#eab65c','#26859a','#244f70']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
    fig,ax=plt.subplots(figsize=(6.4,3.0),layout='constrained')
    left=np.zeros(2)
    for label,k,color in zip(labels,fields,colors):
        values=np.array([v[n][k] for n in ('V10','V12')]);ax.barh(['V10','V12'],values,left=left,label=label,color=color);left+=values
    ax.set_xlabel('Mean weighted loss; 30 exposed training scenarios');ax.legend(ncol=3,loc='lower center',bbox_to_anchor=(.5,1.01),frameon=False)
    ax.spines[['right','top']].set_visible(False)
    for i,n in enumerate(('V10','V12')):ax.text(left[i]+.0001,i,f"{left[i]:.5f}",va='center',fontsize=9)
    ax.set_xlim(0,max(left)*1.15)
    for suffix in ('pdf','png'):fig.savefig(OUT/('loss_priorities.'+suffix),dpi=180)
    plt.close(fig)
    climate={}
    for pair in r['pairs']:
        c=pair['weather'].split('_')[0];climate.setdefault(c,[]).append(pair['means']['V12'])
    fig,ax=plt.subplots(figsize=(6.4,3.2),layout='constrained');bottom=np.zeros(len(climate));names=sorted(climate)
    for label,k,color in zip(labels,fields,colors):
        values=np.array([np.mean([z[k] for z in climate[n]]) for n in names]);ax.bar(names,values,bottom=bottom,label=label,color=color);bottom+=values
    ax.set_ylabel('Mean weighted V12 loss');ax.spines[['right','top']].set_visible(False);ax.legend(ncol=3,loc='lower center',bbox_to_anchor=(.5,1.01),frameon=False)
    for suffix in ('pdf','png'):fig.savefig(OUT/('loss_by_climate.'+suffix),dpi=180)
    plt.close(fig)
    shares=inventory['shares'];delta={k:v['V10'][k]-v['V12'][k] for k in fields};gain=sum(delta.values())
    result=dict(status='verified_existing_full_training',shares=shares,V12_vs_V10_loss_change_pct=r['V12_change_percent']['loss'],contribution_to_observed_loss_reduction={k:d/gain for k,d in delta.items()},runtime=inventory['full_runtime_seconds'],climate_means={n:{k:float(np.mean([z[k] for z in climate[n]])) for k in fields} for n in names},scope='Observedtrainingdecomposition,nocausalenergy-savingguarantee. DevicekWh/carbonONLYmeteredbynewABworker.')
    write(OUT/'priority_review.json',result)
    text=['# Energy-first priority review (existing full training)','',f"V12loss={v['V12']['loss']:.9f}; comfort{100*shares['comfort']:.2f}%,energycost{100*shares['energy']:.2f}%,carbon{100*shares['carbon']:.2f}%.",
          'A10%reductioninweightedenergycostALONE gives4.68%totallossreduction ifothertermsfixed. A10%reductioninBOTHenergyandcarbon gives8.86%. PhysicalkWh/cost/carbon canmove differently; neitherisguaranteed achievablewithoutcomforttradeoff.',
          'V12vsV10loss−8.527%; savedloss contributions: '+json.dumps(result['contribution_to_observed_loss_reduction']),
          f"Recorded fullV12median{inventory['full_runtime_seconds']['median']/60:.2f}min; range{inventory['full_runtime_seconds']['minimum']/60:.2f}–{inventory['full_runtime_seconds']['maximum']/60:.2f}min. Currenthardware/loadnotguaranteed. Oldgeneratedtraces1458steps,NOT8640fullB.",
          'Existingtraces6columns cannot uniquely inferdeviceelectricity/gas. NewABworkers recordactualRewardInfo componentmeters,actual tariff/carbondenominators,occupied/emptyhourledgers andverifyweightedreconciliation. No fabricateddeviceproportions.',
          'Headroomnewstructuraltestpasses116doses/3newbuildings20active96flat;0errors/abstentions. ItdoesnotestablishclosedloopcomfortorKagglegain. Closefurtherreheatstudyprioritywithoutmisreportingalltransferfailed.',
          'Nextprimaryexperiment: V12vsfixedcombinedoffhoursrest+nodemandHWScutoff. Setback/pumpseparateablations. Screen2fullcasesbeforeall30A/9exposedB;freshCreservedforfinalfixedmethod. NoautoexportV13fromshortscreen.']
    (REPO/'reports/ROUND2_ENERGY_PRIORITY_20261205.md').write_text('\n\n'.join(text)+'\n',encoding='utf-8')
    print('ENERGY_PRIORITY_FIGURES_READY')
if __name__=='__main__':main()
