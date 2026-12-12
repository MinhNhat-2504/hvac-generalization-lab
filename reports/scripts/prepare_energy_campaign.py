"""Lightweight campaign plan and trace inventory; no per-ablation paper builds."""
import csv,json,statistics
from pathlib import Path
from energy_campaign_worker import REPO,ROOT,OUT,sha,read,write,key
def main():
    OUT.mkdir(parents=True,exist_ok=True);review=read(REPO/'experiments/round2/analysis/training_review/review.json');v=review['means']['V12'];runtime=[];inventory=[];hours={}
    for p in sorted((ROOT/'results/training').glob('*__V12.csv')):
        with p.open() as f:rows=list(csv.DictReader(f))
        inventory.append(dict(name=p.name,steps=len(rows),columns=list(rows[0]),full_episode=len(rows)==8640))
        if len(rows)==8640:
            meta=read(p.with_suffix('.json'));runtime.append(meta['seconds'])
            for r in rows:
                # Relativehour in recorded simulatorclock: no secondtimezoneconversion.
                hour=int(float(r['epoch'])//3600)%24;group=('occupied' if float(r['occupancy'])>0 else 'empty')+':'+str(hour);z=hours.setdefault(group,dict(steps=0,comfort=0.,energy=0.,carbon=0.));z['steps']+=1
                for n in ('comfort','energy','carbon'):z[n]+=float(r[n])
    audit=dict(status='complete_verified',means=v,shares={n:v[n]/v['loss'] for n in ('comfort','energy','carbon')},ten_percent_energy_cost_only_total_reduction_pct=10*v['energy']/v['loss'],ten_percent_both_energy_carbon_reduction_pct=10*(v['energy']+v['carbon'])/v['loss'],full_runtime_seconds=dict(count=len(runtime),median=statistics.median(runtime),minimum=min(runtime),maximum=max(runtime),sequential30_estimate=sum(runtime)),traces=inventory,aggregate_occupancy_simulator_hour=hours,limitations='Existing six-column traces lack devicepower/cost/physicaltelemetry. Cannot uniquely recover fan/cooling/boiler/pump from total6columns. Generatedtracesare1458stepPREFIXnotfullholdout. Needreadonlymetering duringnewABreference; no fabricateddeviceattribution.')
    write(OUT/'initial_inventory.json',audit)
    if (OUT/'plan.json').exists():return
    manifest=read(ROOT/'manifest.json');training=[dict(building=t['building'],weather=t['weather'],scenarios='smart_buildings/training_scenarios') for t in manifest['stages']['training'] if t['policy']=='V12'];assert len(training)==30
    # Fixed earliest generated building cohort is exposed REGRESSION, never freshconfirmation.
    bcohort=read(REPO/'experiments/round2/analysis/deployment_gate_20261204/cohort.json') if (REPO/'experiments/round2/analysis/deployment_gate_20261204/cohort.json').exists() else None
    folders=list((ROOT/'smart_buildings').glob('holdout*'))
    found=[]
    for b in ('building_2026120400','building_2026120401','building_2026120404'):
        for w in ('denver_7','fairbanks_2','phoenix_8'):
            matches=[p/b/w/'config.gin' for p in folders if (p/b/w/'config.gin').exists()];assert len(matches)==1,(b,w,matches)
            found.append(dict(building=b,weather=w,scenarios=matches[0].parents[2].relative_to(ROOT).as_posix()))
    screen=[next(c for c in training if c['building']=='building_train_1' and c['weather']=='atlanta_2'),next(c for c in training if c['building']=='building_train_8' and c['weather']=='fairbanks_8')]
    plan=dict(status='fixed_campaign_before_ABoutcomes',manifest_sha256=sha(ROOT/'manifest.json'),policy_sha256=sha(ROOT/'policies/V12.py'),candidate_source_sha256=sha(REPO/'reports/scripts/round2_energy_policy.py'),training=training,regression=found,screen=screen,arms=['V12','setback','pump','combined'],steps=8640,max_workers=2,minimum_global_free_gib=1.25,
              selection='CombinedisPREDECLAREDprimary;setback/pumparecomponentablations,nobestwinnerselection. Screen2fullscenariosx4arms. Onlycombinedpromotestoall30A+9Bifmeantotallossimproves>=1pct,meancomfort<=baseline*1.02+1e-6,eachcase loss<=baseline*1.02+1e-6. OtherwiseSTOPretainingnegative;donotpromoteablationposthoc.',
              final_gates='Meanlossimprovement>=1pct separatelyA30andB9;meancomfort<=baseline*1.02+1e-6 pergroup,eachbuildingmeanloss<=baseline*1.02+1e-6; fullhorizon/parity/accountingcomplete;morningregressionsreported. Bexposedregression,NOTindependentvalidation;freshCneededaftermethodlocked.',
              resource='OneCPUworkerinitially,max2onlywhenRAM>=2.5GiBforsecond;min1.25pernewjob. Completedverifiedjobsresume;noheavyhashbankorPDFbuildpertrial.',
              first_candidate='V12wrapperpublicobs only. Outsidecomfort,headcountzero,nextcomfort>2h:restAHUwithincomfortband+/-2Kandcloseitsvalves; turnHWSoffonlyifallcommandedvalves<=.001. NoPI/holdstateoverwrite;last2hbeforearrivalprotected. Occupiedcommands sameFUNCTIONbutstateevolutionmaydiffer. NotnewG36complianceclaimorV13qualification.')
    write(OUT/'plan.json',plan)
    (OUT/'tasks').mkdir(exist_ok=True)
    for c in screen:
        for arm in plan['arms']:
            t=dict(c,group='screen',arm=arm,steps=8640);write(OUT/'tasks'/(key(t)+'.json'),t)
    smoke=dict(screen[0],group='integration',arm='V12',steps=48);write(OUT/'tasks'/(key(smoke)+'.json'),smoke)
    for arm in ('setback','pump','combined'):
        t=dict(smoke,arm=arm);write(OUT/'tasks'/(key(t)+'.json'),t)
    print('ENERGY_PLAN_READY','30A+9Bregression','8fullscreens','4integration')
if __name__=='__main__':main()
