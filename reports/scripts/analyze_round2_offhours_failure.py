"""Accounting only: old traces cannot identify PI windup causally."""
import csv
import energy_campaign_worker as b
OUT=b.REPO/'experiments/round2/state_machine_20261205'
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
def summarize(rs):
    return {name:sum(float(r['energy'])+float(r['carbon']) for r in rs if (float(r['occupancy'])>0)==flag) for name,flag in [('occupied',True),('empty',False)]}|dict(comfort=sum(float(r['comfort']) for r in rs))
def main():
    total=empty=0.
    for case in b.read(b.OUT/'plan.json')['training']:
        p=b.ROOT/'results/training'/(case['building']+'__'+case['weather']+'__V12.csv')
        rs=rows(p);assert len(rs)==8640
        total+=sum(-float(r['reward']) for r in rs);empty+=summarize(rs)['empty']
    c=b.REPO/'experiments/round2/energy_campaign_20261205/jobs/A__building_train_8__singapore_7__combined.csv'
    ref=b.ROOT/'results/training/building_train_8__singapore_7__V12.csv'
    b.write(OUT/'offhours_accounting.json',dict(status='complete',baseline=summarize(rows(ref)),old_combined=summarize(rows(c)),training_empty_energy_carbon_fraction=empty/total,units='Sums of per-step normalized weighted losses, not kWh/USD.',limits='Accounting verifies localization, not windup. Original traces lack internal PI/hold state and per-AHU switching. Zero headcount does not alone prove zero comfort scoring; comfort mode remains separate. Eliminating empty losses is not feasible-control bound.'))
if __name__=='__main__':main()
