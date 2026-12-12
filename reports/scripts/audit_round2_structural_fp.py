"""Independent scalar reconstruction of the retrospective FP diagnosis."""
import hashlib
import json
from pathlib import Path
import numpy as np

REPO=Path(__file__).resolve().parents[2]
OUT=REPO/'experiments/round2/analysis/structural_fp_20261205'
PARENT=OUT.parent/'structural_transfer_20261204'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())

def main():
    r=read(OUT/'review.json');parent=read(PARENT/'verified_review.json')
    for n,h in r['inputs'].items():assert sha(PARENT/n)==h
    for n,h in r['sources'].items():assert sha(REPO/'reports/scripts'/n)==h
    for n,h in r['simulator_source_sha256'].items():assert sha(REPO/n)==h
    a=np.load(PARENT/'public_labels.npz');assert len(r['all_doses'])==len(a['dose_ids'])==113
    cases={};counts={n:dict(tp=0,fn=0,fp=0,tn=0) for n in r['substitution_confusions']}
    fp=[]
    for j,row in enumerate(r['all_doses']):
        assert row['id']==str(a['dose_ids'][j])
        case=cases.setdefault(row['case'],None)
        if case is None:case=cases[row['case']]=read(PARENT/(row['case']+'.json'))
        s=next(v for v in case['states'] if v['index']==row['origin']);b=next(v for v in s['branches'] if v['name']==row['id'].split('@')[2]);ref=s['branches'][0];target=s['target'];vav=s['vav']
        raw=s['public_origin']['raw_flow_valve_supply_water_pressure'][target]
        assert row['public_raw']==raw and row['candidate']==b['valve_fraction']
        yy=[b['public_received_temperature_K'][h][target]-ref['public_received_temperature_K'][h][target] for h in range(1,7)]
        pp=[b['private_physical_temperature_K'][h][target]-ref['private_physical_temperature_K'][h][target] for h in range(7)]
        hh=[b['private_telemetry'][h][vav]['heat_W']-ref['private_telemetry'][h][vav]['heat_W'] for h in range(7)]
        assert yy==row['public_curve_K'] and pp==row['physical_curve_K'] and hh==row['coil_curve_W']
        truth=max(map(abs,yy))>1e-4;assert truth==row['label']==bool(a['active_label'][j])
        t=ref['private_telemetry'][0][vav]
        for name,out in row['substitutions'].items():
            q,v,S,W,P=raw
            fields=name.split('+')
            if 'flow' in fields:q=t['flow_m3s']
            if 'sat' in fields:S=t['supply_K']
            if 'water' in fields:W=t['entering_water_K']
            def scalar(vv):return min(.1*vv*(P**.5)*max(W-S,0),q*max(W-S,0),q*max(308.15-S,0))/10
            z=scalar(b['valve_fraction'])-scalar(v)
            np.testing.assert_allclose(z,out['contrast'],rtol=0,atol=1e-15)
            factor=.1*(P**.5)*max(W-S,0)
            turn=None if factor==0 else min(q*max(W-S,0),q*max(308.15-S,0))/factor
            assert turn==out['turnover']
            positive=abs(z)>1e-12;counts[name]['tp' if truth and positive else 'fn' if truth else 'fp' if positive else 'tn']+=1
        if row['primary'] and not truth:
            fp.append(row['id']);assert not any(yy+pp+hh)
            assert row['all_target_physical_equal'] and row['all_target_heat_equal'] and row['full_telemetry_equal_except_command']
            for u,z in zip(b['private_telemetry'],ref['private_telemetry']):
                assert {k:v for k,v in u[vav].items() if k!='valve_fraction'}=={k:v for k,v in z[vav].items() if k!='valve_fraction'}
            for h,z in enumerate(ref['private_telemetry']):
                t0=z[vav];discharge=t0['supply_K']+t0['heat_W']/(1.2*1006*t0['flow_m3s'])
                assert abs(discharge-308.15)<1e-10 and abs(discharge-row['reference_discharge_K'][h])<1e-10
    assert counts==r['substitution_confusions'] and counts['public']==parent['metrics']['overall']['primary']['counts']
    assert fp==[r['id'] for r in r['false_positives']] and len(fp)==4
    for detail in r['states']:
        s=next(v for v in cases[detail['case']]['states'] if v['index']==detail['origin']);ref=s['branches'][0];vav=s['vav']
        history=cases[detail['case']]['public_prefix'][max(0,detail['origin']-12):detail['origin']+1]
        expected=[dict(index=z['index'],headcount=z['headcount'],comfort_mode=z['comfort_mode'],raw=z['raw'][s['target']],received_K=z['received_temperature_K'][s['target']]) for z in history]
        assert expected==detail['history']
        closing=[b for b in s['branches'] if b['valve_fraction']<ref['valve_fraction'] and b['private_telemetry'][0][vav]['heat_W']<ref['private_telemetry'][0][vav]['heat_W']]
        assert [max(b['valve_fraction'] for b in closing),ref['valve_fraction']]==detail['first_step_plateau_bracket']
        for b,alpha in zip(closing,detail['private_unsaturated_effective_alpha']):
            t=b['private_telemetry'][0][vav];pressure=s['public_origin']['raw_flow_valve_supply_water_pressure'][s['target']][4]
            effective=t['heat_W']/1.2/1006/b['valve_fraction']/(pressure**.5)/(t['entering_water_K']-t['supply_K'])
            assert abs(alpha-effective)<1e-14
    out=dict(status='complete_verified',review_sha256=sha(OUT/'review.json'),audit_source_sha256=sha(Path(__file__)),doses=len(r['all_doses']),false_positives=len(fp),substitutions=len(counts),checks='Independent scalar contrasts and labels, all target public/physical/heat curves, source and parent hashes, discharge cap and local plateau bracket/ratio. No fit or simulator steps.')
    (OUT/'independent_audit.json').write_text(json.dumps(out,indent=2))
    print('STRUCTURAL_FP_AUDIT_VERIFIED',len(r['all_doses']),len(fp),len(counts))

if __name__=='__main__':main()
