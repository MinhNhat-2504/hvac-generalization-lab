"""Emit paper facts for a completed rejected screen, from receipts not estimates."""
import json
from pathlib import Path
import run_round2_zone_price as trial
from summarize_round2_two_track import validate_means


if __name__=="__main__":
    p=trial.prepare();review=trial.review("screen")
    assert review["complete"] and not review["passed"]
    provenance={}
    for file in trial.OUT.glob('*/*/*/summary.json'):
        r=trial.io.read(file)
        assert r['status']=='complete_verified' and r['steps']==8640
        assert r['protocol_sha256']==trial.io.sha(trial.OUT/'protocol.json')
        validate_means(r['means']);provenance[file.relative_to(trial.ROOT).as_posix()]=trial.io.sha(file)
    assert len(provenance)==10
    case=p['diagnostics'][0]['case']
    base=trial.result('diagnostics','elreyleon',case);m1=trial.result('diagnostics','m1',case)
    difference={k:100*((m1['device_weighted_energy'][k]+m1['device_weighted_carbon'][k])-
                      (base['device_weighted_energy'][k]+base['device_weighted_carbon'][k]))/base['means']['loss'] for k in base['device_kwh']}
    energy_delta=100*(m1['means']['energy_carbon']-base['means']['energy_carbon'])/base['means']['loss']
    assert abs(sum(difference.values())-energy_delta)<1e-5
    macros=dict(MeterMoneEnergy=energy_delta,MeterMoneFan=difference['fan'],MeterMoneCooling=difference['cooling'],
                ZonePricePooled=review['pooled_vs_r2_pct'],ZonePriceWorst=review['worst_vs_r2_pct'])
    paper=trial.ROOT/'reports/paper_round2_release_audit'
    text='% Completed exposed screen and metered diagnostic only.\n'
    for name,value in macros.items():
        decimals=3 if name.startswith('ZonePrice') else 2
        text+='\\newcommand{\\'+name+'}{'+f'{value:+.{decimals}f}'+'}\n'
    (paper/'zone_price_macros.tex').write_text(text,encoding='utf-8')
    trial.io.write(paper/'zone_price_evidence.json',dict(protocol_sha256=trial.io.sha(trial.OUT/'protocol.json'),
        raw_values=macros,device_deltas_pp=difference,screen=review,provenance=provenance,
        source_sha256=trial.io.sha(Path(__file__))))
    print(json.dumps(macros,indent=2))
