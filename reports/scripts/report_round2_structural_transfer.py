"""Report all locked structural outcomes; never fit or export a controller."""
import json
from run_round2_structural_transfer import OUT,REPO,verify,read,sha,write

def main():
    p=verify();r=read(OUT/'verified_review.json');a=read(OUT/'independent_audit.json');assert a['review_sha256']==sha(OUT/'verified_review.json')
    lines=['# Fresh structural-response hypothesis confirmation','',p['scope'],'',
        'Primary fixed BEFORE generation: existing alpha0.1/cap308.15K publicproxy finite difference; abscontrast>1e-12proxyunits. Newbuildings fromfirst3structurallyvalidseeds2026120450..479;9casescrossingknownDenver7/Fairbanks2/Phoenix8. Allreference/replay actionsremainV12. Unique actualcommandsdeduplicatedbeforelabels; prebranch receipts freeze all11requested arm predictions beforeanyclone step. No alternativefamily selected afteroutcomes.','',
        '**Structural qualification: '+str(r['passed'])+'.** This is nottemperature-gain/horizon-accuracy, identifiedphysicalcap, onlineidentification, comfort/energy/Kaggle orV13qualification. No amplitude model or notebook is created.','']
    if r['status']=='complete_verified_insufficient':lines += [r['reason']]
    else:
        lines += ['## Coverage','',json.dumps(r['summary'],indent=2),'','## All groups: primary and fixed controls','',
            '| Group | Arm | TP | FN | FP | TN | Recall | Specificity |','|---|---|---:|---:|---:|---:|---:|---:|']
        fmt=lambda v:'N/A' if v is None else f'{v:.4f}'
        for group,arms in r['metrics'].items():
            for arm,v in arms.items():
                c=v['counts'];lines.append('| '+group+' | '+arm+' | '+' | '.join(str(c[n]) for n in ('tp','fn','fp','tn'))+' | '+fmt(v['recall'])+' | '+fmt(v['specificity'])+' |')
        lines+=['','## Locked gates','',json.dumps(r['gates'],indent=2),'',
            'Allsixindividualhorizonlabel sensitivities are preserved in verified_review.json; primarylabel ismaxabswholecurve>1e-4K. Horizonrows,doseswithsharedstates andbuildingsaredependent; no pseudoreplicatedconfidenceintervals. MissingclassratesareN/A, missingglobalsupportisinsufficient, missingwindowsarenotreplaced.','',
            'Private solver/plant values are used only by the strict delivery/first-step-isolation audit and never the predictor. Allclassificationfeatures/outputs match prebranch predictionreceipts. The public classifier uses estimatedq/SAT andheaderwatersensor; proxycapisnotidentifiedequipmentcap.','',
            'Next decision: a structuralpass permits only a SEPARATE frozen amplitude/readout development study. A failure/insufficientcohort must be retained withoutswitchingtoanotherbankmember oropeningoutcome-selectedreplacementcases.']
    (REPO/'reports/ROUND2_STRUCTURAL_TRANSFER_20261204.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write(OUT/'report_summary.json',dict(status='complete_verified',source_sha256=sha(__file__),review_sha256=sha(OUT/'verified_review.json'),audit_sha256=sha(OUT/'independent_audit.json'),structural_pass=r['passed'],no_temperature_fit=True,no_controller_export=True))
    print('STRUCTURAL_REPORT_COMPLETE',r['passed'],flush=True)

if __name__=='__main__':main()
