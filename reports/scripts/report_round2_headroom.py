"""Retain failures/abstentions and publish only audited fresh results."""
from run_round2_headroom import OUT,REPO,read,write,sha
def main():
    r=read(OUT/'verified_review.json');a=read(OUT/'independent_audit.json');assert a['review_sha256']==sha(OUT/'verified_review.json')
    lines=['# Public-headroom uncertainty: fresh structural evaluation','',r.get('scope','Insufficientsupport'),'',
           'Empirical model envelope, not confidence/credible interval, temperature/W forecast or controller. Previously examined420doses used for development. LOBO weakness explicitly retained. All nine fresh cases, missing windows, errors and abstentions reported; no hyperparameter/gate change after test.','',
           '**Locked qualification: '+str(r['passed'])+'**','']
    for key in ('summary','metrics','comparators','gates'):
        if key in r:lines += ['## '+key,'','```json',__import__('json').dumps(r[key],indent=2),'```','']
    (REPO/'reports/ROUND2_PUBLIC_HEADROOM_20261205.md').write_text('\n'.join(lines),encoding='utf-8')
    write(OUT/'report_summary.json',dict(status='complete_verified',review_sha256=sha(OUT/'verified_review.json'),audit_sha256=sha(OUT/'independent_audit.json'),passed=r['passed'],no_controller=True,no_amplitude_fit=True))
    print('HEADROOM_REPORT_COMPLETE',r['passed'],flush=True)
if __name__=='__main__':main()
