"""Persist final screen outcome and update local focused draft once, never submit."""
import json,subprocess,sys,time
from pathlib import Path
REPO=Path(__file__).resolve().parents[2]
OUT=REPO/'experiments/round2/gas_screen_20261205'
PAPER=REPO/'reports/paper_round2_submission'
def save(path,d):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2));tmp.replace(path)
def main():
    deadline=time.monotonic()+7200
    while time.monotonic()<deadline:
        p=OUT/'status.json'
        d=json.loads(p.read_text()) if p.exists() else {}
        if d.get('status')=='complete_verified':break
        for log in OUT.glob('*.log'):
            if 'Traceback (most recent call last)' in log.read_text(errors='replace'):
                save(OUT/'finalization.json',dict(status='worker_failed',log=str(log)));return
        time.sleep(15)
    else:raise TimeoutError('Screen not complete after two hours; inspect worker, do not duplicate')
    r=json.loads((OUT/'review.json').read_text());records=[]
    for path in (OUT/'jobs').glob('screen*.json'):records.append(json.loads(path.read_text()))
    outcome=('passes' if r['passed'] else 'fails')
    paragraph=(r'\paragraph{Gas-informed two-case screen.} '
      f"The locked second candidate {outcome} its screen: mean loss changes by {r['loss_change_percent']:+.3f} percent; morning regressions occur on {r['morning_failures']}/{r['morning_days']} windows. "
      r'This exposed screening result is not independent confirmation and does not qualify a Kaggle notebook. Component activation counts are retained with each full trajectory.')
    source=PAPER/'main.tex';text=source.read_text();old='Outcome is pending; no new notebook is qualified.'
    assert old in text,'Refuse unexpected paper edit'
    text=text.replace(old,paragraph);source.write_text(text)
    with (OUT/'paper_build.log').open('w') as log:
        subprocess.run([sys.executable,str(PAPER/'build.py')],cwd=REPO,stdout=log,stderr=subprocess.STDOUT,check=True)
    meta=json.loads((PAPER/'build_verification.json').read_text());assert meta['pages']==5
    report=dict(status='complete',passed=r['passed'],review=r,activation_counts=[dict(task=v['task'],counts=v.get('gas_counts',{}),policy_counts=v['policy_counts']) for v in records],paper=meta,scope='No notebook exported; no automatic A/B; visual check required after final paragraph update.')
    save(OUT/'finalization.json',report)
    with (REPO/'PROJECT_CONTEXT.md').open('a',encoding='utf-8') as f:f.write(f"\n- Gas screen finalized automatically: loss change {r['loss_change_percent']:+.6f}%, passed={r['passed']}; morning {r['morning_failures']}/{r['morning_days']}. Full review/activation counts in gas_screen_20261205/finalization.json. Focused PDF remains {meta['pages']} pages; final paragraph visual review pending, no export/push.\n")
    print('GAS_SCREEN_AND_LOCAL_PAPER_FINALIZED',outcome,flush=True)
if __name__=='__main__':main()
