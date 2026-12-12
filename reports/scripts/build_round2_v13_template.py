"""Standalone notebook scaffold, with explicit release gate. Never auto-submit."""
import argparse,ast,hashlib,json
from pathlib import Path
import energy_campaign_worker as b
from round2_delivery import OUT,nb
DEST=OUT/'submission_template'
def build(model_path=None):
    DEST.mkdir(parents=True,exist_ok=True)
    model=Path(model_path).resolve() if model_path else b.REPO/'reports/scripts/round2_state_machine.py'
    assert model.is_relative_to(b.REPO)
    source=(b.ROOT/'policies/V12.py').read_text()+"\n_OccupiedCore = FinalPolicy\n"+model.read_text()+"\nCandidatePolicy = make_policy(_OccupiedCore)\n"
    ast.parse(source);(DEST/'standalone_policy.py').write_text(source)
    code="from pathlib import Path\nimport sys,time\nroots=[Path('/kaggle/input/competitions/neurips-2026-smart-buildings'),Path('/kaggle/input/neurips-2026-smart-buildings')]\nDATA_ROOT=next(p for p in roots if (p/'kaggle_evaluation').exists())\nsys.path.insert(0,str(DATA_ROOT/'kaggle_evaluation'))\nfrom kaggle_evaluation import smart_buildings_inference_server\n"
    code+=source
    # A `from __future__` import must be the cell's first statement; ast.parse accepts it mid-cell, compile() does not.
    fut='from __future__ import annotations\n'
    if fut in code:code=fut+code.replace(fut,'',1)
    code+='''
class SubmissionPolicy(smart_buildings_inference_server.Policy):
    def __init__(self,building_meta_data,action_spec):
        super().__init__(building_meta_data,action_spec)
        self.policy=CandidatePolicy(building_meta_data,action_spec,'combined')
        self.controller_seconds=0.
    def get_action(self,obs):
        started=time.perf_counter();a=self.policy.get_action(obs)
        self.controller_seconds+=time.perf_counter()-started
        return a
smart_buildings_inference_server.SmartBuildingsInferenceServer(SubmissionPolicy).run(competition_data_folder=str(DATA_ROOT))
'''
    compile(code,'notebook_cell','exec')
    (DEST/'v13_template_NOT_QUALIFIED.ipynb').write_text(json.dumps(nb(code)))
    b.write(DEST/'qualification.json',dict(qualified=False,model_path=model.relative_to(b.REPO).as_posix(),model_sha256=b.sha(model),standalone_sha256=b.sha(DEST/'standalone_policy.py'),notebook_sha256=b.sha(DEST/'v13_template_NOT_QUALIFIED.ipynb'),blocked_by=['Ten-case primary not yet qualified','Full training and exposed regression plus independently locked new geometry/weather evaluation required','Actual multi-mode observation/action replay parity not yet verified','Actual end-to-end Kaggle CPU runtime across full evaluation <9h not yet verified'],runtime_note='Controller timer is diagnostic only; it cannot certify simulation/server runtime. No claim of readiness or V13 gain.'))
def parity(tape):
    import numpy as np
    ns={};exec(compile((DEST/'standalone_policy.py').read_text(),'standalone','exec'),ns)
    original=b.load('original_state_machine',b.REPO/b.read(DEST/'qualification.json')['model_path']);core=b.load('frozen_v12_parity',b.ROOT/'policies/V12.py')
    d=json.loads(open(tape,encoding='utf-8').read());meta=d['metadata'];spec={k: type('Spec',(),dict(shape=tuple(v['shape']),dtype=np.dtype(v['dtype'])))() for k,v in d['spec'].items()}
    p=original.make_policy(core.FinalPolicy)(meta,spec,'combined');q=ns['CandidatePolicy'](meta,spec,'combined');modes=set()
    for row in d['observations']:
        obs=np.asarray(row,dtype=np.float32);a=p.get_action(obs.copy());z=q.get_action(obs.copy())
        assert all(np.array_equal(a[k],z[k]) for k in a);assert p.mode==q.mode;modes.add(p.mode)
    assert {'OFF','WEEKEND','RECOVERY','OCCUPIED'}<=modes,'Parity tape must cover every mode'
    b.write(DEST/'parity.json',dict(status='exact_action_parity',frames=len(d['observations']),modes=sorted(modes),tape_sha256=b.sha(tape),standalone_sha256=b.sha(DEST/'standalone_policy.py')))
def release(certificate):
    q=b.read(DEST/'qualification.json');c=b.read(certificate);p=b.read(DEST/'parity.json')
    assert c['model_sha256']==q['model_sha256']==b.sha(b.REPO/q['model_path'])
    assert p['standalone_sha256']==q['standalone_sha256']==b.sha(DEST/'standalone_policy.py')
    assert c['notebook_sha256']==q['notebook_sha256']==b.sha(DEST/'v13_template_NOT_QUALIFIED.ipynb')
    assert c['training_passed'] and c['regression_passed'] and c['new_cohort_passed']
    assert c['runtime_environment']=='Kaggle CPU end-to-end' and 0<c['runtime_seconds']<9*3600 and c['horizon_steps']==8640 and c['scenarios']>=30
    q.update(qualified=True,certificate_sha256=b.sha(certificate));b.write(DEST/'qualification.json',q)
    (DEST/'submission.ipynb').write_bytes((DEST/'v13_template_NOT_QUALIFIED.ipynb').read_bytes());print('LOCAL_RELEASE_ONLY_NO_UPLOAD')
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('command',choices=['build','parity','release']);ap.add_argument('--tape');ap.add_argument('--certificate');ap.add_argument('--model');a=ap.parse_args()
    if a.command=='build':build(a.model)
    elif a.command=='parity':assert a.tape;parity(a.tape)
    else:assert a.certificate;release(a.certificate)
