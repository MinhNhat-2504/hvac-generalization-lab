"""Private CPU integration pilot, separate from competition submission notebook."""
import base64,io,json,zipfile
from pathlib import Path
import energy_campaign_worker as b
OUT=b.REPO/'experiments/round2/state_machine_20261205/kaggle_pilot'
def main():
    OUT.mkdir(parents=True,exist_ok=True);buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
        for path in (b.ROOT/'smart_buildings').rglob('*'):
            if not path.is_file() or '__pycache__' in path.parts:continue
            rel=path.relative_to(b.ROOT).as_posix()
            if path.suffix in ('.py','.gin','.yaml') and not any(x in rel for x in ('training_scenarios','holdout_')):z.write(path,rel)
        for name in ('pyproject.toml','README.md','LICENSE','NOTICE'):z.write(b.ROOT/name,name)
        for w in ('atlanta','singapore'):z.write(b.ROOT/f'smart_buildings/weather/csv/{w}.csv',f'smart_buildings/weather/csv/{w}.csv')
        for build,weather in [('building_train_1','atlanta_2'),('building_train_8','singapore_7')]:
            for path in (b.ROOT/'smart_buildings/training_scenarios'/build/weather).iterdir():
                if path.is_file():z.write(path,path.relative_to(b.ROOT).as_posix())
            p=b.ROOT/'results/training'/f'{build}__{weather}__V12.csv'
            z.writestr(f'cache/{build}__{weather}.csv','\n'.join(p.read_text().splitlines()[:49])+'\n')
        z.write(b.ROOT/'policies/V12.py','V12.py');z.write(b.REPO/'reports/scripts/round2_state_machine.py','round2_state_machine.py')
    worker=r'''
import csv,json,os,random,sys,time
os.environ['MPLBACKEND']='Agg'
from pathlib import Path
import numpy as np
from numba import njit
from smart_buildings import evaluate as ev
from V12 import FinalPolicy
from round2_state_machine import make_policy
@njit
def seed():np.random.seed(20261202)
random.seed(20261202);np.random.seed(20261202);seed()
building,weather,arm=sys.argv[1:];started=time.monotonic()
folder=Path('smart_buildings/training_scenarios')/building/weather
env=ev.load_hybrid_environment(folder/'config.gin');meta=ev.create_building_meta_data(env,folder);spec=env.action_spec()
p=make_policy(FinalPolicy)(meta,spec,arm);obs,_=env.reset();rewards=[]
cached=list(csv.DictReader(open(f'cache/{building}__{weather}.csv')))
for i in range(48):
    action=p.get_action(obs);checked=ev.validate_action(action,spec)
    assert all(np.array_equal(action[k],checked[k]) for k in action)
    obs,reward,*_=env.step(action);rewards.append(float(reward))
    if arm=='V12':assert np.isclose(reward,float(cached[i]['reward']),rtol=1e-6,atol=1e-9)
result=dict(building=building,weather=weather,arm=arm,steps=48,seconds=time.monotonic()-started,mean_reward=float(np.mean(rewards)),mode_counts=p.counts,scope='Integration/CPU pilot ONLY; not a full-episode performance claim')
Path(f'{building}__{weather}__{arm}.json').write_text(json.dumps(result));print(json.dumps(result))
'''
    code="import base64,zipfile,io,os,sys,subprocess,json,time\nfrom pathlib import Path\nfrom concurrent.futures import ThreadPoolExecutor\n"
    code+=f"payload=base64.b64decode({base64.b64encode(buf.getvalue()).decode()!r})\n"
    code+="root=Path('/kaggle/working/pilot');root.mkdir(exist_ok=True);zipfile.ZipFile(io.BytesIO(payload)).extractall(root);os.chdir(root)\n"
    code+="print('Notebook Python:',sys.version,flush=True)\nsubprocess.run([sys.executable,'-m','pip','install','uv'],check=True)\nsubprocess.run([sys.executable,'-m','uv','venv','--python','3.12','--seed','/tmp/hvac-pilot-env'],check=True)\nworker_python='/tmp/hvac-pilot-env/bin/python'\nsubprocess.run([worker_python,'-m','pip','install','-e','.'],check=True)\nsubprocess.run([worker_python,'-c','import sys,numpy,numba; print(sys.version,numpy.__version__,numba.__version__)'],check=True)\n"
    code+=f"Path('worker.py').write_text({worker!r})\n"
    code+="jobs=[(b,w,a) for b,w in [('building_train_1','atlanta_2'),('building_train_8','singapore_7')] for a in ['V12','combined']]\n"
    code+="def run(t):\n    env=os.environ.copy();env['MPLBACKEND']='Agg'\n    for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']: env[key]='1'\n    with open('__'.join(t)+'.log','w') as log:\n        q=subprocess.run([worker_python,'worker.py',*t],stdout=log,stderr=subprocess.STDOUT,env=env)\n    if q.returncode: print(Path('__'.join(t)+'.log').read_text()[-6000:],flush=True)\n    return dict(task=t,returncode=q.returncode)\n"
    code+="start=time.monotonic()\nwith ThreadPoolExecutor(max_workers=2) as pool: results=list(pool.map(run,jobs))\nPath('/kaggle/working/pilot_summary.json').write_text(json.dumps(dict(jobs=results,wall_seconds=time.monotonic()-start,workers=2,scope='Private integration pilot; NOT a competition submission'),indent=2))\nassert all(r['returncode']==0 for r in results),results\n"
    nb=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python')),cells=[dict(id='cpu-pilot',cell_type='code',metadata={},execution_count=None,outputs=[],source=code.splitlines(True))])
    (OUT/'pilot.ipynb').write_text(json.dumps(nb))
    (OUT/'kernel-metadata.json').write_text(json.dumps(dict(id='mnhat2504/hvac-r2-state-machine-cpu-pilot',title='HVAC R2 State Machine CPU Pilot',code_file='pilot.ipynb',language='python',kernel_type='notebook',is_private=True,enable_gpu=False,enable_internet=True,dataset_sources=[],competition_sources=[],kernel_sources=[]),indent=2))
    print('PRIVATE_PILOT_PREPARED',len(buf.getvalue()),'compressed bytes')
if __name__=='__main__':main()
