"""Offline artifacts for approved private shards and an unqualified submission template."""
import ast,base64,csv,hashlib,io,json,zipfile
from pathlib import Path
import energy_campaign_worker as b
OUT=b.REPO/'experiments/round2/v13_delivery_20261205'
def notebook_parts():
    nb=b.read(b.REPO/'experiments/round2/state_machine_20261205/kaggle_pilot/pilot.ipynb')
    tree=ast.parse(''.join(nb['cells'][0]['source']))
    payload=next(ast.literal_eval(n.value.args[0]) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='payload' for t in n.targets))
    worker=next(ast.literal_eval(n.value.args[0]) for n in tree.body if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Attribute) and n.value.func.attr=='write_text' and isinstance(n.value.func.value,ast.Call) and n.value.func.value.args and isinstance(n.value.func.value.args[0],ast.Constant) and n.value.func.value.args[0].value=='worker.py')
    return base64.b64decode(payload),worker
def full_worker():
    _,s=notebook_parts()
    s=s.replace('building,weather,arm=sys.argv[1:]','building,weather,arm=sys.argv[1:4];steps=int(sys.argv[4])')
    s=s.replace('for i in range(48):',"trace_path=Path(f'{building}__{weather}__{arm}__{steps}.csv')\ntrace=trace_path.open('w',newline='');writer=csv.writer(trace);writer.writerow(['step','reward','comfort','energy','carbon','occupancy'])\nslack_counts=dict(occupied_zone_steps=0,inside_over1K=0,outside=0)\nfor i in range(steps):")
    s=s.replace("if arm=='V12':assert", "info,response=env.get_reward_info_and_response()\n    writer.writerow([i,float(reward),-.6*float(response.normalized_productivity_regret),.2*float(response.normalized_energy_cost),.2*float(response.normalized_carbon_emission),float(response.total_occupancy)])\n    for zone in info.zone_reward_infos.values():\n        if zone.average_occupancy>0:\n            margin=min(zone.zone_air_temperature-zone.heating_setpoint_temperature,zone.cooling_setpoint_temperature-zone.zone_air_temperature)\n            slack_counts['occupied_zone_steps']+=1;slack_counts['inside_over1K']+=int(margin>1);slack_counts['outside']+=int(margin<0)\n    if (i+1)%288==0: print('HEARTBEAT',i+1,steps,flush=True)\n    if arm=='V12':assert")
    s=s.replace('result=dict(',"trace.close()\nimport hashlib\nresult=dict(timezone=meta['time_zone'],naive_clock=env.current_simulation_timestamp.tzinfo is None,trace_sha256=hashlib.sha256(trace_path.read_bytes()).hexdigest(),slack_counts=slack_counts,model_sha256=hashlib.sha256(Path('round2_state_machine.py').read_bytes()).hexdigest(),")
    s=s.replace('steps=48,','steps=steps,').replace("{arm}.json","{arm}__{steps}.json")
    s=s.replace('Integration/CPU pilot ONLY; not a full-episode performance claim','Frozen development evaluation; exposed cases, no independent transfer claim')
    ast.parse(s);return s
def pack(cases,model_path=None):
    original,_=notebook_parts();buf=io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(original)) as old,zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
        for n in old.namelist():
            if n!='round2_state_machine.py' and not n.startswith(('cache/','smart_buildings/training_scenarios/','smart_buildings/weather/csv/')):z.writestr(n,old.read(n))
        model=Path(model_path) if model_path else b.REPO/'reports/scripts/round2_state_machine.py'
        z.write(model,'round2_state_machine.py')
        for climate in sorted({c['weather'].split('_')[0] for c in cases}):
            name=f'smart_buildings/weather/csv/{climate}.csv';z.write(b.ROOT/name,name)
        for c in cases:
            folder=b.ROOT/'smart_buildings/training_scenarios'/c['building']/c['weather']
            for p in folder.iterdir():
                if p.is_file():z.write(p,p.relative_to(b.ROOT).as_posix())
            p=b.ROOT/'results/training'/(c['building']+'__'+c['weather']+'__V12.csv')
            z.write(p,'cache/'+c['building']+'__'+c['weather']+'.csv')
        z.writestr('worker.py',full_worker())
        z.writestr('experiment_identity.json',json.dumps(dict(model_sha256=b.sha(model),frozen_manifest_sha256=b.sha(b.ROOT/'manifest.json'))))
    return buf.getvalue()
def nb(code):return dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python'),language_info=dict(name='python')),cells=[dict(id='evaluation',cell_type='code',metadata={},outputs=[],execution_count=None,source=code.splitlines(True))])
def prepare(model_path=None,output=None):
    global OUT
    if output is not None:OUT=Path(output)
    model=Path(model_path) if model_path else b.REPO/'reports/scripts/round2_state_machine.py'
    label='smv3' if '_v3' in model.stem else ('smv2' if model.stem.endswith('_v2') else 'v13')
    assert not (OUT/'shard_plan.json').exists(),'Version artifacts instead of overwriting'
    cases=b.read(b.OUT/'plan.json')['training'];shards=[]
    # Round-robin sorted cases: no selection by achieved loss.
    for i in range(6):
        group=cases[i::6];path=OUT/'shards'/f'{i:02d}';path.mkdir(parents=True,exist_ok=True);payload=pack(group,model)
        code="import base64,zipfile,io,os,sys,subprocess,json,time\nfrom pathlib import Path\nfrom concurrent.futures import ThreadPoolExecutor\n"
        code+=f"payload=base64.b64decode({base64.b64encode(payload).decode()!r})\nroot=Path('/kaggle/working/eval');root.mkdir(exist_ok=True);zipfile.ZipFile(io.BytesIO(payload)).extractall(root);os.chdir(root)\n"
        code+="subprocess.run([sys.executable,'-m','pip','install','uv'],check=True)\nsubprocess.run([sys.executable,'-m','uv','venv','--python','3.12','--seed','/tmp/eval-env'],check=True)\npy='/tmp/eval-env/bin/python'\nsubprocess.run([py,'-m','pip','install','-e','.'],check=True)\n"
        jobs=[(c['building'],c['weather'],'V12',48) for c in group]+[(c['building'],c['weather'],'combined',8640) for c in group]
        code+=f"jobs={jobs!r}\ndeadline=time.monotonic()+8*3600\n"
        code+="def run(t):\n    env=os.environ.copy();env['MPLBACKEND']='Agg'\n    for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:env[k]='1'\n    with open('__'.join(map(str,t))+'.log','w') as log:\n        p=subprocess.run([py,'worker.py',*map(str,t)],env=env,stdout=log,stderr=subprocess.STDOUT,timeout=max(1,deadline-time.monotonic()))\n    return dict(task=t,returncode=p.returncode)\n"
        code+="with ThreadPoolExecutor(max_workers=2) as pool:\n    smoke=list(pool.map(run,jobs[:5]));assert all(x['returncode']==0 for x in smoke),smoke\n    full=list(pool.map(run,jobs[5:]))\nPath('/kaggle/working/shard_result.json').write_text(json.dumps(dict(smoke=smoke,full=full),indent=2))\nassert all(x['returncode']==0 for x in full),full\n"
        (path/'evaluation.ipynb').write_text(json.dumps(nb(code)))
        kernel=f'mnhat2504/hvac-r2-{label}-eval-20261205-{i:02d}'
        b.write(path/'kernel-metadata.json',dict(id=kernel,title=f'HVAC R2 V13 evaluation shard {i:02d}',code_file='evaluation.ipynb',language='python',kernel_type='notebook',is_private=True,enable_gpu=False,enable_internet=True,competition_sources=[],dataset_sources=[],kernel_sources=[]))
        shards.append(dict(index=i,kernel=kernel,cases=group,folder=str(path.relative_to(b.REPO)),notebook_sha256=b.sha(path/'evaluation.ipynb'),payload_bytes=len(payload)))
    b.write(OUT/'shard_plan.json',dict(status='prepared_not_uploaded',shards=shards,model_path=model.relative_to(b.REPO).as_posix(),model_sha256=b.sha(model),max_concurrent_notebooks=2,workers_per_notebook=2,scope='30 exposed training cases; each48step V12 smoke plus8640candidate. Per-upload approval receipt required. Six shards prepared; do not launch all by default. Eight-hour post-setup timeout is safety cutoff, NOT measured runtime compliance.'))
    print('SIX_PRIVATE_SHARDS_PREPARED_NO_UPLOAD')
if __name__=='__main__':prepare()
