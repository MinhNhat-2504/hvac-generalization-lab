"""Independent geometry check of frozen guards. One worker, no model selection."""
import os, sys, time, subprocess, msvcrt
from pathlib import Path
import psutil
import run_round2_joint_dispatch as engine
from replay_round2_phoenix_followup import REPO, SIM, read, write, sha

OUT=REPO/'experiments/round2/final_guard_20261213'
SCRIPT=Path(__file__).resolve()
ARMS=['elreyleon','m1_r2','hot_loop_full']
WEATHER=['phoenix_6','fairbanks_3','atlanta_4']
SCENARIOS=Path('smart_buildings/holdout_final_guard_20261213')
LOCK=OUT/'protocol.json'

def prepare():
    p=read(LOCK)
    for key in ['inputs','sources']:
        for path,digest in p[key].items():
            assert sha(REPO/path)==digest,path
    return p

def lock():
    if LOCK.exists():
        return prepare()
    old=engine.prepare()
    assert not (SIM/SCENARIOS).exists()
    assert all(not (SIM/f'smart_buildings/buildings/building_{n}.yaml').exists() for n in range(2026122100,2026122180))
    sources={**old['sources'],SCRIPT.relative_to(REPO).as_posix():sha(SCRIPT)}
    for name in ('model','hot_loop_model'):
        sources[old[name]['path']]=old[name]['sha256']
    write(LOCK,dict(sources=sources,inputs=old['inputs'],model=old['model'],hot_loop_model=old['hot_loop_model'],
        steps=8640,seed=20261202,arms=ARMS,weather=WEATHER,first_valid=6,start=2026122100,attempts=80,
        question='Does M1+R2 reduce the count above +3% versus Hot Loop Full compared with original?',
        secondary='Pooled ratio of sums vs original, worst case and cost on original non-tails. Leave one building out and resample 6 buildings with all weather 10000 times seed 20261213 for sensitivity.',
        scope='Fresh geometry on known windows. No tuning, no promotion.'))
    return prepare()

def bind():
    # Process-local reuse of the existing metered task implementation.
    engine.OUT,engine.prepare,engine.SCENARIOS=OUT,prepare,SCENARIOS
    engine.FRESH_SEED,engine.FRESH_COUNT,engine.ATTEMPTS,engine.WEATHERS=2026122100,6,80,WEATHER

def schedule():
    lock()
    bind()
    start=time.time()
    done=0
    with (OUT/'scheduler.log').open('a',encoding='utf8') as log:
        for i in range(-1,18):
            for arm in (['generate'] if i<0 else ARMS):
                if i>=0:
                    case=read(OUT/'fresh_cohort.json')['cases'][i]
                    if engine.result('fresh',arm,case):
                        done+=1
                        continue
                state=dict(pid=os.getpid(),index=i,arm=arm,completed=done,total=54,started=start)
                while psutil.virtual_memory().available<1.5*2**30:
                    write(OUT/'status.json',dict(state,status='waiting_for_ram'))
                    time.sleep(30)
                write(OUT/'status.json',dict(state,status='running'))
                rc=subprocess.call([sys.executable,'-u',str(SCRIPT),str(i),arm],cwd=REPO,stdout=log,stderr=subprocess.STDOUT)
                if rc:
                    write(OUT/'status.json',dict(state,status='failed',code=rc))
                    raise RuntimeError('See scheduler.log')
                done+=int(i>=0)
                write(OUT/'status.json',dict(state,status='between_jobs',completed=done))
    write(OUT/'status.json',dict(status='complete',completed=done,total=54))

if __name__=='__main__':
    os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    OUT.mkdir(parents=True,exist_ok=True)
    if len(sys.argv)==1:
        with (OUT/'scheduler.lock').open('a+b') as f:
            f.seek(0)
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            schedule()
    else:
        prepare()
        bind()
        i=int(sys.argv[1])
        if i==-1:
            assert len(engine.generate())==18
        else:
            assert sys.argv[2] in ARMS and 0<=i<18
            engine.task('fresh',sys.argv[2],i,8640)
