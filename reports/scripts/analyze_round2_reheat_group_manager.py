"""Offline input-only manager behavior, static comparator; no forecast edits."""
import json
import numpy as np
from run_round2_room_dynamics import REPO,sha,write
from round2_reheat_group_manager import SplitGroupManager,pair_count,CUTS

BASE=REPO/'experiments/round2/analysis'
OUT=BASE/'reheat_group_manager'


def membership(result,n):
    out=np.full(n,-1,dtype=np.int16)
    if result['active']:
        for k,g in enumerate(result['groups']):
            for i in g:
                if i not in result['unresolved']:out[i]=k
    return out


def main():
    OUT.mkdir(parents=True,exist_ok=True);trace=BASE/'reheat_input_trace'
    parent=trace/'verified_review.json';review=json.loads(parent.read_text())
    if review['status']!='complete_verified' or review['arrays_sha256']!=sha(trace/'public_trace.npz'):raise ValueError('Trace provenance differs')
    sources=('round2_reheat_group_manager.py','test_round2_reheat_group_manager.py','analyze_round2_reheat_group_manager.py','review_round2_reheat_group_manager.py')
    plan=dict(sources={n:sha(REPO/'reports/scripts'/n) for n in sources},helper_sha256=sha(REPO/'reports/scripts/round2_reheat_groups.py'),
        parent_review_sha256=sha(parent),input_sha256=sha(trace/'public_trace.npz'),cuts=CUTS,
        rules='Directdose-differenceinputsonly,21shapes. Eligible=samePUBLICstrataonadjacentinputframes,fanaswellasheadcountpositive,linearheatdosepositiveoneitherframe,origin>=288. Reconstructeligibilityfromstrataatinputarrival;doNOTreadtemperaturelabelsorrecordedlabeltime/update-mask. Groupfitsatcuts288..1008step144 usingstrictlyPASTinputrows,minimum48;constant-zero nuisanceplaceholder(interceptonly),samecos/normalizationasfrozenhelper. NewcurrentinputcheckedBEFOREgroupsareexposed:abs(paircontrast)/PASTresidualRMS>.01 permanentlybanspairuntilreset. Subdivideexistingblocks,nevercreateuntestedcrossblockmerge. Scheduledrefitscanreconsiderunbannedpairs;unsupported/invalidcontextreturnsunresolvedsingletons,nohistoryupdate. No calibrationtoforecast/comforterrors.',
        comparison='Identicalscheduled-refitstaticmanagerwithsplittingdisabled. Bothreceiveexactlythesameinputs/histories/fits. Comparepairuses,alerts,bans,groups andcausality/checkinvariants. Post-checkzeroaliasesabove1%isaguardinvariant,NOTpredictiveimprovement. No new simulation/thermallearner/weights/control/Kaggle/notebook. One exposedDenver7case,notindependentvalidation.')
    lock=OUT/'protocol.json';expected=json.loads(json.dumps(plan))
    if lock.exists() and json.loads(lock.read_text())!=expected:raise ValueError('Group manager plan differs')
    if not lock.exists():write(lock,expected)
    with np.load(trace/'public_trace.npz',allow_pickle=False) as a:ix=a['index'];dose=a['dose'];s=a['stratum']
    origins=ix[1:];h=np.diff(dose[:,:,1:,3],axis=0)
    eligible=np.all(s[1:]==s[:-1],axis=2)&(s[1:,:,1]>0)&(s[1:,:,2]>0)&((dose[1:,:,0,3]>1e-10)|(dose[:-1,:,0,3]>1e-10))&(origins>=288)[:,None]
    n=dose.shape[1];dynamic=[SplitGroupManager(21) for _ in range(n)];static=[SplitGroupManager(21,split_enabled=False) for _ in range(n)]
    arrays={k:[] for k in ('active','dynamic_groups','static_groups','dynamic_pair_uses','static_pair_uses','dynamic_alerts','static_alerts','new_bans')}
    fits=[];events=[]
    for k,i in enumerate(origins):
        frame={name:[] for name in arrays}
        for z in range(n):
            d=dynamic[z].receive(h[k,z],int(i),bool(eligible[k,z]));b=static[z].receive(h[k,z],int(i),bool(eligible[k,z]))
            if d['active']!=b['active'] or d['history_rows_after']!=b['history_rows_after']:raise ValueError('Comparator support differs')
            if d['refit']:
                if dynamic[z].fit!=static[z].fit:raise ValueError('Candidate fit differs between comparators')
                fits.append(dict(region=z,index=int(i),fit=dynamic[z].fit))
            frame['active'].append(d['active']);frame['dynamic_groups'].append(membership(d,21));frame['static_groups'].append(membership(b,21))
            frame['dynamic_pair_uses'].append(pair_count(d['groups']) if d['active'] else 0);frame['static_pair_uses'].append(pair_count(b['groups']) if b['active'] else 0)
            frame['dynamic_alerts'].append(len(d['alerts']));frame['static_alerts'].append(len(b['alerts']));frame['new_bans'].append(len(d['new_bans']))
            if d['alerts']:events.append(dict(index=int(i),region=z,alerts=d['alerts'],new_bans=d['new_bans'],groups_after=d['groups'],fit_cut=d['fit_cut']))
        for name in arrays:arrays[name].append(frame[name])
    path=OUT/'manager_trace.npz';np.savez_compressed(path,index=origins,eligible=eligible,**{k:np.asarray(v) for k,v in arrays.items()})
    write(OUT/'fits_and_events.json',dict(status='recorded',fits=fits,events=events,terminal_banned_pairs=[int(np.triu(m.banned,1).sum()) for m in dynamic]))
    write(OUT/'run_review.json',dict(status='complete_recorded',protocol_sha256=sha(lock),source_sha256=sha(__file__),arrays_sha256=sha(path),events_sha256=sha(OUT/'fits_and_events.json'),
        origin_frames=len(origins),regions=n,scope=plan['comparison']))
    print('GROUP_MANAGER_OFFLINE_RECORDED',len(origins),'inputorigins',n,'regions; no simulation')


if __name__=='__main__':main()
