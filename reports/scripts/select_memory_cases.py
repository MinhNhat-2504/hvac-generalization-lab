"""Deterministic post-hoc selection of passing and failed morning controls."""

def warmup_before_reward(start_epoch,target_epoch,step_seconds=300):
    """Reward is stamped after advancing the simulator, so exclude that step."""
    delta=(target_epoch-start_epoch)/step_seconds
    if delta!=int(delta) or delta<1:raise ValueError('target is not a scored reward step')
    return int(delta)-1
def select_cases(records,starts):
    """Two distinct buildings per weather, one earliest passing/failing day each."""
    chosen={};used=set()
    for weather in ('atlanta_4','singapore_2'):
        found=0
        for building in sorted({b for b,w,a in records if w==weather}):
            if building in used:continue
            base=records[building,weather,'phase_ctrl'];candidate=records[building,weather,'reserve20']
            outcomes={'passed':[],'failed':[]}
            for day,m in sorted(base['morning_comfort'].items()):
                n=candidate['morning_comfort'][day]
                if m['steps']!=24 or n['steps']!=24:continue
                if m['first_occupied_epoch']!=n['first_occupied_epoch']:raise ValueError('unaligned morning')
                epoch=n['first_occupied_epoch']
                try:warmup=warmup_before_reward(starts[weather],epoch)
                except ValueError:continue
                if not 1<=warmup<=8640-144:continue
                a=-.6*m['prod_regret']/24;c=-.6*n['prod_regret']/24
                outcome='failed' if c>a+max(1e-6,.001*abs(a)) else 'passed'
                outcomes[outcome].append(dict(building=building,weather=weather,date=day,
                    outcome=outcome,branch_step=warmup,branch_epoch=epoch,
                    reference_morning_comfort=c,v10_morning_comfort=a,
                    scenario_dir=f'smart_buildings/holdout_paper_confirmation_20261106/{building}/{weather}'))
            if not all(outcomes.values()):continue
            for outcome,days in outcomes.items():chosen[f'{building}__{weather}__{outcome}']=days[0]
            used.add(building);found+=1
            if found==2:break
        if found!=2:raise ValueError('not enough distinct passing/failing building cases')
    return chosen
