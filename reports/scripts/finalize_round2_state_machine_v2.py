"""Wait for V2; prepare versioned artifacts only on pass, never upload/tune/submit."""
import subprocess,sys,time
import energy_campaign_worker as b
OUT=b.REPO/'experiments/round2/state_machine_v2_20261205'
def main():
    for _ in range(720):
        status=b.read(OUT/'status.json') if (OUT/'status.json').exists() else {}
        if status.get('status')=='failed':b.write(OUT/'finalization.json',dict(status='worker_failed',detail=status));return
        if status.get('status')=='complete_verified':break
        time.sleep(30)
    else:raise TimeoutError('No completed V2 result; no automatic relaunch')
    subprocess.run([sys.executable,str(b.REPO/'reports/scripts/analyze_round2_state_machine_modes.py')],check=True)
    subprocess.run([sys.executable,str(b.REPO/'reports/scripts/update_round2_state_machine_paper.py')],check=True)
    result=b.read(OUT/'primary_review.json');artifact=None
    from round2_post_v2_decisions import classify
    decision=classify(result);b.write(OUT/'decision.json',decision)
    if decision['branch']=='promising_all_screen_climates':
        import round2_delivery as delivery
        artifact=b.REPO/'experiments/round2/v13_v2_delivery_20261205'
        if not (artifact/'shard_plan.json').exists():delivery.prepare(b.REPO/'reports/scripts/round2_state_machine_v2.py',artifact)
        import round2_tuning_scaffold as tuning
        tuning.TUNE=artifact/'tuning';tuning.plan('reports/scripts/round2_state_machine_v2.py','experiments/round2/state_machine_v2_20261205/primary_review.json')
        # Artifacts exist for user review only. Approval must name each new hash.
    b.write(OUT/'finalization.json',dict(status='complete',passed=result['passed'],decision=decision,artifacts=str(artifact) if artifact else None,uploads=0,tuning_started=False,leaderboard_submitted=False,paper_visual_review='pending after final result rebuild'))
    with (b.REPO/'PROJECT_CONTEXT.md').open('a',encoding='utf-8') as f:f.write(f"\n- State-machine V2 finalized: loss change {result['loss_change_percent']:+.4f}%, passed={result['passed']}; paper rebuilt, final visual check pending; new shards prepared only on pass, no upload/tune/submit.\n")
if __name__=='__main__':main()
