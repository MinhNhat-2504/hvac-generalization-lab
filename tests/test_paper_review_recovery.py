import copy,json
from pathlib import Path
import sys,unittest,uuid
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'reports/scripts'))
import run_paper_full_factorial as runner
import recover_paper_full_review as recovery
import run_paper_robustness as old
class ReviewRecoveryTests(unittest.TestCase):
    def test_review_missing_helper_reproduced_then_complete_without_rollouts(self):
        repo=Path(__file__).resolve().parents[1];root=Path('experiments/runs/review_recovery_tests')/uuid.uuid4().hex
        arms=['V10','static','projection_only','reserve_only','full']
        tasks=[dict(kind='full',building='b',weather='w',policy=a,delay_steps=0,steps=8640) for a in arms]
        plan=dict(buildings=['b'],weather=['w'],arms=arms,stress_tasks=tasks,scope='synthetic only')
        runner.write(repo/root/'plan.json',plan)
        def get(item,repo,plan):
            value={'V10':10.,'static':9.,'projection_only':8.,'reserve_only':7.,'full':6.}[item['task']['policy']]
            return dict(means=dict(loss=value,comfort=value,energy=0.,carbon=0.),mechanism_summary=dict(metered_Wh=dict(blower=value)),morning_comfort={'d':dict(steps=24,first_occupied_epoch=1000,prod_regret=-value)})
        with patch.object(runner,'RUN',root),patch.object(runner,'PLAN',root/'plan.json'),patch.object(runner,'item_valid',side_effect=get):
            with self.assertRaises(NameError):runner.review(repo,plan)
            with patch.object(runner,'morning_compare',old.morning_compare,create=True):
                runner.review(repo,plan)
                d=runner.read(repo/root/'verified_review.json')
                self.assertEqual(d['status'],'complete_verified');self.assertEqual(len(d['comparisons']),7)
                self.assertEqual(d['comparisons']['full_vs_reserve_only'][0]['morning']['failed'],[])
                self.assertEqual(d['factorial'][0]['interaction']['loss'],0.)
    def test_binding_is_exact_existing_helper_with_source_lock(self):
        repo=Path(__file__).resolve().parents[1]
        existed=hasattr(runner,'morning_compare')
        try:
            evidence=recovery.install_review_helper(repo,runner)
            self.assertIs(runner.morning_compare,old.morning_compare)
            self.assertEqual(evidence['helper_sha256'],runner.sha(repo/evidence['helper_source']))
        finally:
            if not existed and hasattr(runner,'morning_compare'):delattr(runner,'morning_compare')
if __name__=='__main__':unittest.main()
