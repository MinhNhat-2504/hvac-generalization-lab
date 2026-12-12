"""Final-transfer locks, scalar/clock checks and real-controller save integration."""
from pathlib import Path
import copy
import sys
import unittest
import uuid
from types import SimpleNamespace
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'reports/scripts'))
import run_paper_final_transfer as runner
from paper_robustness_tools import tail_metrics

class FinalTransferTests(unittest.TestCase):
    def test_fixed_budget_unique_and_known_weather_scope(self):
        tasks=runner.expected_tasks(['building_'+str(runner.SEED+i) for i in range(12)])
        self.assertEqual(len(tasks),96)
        self.assertEqual(len({(t['building'],t['weather'],t['policy']) for t in tasks}),96)
        self.assertEqual({t['policy'] for t in tasks},{'V10','reserve_only','full','request_pressure'})
        self.assertEqual({t['weather'] for t in tasks},{'denver_4','singapore_5'})
        with self.assertRaises(ValueError):runner.expected_tasks(['duplicate']*12)

    def test_components_differ_only_in_projection(self):
        reserve=runner.component_parameters('reserve_only');full=runner.component_parameters('full')
        self.assertFalse(reserve.pop('project_lift'));self.assertTrue(full.pop('project_lift'))
        self.assertEqual(reserve,full);self.assertEqual(reserve['reserve_fraction'],.2)
        with self.assertRaises(ValueError):runner.component_parameters('winner')

    def test_active_smoke_requires_four_arms_and_frozen_identity(self):
        marker=dict(status='complete_verified_active_integration',locked_protocol_sha256='p',smoke_protocol_sha256='s',jobs=4,steps=864,allocation_checked_zone_steps=1,reserve_zone_steps=1)
        runner.validate_smoke_marker(marker,'p','s')
        for key,value in [('jobs',3),('allocation_checked_zone_steps',0),('locked_protocol_sha256','wrong')]:
            bad=dict(marker);bad[key]=value
            with self.assertRaises(ValueError):runner.validate_smoke_marker(bad,'p','s')

    def test_trace_rejects_shift_and_cost_tampering(self):
        rows=[[1000+(i+1)*300,-.006,.002,.003,.001,True] for i in range(24)]
        record=dict(task=dict(steps=24),initial_epoch=1000,sums=dict(reward=-.006*24,comfort=.002*24,energy=.003*24,carbon=.001*24),occupied_tail=tail_metrics([.002]*24))
        runner.validate_trace(record,rows)
        bad=copy.deepcopy(rows);bad[2][0]+=300
        with self.assertRaises(ValueError):runner.validate_trace(record,bad)
        bad=copy.deepcopy(rows);bad[2][3]+=.001
        with self.assertRaises(ValueError):runner.validate_trace(record,bad)

    def test_morning_failures_keep_declared_tolerance(self):
        row=dict(steps=24,first_occupied_epoch=1000,prod_regret=-.4)
        base={'d':row};candidate={'d':dict(row,prod_regret=-.401)}
        self.assertEqual(len(runner.morning_compare(base,candidate)['failed_mornings']),1)
        self.assertEqual(runner.morning_compare(base,base)['failed_mornings'],[])
        with self.assertRaises(ValueError):runner.morning_compare(base,{'d':dict(row,first_occupied_epoch=1300)})

    def test_real_v10_and_reserve_only_save_full_record_paths(self):
        # Synthetic deterministic plant validates instrumentation/save plumbing;
        # no physical efficacy claim is made by this test.
        import pandas as pd
        import test_cooling_lift as fixture
        import paper_full_mechanism as helper
        from smart_buildings import evaluate as ev
        from hvaclab.pipeline_entry import register
        from hvaclab.registry import _VARIANTS
        register();repo=Path(__file__).resolve().parents[1]
        relative=Path('experiments/runs/final_transfer_save_regression')/uuid.uuid4().hex
        root=repo/relative;root.mkdir(parents=True);runner.write(root/'protocol.json',{'fixture':True})
        tasks=[dict(building='fixture',weather='fixture',policy=a,steps=864) for a in ('V10','reserve_only')]
        protocol=dict(v10_parameters=dict(_VARIANTS['damper12_mid'][1]),request_parameters=runner.BASELINE,scope='synthetic integration only')
        smoke=dict(locked_protocol_sha256=runner.sha(root/'protocol.json'),tasks=tasks,input_sha256={})
        runner.write(root/'smoke/protocol.json',smoke)
        class Env:
            def __init__(self):
                self.current_simulation_timestamp=pd.Timestamp('2023-01-02 09:00')
                self.building=SimpleNamespace(simulator=SimpleNamespace(hvac=SimpleNamespace(vavs={})))
            def action_spec(self):return None
            def reset(self):return fixture.CoolingLiftTest().obs(),{}
            def step(self,action):
                self.current_simulation_timestamp+=pd.Timedelta(seconds=300)
                return fixture.CoolingLiftTest().obs(),-.016,False,False,{}
            def get_reward_info_and_response(self):
                info=SimpleNamespace(start_timestamp=SimpleNamespace(seconds=int(self.current_simulation_timestamp.value/1e9),nanos=0))
                response=SimpleNamespace(total_occupancy=1,normalized_productivity_regret=-.01,normalized_energy_cost=.02,normalized_carbon_emission=.03,agent_reward_value=-.016)
                return info,response
        class Observer:
            def __init__(self,env,policy):self.series=[]
            def capture(self,action,obs=None):pass
            def observe(self,info,response):
                self.series.append(dict(epoch=info.start_timestamp.seconds,dt_seconds=300,watts={k:1. for k in ('blower','cooling','pump','gas','heatpump')},run=[1],parent_run=[1],heat_override=[0],hold_left=[0],pump=1,hold=[0],starts=[0],stops=[0],pump_start=0,refreshed=[0],new_hold=[0],weighted_energy=.004))
            def close(self):pass
            def report(self):return helper.summarize_mechanism(self.series)
        meta=fixture.meta();meta['time_zone']='UTC'
        with patch.object(runner,'RUN',relative),patch.object(runner,'load_protocol',return_value=protocol),patch.object(ev,'load_hybrid_environment',side_effect=lambda p:Env()),patch.object(ev,'create_building_meta_data',return_value=meta),patch.object(ev,'validate_action',side_effect=lambda a,s:a),patch.object(helper,'PhysicalMechanismObserver',Observer):
            for task in tasks:
                out=root/(task['policy']+'.result.json');descriptor=root/(task['policy']+'.job.json')
                runner.write(descriptor,dict(scope='integration_only',task=task,protocol_sha256=runner.sha(root/'protocol.json'),cohort_sha256=runner.sha(root/'smoke/protocol.json'),result_path=str(out)))
                runner.run_job(repo,descriptor)
                record=runner.read(out)
                runner.validate_trace(record,runner.read(out.with_suffix('.trace.json')))
                runner.validate_mechanism(record,runner.read(out.with_suffix('.mechanism.json')))
                self.assertEqual(record['sums']['steps'],864)
                self.assertEqual(record['shadow_action_parity_steps'],864 if task['policy']=='V10' else 0)

if __name__=='__main__':unittest.main()
