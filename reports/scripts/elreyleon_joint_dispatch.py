"""Joint SAT/airflow search with separate prices for reserve and true comfort.

M1's extra price applies to violations outside the true comfort band, rather
than multiplying the cost of the adaptive reserve margin. Both reserve-target
and true-band airflow allocations compete on the same objective. First occupied
hour, prestart, unoccupied operation and R2 logic retain the original policy.
"""
import ast
import json
import math
from pathlib import Path
import numpy as np
import elreyleon_guards as guards


def tiered_penalty(reserve_miss,hard_miss,base_price,scale):
    return base_price*(np.asarray(reserve_miss)+(scale-1)*np.asarray(hard_miss))


def compile_dispatch(notebook_path):
    nb=json.loads(Path(notebook_path).read_text(encoding="utf-8"));found=[]
    for cell in nb["cells"]:
        if cell["cell_type"]=="code":
            for node in ast.walk(ast.parse("".join(cell["source"]))):
                if isinstance(node,ast.FunctionDef) and node.name=="_dispatch":found.append(node)
    assert len(found)==1
    counts=dict(off=0,on=0,off_dict=0,on_dict=0)
    class Rewrite(ast.NodeTransformer):
        def visit_Assign(self,node):
            name=node.targets[0].id if len(node.targets)==1 and isinstance(node.targets[0],ast.Name) else None
            if name=="cost_off":
                counts["off"]+=1
                additions=ast.parse('''reserve_lo,reserve_hi=self._reserve_band
hard_lo,hard_hi=self._hard_band
priced_off=np.maximum(reserve_lo-floating,0.)+np.maximum(floating-reserve_hi,0.)
hard_off=np.maximum(hard_lo-floating,0.)+np.maximum(floating-hard_hi,0.)''').body
                node.value=ast.parse('self.COMFORT_W_PER_K * (float(priced_off.sum()) + (self._extra_scale-1.)*float(hard_off.sum()))',mode="eval").body
                return additions+[node]
            if name=="cost":
                counts["on"]+=1
                additions=ast.parse('''priced_miss=np.maximum(reserve_lo[None,:]-after,0.)+np.maximum(after-reserve_hi[None,:],0.)
hard_miss=np.maximum(hard_lo[None,:]-after,0.)+np.maximum(after-hard_hi[None,:],0.)''').body
                expected='self.COMFORT_W_PER_K * miss.sum(axis=1)'
                class Price(ast.NodeTransformer):
                    hits=0
                    def visit_BinOp(self,expr):
                        if ast.unparse(expr)==expected:
                            self.hits+=1
                            return ast.parse('self.COMFORT_W_PER_K * (priced_miss.sum(axis=1)+(self._extra_scale-1.)*hard_miss.sum(axis=1))',mode="eval").body
                        return self.generic_visit(expr)
                modifier=Price();node=modifier.visit(node);assert modifier.hits==1
                return additions+[node]
            return self.generic_visit(node)
        def visit_Dict(self,node):
            node=self.generic_visit(node)
            mapping={k.value:i for i,k in enumerate(node.keys) if isinstance(k,ast.Constant)}
            if "run" in mapping and "miss" in mapping:
                run=node.values[mapping["run"]].value
                assert run in (0,1)
                key="off_dict" if run==0 else "on_dict";counts[key]+=1
                node.values[mapping["miss"]]=ast.parse('float(priced_off.sum())' if run==0 else 'float(priced_miss[best].sum())',mode="eval").body
                node.keys.append(ast.Constant("_objective_cost"))
                node.values.append(ast.parse('float(cost_off)' if run==0 else 'float(cost[best])',mode="eval").body)
            return node
    tree=ast.fix_missing_locations(Rewrite().visit(ast.Module(body=found,type_ignores=[])))
    assert all(n==1 for n in counts.values()),counts
    scope=dict(np=np,math=math);exec(compile(tree,str(notebook_path)+"#tiered-dispatch","exec"),scope)
    return scope["_dispatch"]


def make(base,notebook_path=None,enabled=True,hard_catalog=True,dispatch=None):
    patched=dispatch if dispatch is not None else compile_dispatch(notebook_path)
    parent=guards.make(base,("M1","R2"))
    class JointDispatch(parent):
        def reset(self):
            super().reset()
            self._joint_active=False
            self.joint_stats=dict(active_calls=0,hard_catalog_chosen=0,original_phase_calls=0)
        def _decide(self,obs):
            obs=np.asarray(obs,dtype=float).reshape(-1)
            hour,_=self._clock(obs)
            count=float(obs[self.count_col]) if self.count_col is not None else 0.
            now=bool(obs[self.now_col]>.5) if self.now_col is not None else False
            elapsed=(hour-self.day_start)%24.
            self._joint_active=bool(enabled and now and np.isfinite(count) and count>0 and elapsed>=1.)
            return super()._decide(obs)
        def _dispatch(self,group,temp,low,high,load,mass,outside,water,max_flow,engaged):
            args=(group,temp,low,high,load,mass,outside,water,max_flow,engaged)
            index=next((a for a,g in enumerate(self.members) if g is group),None)
            scale=float(self.price_scale[index]) if index is not None else 1.
            hard_low=np.minimum(low,self.comfort[0]);hard_high=np.maximum(high,self.comfort[1])
            if not self._joint_active or not engaged or scale<=1. or (np.array_equal(low,hard_low) and np.array_equal(high,hard_high)):
                self.joint_stats["original_phase_calls"]+=1
                return super()._dispatch(*args)
            self._extra_scale=scale;self._reserve_band=(low,high);self._hard_band=(hard_low,hard_high)
            reserve=patched(self,*args)
            self.joint_stats["active_calls"]+=1
            if not hard_catalog:return reserve
            hard=patched(self,group,temp,hard_low,hard_high,load,mass,outside,water,max_flow,engaged)
            if hard["_objective_cost"]<reserve["_objective_cost"]:
                self.joint_stats["hard_catalog_chosen"]+=1
                return hard
            return reserve
    JointDispatch.__name__=JointDispatch.__qualname__="Guarded_R2_JointTieredDispatch"
    return JointDispatch
