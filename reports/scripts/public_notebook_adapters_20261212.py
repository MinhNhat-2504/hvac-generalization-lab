"""Read-only inference adapters for two public notebook snapshots."""
import ast
import json
import re
from typing import Any
import numpy as np


def load_avik_rerun(path, policy_base):
    nb=json.loads(path.read_text(encoding="utf-8"))
    source="".join(nb["cells"][23]["source"])
    tree=ast.parse(source)
    assert len(tree.body)==1 and isinstance(tree.body[0],ast.ClassDef)
    assert tree.body[0].name=="HybridPhysicsInformedMPCNeuralPolicy"
    state=ast.parse("".join(nb["cells"][19]["source"])).body[0]
    assert isinstance(state,ast.AnnAssign) and isinstance(state.target,ast.Name)
    assert state.target.id=="RESIDUAL_ACTOR_STATE" and ast.literal_eval(state.value)=={}
    wrapper=ast.parse("".join(nb["cells"][31]["source"]))
    definitions=[n for n in wrapper.body if isinstance(n,ast.ClassDef)]
    assert len(definitions)==1 and definitions[0].name=="CompetitionSubmissionPolicy"
    scope=dict(__name__="public_avik_rerun",np=np,re=re,Any=Any,RESIDUAL_ACTOR_STATE={},
               ZoneSetResidualActor=None,torch=None,Policy=policy_base)
    # The source initializes an empty actor state and trains it only in the
    # interactive branch. The authored competition rerun executes neither
    # that training nor the residual actor, so no torch operation is reached.
    exec(compile(source,str(path)+"#23","exec"),scope)
    module=ast.Module(body=definitions,type_ignores=[])
    exec(compile(module,str(path)+"#31-wrapper","exec"),scope)
    return scope["CompetitionSubmissionPolicy"]
