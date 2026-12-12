"""Thin Kaggle adapter for the already studied public-input allocation layer."""
import numpy as np
from hvaclab.zone_reserve_policy import ZoneReservePolicy

class KaggleAirflowPolicy(ZoneReservePolicy):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.changed_action_steps=0

    def reset(self):
        super().reset()
        self.changed_action_steps=0

    def get_action(self,obs):
        action=super().get_action(obs)
        if self.last_parent_action is not None:
            self.changed_action_steps+=int(any(not np.array_equal(action[k],self.last_parent_action[k]) for k in action))
        return action
