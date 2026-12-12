"""Velocity-form readout of frozen gain learner; no fitted background model."""
import numpy as np
from round2_direct_forcing import DirectForcing


class AnchoredForcing(DirectForcing):
    def background(self,b,horizon):
        if horizon not in (1,7):raise ValueError('Only locked horizons1and7')
        if self.previous_delta is None:return np.zeros(self.zones)
        # Both quantities became available at the last observe(), before the
        # current pending frame/target. Gains are the unchanged online estimates.
        latent=self.previous_delta-np.einsum('ni,ni->n',self.gain,self.previous_u)
        return horizon*latent
