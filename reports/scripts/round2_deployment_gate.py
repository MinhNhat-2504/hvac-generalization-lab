"""Fixed six-member public-input ensemble; no building ID or online fitting."""
import numpy as np
from round2_bounded_gate import probabilities, predict_model
from round2_response_gate import predict_model as reference_predict


def predict(bundle, x):
    x = np.asarray(x, float)
    if x.ndim != 2 or x.shape[1] != 12 or not np.isfinite(x).all():
        raise ValueError('Expected finite public Nx12 features')
    members = bundle['members']
    if len(members) != 6:
        raise ValueError('Deployment ensemble requires six frozen members')
    bounded, nonlinear, reference, amplitudes = [], [], [], []
    for member in members:
        logistic, nearest = probabilities(member['bounded'], x)
        _, _, amp = predict_model(member['bounded'], x)
        old, _, old_amp = reference_predict(member['reference'], x)
        np.testing.assert_array_equal(amp, old_amp)
        bounded.append(logistic); nonlinear.append(nearest)
        reference.append(old); amplitudes.append(amp)
    amp = np.mean(amplitudes, axis=0)
    scores = dict(primary=np.mean(nonlinear, axis=0),
                  bounded_logit=np.mean(bounded, axis=0),
                  reference_gate=np.mean(reference, axis=0))
    predictions = dict(zero=np.zeros(len(x)), ungated=amp)
    predictions.update({n: np.where(p >= .5, amp, 0.) for n, p in scores.items()})
    return scores, predictions
