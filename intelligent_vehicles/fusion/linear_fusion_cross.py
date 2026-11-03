"""Linear fusion gated by a worst-case bound on cross-source error moments."""

import numpy as np

from .linear_fusion import LinearFusion


class LinearFusionCross(LinearFusion):
    """Use mean_t (sum_r a_r sqrt(U_r(t)))**2 with the existing weights.

    Valid conditional marginal risk bounds suffice for the expected-MSE bound;
    pair-specific calibration and zero cross-error moments are not required.
    Weights are constant per availability interval. Corrections are uncapped.
    """

    def __init__(self, ego_source_id, *, gate_ratio=1.0, rtol=1e-10, atol=1e-12):
        super().__init__(ego_source_id, gate_ratio=gate_ratio, rtol=rtol, atol=atol)

    @staticmethod
    def _upper_bound(risks, weights):
        return float(np.mean((np.sqrt(risks) @ weights) ** 2))
