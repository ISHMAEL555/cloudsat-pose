"""Navigation: in 7a the estimate is the truth (docs/gnc_7a_design.md, section 10).

7b replaces `update` with the MEKF and the CW EKF; the output type stays the same.
"""

import numpy as np
from numpy.typing import NDArray

from gnc.dynamics import relative_pose
from gnc.types import NavEstimate, TruthState
from pose.attitude import dcm_to_beta

FloatArray = NDArray[np.float64]


def update(truth: TruthState, dcm_CA: FloatArray) -> NavEstimate:
    """Return the perfect estimate of the truth, with the relative pose derived from it."""
    dcm_bc, omega_bc = relative_pose(truth, dcm_CA)
    return NavEstimate(
        truth.t,
        truth.rho_H.copy(),
        truth.v_H.copy(),
        truth.beta_AN.copy(),
        truth.omega_AN.copy(),
        dcm_to_beta(dcm_bc),
        omega_bc,
        None,
        True,
        float("nan"),
    )
