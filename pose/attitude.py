"""Euler parameter attitude maths (Schaub & Junkins conventions, scalar first)."""

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def beta_to_dcm(beta: FloatArray) -> FloatArray:
    """Return the DCM [BC] of Euler parameters beta_BC, so that v_B = [BC] v_C."""
    b0, b1, b2, b3 = beta
    return np.array(
        [
            [b0**2 + b1**2 - b2**2 - b3**2, 2 * (b1 * b2 + b0 * b3), 2 * (b1 * b3 - b0 * b2)],
            [2 * (b1 * b2 - b0 * b3), b0**2 - b1**2 + b2**2 - b3**2, 2 * (b2 * b3 + b0 * b1)],
            [2 * (b1 * b3 + b0 * b2), 2 * (b2 * b3 - b0 * b1), b0**2 - b1**2 - b2**2 + b3**2],
        ]
    )


def dcm_to_beta(dcm: FloatArray) -> FloatArray:
    """Return the Euler parameters of a DCM with Sheppard's method, with b0 >= 0."""
    trace = np.trace(dcm)
    squares = 0.25 * np.array(
        [
            1.0 + trace,
            1.0 + 2.0 * dcm[0, 0] - trace,
            1.0 + 2.0 * dcm[1, 1] - trace,
            1.0 + 2.0 * dcm[2, 2] - trace,
        ]
    )
    largest = int(np.argmax(squares))
    pivot = np.sqrt(squares[largest])
    products = 0.25 * np.array(
        [
            [0.0, dcm[1, 2] - dcm[2, 1], dcm[2, 0] - dcm[0, 2], dcm[0, 1] - dcm[1, 0]],
            [dcm[1, 2] - dcm[2, 1], 0.0, dcm[0, 1] + dcm[1, 0], dcm[2, 0] + dcm[0, 2]],
            [dcm[2, 0] - dcm[0, 2], dcm[0, 1] + dcm[1, 0], 0.0, dcm[1, 2] + dcm[2, 1]],
            [dcm[0, 1] - dcm[1, 0], dcm[2, 0] + dcm[0, 2], dcm[1, 2] + dcm[2, 1], 0.0],
        ]
    )
    beta = products[largest] / pivot
    beta[largest] = pivot
    return canonical_beta(beta)


def canonical_beta(beta: FloatArray) -> FloatArray:
    """Return the equivalent Euler parameters with b0 >= 0."""
    return -beta if beta[0] < 0.0 else beta


def random_beta(rng: np.random.Generator) -> FloatArray:
    """Draw uniformly distributed Euler parameters with Shoemake's method, with b0 >= 0."""
    u1, u2, u3 = rng.random(3)
    return canonical_beta(
        np.array(
            [
                np.sqrt(u1) * np.cos(2.0 * np.pi * u3),
                np.sqrt(1.0 - u1) * np.sin(2.0 * np.pi * u2),
                np.sqrt(1.0 - u1) * np.cos(2.0 * np.pi * u2),
                np.sqrt(u1) * np.sin(2.0 * np.pi * u3),
            ]
        )
    )
