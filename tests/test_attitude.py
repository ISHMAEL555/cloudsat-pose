"""Tests for the Euler parameter maths."""

import numpy as np
import pytest

from pose.attitude import beta_to_dcm, canonical_beta, dcm_to_beta, random_beta


def test_identity_beta_gives_identity_dcm() -> None:
    assert beta_to_dcm(np.array([1.0, 0.0, 0.0, 0.0])) == pytest.approx(np.eye(3))


def test_beta_to_dcm_matches_a_passive_rotation_about_axis_3() -> None:
    # Schaub & Junkins: the frame rotates by theta about 3, so [M3] has +sin in row 1.
    theta = 0.7
    beta = np.array([np.cos(theta / 2), 0.0, 0.0, np.sin(theta / 2)])
    c, s = np.cos(theta), np.sin(theta)
    assert beta_to_dcm(beta) == pytest.approx(np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]))


def test_beta_to_dcm_is_a_proper_rotation() -> None:
    dcm = beta_to_dcm(random_beta(np.random.default_rng(0)))
    assert dcm @ dcm.T == pytest.approx(np.eye(3))
    assert np.linalg.det(dcm) == pytest.approx(1.0)


def test_dcm_beta_round_trip_covers_every_sheppard_branch() -> None:
    rng = np.random.default_rng(1)
    largest = set()
    for _ in range(500):
        beta = random_beta(rng)
        largest.add(int(np.argmax(np.abs(beta))))
        assert dcm_to_beta(beta_to_dcm(beta)) == pytest.approx(canonical_beta(beta), abs=1e-10)
    assert largest == {0, 1, 2, 3}


def test_canonical_beta_makes_the_scalar_non_negative() -> None:
    assert canonical_beta(np.array([-0.5, 0.5, -0.5, 0.5])) == pytest.approx([0.5, -0.5, 0.5, -0.5])


def test_random_beta_is_unit_seeded_and_repeatable() -> None:
    first = random_beta(np.random.default_rng(2))
    assert np.linalg.norm(first) == pytest.approx(1.0)
    assert random_beta(np.random.default_rng(2)) == pytest.approx(first)


def test_random_beta_is_uniform_over_rotations() -> None:
    # For uniform rotations, every DCM element has mean 0 and variance 1/3.
    rng = np.random.default_rng(3)
    dcms = np.array([beta_to_dcm(random_beta(rng)) for _ in range(20000)])
    assert dcms.mean(axis=0) == pytest.approx(np.zeros((3, 3)), abs=0.02)
    assert dcms.var(axis=0) == pytest.approx(np.full((3, 3), 1.0 / 3.0), abs=0.02)
