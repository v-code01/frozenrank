"""Tests for the DeltaProduct frozen-subspace stability and rank expressivity ledger."""
import math

import torch

from expressivity import (is_orthogonal, nearest_reflection_distance,
                          plane_rotation, two_reflection_rotation)
from forgetting import (active_rank, eigenvalue_one_multiplicity,
                        spectral_radius)
from householder import householder, random_transition, transition

torch.set_default_dtype(torch.float64)


def test_single_factor_eigenstructure():
    torch.manual_seed(0)
    k = torch.randn(8)
    for beta in [0.5, 1.0, 2.0]:
        Hf = householder(k, beta)
        assert abs(torch.det(Hf).item() - (1 - beta)) < 1e-12         # det = 1 - beta
        assert abs(torch.linalg.svdvals(Hf).max().item() - 1.0) < 1e-12  # sigma_max = 1


def test_rho_pinned_at_one_for_any_beta_when_nh_less_than_d():
    d = 8
    for n_h in [1, 2, 4, 7]:
        for seed in range(50):
            A, _, _ = random_transition(d, n_h, beta_max=2.0, seed=seed)
            assert abs(spectral_radius(A) - 1.0) < 1e-9


def test_frozen_subspace_has_dimension_d_minus_nh():
    d = 8
    for n_h in [1, 2, 4, 7]:
        min_mult = min(eigenvalue_one_multiplicity(random_transition(d, n_h, seed=s)[0])
                       for s in range(50))
        assert min_mult == d - n_h                    # frozen dim exactly d - n_h
        assert active_rank(random_transition(d, n_h, seed=0)[0]) <= n_h  # rank(A-I) <= n_h


def test_full_rank_can_contract():
    d = 8
    torch.manual_seed(1)
    Q = torch.linalg.qr(torch.randn(d, d))[0]
    A = transition([Q[:, i] for i in range(d)], [1.0] * d)  # orthonormal keys, beta=1
    assert spectral_radius(A) < 1.0                   # contraction only at n_h >= d


def test_beta_two_is_orthogonal_with_det_parity():
    d = 8
    torch.manual_seed(2)
    for n_h in [1, 2, 3, 4]:
        A = transition([torch.randn(d) for _ in range(n_h)], [2.0] * n_h)
        assert is_orthogonal(A) < 1e-12
        assert abs(torch.det(A).item() - (-1) ** n_h) < 1e-9  # det = (-1)^n_h


def test_two_reflections_realize_rotation_exactly():
    d = 8
    for theta in [0.3, 1.0, 2.5, math.pi]:
        R = plane_rotation(d, theta)
        assert (two_reflection_rotation(d, theta) - R).norm().item() < 1e-12


def test_single_reflection_cannot_rotate_floor_two():
    d = 8
    for theta in [0.3, 1.0, 2.5, math.pi]:
        R = plane_rotation(d, theta)
        assert abs(nearest_reflection_distance(R, d) - 2.0) < 1e-3  # floor exactly 2


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("ok", fn.__name__)
    print(f"\nall {len(fns)} tests passed")
