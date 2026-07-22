"""DeltaProduct freezes a state subspace of dimension at least d - n_h and pins its spectral
radius at exactly 1 for any betas, so its forgetting is rank-limited to n_h.

Each factor `H_i = I - beta_i k_i k_i^T` fixes the hyperplane orthogonal to `k_i`
(eigenvalue 1, multiplicity d - 1). The `n_h` fixed hyperplanes intersect in a subspace of
dimension at least `d - n_h`, on which every factor acts as the identity, so the product
`A` acts as the identity there. Two consequences, both exact and independent of the
`beta_i`:

- Whenever `n_h < d`, `A` has eigenvalue exactly 1 with algebraic multiplicity at least
  `d - n_h`, so `rho(A) >= 1`. Combined with non-expansiveness (`||A||_2 <= prod ||H_i||_2
  = 1` since each `|1 - beta_i| <= 1`), this pins `rho(A) = 1` exactly.
- The rank of `A - I` is at most `n_h`, so DeltaProduct's forgetting and mixing live in an
  at-most-`n_h`-dimensional active subspace; along the frozen `d - n_h` directions the
  state neither decays nor rotates, whatever the deltas.

Contraction to `rho(A) < 1`, an actually forgetting memory, is possible only at full rank
`n_h >= d`. So `n_h` is exactly the rank budget of what DeltaProduct can forget per token.
"""
from __future__ import annotations

import torch

from householder import random_transition, transition


def spectral_radius(A):
    return torch.linalg.eigvals(A).abs().max().item()


def eigenvalue_one_multiplicity(A, tol=1e-9):
    """Algebraic multiplicity of eigenvalue 1, as d - rank(A - I)."""
    d = A.shape[0]
    return d - torch.linalg.matrix_rank(A - torch.eye(d), tol=tol).item()


def active_rank(A, tol=1e-9):
    """rank(A - I): the dimension of the active (non-frozen) subspace, at most n_h."""
    d = A.shape[0]
    return torch.linalg.matrix_rank(A - torch.eye(d), tol=tol).item()


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    d = 8
    print("for any betas, n_h < d pins rho = 1 and freezes a (d - n_h)-dim subspace:")
    for n_h in [1, 2, 4, 7]:
        worst_rho = 0.0
        min_mult = d
        for seed in range(200):
            A, _, _ = random_transition(d, n_h, beta_max=2.0, seed=seed)
            worst_rho = max(worst_rho, abs(spectral_radius(A) - 1.0))
            min_mult = min(min_mult, eigenvalue_one_multiplicity(A))
        print(f"  n_h={n_h}: max|rho - 1| = {worst_rho:.1e}, min mult(eig=1) = {min_mult}"
              f" (= d - n_h = {d - n_h}), frozen dim {d - n_h}")

    print("\ncontraction (rho < 1) is possible only at full rank n_h >= d:")
    torch.manual_seed(1)
    # orthonormal keys with beta < 2 contract every direction
    Q = torch.linalg.qr(torch.randn(d, d))[0]
    A = transition([Q[:, i] for i in range(d)], [1.0] * d)
    print(f"  n_h = d = {d}, orthonormal keys beta=1: rho = {spectral_radius(A):.4f} (< 1),"
          f" active rank {active_rank(A)}")
