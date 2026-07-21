"""DeltaProduct's per-token transition is a product of n_h generalized Householder factors,
each of which fixes a hyperplane.

DeltaProduct (Siems et al. 2025) generalizes DeltaNet by applying a product of `n_h`
generalized Householder transformations to the recurrent state each token:

    A = prod_{i=1..n_h} (I - beta_i k_i k_i^T),   ||k_i|| = 1,   beta_i in [0, 2] .

DeltaNet is the `n_h = 1` case. Each factor `H_i = I - beta_i k_i k_i^T` has eigenvalue
`1 - beta_i` along `k_i` and eigenvalue `1` on the entire orthogonal hyperplane, so
`det H_i = 1 - beta_i`, its singular values are `{|1 - beta_i|, 1^(d-1)}`, and it is
non-expansive exactly for `beta_i in [0, 2]` (a true reflection at `beta_i = 2`, the
identity at `beta_i = 0`). The product `A` is what the two other modules analyze: its
forgetting is confined to the directions the factors move, and at `beta = 2` its reachable
orthogonal transformations are set by how many reflections are composed.
"""
from __future__ import annotations

import torch


def householder(k, beta, d=None):
    """A single generalized Householder factor I - beta k k^T (k need not be unit)."""
    k = k / k.norm()
    d = k.shape[0] if d is None else d
    return torch.eye(d) - beta * torch.outer(k, k)


def transition(keys, betas):
    """The DeltaProduct product transition A = prod_i (I - beta_i k_i k_i^T)."""
    d = keys[0].shape[0]
    A = torch.eye(d)
    for k, b in zip(keys, betas):
        A = A @ householder(k, b, d)
    return A


def random_transition(d, n_h, beta_max=2.0, seed=0):
    """A product of n_h factors with random unit keys and betas in (0, beta_max)."""
    g = torch.Generator().manual_seed(seed)
    keys = [torch.randn(d, generator=g) for _ in range(n_h)]
    betas = [torch.rand(1, generator=g).item() * beta_max for _ in range(n_h)]
    return transition(keys, betas), keys, betas


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    d = 8
    k = torch.randn(d)
    print("a single generalized Householder factor I - beta k k^T:")
    for beta in [0.5, 1.0, 2.0]:
        Hf = householder(k, beta)
        sv = torch.linalg.svdvals(Hf)
        print(f"  beta={beta}: det = {torch.det(Hf).item():+.3f} (= 1 - beta),"
              f" sigma_max = {sv.max().item():.3f}, sigma_min = {sv.min().item():.3f}")
