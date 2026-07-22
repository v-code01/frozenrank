"""At beta = 2 each factor is a reflection, and the reachable orthogonal transitions are
exactly those with rank(g - I) <= n_h, so the minimal n_h to realize a rotation is its
rank. DeltaNet's single reflection cannot rotate at all.

With `beta_i = 2` each factor is a true reflection (orthogonal, isometry), so the product
`A` is orthogonal, `A^T A = I`, and `det A = prod (1 - beta_i) = (-1)^{n_h}`: an odd
number of reflections is orientation-reversing (a proper reflection), an even number can
be a rotation. By the Cartan-Dieudonne and Scherk theorems the set of orthogonal maps
reachable as a product of `n_h` reflections is exactly `{g in O(d) : rank(g - I) <= n_h}`,
and the minimal number of reflections needed to realize a target `g` is exactly
`rank(g - I)`.

The consequence for DeltaProduct is a rank ledger. A 2-plane rotation `R_theta` has
`rank(R_theta - I) = 2`, so it needs `n_h = 2` and DeltaNet (`n_h = 1`) cannot represent
any rotation: its Frobenius distance to a 2-plane rotation is exactly `2`, independent of
the angle. Two reflections realize any 2-plane rotation exactly (residual at machine zero),
and a general element of `SO(d)` with `m` active rotation planes needs `n_h = 2m`, up to
`d`.
"""
from __future__ import annotations

import math

import torch

from householder import householder, transition


def is_orthogonal(A):
    """Max deviation of A^T A from the identity (0 when all betas are 2)."""
    return (A.t() @ A - torch.eye(A.shape[0])).abs().max().item()


def plane_rotation(d, theta):
    """A rotation by theta in the (e0, e1) plane, identity elsewhere."""
    R = torch.eye(d)
    R[0, 0] = math.cos(theta); R[0, 1] = -math.sin(theta)
    R[1, 0] = math.sin(theta); R[1, 1] = math.cos(theta)
    return R


def two_reflection_rotation(d, theta):
    """Realize R_theta exactly as a product of two reflections at plane-angle theta/2."""
    a = torch.zeros(d); a[0] = 1.0
    b = torch.zeros(d); b[0] = math.cos(theta / 2); b[1] = math.sin(theta / 2)
    return transition([b, a], [2.0, 2.0])


def nearest_reflection_distance(R, d, samples=2000):
    """Exact minimal Frobenius distance from R to a single reflection (in-plane search)."""
    best = float("inf")
    for i in range(samples):
        phi = i * math.pi / samples
        k = torch.zeros(d); k[0] = math.cos(phi); k[1] = math.sin(phi)
        best = min(best, (R - householder(k, 2.0)).norm().item())
    return best


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    d = 8

    print("beta = 2 gives an orthogonal transition with det = (-1)^{n_h}:")
    for n_h in [1, 2, 3, 4]:
        keys = [torch.randn(d) for _ in range(n_h)]
        A = transition(keys, [2.0] * n_h)
        print(f"  n_h={n_h}: ||A^T A - I|| = {is_orthogonal(A):.1e},"
              f" det = {torch.det(A).item():+.1f} (= (-1)^{n_h} = {(-1)**n_h})")

    print("\nn_h = 2 realizes any 2-plane rotation exactly; n_h = 1 cannot (floor exactly 2):")
    for theta in [0.3, 1.0, 2.5, math.pi]:
        R = plane_rotation(d, theta)
        exact = (two_reflection_rotation(d, theta) - R).norm().item()
        floor = nearest_reflection_distance(R, d)
        print(f"  theta={theta:.3f}: n_h=2 residual {exact:.1e},"
              f" nearest single reflection {floor:.4f}")
