#!/usr/bin/env python3
# Based on Claude's original checks.
# Fourth cumulants of real orthonormal linear slices of O_N^+.
# General bounds (D^2-1)/(N^2-1) and (2ND-1)/(N^2-1).
# The lower bound for selected matrix entries is (D+1)/(N+1).
import numpy as np
def gamma4(K):
    d = K.shape[0]
    return max(np.linalg.norm(K.reshape(d, -1), 2), np.linalg.norm(K.reshape(d * d, d * d), 2),
               np.linalg.norm(K.transpose(1, 2, 3, 0).reshape(d * d, d * d), 2))
def K4(A, N):
    d = A.shape[0]; I = np.eye(d)
    Taa = np.einsum('ij,kl->ijkl', I, I); Tbb = np.einsum('il,jk->ijkl', I, I)
    Tab = np.einsum('iab,jac,kxc,lxb->ijkl', A, A, A, A, optimize=True)
    Tba = np.einsum('iab,jxb,kxc,lac->ijkl', A, A, A, A, optimize=True)
    return (Taa + Tbb) / (N * N - 1) - N * (Tab + Tba) / (N * N - 1)
def Dof(A):
    return max(np.linalg.norm(np.einsum('iab,icb->ac', A, A), 2), np.linalg.norm(np.einsum('iab,iac->bc', A, A), 2))


if __name__ == "__main__":
    rng = np.random.default_rng(5)
    ok = True; worst_lo = 9; worst_hi = 0
    for trial in range(60):
        N = int(rng.integers(4, 9)); d = int(rng.integers(1, min(N * N, 14) + 1))
        if trial % 2:
            pos = rng.choice(N * N, size=d, replace=False)
            A = np.zeros((d, N, N))
            for i, p in enumerate(pos): A[i, p // N, p % N] = 1
            unit = True
        else:
            Q, _ = np.linalg.qr(rng.standard_normal((N * N, d)))
            A = Q.T.reshape(d, N, N); unit = False
        K = K4(A, N); g = gamma4(K); D = Dof(A)
        lo = (D + 1) / (N + 1) if unit else (D * D - 1) / (N * N - 1)
        hi = (2 * N * D - 1) / (N * N - 1)
        if not (lo <= g + 1e-12 and g <= hi + 1e-12): ok = False
        # K_4 is cyclic and real
        assert np.allclose(K, K.transpose(1, 2, 3, 0))
        if lo > 0: worst_lo = min(worst_lo, g / lo)
        worst_hi = max(worst_hi, g / hi)
    print("Fourth cumulant on 60 random families:", "bounds hold" if ok else "VIOLATED",
          "| min gamma/lower = %.3f, max gamma/upper = %.3f" % (worst_lo, worst_hi))

    assert ok
