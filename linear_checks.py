#!/usr/bin/env python3
"""Test the general fourth-cumulant bound and its intermediate identities."""

import numpy as np
from fourth import K4, gamma4, Dof


def check(A, x):
    d, N, _ = A.shape
    X = np.einsum('i,ijk->jk', x, A)
    G = K4(A, N) * (N*N - 1)

    # In matrix-unit coordinates the rows of B,C are respectively the
    # vectorizations of A_i A_j^t and A_i^t A_j.
    B = np.einsum('iab,jcb->ijac', A, A).reshape(d*d, -1)
    C = np.einsum('iba,jbc->ijac', A, A).reshape(d*d, -1)
    middle = G.transpose(0, 1, 3, 2).reshape(d*d, d*d)
    J = np.eye(d).reshape(-1)
    assert np.allclose(middle, np.eye(d*d) + np.outer(J, J) - N*(B @ B.T + C @ C.T))

    # The single-letter cut applied to x.
    U = np.einsum('i,jk->ijk', x, np.eye(d))
    V = np.einsum('ab,icb,jcd,kad->ijk', X, A, A, A, optimize=True)
    T, S = U + U.T, V + V.T
    assert np.allclose(np.einsum('i,ijkl->jkl', x, G), T - N*S)
    a = np.linalg.norm(X.T @ A)**2
    b = np.linalg.norm(X @ A.transpose(0, 2, 1))**2
    D = Dof(A)
    assert max(a, b) <= D + 1e-10
    assert abs(np.sum(S*T) - 2*(a + b)) < 1e-10
    assert np.linalg.norm(V)**2 <= D*min(a, b) + 1e-10
    assert gamma4(G) <= 2*N*D - 1 + 1e-10


if __name__ == '__main__':
    rng = np.random.default_rng(5)
    for trial in range(500):
        N = int(rng.integers(2, 12))
        d = int(rng.integers(1, min(11, N*N) + 1))
        Q, _ = np.linalg.qr(rng.standard_normal((N*N, d)))
        x = rng.standard_normal(d)
        check(Q.T.reshape(d, N, N), x / np.linalg.norm(x))
    print('All 500 linear slice tests passed.')
