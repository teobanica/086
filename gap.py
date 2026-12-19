#!/usr/bin/env python3
"""Theorem 11.2. The estimates behind the spectral gap.

On H = C^N, for small N, we build the projections F_n onto the common
kernel of the adjacent contractions and test, in exact linear algebra up
to rounding, the inequalities used in the proof:

  * A_t^* A_t >= |t|_2^2 - q(1+q^2) |t|^2 for t in H_2, on both sides;
  * | sum_{i,j<=2} A_ij^* R_ij | <= 1 + 4 eps, eps = 1/N + q(1+q^2);
  * W^* W = s_n with s_n >= N - 1/N - q for W = (F_2 x F_n) T_2^*;
  * d_2 d_n / d_{n+2} in [1 - N^-2, (1+q^2)^2].

Then we evaluate the 3 constants of the proof for N >= 800 and h >= 400.
"""

from itertools import product
import numpy as np


def contraction(N, n, i):
    """T_i : H^{(n)} -> H^{(n-2)} contracting the legs i, i+1 (from 0)"""
    T = np.zeros((N**(n - 2), N**n))
    for rest in product(range(N), repeat=n - 2):
        row = sum(x*N**k for k, x in enumerate(reversed(rest)))
        for a in range(N):
            word = rest[:i] + (a, a) + rest[i:]
            T[row, sum(x*N**k for k, x in enumerate(reversed(word)))] = 1
    return T


def projection(N, n):
    if n < 2:
        return np.eye(N**n)
    S = sum(contraction(N, n, i).T @ contraction(N, n, i) for i in range(n - 1))
    w, v = np.linalg.eigh(S)
    kernel = v[:, w < 1e-9]
    return kernel @ kernel.T


def dims(N, top):
    d = [1, N]
    while len(d) <= top:
        d.append(N*d[-1] - d[-2])
    return d


def small_cases(N, top):
    q = 2/(N + np.sqrt(N*N - 4)) if N > 2 else 1.0
    eps = 1/N + q*(1 + q*q)
    d = dims(N, top + 2)
    F = {n: projection(N, n) for n in range(top + 3)}
    for n in range(top + 3):
        assert round(np.trace(F[n])) == d[n]
    I = np.eye(N)
    e = [I[:, [k]] for k in range(N)]
    tests = []
    for i, j in product(range(2), repeat=2):
        tests.append(F[2] @ np.kron(e[i], e[j]))
    for b in range(1, N):
        P = np.diag([1.0]*b + [0.0]*(N - b)) - b/N*I
        tests.append(P.reshape(-1, 1)/np.linalg.norm(P))
    rng = np.random.default_rng(N)
    for _ in range(3):
        tests.append(F[2] @ rng.standard_normal((N*N, 1)))
    margin = 9.0
    for n in range(0, top + 1):
        basis = np.linalg.svd(F[n])[0][:, :d[n]]            # isometry onto H_n
        for t in tests:
            two, op = np.linalg.norm(t)**2, np.linalg.norm(t.reshape(N, N), 2)**2
            for left in (True, False):
                A = F[n + 2] @ (np.kron(t, basis) if left else np.kron(basis, t))
                low = np.linalg.eigvalsh(A.T @ A)[0]
                assert low >= two - q*(1 + q*q)*op - 1e-9, (N, n)
                margin = min(margin, low - (two - q*(1 + q*q)*op))
        lam = d[2]*d[n]/d[n + 2]
        assert 1 - N**-2 - 1e-12 <= lam <= (1 + q*q)**2 + 1e-12
        if n == 0:
            continue
        cross = sum((F[n + 2] @ np.kron(np.kron(e[i], e[j]), basis)).T
                    @ (F[n + 2] @ np.kron(basis, np.kron(e[i], e[j])))
                    for i, j in product(range(2), repeat=2))
        assert np.linalg.norm(cross, 2) <= 1 + 4*eps + 1e-9
        T2 = contraction(N, n + 2, 1)
        W = np.kron(F[2], F[n]) @ T2.T @ basis
        G = W.T @ W
        s = G[0, 0]
        assert np.allclose(G, s*np.eye(d[n])) and s >= N - 1/N - q - 1e-9
    return margin


if __name__ == '__main__':
    for N, top in ((2, 4), (3, 3), (4, 2), (5, 2)):
        margin = small_cases(N, top)
        print(f'N={N}: inequalities verified for n<={top}, least margin {margin:.4f}')
    worst = [9.0, 0.0, 0.0]
    for N in list(range(800, 5000)) + [10**4, 10**5, 10**6, 10**8]:
        q = 2/(N + np.sqrt(N*N - 4))
        eps = 1/N + q*(1 + q*q)
        assert eps < 0.003
        inc = np.sqrt(2*(1 - N**-2)*(4*(1 - eps)**2 - 1 - 4*eps))
        free = np.sqrt(8*(1 - N**-2)*(1 - eps)**2 - 2*(1 + q*q)**2)
        dec = 2*(1 + q*q)
        mid = 4*np.sqrt(N*N - 1)/((N - 1/N - q)*np.sqrt(400))
        worst = [min(worst[0], inc, free), max(worst[1], dec), max(worst[2], mid)]
        d = dims(N, 40)
        for n in range(38):
            lam = d[2]*d[n]/d[n + 2]
            assert 1 - N**-2 <= lam*(1 + 1e-12) and lam <= (1 + q*q)**2*(1 + 1e-12)
    assert worst[0] > 2.43 and worst[1] < 2.001 and worst[2] < 0.201
    print('N>=800, h>=400: increasing >= %.4f, decreasing <= %.6f, middle <= %.6f,'
          ' gap >= %.4f' % (worst[0], worst[1], worst[2], worst[0] - worst[1] - worst[2]))
