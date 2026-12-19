#!/usr/bin/env python3
"""Section 10. Projective coefficients of O_N^+ by the pairing formula.

For Hermitian orthonormal families A, B the variables are
Y_ij = sum A_i(a,b) B_j(c,h) Z_ac Z_bh with Z = sqrt(N) u. We compute
their moments of order 1,...,4 from the inverse Gram matrix of the
noncrossing pairings, then the free cumulants, and check

  * the mean and the covariance formula of Proposition 10.3;
  * that the cumulants are cyclic and conjugated by reversal;
  * the size of gamma(K_3), gamma(K_4) against (D_A D_B)^((n-2)/2),
    for random families and for the corner of the projection u P_b u^t.
"""

from itertools import combinations
import numpy as np

LETTERS = 'abcdefghijklmnopqrstuvwxyz'


def nc_pairings(points):
    if not points:
        yield ()
        return
    for j in range(1, len(points), 2):
        for left in nc_pairings(points[1:j]):
            for right in nc_pairings(points[j + 1:]):
                yield ((points[0], points[j]),) + left + right


def loops(p, q):
    nxt = {}
    for a, b in p:
        nxt[a, 0] = b
        nxt[b, 0] = a
    for a, b in q:
        nxt[a, 1] = b
        nxt[b, 1] = a
    seen, count = set(), 0
    for start in nxt:
        if start[1] or start[0] in seen:
            continue
        count += 1
        x, side = start[0], 0
        while True:
            seen.add(x)
            x = nxt[x, side]
            side = 1 - side
            if x == start[0] and side == 0:
                break
    return count


def side_tensor(A, p, n):
    """sum over indices of prod A_{i_k}(x_{2k-1}, x_{2k}) with x constant
    on the pairs of p; legs i_1, ..., i_n."""
    name = {}
    for t, (a, b) in enumerate(p):
        name[a] = name[b] = LETTERS[t]
    ops = ','.join(LETTERS[13 + k] + name[2*k] + name[2*k + 1] for k in range(n))
    return np.einsum(ops + '->' + LETTERS[13:13 + n], *([A]*n), optimize=True)


def projection_tensor(b, p, n):
    """side_tensor for the single matrix P_b/sqrt(b)"""
    rho = tuple((2*k, 2*k + 1) for k in range(n))
    return np.full((1,)*n, float(b)**(loops(p, rho) - n/2), dtype=complex)


def moments(A, B, N, n):
    """B is a Hermitian family, or an integer b standing for P_b/sqrt(b)."""
    pairs = list(nc_pairings(tuple(range(2*n))))
    G = np.array([[float(N)**loops(p, q) for q in pairs] for p in pairs])
    W = np.linalg.inv(G) * float(N)**n
    rows = [side_tensor(A, p, n) for p in pairs]
    if isinstance(B, int):
        cols = [projection_tensor(B, q, n) for q in pairs]
    else:
        cols = [side_tensor(B, q, n) for q in pairs]
    d, e = rows[0].shape[0], cols[0].shape[0]
    M = np.zeros((d, e)*n, dtype=complex)
    interleave = [x for k in range(n) for x in (k, n + k)]
    for i, R in enumerate(rows):
        for j, C in enumerate(cols):
            M += W[i, j]*np.multiply.outer(R, C).transpose(interleave)
    return M.reshape((d*e,)*n)


def nc_partitions(n):
    """noncrossing partitions of range(n) as lists of blocks"""
    def rec(points):
        if not points:
            yield []
            return
        first, rest = points[0], points[1:]
        for size in range(len(rest) + 1):
            for others in combinations(rest, size):
                block = (first,) + others
                gaps, lo = [], first
                for x in others + (points[-1] + 1,):
                    gaps.append([y for y in rest if lo < y < x])
                    lo = x
                def fill(k):
                    if k == len(gaps):
                        yield []
                        return
                    for part in rec(gaps[k]):
                        for more in fill(k + 1):
                            yield part + more
                for part in fill(0):
                    yield [block] + part
    return list(rec(list(range(n))))


def cumulants(M):
    """free cumulants K_1..K_n from the moment tensors M[1..n]"""
    K = {}
    for n in sorted(M):
        total = M[n].copy()
        for part in nc_partitions(n):
            if len(part) == 1:
                continue
            ops = ','.join(''.join(LETTERS[x] for x in blk) for blk in part)
            total -= np.einsum(ops + '->' + LETTERS[:n],
                               *[K[len(blk)] for blk in part])
        K[n] = total
    return K


def gamma(T):
    n, d = T.ndim, T.shape[0]
    best = 0.0
    for start in range(n):
        R = np.moveaxis(T, range(n), [(k - start) % n for k in range(n)])
        for size in range(1, n):
            best = max(best, np.linalg.norm(R.reshape(d**size, -1), 2))
    return best


def hermitian_family(rng, N, d, traceless=False):
    X = rng.standard_normal((d, N, N)) + 1j*rng.standard_normal((d, N, N))
    X = (X + X.conj().transpose(0, 2, 1))/2
    if traceless:
        X -= np.einsum('i,ab->iab', np.trace(X, axis1=1, axis2=2)/N, np.eye(N))
    # Gram-Schmidt for the real scalar product Tr(XY)
    out = []
    for x in X:
        for y in out:
            x = x - np.trace(x @ y).real*y
        out.append(x/np.sqrt(np.trace(x @ x).real))
    return np.array(out)


def corner_family(a):
    """Hermitian orthonormal basis of the corner, as matrices of size a.
    The other rows and columns of the matrices of size N are zero."""
    out = []
    for k in range(a):
        E = np.zeros((a, a), dtype=complex)
        E[k, k] = 1
        out.append(E)
    for k in range(a):
        for l in range(k + 1, a):
            E = np.zeros((a, a), dtype=complex)
            E[k, l] = E[l, k] = 1/np.sqrt(2)
            out.append(E)
            E = np.zeros((a, a), dtype=complex)
            E[k, l], E[l, k] = 1j/np.sqrt(2), -1j/np.sqrt(2)
            out.append(E)
    return np.array(out)


def study(A, B, N, top):
    d = A.shape[0]
    DA = np.linalg.norm(np.einsum('iab,ibc->ac', A, A), 2)
    a = np.trace(A, axis1=1, axis2=2).real
    if isinstance(B, int):
        e, DB, b = 1, 1/B, np.array([np.sqrt(B)])
    else:
        e = B.shape[0]
        DB = np.linalg.norm(np.einsum('iab,ibc->ac', B, B), 2)
        b = np.trace(B, axis1=1, axis2=2).real
    K = cumulants({n: moments(A, B, N, n) for n in range(1, top + 1)})
    assert np.allclose(K[1], np.outer(a, b).reshape(-1))
    cov = N*N/(N*N - 1)*np.kron(np.eye(d) - np.outer(a, a)/N,
                                np.eye(e) - np.outer(b, b)/N)
    assert np.allclose(K[2], cov)
    ratios = []
    for n in range(3, top + 1):
        assert np.allclose(K[n], np.moveaxis(K[n], 0, -1))
        assert np.allclose(K[n].conj(), K[n].transpose(range(n - 1, -1, -1)))
        ratios.append(gamma(K[n])/(DA*DB)**((n - 2)/2))
    return DA*DB, ratios


if __name__ == '__main__':
    rng = np.random.default_rng(7)
    worst = [0.0, 0.0]
    for trial in range(24):
        N = int(rng.integers(4, 8))
        d, e = int(rng.integers(1, 4)), int(rng.integers(1, 3))
        A = hermitian_family(rng, N, d, traceless=bool(trial % 2))
        B = hermitian_family(rng, N, e, traceless=bool(trial % 3))
        size, ratios = study(A, B, N, 4)
        worst = [max(x, y) for x, y in zip(worst, ratios)]
    print('Proposition 10.3 on 24 random Hermitian families, N = 4,...,7.')
    print('   largest gamma(K_n)/(D_A D_B)^((n-2)/2): n=3: %.3f  n=4: %.3f'
          % tuple(worst))
    print('Corner of size a of the projection u P_b u^t:')
    for N, a, b in ((16, 2, 8), (64, 2, 32), (1024, 2, 512), (64, 2, 2),
                    (1024, 2, 2), (1024, 2, 1000), (64, 3, 32), (64, 3, 4),
                    (1024, 3, 4), (1024, 3, 100)):
        size, ratios = study(corner_family(a), b, N, 4)
        assert abs(size - a/b) < 1e-12
        print('   N=%4d a=%d b=%4d  D_A D_B = %.4f  ratios n=3: %.3f  n=4: %.3f'
              % (N, a, b, size, ratios[0], ratios[1]))
