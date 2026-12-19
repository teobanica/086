#!/usr/bin/env python3
# Based on Claude's original checks.
# End-to-end numerical test of the construction in Theorem 4.3
# (Sections 3-4), for d=3 noncommuting variables, J empty.
# Cumulants: K_1=0, K_2=1, random cyclic K_3, K_4 conjugated by reversal
# (complex, including an alternating part), K_n=0 for n>=5.
# We solve G v_i = a_i (Proposition 3.1), build B_t (Lemma 4.1), integrate
# f' = -B_t f from t=1 to t=0 in degrees <= DMAX, and compare the moments of
# Y_i = P_0(U(0,1)e_i), computed in the free semicircular algebra, with the
# moments prescribed by the cumulants.
import itertools, sys
import numpy as np
from functools import lru_cache
d = 3
def randcum(n, rng):
    K = np.zeros((d,) * n, dtype=complex); done = set()
    for w in itertools.product(range(d), repeat=n):
        if w in done: continue
        rots = {w[j:] + w[:j] for j in range(n)}
        rev = w[::-1]
        c = complex(rng.uniform(-1, 1), rng.uniform(-1, 1))
        if rev in rots: c = c.real + 0j
        for x in rots: K[x] = c; done.add(x)
        for x in {rev[j:] + rev[:j] for j in range(n)}: K[x] = np.conj(c); done.add(x)
    return K
def run(eps, DMAX, nsteps=24, seed=3, verbose=True):
    rng = np.random.default_rng(seed)
    K3 = eps * randcum(3, rng); K4 = eps * randcum(4, rng)
    Ks = {3: K3, 4: K4}
    def Kcut(x, y, t):
        n = x + y
        if n == 2: return np.eye(d, dtype=complex)
        if n not in Ks: return None
        arr = Ks[n] * t ** n
        perm = list(range(x - 1, -1, -1)) + list(range(x, n))
        return arr.transpose(perm).reshape(d ** x, d ** y)
    def data(t):
        G = {(0, 0): np.ones((1, 1), dtype=complex)}
        for s in range(1, 2 * DMAX + 1):
            for a in range(0, DMAX + 1):
                b = s - a
                if b < 0 or b > DMAX: continue
                M = np.zeros((d ** a, d ** b), dtype=complex)
                for x in range(1, a + 1):
                    for y in range(1, b + 1):
                        Kc = Kcut(x, y, t)
                        if Kc is None: continue
                        if (a - x == 0) != (b - y == 0): continue
                        M += np.kron(Kc, G[(a - x, b - y)])
                G[(a, b)] = M
        Mb = {}
        for (P, l), M in G.items():
            perm = list(range(P - 1, -1, -1)) + [P]
            Mb[(P, l)] = M.reshape((d,) * P + (d ** l,)).transpose(perm).reshape(d ** P, d ** l)
        degs = list(range(1, DMAX + 1))
        Gfull = np.block([[G[(a, b)] for b in degs] for a in degs])
        rhs = np.zeros((Gfull.shape[0], d), dtype=complex)
        off = {n: sum(d ** k for k in range(1, n)) for n in degs}
        for n in (2, 3):
            if n > DMAX: continue
            arr = Ks[n + 1] * t ** n
            for i in range(d):
                rhs[off[n]:off[n] + d ** n, i] = arr[i].transpose(list(range(n - 1, -1, -1))).reshape(-1)
        v = np.linalg.solve(Gfull, rhs)
        vt = {m: v[off[m]:off[m] + d ** m, :].T.copy() for m in degs}   # shape (d, d^m)
        Comb = {}
        for P in range(0, DMAX):
            for Q in range(0, DMAX):
                for k in range(1, DMAX + 1):
                    acc = np.zeros((d ** P, d, d ** Q, d ** k), dtype=complex)
                    for l in ([0] if P == 0 else range(1, DMAX)):
                        for j in ([0] if Q == 0 else range(1, DMAX)):
                            m = l + k + j
                            if m > DMAX: continue
                            V = vt[m].reshape(d, d ** l, d ** k, d ** j)
                            acc += np.einsum('pr,irhs,sq->piqh', Mb[(P, l)], V, Mb[(j, Q)], optimize=True)
                    Comb[(P, Q, k)] = acc
        return Comb
    def applyB(Comb, f):
        out = {n: np.zeros_like(f[n]) for n in f}
        for n in range(1, DMAX + 1):
            fn = f[n]
            for A in range(0, n):
                for P in range(0, n - A):
                    for Q in range(0, n - A - P):
                        C = n - 1 - A - P - Q
                        T = fn.reshape(-1, d ** A, d ** P, d, d ** Q, d ** C)
                        for k in range(1, DMAX + 1):
                            if A + k + C > DMAX: continue
                            out[A + k + C] += np.einsum('zapiqc,piqh->zahc', T, Comb[(P, Q, k)], optimize=True).reshape(d, -1)
        return out
    # f[n] has shape (d, d^n): the 3 coefficient vectors U(t,1)e_i
    f = {n: np.zeros((d, d ** n), dtype=complex) for n in range(0, DMAX + 1)}
    f[1] = np.eye(d, dtype=complex)
    h = -1.0 / nsteps; t = 1.0
    lin = lambda f, g, s: {n: f[n] + s * g[n] for n in f}
    C0 = data(t)
    for step in range(nsteps):
        C1 = data(t + h / 2); C2 = data(t + h)
        k1 = applyB(C0, f); k1 = {n: -k1[n] for n in k1}
        k2 = applyB(C1, lin(f, k1, h / 2)); k2 = {n: -k2[n] for n in k2}
        k3 = applyB(C1, lin(f, k2, h / 2)); k3 = {n: -k3[n] for n in k3}
        k4 = applyB(C2, lin(f, k3, h)); k4 = {n: -k4[n] for n in k4}
        f = {n: f[n] + h / 6 * (k1[n] + 2 * k2[n] + 2 * k3[n] + k4[n]) for n in f}
        t += h; C0 = C2
    # self-adjointness of the coefficient vectors
    sa = 0
    for n in range(1, DMAX + 1):
        for i in range(d):
            arr = f[n][i].reshape((d,) * n)
            sa = max(sa, np.abs(arr - np.conj(arr.transpose(list(range(n - 1, -1, -1))))).max())
    # products of Appell series at t=0 (free Wick products)
    def prod(F, H, cap):
        out = {}
        for n1, x in F.items():
            for n2, y in H.items():
                for P in range(0, min(n1, n2) + 1):
                    n = n1 + n2 - 2 * P
                    if n > cap: continue
                    yr = y.reshape((d,) * P + (-1,)).transpose(list(range(P - 1, -1, -1)) + [P]).reshape(d ** P, -1)
                    z = (x.reshape(-1, d ** P) @ yr).reshape(-1)
                    out[n] = out.get(n, 0) + z
        return out
    Y = [{n: f[n][i] for n in f} for i in range(d)]
    def cum(w):
        n = len(w)
        if n == 2: return 1.0 if w[0] == w[1] else 0
        if n in Ks: return Ks[n][w]
        return 0
    @lru_cache(None)
    def tau(w):
        n = len(w)
        if n == 0: return 1
        tot = 0
        for mask in range(1 << (n - 1)):
            B = [0] + [j + 1 for j in range(n - 1) if mask >> j & 1]
            c = cum(tuple(w[j] for j in B))
            if c == 0: continue
            for a, b in zip(B, B[1:] + [n]): c *= tau(w[a + 1:b])
            tot += c
        return tot
    pair = {(a, b): prod(Y[a], Y[b], 2 * DMAX) for a in range(d) for b in range(d)}
    res = {}
    # All words, including all 729 words at order 6. Only degrees through
    # 2*DMAX of a product of four variables can pair to the vacuum with
    # the remaining two. Cache this exact intermediate contraction.
    @lru_cache(None)
    def pairpair(a,b):
        return prod(pair[a], pair[b], 2 * DMAX)

    for L in (2, 3, 4, 5, 6):
        err = 0
        ws = list(itertools.product(range(d), repeat=L))
        for w in ws:
            if L == 2: val = pair[w].get(0, 0)
            elif L == 3: val = prod(pair[w[:2]], Y[w[2]], 0).get(0, 0)
            elif L == 4: val = prod(pair[w[:2]], pair[w[2:]], 0).get(0, 0)
            elif L == 5: val = prod(pair[w[:2]], prod(pair[w[2:4]], Y[w[4]], 2 * DMAX), 0).get(0, 0)
            else: val = prod(pair[w[:2]], pairpair(w[2:4], w[4:]), 0).get(0, 0)
            val = np.asarray(val).reshape(-1)[0] if not np.isscalar(val) else val
            tg = tau(w)
            err = max(err, abs(val - tg))
        res[L] = err
    # size of the cumulants, and the quantity M(K) in the transport criterion
    dev3 = np.abs(K3).max(); dev4 = np.abs(K4).max()
    def gamma(T):
        n = T.ndim; g = 0
        for rot in range(n):
            Tr = T.transpose([(j + rot) % n for j in range(n)])
            for s in range(1, n): g = max(g, np.linalg.norm(Tr.reshape(d ** s, -1), 2))
        return g
    M = 16 * gamma(K3) + 256 * gamma(K4)
    assert sa < 1e-12 and all(np.isfinite(v) for v in res.values())
    if verbose:
        print("eps=%.3f DMAX=%d  max|K3|=%.4f max|K4|=%.4f  M(K)=%.3f  selfadjointness defect %.1e" % (eps, DMAX, dev3, dev4, M, sa))
        print("   max moment error by order: " + "  ".join("%d: %.2e" % (L, res[L]) for L in res))
        print("   Im K_3(1,2,3) = %.5f, tau(Y1Y2Y3) = %.5f%+.5fi" % (K3[0, 1, 2].imag, prod(pair[(0, 1)], Y[2], 0)[0][0].real, prod(pair[(0, 1)], Y[2], 0)[0][0].imag))
    return res
if __name__ == "__main__":
    for eps in (0.04, 0.02, 0.01):
        for DMAX in (4, 5):
            errors = run(eps, DMAX)
            assert max(errors.values()) < 0.005
