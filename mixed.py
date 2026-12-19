#!/usr/bin/env python3
# Based on Claude's original checks.
# Checks for Lemma 6.1 of the paper (mixed q-Gaussians).
# (1) moments from all pairings agree with the noncrossing cumulant expansion
#     where K_2m is the sum over crossing-connected pairings (sixth moment);
# (2) gamma(K_4) = eta (largest Euclidean row norm of Q);
# (3) gamma(K_6) <= sum over connected pairings of eta^cr <= 8^3 (2 eta)^2.
import itertools, numpy as np
rng = np.random.default_rng(11)
def pairings(pts):
    if not pts: yield []; return
    a = pts[0]
    for j in range(1, len(pts)):
        for rest in pairings(pts[1:j] + pts[j + 1:]): yield [(a, pts[j])] + rest
def crossings(p): return [(e, f) for e, f in itertools.combinations(p, 2) if e[0] < f[0] < e[1] < f[1] or f[0] < e[0] < f[1] < e[1]]
def connected(p):
    cr = crossings(p); comp = {e: e for e in p}
    def find(e):
        while comp[e] != e: e = comp[e]
        return e
    for e, f in cr: comp[find(e)] = find(f)
    return len({find(e) for e in p}) == 1
def tensor(n, d, Q, only_connected):
    T = np.zeros((d,) * n)
    for p in pairings(list(range(n))):
        if only_connected and not connected(p): continue
        cr = crossings(p)
        for lab in itertools.product(range(d), repeat=n // 2):
            idx = [0] * n; w = 1.0
            for (a, b), x in zip(p, lab): idx[a] = idx[b] = x
            for e, f in cr: w *= Q[idx[e[0]], idx[f[0]]]
            T[tuple(idx)] += w
    return T
def gamma(T):
    n = T.ndim; d = T.shape[0]; g = 0
    for rot in range(n):
        Tr = T.transpose([(j + rot) % n for j in range(n)])
        for s in range(1, n): g = max(g, np.linalg.norm(Tr.reshape(d ** s, -1), 2))
    return g
d = 4
for trial in range(3):
    Q = rng.uniform(-0.3, 0.3, (d, d)) * rng.integers(0, 2, (d, d)); Q = (Q + Q.T) / 2
    eta = np.sqrt((Q ** 2).sum(1)).max()
    K2 = np.eye(d); K4 = tensor(4, d, Q, True); K6 = tensor(6, d, Q, True)
    M6 = tensor(6, d, Q, False)
    # noncrossing expansion of the sixth moment with K_2, K_4, K_6
    I = np.eye(d)
    R = K6.copy()
    letters = 'abcdef'
    def setparts(n):
        if n == 0: yield []; return
        for P in setparts(n - 1):
            for j in range(len(P)): yield P[:j] + [P[j] + [n - 1]] + P[j + 1:]
            yield P + [[n - 1]]
    def nc(P):
        for A, B in itertools.combinations(P, 2):
            for a1, a2 in itertools.combinations(A, 2):
                ins = [a1 < b < a2 for b in B]
                if any(ins) and not all(ins): return False
        return True
    R = np.zeros((d,) * 6)
    for P in setparts(6):
        if not nc(P) or any(len(B) % 2 for B in P): continue
        ops = []; subs = []
        for B in P:
            ops.append({2: K2, 4: K4, 6: K6}[len(B)]); subs.append(''.join(letters[x] for x in B))
        R += np.einsum(','.join(subs) + '->' + letters, *ops)
    S = sum(eta ** len(crossings(p)) for p in pairings(list(range(6))) if connected(p))
    print("eta=%.4f  moment vs cumulant expansion: %.1e  gamma(K4)-eta: %.1e  gamma(K6)=%.5f <= %.5f <= %.5f" %
          (eta, np.abs(R - M6).max(), gamma(K4) - eta, gamma(K6), S, 8 ** 3 * (2 * eta) ** 2))

    assert np.abs(R - M6).max() < 1e-12 and abs(gamma(K4) - eta) < 1e-12
    assert gamma(K6) <= S + 1e-12 and S <= 8**3 * (2 * eta)**2 + 1e-12
