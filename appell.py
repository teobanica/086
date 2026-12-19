#!/usr/bin/env python3
# Based on Claude's original checks.
# Checks of Section 2 of the paper: Appell polynomials in the free algebra.
# Random cyclic cumulants, conjugated by reversal, d=2, orders 3..5.
# Verifies: tau(W_w)=0, Lemma 2.3 (partition formula and product formula),
# Lemma 2.4 (triple products), the Gram recursion of Section 3.
import itertools, random, sys
from functools import lru_cache
random.seed(7)
d, LMAX = 2, 5
def words(n): return list(itertools.product(range(d), repeat=n))
K = {}
for n in range(3, LMAX + 1):
    for w in words(n):
        if w in K: continue
        rots = {w[j:] + w[:j] for j in range(n)}
        rev = w[::-1]
        c = complex(random.uniform(-1, 1), random.uniform(-1, 1)) * 0.3
        if rev in rots: c = c.real + 0j
        for x in rots: K[x] = c
        for x in {rev[j:] + rev[:j] for j in range(n)}: K[x] = c.conjugate()
def cum(w):
    n = len(w)
    if n == 1: return 0
    if n == 2: return 1.0 if w[0] == w[1] else 0
    return K.get(w, 0)
@lru_cache(None)
def tau(w):
    n = len(w)
    if n == 0: return 1
    tot = 0
    for mask in range(1 << (n - 1)):
        B = [0] + [j + 1 for j in range(n - 1) if mask >> j & 1]
        if len(B) > LMAX or len(B) == 1: continue
        c = cum(tuple(w[j] for j in B))
        if c == 0: continue
        for a, b in zip(B, B[1:] + [n]):
            c *= tau(w[a + 1:b])
            if c == 0: break
        tot += c
    return tot
def add(P, Q, s=1):
    R = dict(P)
    for w, c in Q.items(): R[w] = R.get(w, 0) + s * c
    return R
def mul(P, Q):
    R = {}
    for u, a in P.items():
        for v, b in Q.items(): R[u + v] = R.get(u + v, 0) + a * b
    return R
def sc(P, s): return {w: s * c for w, c in P.items()}
@lru_cache(None)
def Wt(w):
    if len(w) == 0: return (((), 1),)
    i, u = w[0], w[1:]
    R = mul({(i,): 1}, dict(Wt(u)))
    for j in range(len(u) + 1):
        c = cum((i,) + u[:j])
        if c: R = add(R, dict(Wt(u[j:])), -c)
    return tuple(R.items())
def W(w): return dict(Wt(w))
def T(P): return sum(c * tau(w) for w, c in P.items())
@lru_cache(None)
def m(p, q): return T(mul(W(p), W(q)))
def dist(P, Q): return max([abs(c) for c in add(P, Q, -1).values()] + [0])
allw = [w for n in range(0, 4) for w in words(n)]
e1 = max(abs(T(W(w))) for w in allw if w)
e2 = 0
for u in allw:
    for v in allw:
        R = {}
        for j in range(len(u) + 1):
            for k in range(len(v) + 1):
                R = add(R, W(u[:j] + v[k:]), m(u[j:], v[:k]))
        e2 = max(e2, dist(mul(W(u), W(v)), R))
e3 = 0
short = [w for n in range(0, 3) for w in words(n)]
for u in short:
    for b in allw:
        for v in short:
            R = {}
            for j in range(len(u) + 1):
                for k in range(len(v) + 1):
                    a, p, q, c = u[:j], u[j:], v[:k], v[k:]
                    for x in range(len(b) + 1):
                        for y in range(x + 1, len(b) + 1):
                            R = add(R, W(a + b[x:y] + c), m(p, b[:x]) * m(b[y:], q))
                    R = add(R, mul(W(a), W(c)), m(b, q + p))
            e3 = max(e3, dist(mul(mul(W(u), W(b)), W(v)), R))
e4 = 0
for u in allw:
    for v in allw:
        if len(u) + len(v) == 0: continue
        s = 0
        for j in range(1, len(u) + 1):
            for k in range(1, len(v) + 1):
                s += cum(u[:j][::-1] + v[:k]) * m(u[j:][::-1], v[k:])
        e4 = max(e4, abs(s - m(u[::-1], v)))
# Lemma 2.3, first formula: noncrossing partitions with no block inside a word
def setparts(n):
    if n == 0: yield []; return
    for P in setparts(n - 1):
        for j in range(len(P)): yield P[:j] + [P[j] + [n - 1]] + P[j + 1:]
        yield P + [[n - 1]]
def noncrossing(P):
    for A in P:
        for B in P:
            if A is B: continue
            for a1 in A:
                for a2 in A:
                    if a1 < a2 and any(a1 < b < a2 for b in B) and any(b < a1 or b > a2 for b in B): return False
    return True
e5 = 0
for trial in range(40):
    ws = [random.choice(allw[1:]) for _ in range(3)]
    if sum(map(len, ws)) > 8: continue
    full = sum(ws, ())
    owner = [j for j, w in enumerate(ws) for _ in w]
    s = 0
    for P in setparts(len(full)):
        if not noncrossing(P): continue
        if any(len({owner[x] for x in B}) == 1 for B in P): continue
        c = 1
        for B in P: c *= cum(tuple(full[x] for x in B))
        s += c
    e5 = max(e5, abs(s - T(mul(mul(W(ws[0]), W(ws[1])), W(ws[2])))))
print("max |tau(W_w)|, w nonempty        :", e1)
print("Lemma 2.3 product formula, error  :", e2)
print("Lemma 2.4 triple product, error   :", e3)
print("Gram recursion (Section 3), error :", e4)
print("Lemma 2.3 partition formula, error:", e5)

assert max(e1,e2,e3,e4,e5) < 1e-12
