#!/usr/bin/env python3
# Based on Claude's original checks.
# Brute force checks for Section 10 of the paper:
# (1) Lemma 10.1: n-2s+l >= k_p+k_q-2, for all partitions sigma of 2n points
#     with even blocks and sigma v rho = 1, and all pairings p,q <= sigma;
# (2) the polygon observation: for p in NC_2(2n), a cyclic interval cut on the
#     n collapsed points makes at most 2 changes of side on each cycle of p,rho.
import itertools
def setparts(n):
    if n == 0: yield []; return
    for P in setparts(n - 1):
        for j in range(len(P)): yield P[:j] + [P[j] + [n - 1]] + P[j + 1:]
        yield P + [[n - 1]]
def pairings(pts):
    if not pts: yield []; return
    a = pts[0]
    for j in range(1, len(pts)):
        for rest in pairings(pts[1:j] + pts[j + 1:]): yield [[a, pts[j]]] + rest
def crossing(P):
    for A, B in itertools.combinations(P, 2):
        for a1, a2 in itertools.combinations(A, 2):
            ins = [a1 < b < a2 for b in B]
            if any(ins) and not all(ins): return True
    return False
def nblocks(n, *parts):
    par = list(range(n))
    def find(x):
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    for P in parts:
        for B in P:
            for x in B[1:]: par[find(x)] = find(B[0])
    return len({find(x) for x in range(n)})
def refines(p, blockof): return all(blockof[a] == blockof[b] for a, b in p)
tot = bad = 0; tight = 0
for n in (2, 3, 4):
    N = 2 * n
    rho = [[2 * j, 2 * j + 1] for j in range(n)]
    allp = list(pairings(list(range(N))))
    for sigma in setparts(N):
        if any(len(B) % 2 for B in sigma): continue
        if nblocks(N, sigma, rho) != 1: continue
        blockof = {x: j for j, B in enumerate(sigma) for x in B}
        ps = [p for p in allp if refines(p, blockof)]
        s = len(sigma)
        kk = [nblocks(N, p, rho) for p in ps]
        for i, p in enumerate(ps):
            for j, q in enumerate(ps):
                l = nblocks(N, p, q); tot += 1
                if n - 2 * s + l < kk[i] + kk[j] - 2: bad += 1
                if n - 2 * s + l == kk[i] + kk[j] - 2: tight += 1
print("Lemma 10.1: %d triples (sigma,p,q) with n<=4, arbitrary partitions and pairings: %d violations, %d equalities" % (tot, bad, tight))
assert bad == 0
tot = bad = 0
for n in (2, 3, 4, 5, 6):
    N = 2 * n
    for p in pairings(list(range(N))):
        if crossing(p): continue
        mate = {}
        for a, b in p: mate[a] = b; mate[b] = a
        seen = set(); cycles = []
        for x in range(N):
            if x in seen: continue
            cyc = []; y = x
            while y not in seen:
                seen.add(y); seen.add(y ^ 1); cyc.append(y // 2); y = mate[y ^ 1]
            cycles.append(cyc)
        for start in range(n):
            for size in range(1, n):
                U = {(start + j) % n for j in range(size)}
                for cyc in cycles:
                    ch = sum((cyc[j] in U) != (cyc[(j + 1) % len(cyc)] in U) for j in range(len(cyc)))
                    tot += 1
                    if ch > 2: bad += 1
print("Polygon observation: %d (pairing, cut, cycle) cases with n<=6: %d with more than 2 changes of side" % (tot, bad))

assert bad == 0
