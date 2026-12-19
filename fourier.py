#!/usr/bin/env python3
"""Section 12. Fourier coefficients of the quantum reflection groups.

For H_N^{s+} the Haar moments of the entries are given by the inverse
Gram matrix of the noncrossing partitions with balanced blocks. For the
coefficients Y_ab the sums over the indices give N per block with zero
signed label sum, so that

  tau(Y_{e_1}^{eps_1} ... Y_{e_n}^{eps_n})
     = d_s^(n/2) N^(-n) sum_{p,q} W(p,q) N^(|p|+|q|) 1_p(a) 1_q(b).

We compute the free cumulants through order 6 for s = 1, 2, 3 and for
s infinite, on all words in 3 frequencies and their adjoints, up to
rotation. We check the normalization, the vanishing unless the total
signed label is zero, and the size N^(1-n/2) of Lemma 12.1. For s = 1 we
also check the value sqrt(N-1)/(N-2) of the third cumulant.
"""

from functools import lru_cache
from itertools import combinations
import numpy as np


@lru_cache(None)
def nc_partitions(n):
    def rec(points):
        if not points:
            yield ()
            return
        first, rest = points[0], points[1:]
        for size in range(len(rest) + 1):
            for others in combinations(rest, size):
                bounds = others + (points[-1] + 1,)
                gaps = [tuple(y for y in rest if lo < y < hi)
                        for lo, hi in zip((first,) + others, bounds)]

                def fill(k):
                    if k == len(gaps):
                        yield ()
                        return
                    for part in rec(gaps[k]):
                        for more in fill(k + 1):
                            yield part + more
                for part in fill(0):
                    yield ((first,) + others,) + part
    return tuple(rec(tuple(range(n))))


def join_size(n, p, q):
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for part in (p, q):
        for block in part:
            for x in block[1:]:
                parent[find(x)] = find(block[0])
    return len({find(x) for x in range(n)})


@lru_cache(None)
def weingarten(N, s, signs):
    """balanced noncrossing partitions and N^(|p|+|q|) W(p,q)"""
    n = len(signs)

    def balanced(block):
        total = sum(signs[x] for x in block)
        return total == 0 if s == 0 else total % s == 0
    parts = [p for p in nc_partitions(n) if all(balanced(b) for b in p)]
    if not parts:
        return parts, None
    G = np.array([[float(N)**join_size(n, p, q) for q in parts] for p in parts])
    size = np.array([float(N)**len(p) for p in parts])
    return parts, np.linalg.inv(G)*np.outer(size, size)


def moment(N, s, word):
    """word = ((sign, a, b), ...) with a, b in Z_N; s = 0 means Z"""
    n = len(word)
    if n == 0:
        return 1.0
    signs = tuple(w[0] for w in word)
    parts, W = weingarten(N, s, signs)
    if not parts:
        return 0.0
    rows = np.array([all(sum(word[x][0]*word[x][1] for x in blk) % N == 0
                         for blk in p) for p in parts], dtype=float)
    cols = np.array([all(sum(word[x][0]*word[x][2] for x in blk) % N == 0
                         for blk in p) for p in parts], dtype=float)
    d = N - 1 if s == 1 else N
    return float(d)**(n/2)/float(N)**n*(rows @ W @ cols)


def cumulant(N, s, word, cache):
    key = (N, s, word)
    if key not in cache:
        n = len(word)
        total = moment(N, s, word)
        for part in nc_partitions(n):
            if len(part) == 1:
                continue
            term = 1.0
            for blk in part:
                term *= cumulant(N, s, tuple(word[x] for x in blk), cache)
                if term == 0.0:
                    break
            total -= term
        cache[key] = total
    return cache[key]


if __name__ == '__main__':
    from itertools import product
    rng = np.random.default_rng(3)
    cache = {}
    freq = [(1, 1), (1, 2), (-2, -3)]            # of sum zero
    letters = [(sign,) + e for sign in (1, -1) for e in freq]
    names = {0: 'infinity', 1: '1', 2: '2', 3: '3'}
    for s in (1, 2, 3, 0):
        line = []
        for N in (16, 64, 256):
            for e in freq:
                up, down = (1,) + e, (-1,) + e
                assert abs(moment(N, s, (up, down)) - 1) < 1e-9
                assert abs(moment(N, s, (up,))) < 1e-12
                assert abs(moment(N, s, (up, up))) < 1e-9
            if s == 1:                                # third cumulant, exactly
                word = tuple((1,) + e for e in freq)
                exact = (N - 1)**0.5/(N - 2)
                assert abs(cumulant(N, s, word, cache) - exact) < 1e-9
            worst, count = {}, 0
            for n in range(3, 7):
                worst[n] = 0.0
                for word in product(letters, repeat=n):
                    if word != min(word[j:] + word[:j] for j in range(n)):
                        continue                      # one word per rotation
                    a = sum(w[0]*w[1] for w in word) % N
                    b = sum(w[0]*w[2] for w in word) % N
                    if a or b:
                        if rng.integers(40) == 0:     # sample of the vanishing
                            assert abs(cumulant(N, s, word, cache)) < 1e-9
                        continue
                    count += 1
                    k = cumulant(N, s, word, cache)
                    worst[n] = max(worst[n], abs(k)*float(N)**(n/2 - 1))
            line.append('N=%3d: ' % N + ' '.join('%.3f' % worst[n] for n in range(3, 7))
                        + '   (%d words)' % count)
        print('s = %-8s largest |K_n| N^(n/2-1), n=3,...,6:' % names[s])
        for x in line:
            print('   ' + x)
