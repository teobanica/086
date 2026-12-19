#!/usr/bin/env python3
"""Section 9. Exact fourth cumulants, radial variances and sixth Wick traces."""

from fractions import Fraction
from functools import lru_cache
from itertools import combinations, product
from math import prod, sqrt


def moment_numerator(n, a, b, c, d):
    """Fourth Haar moment of sqrt(n) u, multiplied by n^2 - 1.

    The normalized pairing Gram matrix has diagonal 1 and off-diagonal 1/n.
    Contract its inverse against the two row and column pairing indicators.
    """
    r0 = a[0] == b[0] and c[0] == d[0]
    r1 = a[0] == d[0] and b[0] == c[0]
    c0 = a[1] == b[1] and c[1] == d[1]
    c1 = a[1] == d[1] and b[1] == c[1]
    return n*n*(r0*c0 + r1*c1) - n*(r0*c1 + r1*c0)


def norm_squared(n, d, rectangles, degree_squares):
    """Squared Euclidean norm from the counts of the incidence graph."""
    numerator = 2*((n*n + 1)*(rectangles + d) - 2*n*degree_squares
                   + d*d - rectangles)
    return Fraction(numerator, (n*n - 1)**2)


def check(n, edges):
    scale = n*n - 1
    total = 0
    for a, b, c, d in product(edges, repeat=4):
        wick = (a == b)*(c == d) + (a == d)*(b == c)
        cumulant = moment_numerator(n, a, b, c, d) - scale*wick
        total += cumulant*cumulant

    rows = [{j for i, j in edges if i == x} for x in range(n)]
    rectangles = sum(len(a & b)**2 for a, b in product(rows, repeat=2))
    degree_squares = 0
    for axis, x in product(range(2), range(n)):
        star = [e for e in edges if e[axis] == x]
        k = len(star)
        if k == 0:
            continue
        degree_squares += k*k
        # Variance of the sum of centered squares divided by sqrt(k).
        second = sum(moment_numerator(n, a, a, b, b)
                     for a, b in product(star, repeat=2))
        variance = Fraction(second - scale*k*k, scale*k)
        assert variance == Fraction(n - k, n + 1), (n, edges, axis, x)

    actual = Fraction(total, scale**2)
    assert actual == norm_squared(n, len(edges), rectangles, degree_squares), (n, edges)


def pairings(points):
    if not points:
        yield ()
        return
    for j in range(1, len(points), 2):
        for left in pairings(points[1:j]):
            for right in pairings(points[j + 1:]):
                yield ((points[0], points[j]),) + left + right


def inverse_gram(n, pairs):
    # For 2, 4 or 6 legs, distinct pairings have one loop, plus a
    # second loop precisely when they share a pair.
    m = len(pairs[0])
    rows = []
    for i, p in enumerate(pairs):
        row = []
        for q in pairs:
            loops = m if p == q else 1 + len(set(p) & set(q))
            row.append(Fraction(1, n**(m - loops)))
        rows.append(row + [Fraction(i == j) for j in range(len(pairs))])
    for i in range(len(rows)):
        pivot = rows[i][i]
        rows[i] = [x/pivot for x in rows[i]]
        for j in range(len(rows)):
            if j != i:
                factor = rows[j][i]
                rows[j] = [x - factor*y for x, y in zip(rows[j], rows[i])]
    return [row[len(rows):] for row in rows]


def check_sixth(n):
    @lru_cache(None)
    def moment(w):
        if not w:
            return Fraction(1)
        if len(w) % 2:
            return Fraction(0)
        pairs = list(pairings(tuple(range(len(w)))))
        assert len(w) != 6 or len(pairs) == 5
        inverse = inverse_gram(n, pairs)
        good = [i for i, p in enumerate(pairs) if all(w[a] == w[b] for a, b in p)]
        return sum(inverse[i][j] for i, j in product(good, repeat=2))

    @lru_cache(None)
    def cumulant(w):
        # Split at the block containing position zero. Fill its gaps by moments.
        result = moment(w)
        for size in range(1, len(w)):
            for others in combinations(range(1, len(w)), size - 1):
                block = (0,) + others
                gaps = [w[a + 1:b] for a, b in zip(block, others + (len(w),))]
                result -= cumulant(''.join(w[a] for a in block))*prod(map(moment, gaps))
        return result

    def wick_trace(prefix, w):
        # W^0_{abv} = X_a W^0_{bv} - delta_ab W^0_v.
        if len(w) < 2:
            return moment(prefix + w)
        return (wick_trace(prefix + w[0], w[1:])
                - (w[0] == w[1])*wick_trace(prefix, w[2:]))

    expected = {
        'ijjjji': Fraction(-2*(n**3 - n*n - 1), (n*n - 1)*(n*n - 2)),
        'jjjjjj': Fraction(-2*(n*n - 5*n + 5), (n + 1)*(n*n - 2)),
    }
    assert cumulant('jjjj') == Fraction(-2, n + 1)
    for w, value in expected.items():
        trace = wick_trace('', w)
        assert trace == cumulant(w) + cumulant('jjjj') == value, (n, w, trace)
    average = (n - 1)*wick_trace('', 'ijjjji') + wick_trace('', 'jjjjjj')
    assert average == Fraction(-2*(n - 1)*(n*n + n - 4), (n + 1)*(n*n - 2))


if __name__ == '__main__':
    count = 0
    for n in (2, 3):
        positions = list(product(range(n), repeat=2))
        for mask in range(1, 1 << (n*n)):
            check(n, [e for i, e in enumerate(positions) if mask & (1 << i)])
            count += 1
    print(f'Exact squared fourth norm and radial variance on {count} supports for N=2,3.')
    for n in (2, 3, 4, 10, 64, 101):
        check_sixth(n)
    print('Exact sixth Wick traces and normalized sum at N=2,3,4,10,64,101.')
    # The next examples use the checked count formula, not a tensor expansion.
    print('Square of side k at N=k^2. Euclidean fourth norm from the counts:')
    for k in (2, 4, 16, 256, 4096):
        n = k*k
        squared = norm_squared(n, k*k, k**4, 2*k**3)
        assert abs(squared - 2) <= Fraction(4, k*k)
        print(f'  k={k:4d}  norm={sqrt(squared):.9f}')
