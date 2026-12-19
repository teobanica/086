#!/usr/bin/env python3
"""Check both sharp fourth-cumulant bounds for coordinate subspaces."""

import numpy as np
from fourth import K4, gamma4


def check(mask, which=None):
    n = len(mask)
    i, j = np.where(mask)
    d = len(i)
    A = np.zeros((d, n, n))
    A[np.arange(d), i, j] = 1
    G = K4(A, n) * (n * n - 1)
    rows, cols = mask.sum(1), mask.sum(0)
    D = max(rows.max(), cols.max())

    # Single-letter cut. The remaining three entries of a nonzero term
    # determine the missing one by row and column parity. Consequently
    # the row vectors are orthogonal. Count the rectangles rooted at (i,j).
    counts = (mask @ mask.T @ mask)[i, j]
    gram = G.reshape(d, -1) @ G.reshape(d, -1).T
    squared_norms = 2*d + 2 + 2*n*n*(counts + 1) - 4*n*(rows[i] + cols[j])
    assert np.allclose(gram, np.diag(squared_norms))

    # Two-letter cut, with the outputs reversed. Restrict to equal pairs.
    middle = G.transpose(0, 1, 3, 2).reshape(d*d, d*d)
    diag = np.arange(d) * (d + 1)
    same_row = (i[:, None] == i[None, :]).astype(int)
    same_col = (j[:, None] == j[None, :]).astype(int)
    assert np.allclose(middle[np.ix_(diag, diag)],
                       np.eye(d) + 1 - n*(same_row + same_col))

    g = gamma4(G)
    assert (D + 1)*(n - 1) <= g + 1e-10
    assert g <= 2*n*D - 1 + 1e-10
    if which == 'one row':
        assert np.isclose(g, (D + 1)*(n - 1), rtol=1e-10, atol=1e-10)
    if which == 'two blocks':
        assert np.isclose(g, 2*n*D - 1, rtol=1e-10, atol=1e-10)


if __name__ == '__main__':
    count = 0
    for n in (2, 3):
        for k in range(1, 1 << (n*n)):
            bits = [int(x) for x in f'{k:0{n*n}b}']
            check(np.array(bits).reshape(n, n))
            count += 1
    print(f'Checked all {count} nonempty supports for N=2,3.')
    for n in range(4, 11):
        for D in range(1, n + 1):
            m = np.zeros((n, n), dtype=int)
            m[0, :D] = 1
            check(m, 'one row')
            if 2*D <= n:
                m[:D, :D] = 1
                m[D:2*D, D:2*D] = 1
                check(m, 'two blocks')
    print('Both sharp cases passed for N=4,...,10 and all admissible D.')
