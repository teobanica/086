#!/usr/bin/env python3
"""Lemma 7.2. Cut norms of cyclic traces of orthonormal matrices.

For random real orthonormal families and random transposes we form the
tensor Tr(A_{i_1} ... A_{i_s}) and test every division of its s legs into
inputs and outputs: Euclidean norm at most sqrt(N) D^((s-1)/2) when all
legs are on one side, operator norm at most D^((s-2h)/2) with 2h changes
of side around the cycle.
"""

from itertools import product
import numpy as np


def trace_tensor(A, flips):
    mats = [A.transpose(0, 2, 1) if f else A for f in flips]
    T = mats[0]
    for M in mats[1:]:
        T = np.einsum('...ab,jbc->...jac', T, M)
    return np.trace(T, axis1=-2, axis2=-1)


if __name__ == '__main__':
    rng = np.random.default_rng(11)
    cases = worst = 0
    for trial in range(40):
        N = int(rng.integers(2, 6))
        d = int(rng.integers(2, 5))
        s = int(rng.integers(2, 6))
        Q, _ = np.linalg.qr(rng.standard_normal((N*N, d)))
        A = Q.T.reshape(d, N, N)
        D = max(np.linalg.norm(np.einsum('iab,icb->ac', A, A), 2),
                np.linalg.norm(np.einsum('iab,iac->bc', A, A), 2))
        flips = rng.integers(0, 2, size=s)
        T = trace_tensor(A, flips)
        # direct evaluation on one random word
        w = rng.integers(0, d, size=s)
        P = np.eye(N)
        for i, f in zip(w, flips):
            P = P @ (A[i].T if f else A[i])
        assert abs(np.trace(P) - T[tuple(w)]) < 1e-10
        one_side = np.linalg.norm(T)
        assert one_side <= np.sqrt(N)*D**((s - 1)/2) + 1e-10
        for sides in product((0, 1), repeat=s):
            if len(set(sides)) == 1:
                continue
            changes = sum(sides[k] != sides[k - 1] for k in range(s))
            ins = [k for k in range(s) if sides[k] == 0]
            outs = [k for k in range(s) if sides[k] == 1]
            M = T.transpose(outs + ins).reshape(d**len(outs), d**len(ins))
            bound = D**((s - changes)/2)
            norm = np.linalg.norm(M, 2)
            assert norm <= bound + 1e-10, (N, d, s, sides)
            worst = max(worst, norm/bound)
            cases += 1
    print(f'Lemma 7.2: {cases} cuts of cyclic traces, largest norm/bound = {worst:.3f}')
