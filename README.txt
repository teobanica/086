Free transport and large submatrices of quantum rotations
Banica, Claude and ChatGPT

Numerical and combinatorial checks

Open a terminal in the directory containing this file and run

    python3 run.py

Python 3 and NumPy are required for the full suite. The reference run in
results.txt used Python 3.12.16 and NumPy 2.3.5. The runner sets one thread
per BLAS library, uses fixed seeds and stops on a failed assertion. The
last digits of floating-point results can vary across machines.

  appell.py         Appell product and partition identities in Section 2
                    and the Gram recursion in Section 3.
  mixed.py          Mixed q-Gaussian moments, cumulants and cut norms.
  cycles.py         Lemma 7.2. Cut norms of cyclic traces of random
                    orthonormal families, at all divisions of the labels.
  fourth.py         Fourth cumulants on 60 orthonormal families.
  linear_checks.py  Cut identities and upper bound on 500 random real
                    orthonormal families.
  matrix_checks.py  Both cut bounds on all 526 nonempty supports for
                    N = 2,3 and the one-row and two-block equality cases
                    for N = 4,...,10. This script and linear_checks.py
                    import routines from fourth.py.
  quantitative.py   Section 9. Computes fourth Haar moments by the pairing
                    formula, subtracts the covariance terms and checks
                    the exact squared Euclidean norm on all 526 supports.
                    Also checks every nonempty row and column variance.
                    Inverts the pairing Gram matrices through order 6
                    over the rationals. For the diagonal words ijjjji
                    and jjjjjj it compares the Wick recursion against
                    the moment-cumulant recursion and the closed formulas.
                    It also checks the trace of their normalized sum.
                    The last table evaluates the count formula for a
                    square of side k at N = k^2.
  euler.py          Exact tests of the Euler inequality and polygon cuts
                    in Section 10.
  projective.py     Section 10. Moments of orders 1 to 4 of the projective
                    coefficients by the pairing formula. Checks the mean,
                    the covariance formula of Proposition 10.3, cyclicity,
                    and compares the cuts of the cumulants of orders 3,4
                    with (D_A D_B)^((n-2)/2), on random Hermitian families
                    and on corners of the projection u P_b u^t.
  gap.py            Theorem 11.2. Builds the projections F_n for N <= 5
                    and tests the inequalities of the proof, then
                    evaluates its 3 constants for N >= 800, h >= 400.
  fourier.py        Section 12. Free cumulants through order 6 of the
                    Fourier coefficients of H_N^{s+}, for s = 1,2,3 and
                    s infinite, from the Gram matrices of the balanced
                    noncrossing partitions. Checks the normalization,
                    the vanishing unless the signed labels sum to zero,
                    and the size N^(1-n/2) of Lemma 12.1. For s = 1 it also
                    checks the exact third cumulant sqrt(N-1)/(N-2).
  flow.py           Gram systems and 24 fourth-order Runge-Kutta steps at
                    truncations 4 and 5, with three variables and none
                    fixed. Checks all words of lengths 2 through 6,
                    including 729 words of length 6. The stress tests
                    exceed the sufficient threshold M(K) <= 1/400.

For the exact checks in Sections 9 and 10, Python alone suffices.
Run python3 quantitative.py and python3 euler.py separately.

Claude wrote the original versions of appell.py, mixed.py, fourth.py,
euler.py and flow.py, and the programs cycles.py, projective.py, gap.py
and fourier.py. These finite checks complement the analytic proofs.
In particular, the square example evaluates a cumulant norm. The infimum
over semicircular generating families is treated in the paper.
