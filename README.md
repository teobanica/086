# Free transport and large submatrices of quantum rotations

**Banica, Claude and ChatGPT** (December 2026)

This repository contains the paper and the programs used for its numerical and combinatorial checks.

## Summary

We show that a fixed positive fraction of the entries of a free orthogonal or unitary matrix can generate a free group factor. The main results are as follows.

* **Positive density.** Let E be a nonempty set of positions with at most 10^-7 N marks on each row and column, and d = |E|. The entries of the fundamental matrices u of O_N^+ and v of U_N^+ at these positions satisfy C\*(u_E) = S_d and C\*(v_E) = S_2d, with S_d the C\*-algebra of d free semicirculars, and W\*(u_E) = L(F_d), W\*(v_E) = L(F_2d). The isomorphisms can respect all initial segments of any ordering of E.
* **Polynomial approximation.** With D the largest number of marks on a row or column and R the number of marked rectangles, the best uniform error e_r in operator norm, on polynomials of degree at most r, satisfies e_2 ~ D/N and e_4 ~ sqrt(R)/N when D is at most 10^-7 N. For fixed m at least 2, the errors e_2m and e_2m+1 tend to zero exactly when d^(m-2) R = o(N^2). For a square of side k this means k = o(N^(1/m)).
* **Free transport.** Cyclic tensors K_n with M(K) = sum 16^(n-2) gamma(K_n) at most 1/400, where gamma is the largest operator norm over the proper cyclic cuts, are the free cumulants of generators of the semicircular algebra, with any prescribed subfamily kept fixed. This applies to mixed q-Gaussians whose matrix Q has rows of Euclidean norm at most 10^-6.
* **Grassmannians.** For the projection p = u P_b u^t and a at most c min(b, N-b), the corner of size a of p generates S_(a^2). For min(b, N-b) at least 400 and a at least 2 it has spectral gap in the Haar algebra, with irreducible inclusions of infinite index.
* **Quantum reflection groups.** For H_N^(s+), including S_N^+, families of order N of Fourier coefficients of the fundamental matrix generate circular algebras.
* **Limits.** The entries of an a x b rectangle with a + b > N, and the coordinates of the corner of p for a > min(b, N-b), do not have maximal free entropy dimension. For S_N^+ the third cumulant of the Fourier coefficients equals sqrt(N-1)/(N-2).

## Contents

| File | Content |
| --- | --- |
| `086.pdf` | The paper |
| `086.tex` | LaTeX source of the paper |
| `README.txt` | Description of the programs |
| `run.py` | Runs all the programs |
| `results.txt` | Output of the reference run |

## Programs

| File | Content | Section |
| --- | --- | --- |
| `appell.py` | Product and partition identities for the Appell polynomials, Gram recursion | 2, 3 |
| `flow.py` | Gram systems and the flow at truncations 4 and 5, with the moments of the table | 4 |
| `mixed.py` | Moments, cumulants and cut norms of mixed q-Gaussians | 6 |
| `cycles.py` | Cut norms of cyclic traces of random orthonormal families | 7 |
| `fourth.py` | Fourth cumulant bounds on 60 random orthonormal families | 7 |
| `linear_checks.py` | Cut identities and upper bound on 500 random orthonormal families | 7 |
| `matrix_checks.py` | Both cut bounds on all sets of positions for N = 2, 3, equality cases for N up to 10 | 7 |
| `quantitative.py` | Norm of the fourth cumulant on all sets of positions for N = 2, 3, diagonal polynomial of degree 6 | 9 |
| `euler.py` | Euler inequality for 3 pairings and polygon cuts | 10 |
| `projective.py` | Covariance and cumulants of orders 3, 4 of the projective coefficients | 10, 11 |
| `gap.py` | Inequalities and constants of the spectral gap theorem | 11 |
| `fourier.py` | Cumulants through order 6 of the Fourier coefficients for s = 1, 2, 3 and s infinite | 12 |

## Running the code

Python 3 and NumPy are required. All the checks are run by

    python3 run.py

which takes about 80 seconds and ends with the line `All 12 checks passed.` The programs use fixed seeds and stop on a failed assertion. The programs `quantitative.py` and `euler.py` need Python alone and can be run separately.

