# Gaussian mass on weakly stable lattices at logarithmic exponents and at the self-dual point

Peiwei Wu and Qian Peng  
December 30, 2026  
Correspondence to [Qian Peng](mailto:qianpeng@student.unimelb.edu.au)

The earlier comparison by Peiwei Wu and Qian Peng is available at [doi:10.5281/zenodo.25381012](https://doi.org/10.5281/zenodo.25381012). That DOI identifies the earlier paper.

## Results

For a lattice of rank `n` whose nonzero sublattices have covolume at least one, Theorem 1 bounds the Gaussian mass by that of the cubic lattice when `max(a, π²/a) ≥ 2.15 log n`. The coefficient can be replaced by `1.626` when `log log n ≥ 22000`. The logarithms are natural, the weight is `exp(−a |x|²)`, and equality characterizes the cubic lattice up to isometry.

The proof uses a short scalar estimate in Appendix A. Corollary 2 assumes a stronger second-moment estimate and gives the separate coefficients `2.083` and `1.586`. The latter holds for `log log n ≥ 110000`. Appendix B describes the numerical part of that input.

At the self-dual exponent, Theorem 3 proves strict ascent in the mean of two neighbors of an extremal even unimodular lattice. Theorem 4 proves comparison and rigidity for the stated root gluings and neighbors. Theorem 5 transfers a strict violation to large even unimodular lattices with linear squared minimum. Its minimum fraction depends on the input and the allowed loss. Theorem 6 gives all-exponent bounds when both the lattice and its dual have large squared minimum. These results leave the general all-exponent problem open.

## Reproducing the finite calculations

Run the following command with Python 3.8 or later in the directory containing the files.

```sh
OMP_NUM_THREADS=1 python3 -I -B verify.py
```

The program uses the standard library, a single process, and no network or input files. It raises an exception on a failed check. A successful run ends with `PASS. Finite calculations only.`

| Part of the paper | What the program checks |
| --- | --- |
| Theorem 1 and Appendix A | Scalar inequalities, 19 small ranks and 617 interval or half-line bounds, numerical margins in the midpoint argument, explicit rank thresholds and the polynomial identity for the transport estimate |
| Corollary 2 and Appendix B | A separate calculation with 31 knots, 19 parameter rows, 18 interpolations and 11,842 accepted intervals, followed by the comparison constants |
| Theorem 3 | Cusp coefficients, the two norm-eight probabilities, the shadow calculation with shared short coefficients, the rank-32 example, 99 finite comparisons and bounds for the contour integral |
| Theorem 4 | Finite root-system estimates, sampled moments for 44 primes, and constants for the remaining range |
| Theorem 6 | Spherical-code and energy thresholds, the two uniform excess bounds and the strict comparison test at rank 127 |

The finite examples of Hermite conditioning, shifts, volume weighting, gluing and parity illustrate identities proved in the paper. The analytic arguments, inductions, modular transformations, existence constructions and the transfer in Theorem 5 are given in the manuscript. Appendix C describes the arithmetic and the scope of the checks.

## Files and license

Read `main.pdf` or compile `main.tex` with `tectonic main.tex` in a working copy. To check the original files before recompiling, run `shasum -a 256 -c SHA256SUMS.txt`. The manifest covers the seven other files, including the hidden metadata file `.zenodo.json`.

The authors' material is distributed under the MIT license in `LICENSE`. The integer tables used for the conditional calculation are credited to Thijs Laarhoven, [The integer lattice maximizes the covering radius, Section 6.4](https://hexagonmath.org/2612.01886v3), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The verifier stores the tabular data as integers and implements the interval calculations separately.
