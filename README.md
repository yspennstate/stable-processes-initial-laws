# Large-time unimodality for stable processes with an initial law

Yitzchak Shmalo

[Read the paper](main.pdf) or [open the LaTeX source](main.tex).

Hasebe and Ueda's [Conjecture 5.5](https://doi.org/10.30757/ALEA.v15-15) asks whether a finite absolute moment of order 2 + α guarantees unimodality at all large times. For nondegenerate strictly stable processes the answer depends on the jumps and on the convolution.

| Process | Classical | Free |
|---|---|---|
| Two jump directions, 0 < α < 1 | Yes | Yes |
| Two jump directions, 1 < α < 2 | Yes | No |
| One jump direction, α ≠ 1 | No | No |
| Cauchy with drift, α = 1 | Yes | Yes |

The Cauchy case is due to Hasebe and Ueda. The [opposite-gap examples](https://doi.org/10.5281/zenodo.24063846) cover positive jumps with α below one, and reflection gives the negative case.

For jumps in both directions and α ≠ 1 the sharp sufficient upper bounds on the initial tail have exponents 2 + α classically and 3α freely. Theorem 7.1 bounds the rescaled slope of the density in one tail. Its examples attain the bound at every positive time.

Theorem 8.1 treats index one beyond strict stability. With jumps in both directions, the sharp sufficient tail exponent is three for either convolution. With one-sided jumps, even all exponential moments can fail to ensure unimodality.

## Reproduction

Compile with `tectonic main.tex`. Run the numerical examples with Python 3.10 or later, NumPy and SciPy.

```
python code/checks.py
python code/slope.py
python code/index_one.py
```

The first program checks the angle parametrization, density profiles, the free gap estimate, and classical Fourier integrals. The second compares scaled derivatives with the sharp tail bounds. It solves for the free density at real arguments and takes finite differences. The examples use a finite truncation of the attaining measure, putting its remaining mass at the third large atom. The ratio in each output line is the tail coefficient divided by the value for which the limiting slope vanishes.

The third program compares classical inversion contours at index one and checks the free boundary parametrization and slopes with logarithmic drift.

These computations illustrate the estimates. The proofs are analytic.
