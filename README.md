# Gradient descent on a known function

[![verify](https://github.com/xdwinwinter-alt/gradient-descent-known-function/actions/workflows/verify.yml/badge.svg)](https://github.com/xdwinwinter-alt/gradient-descent-known-function/actions/workflows/verify.yml)

Gradient descent, run on a function whose answer is already known, so every
number can be checked instead of trusted. Pure standard library, no dependencies.

```
f(x) = x^2 - 4x + 5
f'(x) = 2x - 4
minimum at x* = 2,  f(x*) = 1
```

The update at learning rate `lr` is `x <- x - lr * f'(x)`. Starting from `x = 0`,
iterate until `|x - x*| < 1e-6`, or stop at 1000 iterations.

## Measured results

Reproduce with `python verify.py` (checks everything below) or
`python experiment.py` (prints the table, rewrites `results.json` and
`loss_curves.svg`).

| lr | status | iterations to converge | final x | final loss |
|---|---|---|---|---|
| 0.05 | converged | **138** | 1.999999 | 1.000000 |
| 0.1 | converged | **66** | 1.999999 | 1.000000 |
| 0.5 | converged | **1** | 2.000000 | 1.000000 |
| 0.9 | converged | **66** | 1.999999 | 1.000000 |
| 1.0 | not converged | â€” | 0.000000 | 5.000000 |
| 1.1 | diverged | â€” | (overflow) | (overflow) |

![loss curves](loss_curves.svg)

## What the numbers say

- **lr = 0.5** finishes in a single step. On a quadratic `f''(x) = 2`, one
  step with `lr = 1/f''` lands exactly on the minimum.
- **Smaller lr is slower.** lr = 0.1 takes 66 steps; lr = 0.05 takes 138.
- **Too-large-but-still-inside lr costs the same.** lr = 0.9 takes 66 steps.
  Symmetric around lr = 0.5 for this function.
- **The boundary is sharp.** Convergence needs `0 < lr < 1` here. lr = 1.0
  oscillates forever between `x = 0` and `x = 4`. lr = 1.1 moves away from the
  minimum faster each step until it overflows.

The theory check: the update contracts `x - x*` by `|1 - 2*lr|` per step on
this quadratic. Convergence needs `|1 - 2*lr| < 1`, i.e. `0 < lr < 1`. The
measured counts above match that prediction.

## What was checked

`python verify.py` checks, and prints `PASS` only if all hold:

1. `f(x*) = F_STAR`, `f'(x*) = 0`, `f(0) = 5`.
2. The hand-written `f'(x)` equals a central finite difference at `x = 0.3`
   and `x = 1.7`.
3. The measured iteration counts: lr = 0.05 in 138, lr = 0.1 in 66, lr = 0.5
   in 1, lr = 0.9 in 66, re-checked live.
4. lr = 0.5 hits `x*` with loss `F_STAR` in one step.
5. lr = 1.0 does not converge and does not overflow; lr = 1.1 diverges.
6. The inside boundary lr = 0.95 still converges.

## Run

```bash
python verify.py
python experiment.py
```

Requires Python 3.14. Nothing to install.

## One honest limitation

This is a quadratic with `f''(x) = 2`. The clean convergence boundary and the
exactly-solved lr = 0.5 are special to quadratics. The **direction** of every
lesson holds in general â€” lr too small is slow, lr too large diverges, and the
best lr depends on curvature â€” but the sharp number `0 < lr < 1` does not. On a
non-quadratic function the safe range is roughly `0 < lr < 2/L`, where `L` is
the largest curvature; and once `f'(x)` can no longer be derived by hand, an
autodiff engine supplies it (see `autodiff-from-scratch`, Part 1).

## Files

| File | Purpose |
|---|---|
| `gradient_descent.py` | `f`, `grad`, `run_gd`, `numeric_grad` |
| `experiment.py` | Sweep lr, print table, write `results.json` + `loss_curves.svg` |
| `verify.py` | Reproduce every measured number |
| `results.json` | Machine-readable output of `experiment.py` |
| `loss_curves.svg` | Loss curves per learning rate, log scale, hand-written SVG |

