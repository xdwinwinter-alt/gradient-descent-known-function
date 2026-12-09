"""Gradient descent on a known function, measured carefully.

The function is the scalar quadratic

    f(x) = x^2 - 4x + 5

Its exact minimum is at x* = 2 with f(x*) = 1, because f'(x) = 2x - 4 and
f'(x*) = 0. Because the function is known, every claim can be checked against
calculus and reproduced with `python verify.py`.

For a quadratic with curvature f''(x) = 2, the update

    x  <-  x - lr * f'(x)  =  (1 - 2*lr) * x + 4*lr

contracts the distance to x* by the factor |1 - 2*lr| each step. So:

- 0 < lr < 1   converges
- lr = 0.5     converges in a single step (1 - 2*lr = 0)
- lr >= 1      does not converge
- lr > 1       diverges in exact arithmetic

`run_gd` measures what actually happens instead of relying on that analysis.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

X_STAR = 2.0
F_STAR = X_STAR * X_STAR - 4.0 * X_STAR + 5.0  # 1.0

DEFAULT_TOL = 1e-6
DEFAULT_MAX_ITERS = 1000
DIVERGENCE_BOUND = 1e12


def f(x: float) -> float:
    """The known function."""
    return x * x - 4.0 * x + 5.0


def grad(x: float) -> float:
    """f'(x), derived by hand. `verify.py` checks it against finite differences."""
    return 2.0 * x - 4.0


@dataclass(frozen=True)
class Run:
    lr: float
    converged: bool
    diverged: bool
    iterations_to_converge: int | None
    steps_run: int
    final_x: float
    final_loss: float
    xs: list[float] = field(default_factory=list)
    history: list[float] = field(default_factory=list)

    @property
    def status(self) -> str:
        if self.converged:
            return "converged"
        if self.diverged:
            return "diverged"
        return "not converged"


def run_gd(
    lr: float,
    start: float = 0.0,
    tol: float = DEFAULT_TOL,
    max_iters: int = DEFAULT_MAX_ITERS,
) -> Run:
    """Run gradient descent with learning rate `lr` from `start`. Measure; do not assume."""
    if lr < 0:
        raise ValueError("learning rate must be >= 0")
    if tol <= 0:
        raise ValueError("tol must be > 0")
    if max_iters < 1:
        raise ValueError("max_iters must be >= 1")

    x = start
    xs = [x]
    history = [f(x)]
    converged = abs(x - X_STAR) < tol
    diverged = False
    steps_run = 0

    while not converged and steps_run < max_iters:
        x = x - lr * grad(x)
        steps_run += 1
        value = f(x)
        xs.append(x)
        history.append(value)

        if not math.isfinite(value) or abs(value) > DIVERGENCE_BOUND:
            diverged = True
            break

        if abs(x - X_STAR) < tol:
            converged = True

    return Run(
        lr=lr,
        converged=converged,
        diverged=diverged,
        iterations_to_converge=steps_run if converged else None,
        steps_run=steps_run,
        final_x=x,
        final_loss=f(x) if math.isfinite(f(x)) else math.inf,
        xs=xs,
        history=history,
    )


def numeric_grad(x: float, h: float = 1e-5) -> float:
    """Central finite difference, used to check `grad` rather than trust it."""
    return (f(x + h) - f(x - h)) / (2.0 * h)
