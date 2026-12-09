"""Reproduce every measured number in the README.

    python verify.py

Checks the hand-derived gradient against finite differences, checks the known
minimum, then re-runs the full sweep and asserts the reported iteration counts,
statuses and boundary conditions. Prints PASS or lists what broke.
"""

from __future__ import annotations

import math

from gradient_descent import (
    F_STAR,
    X_STAR,
    f,
    grad,
    numeric_grad,
    run_gd,
)

failures: list[str] = []


def check(label: str, condition: bool, detail: str = "") -> None:
    if condition:
        print(f"  ok  {label}")
    else:
        failures.append(f"{label} {detail}".strip())
        print(f"  BAD {label} {detail}")


def main() -> int:
    print("Calculus checks")
    check("F_STAR == 1", F_STAR == 1.0, f"F_STAR={F_STAR}")
    check("f(X_STAR) == F_STAR", f(X_STAR) == F_STAR, f"f(2)={f(2.0)}")
    check("grad(X_STAR) == 0", grad(X_STAR) == 0.0, f"grad(2)={grad(2.0)}")
    check("f(0) == 5", f(0.0) == 5.0, f"f(0)={f(0.0)}")
    check("f'(x) matches numeric at x=0.3",
          abs(grad(0.3) - numeric_grad(0.3)) < 1e-4,
          f"grad={grad(0.3):.8f} numeric={numeric_grad(0.3):.8f}")
    check("f'(x) matches numeric at x=1.7",
          abs(grad(1.7) - numeric_grad(1.7)) < 1e-4,
          f"grad={grad(1.7):.8f} numeric={numeric_grad(1.7):.8f}")

    print("\nMeasured sweep (tol=1e-6, start=0.0, max_iters=1000)")

    half = run_gd(0.5)
    check("lr=0.5 converges", half.converged and not half.diverged)
    check("lr=0.5 converges in 1 iteration", half.iterations_to_converge == 1,
          f"iters={half.iterations_to_converge}")
    check("lr=0.5 lands on x*", abs(half.final_x - X_STAR) < 1e-6, f"x={half.final_x}")
    check("lr=0.5 final loss == F_STAR", abs(half.final_loss - F_STAR) < 1e-9,
          f"loss={half.final_loss}")

    slow = run_gd(0.1)
    check("lr=0.1 converges in 66 iterations", slow.iterations_to_converge == 66,
          f"iters={slow.iterations_to_converge}")

    gentle = run_gd(0.05)
    check("lr=0.05 converges in 138 iterations", gentle.iterations_to_converge == 138,
          f"iters={gentle.iterations_to_converge}")

    brisk = run_gd(0.9)
    check("lr=0.9 converges in 66 iterations", brisk.iterations_to_converge == 66,
          f"iters={brisk.iterations_to_converge}")

    check("lr=0.1 and lr=0.9 take equally long",
          slow.iterations_to_converge == brisk.iterations_to_converge)

    boundary = run_gd(1.0)
    check("lr=1.0 does not converge", not boundary.converged)
    check("lr=1.0 does not diverge to infinity", not boundary.diverged)
    check("lr=1.0 oscillates without settling", boundary.final_loss > F_STAR + 1e-9,
          f"loss={boundary.final_loss}")

    over = run_gd(1.1)
    check("lr=1.1 flagged diverged", over.diverged and not over.converged)

    inside = run_gd(0.95)
    check("lr=0.95 still converges", inside.converged and not inside.diverged,
          f"iters={inside.iterations_to_converge}")

    print("\nSummary")
    if failures:
        print("FAIL")
        for failure in failures:
            print(f"  {failure}")
        return 1

    print("PASS")
    print(
        "\nHeadline: on f(x)=x^2-4x+5, learning rate lr=0.5 reaches the exact "
        "minimum in 1 iteration; lr=0.1 in 66; lr=0.9 in 66; lr=1.1 diverges."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
