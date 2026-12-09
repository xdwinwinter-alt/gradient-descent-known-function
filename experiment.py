"""Run every learning rate, print the table, draw the loss curves.

    python experiment.py

Writes `results.json` and `loss_curves.svg` next to this file. Every number in
the README comes from this output.
"""

from __future__ import annotations

import json
import math
from html import escape
from pathlib import Path

from gradient_descent import F_STAR, Run, run_gd

BASE = Path(__file__).parent

# Spans too slow, just right, boundary, and diverging.
RATES = [0.05, 0.1, 0.5, 0.9, 1.0, 1.1]

INK = "#111827"
MUTED = "#6b7280"
ACCENT = "#2563eb"
GRID = "#d1d5db"
SERIES_COLOURS = ["#2563eb", "#059669", "#d97706", "#7c3aed", "#dc2626"]


def table(rows: list[Run]) -> str:
    lines = [
        f"{'lr':>5s}  {'status':>13s}  {'iters':>6s}  {'final x':>12s}  {'final loss':>12s}",
        "-" * 56,
    ]
    for run in rows:
        iters = "" if run.iterations_to_converge is None else str(run.iterations_to_converge)
        final_x = f"{run.final_x:.6f}" if math.isfinite(run.final_x) else str(run.final_x)
        final_loss = f"{run.final_loss:.6f}" if math.isfinite(run.final_loss) else str(run.final_loss)
        lines.append(
            f"{run.lr:5.2f}  {run.status:>13s}  {iters:>6s}  {final_x:>12s}  {final_loss:>12s}"
        )
    return "\n".join(lines)


def results_json(rows: list[Run]) -> list[dict]:
    return [
        {
            "lr": run.lr,
            "status": run.status,
            "iterations_to_converge": run.iterations_to_converge,
            "steps_run": run.steps_run,
            "final_x": run.final_x if math.isfinite(run.final_x) else None,
            "final_loss": run.final_loss if math.isfinite(run.final_loss) else None,
        }
        for run in rows
    ]


def headline(rows: list[Run]) -> str:
    converged = [run for run in rows if run.converged]
    fastest = min(converged, key=lambda run: run.iterations_to_converge or 0) if converged else None
    slowest = max(converged, key=lambda run: run.iterations_to_converge or 0) if converged else None
    diverged = [run for run in rows if run.diverged]

    parts: list[str] = []
    if fastest:
        parts.append(
            f"fastest: lr={fastest.lr} in {fastest.iterations_to_converge} iteration(s)"
        )
    if slowest:
        parts.append(
            f"slowest converging: lr={slowest.lr} in {slowest.iterations_to_converge}"
        )
    if diverged:
        parts.append("diverging: " + ", ".join(f"lr={run.lr}" for run in diverged))
    return "; ".join(parts)


def write_svg_loss_curves(rows: list[Run], path: Path) -> None:
    """Log-scale loss reduction for the converging runs. Hand-written SVG; no matplotlib."""
    WIDTH, HEIGHT = 800, 480
    PAD_LEFT, PAD_RIGHT, PAD_TOP, PAD_BOTTOM = 64, 120, 24, 48
    inner_w = WIDTH - PAD_LEFT - PAD_RIGHT
    inner_h = HEIGHT - PAD_TOP - PAD_BOTTOM

    plotted = [run for run in rows if run.converged] or rows
    series = [
        [max(loss - F_STAR, 1e-12) for loss in run.history[: (run.iterations_to_converge or len(run.history)) + 1]]
        for run in plotted
    ]

    n_max = max(len(values) for values in series)
    log_lo, log_hi = -9.0, 1.0
    log_hi = max(log_hi, max(math.log10(max(values)) for values in series))
    log_hi = max(log_hi, 0.0)

    def px(i: int) -> float:
        return PAD_LEFT + inner_w * i / max(n_max - 1, 1)

    def py(value: float) -> float:
        log_value = math.log10(max(value, 1e-12))
        clamped = max(log_lo, min(log_hi, log_value))
        return PAD_TOP + inner_h * (1.0 - (clamped - log_lo) / (log_hi - log_lo))

    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" '
        f'viewBox="0 0 {WIDTH} {HEIGHT}" font-family="Segoe UI, sans-serif">',
        f'<rect width="{WIDTH}" height="{HEIGHT}" fill="white"/>',
        f'<text x="{PAD_LEFT}" y="16" font-size="13" fill="{INK}" font-weight="bold">'
        "Loss reduction  f(x) - f(x*)  per iteration, log scale</text>",
    ]

    # Gridlines at powers of ten.
    decade = int(log_lo)
    while decade <= log_hi:
        y = py(10.0**decade)
        svg.append(
            f'<line x1="{PAD_LEFT}" y1="{y:.1f}" x2="{PAD_LEFT + inner_w}" y2="{y:.1f}" '
            f'stroke="{GRID}" stroke-width="1"/>'
        )
        svg.append(
            f'<text x="{PAD_LEFT - 8}" y="{y + 4:.1f}" font-size="10" fill="{MUTED}" '
            f'text-anchor="end">1e{decade}</text>'
        )
        decade += 1

    svg.append(
        f'<line x1="{PAD_LEFT}" y1="{PAD_TOP + inner_h}" x2="{PAD_LEFT + inner_w}" '
        f'y2="{PAD_TOP + inner_h}" stroke="{MUTED}"/>'
    )
    svg.append(
        f'<line x1="{PAD_LEFT}" y1="{PAD_TOP}" x2="{PAD_LEFT}" y2="{PAD_TOP + inner_h}" '
        f'stroke="{MUTED}"/>'
    )
    svg.append(
        f'<text x="{PAD_LEFT + inner_w / 2:.1f}" y="{HEIGHT - 12}" font-size="11" '
        f'fill="{MUTED}" text-anchor="middle">iteration</text>'
    )

    for tick in range(0, n_max + 1, max(1, n_max // 5)):
        x = px(tick)
        svg.append(
            f'<text x="{x:.1f}" y="{PAD_TOP + inner_h + 18}" font-size="10" '
            f'fill="{MUTED}" text-anchor="middle">{tick}</text>'
        )

    legend_y = PAD_TOP + 6
    for idx, (run, values) in enumerate(zip(plotted, series)):
        colour = SERIES_COLOURS[idx % len(SERIES_COLOURS)]
        points = " ".join(f"{px(i):.1f},{py(value):.1f}" for i, value in enumerate(values))
        svg.append(
            f'<polyline points="{points}" fill="none" stroke="{colour}" stroke-width="2"/>'
        )
        svg.append(
            f'<circle cx="{px(len(values) - 1):.1f}" cy="{py(values[-1]):.1f}" r="3" fill="{colour}"/>'
        )
        svg.append(
            f'<rect x="{PAD_LEFT + inner_w + 12}" y="{legend_y - 8}" width="10" height="10" fill="{colour}"/>'
        )
        svg.append(
            f'<text x="{PAD_LEFT + inner_w + 28}" y="{legend_y + 1}" font-size="11" '
            f'fill="{INK}">{escape(f"lr={run.lr}")}</text>'
        )
        svg.append(
            f'<text x="{PAD_LEFT + inner_w + 28}" y="{legend_y + 15}" font-size="9" '
            f'fill="{MUTED}">{run.iterations_to_converge} iters</text>'
        )
        legend_y += 34

    svg.append("</svg>")
    path.write_text("\n".join(svg), encoding="utf-8")


def run_experiment(output_dir: Path = BASE) -> list[Run]:
    rows = [run_gd(lr) for lr in RATES]

    print(f"known function: f(x) = x^2 - 4x + 5,  minimum at x*=2, f(x*)=1")
    print(f"tol={1e-6}, start=0.0, max_iters=1000\n")
    print(table(rows))
    print("\n" + headline(rows))

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(
        json.dumps(results_json(rows), indent=2), encoding="utf-8"
    )
    write_svg_loss_curves(rows, output_dir / "loss_curves.svg")
    return rows


if __name__ == "__main__":
    run_experiment()
