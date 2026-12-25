#!/usr/bin/env python3
"""Figure 4 plots closed-loop 3D tracking error against median MPC solve time on the 1 kHz quadrotor benchmark."""

from math import sqrt

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

from output import save
from recorded import flights
from style import ACADOS, COLUMN_WIDTH, CROCODDYL, MUTED, RC, SIZE, SRE, STROKE

HEIGHT, LEFT, RIGHT, TOP, BOTTOM = 2.16, .53, .12, .34, .36
SLOWEST_MS = 5.70
GAP = 3
SOLVERS = {
    "acados": ("Acados GL4\nzero-order hold", ACADOS, "s", "--"),
    "crocoddyl": ("Crocoddyl RK4\nquadratic controls", CROCODDYL, "D", "-."),
    "sre": ("SRE (ours)", SRE, "o", "-"),
}
STAGE_LABELS = {
    16: (-5, 0, "right", "center"), 24: (7, 0, "left", "center"), 32: (7, 0, "left", "center"),
    48: (7, 0, "left", "center"), 64: (7, 0, "left", "center"), 96: (-5, 0, "right", "center"),
    128: (7, 0, "left", "center"),
}


def load(solver):
    points = {grid: (row["solve_ms_median"], row["position_m"]) for (name, grid), row in flights().items()
              if name == solver}
    return {resolution: point for resolution, point in points.items()
            if point[0] <= SLOWEST_MS and (solver != "sre" or resolution in STAGE_LABELS)}


def draw(ax, solver, points):
    label, color, marker, linestyle = SOLVERS[solver]
    curve = [points[resolution] for resolution in sorted(points)]
    if solver == "sre":
        ax.plot(*zip(*curve), color=color, linestyle=":", linewidth=STROKE.reference, alpha=.6, zorder=2)
        front = pareto_front(curve)
        ax.scatter(*zip(*(point for point in curve if point not in front)), s=14, marker=marker, facecolors="white",
                   edgecolors=color, linewidths=STROKE.marker_edge, alpha=.75, zorder=3)
        curve = front
    line, = ax.plot(*zip(*curve), color=color, linestyle=linestyle, marker=marker,
                    markeredgewidth=STROKE.marker_edge, markerfacecolor=color if solver == "sre" else "white",
                    zorder=4, label=label)
    return line


def pareto_front(points):
    front = []
    for point in sorted(points):
        if not front or point[1] < front[-1][1]:
            front.append(point)
    return front


def annotate(ax, series):
    labels = {}
    for stages, (dx, dy, ha, va) in STAGE_LABELS.items():
        labels[stages] = ax.annotate(f"$s={stages}$", series["sre"][stages], xytext=(dx, dy),
                                     textcoords="offset points", fontsize=SIZE.small, color=SRE, ha=ha, va=va)
    x, high = min(series["crocoddyl"].values(), key=lambda point: point[1])
    finest = max(series["sre"])
    low = series["sre"][finest][1]
    ax.figure.canvas.draw()
    end = labels[finest].get_window_extent().x1 + GAP * ax.figure.dpi / 72
    start = ax.transData.inverted().transform((end, 0))[0]
    ax.plot([start, x], [low, low], color=MUTED, linewidth=STROKE.reference, linestyle=":")
    ax.annotate("", (x, high), xytext=(x, low),
                arrowprops=dict(arrowstyle="<->", mutation_scale=8, color=MUTED, linewidth=STROKE.reference, shrinkA=0,
                                shrinkB=GAP))
    middle = (x, sqrt(high * low))
    ax.annotate(f"{float(f'{high / low:.3g}'):,.0f}×", middle, xytext=(-GAP, 0), textcoords="offset points",
                fontsize=SIZE.annotation, fontweight="bold", ha="right", va="bottom")
    ax.annotate("more accurate", middle, xytext=(-GAP, 0), textcoords="offset points", fontsize=SIZE.annotation,
                ha="right", va="top")


def main():
    with plt.rc_context(RC):
        figure, ax = plt.subplots(figsize=(COLUMN_WIDTH, HEIGHT))
        figure.subplots_adjust(left=LEFT / COLUMN_WIDTH, right=1 - RIGHT / COLUMN_WIDTH, bottom=BOTTOM / HEIGHT,
                               top=1 - TOP / HEIGHT)
        ax.grid(True, axis="y")
        series = {solver: load(solver) for solver in SOLVERS}
        lines = {solver: draw(ax, solver, points) for solver, points in series.items()}
        errors = [error for points in series.values() for _, error in points.values()]
        ax.set_yscale("log")
        ax.set_xlim(0, SLOWEST_MS)
        ax.xaxis.set_major_locator(MultipleLocator(1))
        ax.set_ylim(min(errors) * .08, max(errors) * 6)
        ax.set_xlabel("Median solve time [ms]")
        ax.set_ylabel("Position RMSE [m]")
        annotate(ax, series)
        legend = figure.legend(handles=[lines[solver] for solver in ("sre", "acados", "crocoddyl")],
                               loc="upper center", ncol=3, bbox_to_anchor=(.55, 1), fontsize=SIZE.column_legend)
        legend.get_texts()[0].set_fontweight("bold")
        save(figure, "fig4_quadrotor_pareto")


if __name__ == "__main__":
    main()
