#!/usr/bin/env python3
"""Figure 3 plots solve time, relative objective error, and per-QP Krylov steps on the 775.6-revolution orbital transfer."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patheffects import withStroke
import numpy as np

from output import save
from recorded import birkhoff_solves, cgpops_solves, reference_objective, sre_solves
from style import BIRKHOFF, CGPOPS, GRID, INK, MUTED, RC, SRE

CANVAS = (515.52, 141.84)
PANELS = ((35.1, 161.5), (223, 126), (388, 119.5))
PANEL_BOTTOM, PANEL_HEIGHT = 31.17, 92.71
LEFT, RIGHT, KRYLOV_LEFT = 184, 7e6, 1310
COARSEST_GLOBAL = 256
SPEEDUP_STAGES = 2**16
FIRST_ZERO_KRYLOV = 881_744

FIGURE_RC = RC | {
    "font.size": 6.9, "axes.labelsize": 7.8, "axes.linewidth": .75, "xtick.labelsize": "medium",
    "ytick.labelsize": "medium", "axes.labelpad": 4, "xtick.major.size": 3, "ytick.major.size": 3,
    "xtick.major.pad": 3.5, "ytick.major.pad": 3.5, "xtick.major.width": .7, "ytick.major.width": .7,
    "xtick.minor.width": .55, "ytick.minor.width": .55, "axes.axisbelow": "line", "lines.solid_capstyle": "projecting",
}
LINES = {
    "sre": dict(marker="o", color=SRE, ms=1.9, mew=0, lw=.9),
    "birkhoff": dict(marker="s", color=BIRKHOFF, mfc="white", mew=1, ms=3.9, lw=1.4),
    "stock": dict(marker="D", color=CGPOPS, mfc="white", mew=1, ms=3.5, lw=1.4),
    "global": dict(marker="^", color=CGPOPS, mfc="white", mew=1, ms=4, lw=1.4, ls=(0, (2.6, 1.3))),
}


def panels():
    figure = plt.figure(figsize=tuple(length / 72 for length in CANVAS))
    axes = [figure.add_axes((left / CANVAS[0], PANEL_BOTTOM / CANVAS[1], width / CANVAS[0], PANEL_HEIGHT / CANVAS[1]))
            for left, width in PANELS]
    # Panel (b) sits one point lower so the superscript star in J^* aligns visually with panels (a) and (c).
    titles = (("(a)  Wall time (776-rev. orbital transfer)", 3.1), (r"(b)  Relative error in $J^\star$", 2.1),
              ("(c)  Krylov steps (Theorem 5)", 3.1))
    for ax, (title, rise) in zip(axes, titles):
        ax.set_xscale("log")
        ax.set_xlim(KRYLOV_LEFT if ax is axes[2] else LEFT, RIGHT)
        ax.set_xlabel(r"Stages $s$", labelpad=2)
        ax.grid(axis="y", lw=.45, ls=":", color=GRID, alpha=.6)
        ax.annotate(title, (0, 1), xycoords="axes fraction", xytext=(0, rise), textcoords="offset points",
                    fontsize=7.9, fontweight="bold", va="baseline")
    return figure, axes


def name(ax, x, y, first, second, color, ha="left"):
    halo = [withStroke(linewidth=1.8, foreground="white")]
    ax.text(x, y, first, color=color, fontsize=6.8, fontweight="bold", ha=ha, va="baseline", path_effects=halo,
            zorder=6)
    ax.annotate(second, (x, y), xytext=(0, -7.1), textcoords="offset points", color=color, fontsize=6.8, ha=ha,
                va="baseline", path_effects=halo, zorder=6)


def draw_times(ax, solves):
    ax.set_ylabel("Solve time [s]", labelpad=3)
    ax.set_yscale("log")
    ax.set_ylim(.025, 4470)
    for solver in ("birkhoff", "stock", "global", "sre"):
        ax.plot([solve.stages for solve in solves[solver]], [solve.seconds for solve in solves[solver]],
                **LINES[solver])
    ax.plot([2**18, 2**22], [.193, 3.088], ls=":", lw=.8, color=MUTED)
    ax.text(1.75e6, .33, r"$\mathcal{O}(s)$", color=MUTED, fontsize=6.6)
    name(ax, 3.6e5, 1350, "Birkhoff", "pseudospectral", BIRKHOFF)
    name(ax, 210, 1350, "CGPOPS", "global", CGPOPS)
    name(ax, 3.5e3, 16, "CGPOPS", "multi-interval", CGPOPS)
    name(ax, 4.6e6, 15, "SRE (ours)", "", SRE, "right")
    slow, fast = (next(solve.seconds for solve in solves[solver] if solve.stages == SPEEDUP_STAGES)
                  for solver in ("birkhoff", "sre"))
    ax.annotate("", xy=(SPEEDUP_STAGES, slow * .82), xytext=(SPEEDUP_STAGES, fast * 1.2),
                arrowprops=dict(arrowstyle="<->", mutation_scale=7, color=MUTED, lw=.75, shrinkA=0, shrinkB=0))
    name(ax, 8.0e4, 4.5, f"{float(f'{slow / fast:.3g}'):,.0f}×", "faster", INK)


def draw_errors(ax, solves):
    reference = reference_objective()
    ax.set_yscale("log")
    ax.set_ylim(1.2e-10, 6)
    ax.set_yticks([1, 1e-3, 1e-6, 1e-9])
    ax.tick_params(axis="y", which="minor", length=0)
    for solver, order in (("stock", 2), ("global", 2), ("birkhoff", 2), ("sre", 4)):
        ax.plot([solve.stages for solve in solves[solver]],
                [abs(solve.objective - reference) / reference for solve in solves[solver]], zorder=order,
                **LINES[solver])
    name(ax, 1.7e3, .62, "CGPOPS", "global", CGPOPS)
    name(ax, 1.05e4, 1.5e-3, "CGPOPS", "multi-interval", CGPOPS)
    name(ax, 1.25e5, 9e-8, "Birkhoff", "pseudospectral", BIRKHOFF)
    name(ax, 1.35e4, 1.4e-9, "SRE (ours)", "", SRE)


def draw_krylov_steps(ax, solves):
    ax.set_ylabel(r"Steps per QP (tol. $10^{-7}$)", labelpad=2)
    ax.set_yscale("symlog", linthresh=1, linscale=.95)
    ax.set_ylim(-.12, 256.2)
    ticks = [0, 1, 2, 5, 10, 20, 50, 100, 200]
    ax.set_yticks(ticks, labels=ticks)
    stages = [solve.stages for solve in solves]
    ax.fill_between(stages, [min(solve.krylov_steps) for solve in solves], [max(solve.krylov_steps) for solve in solves],
                    fc=SRE, alpha=.13, lw=0)
    ax.axhline(0, color=INK, lw=.45, alpha=.6)
    ax.plot(stages, [np.mean(solve.krylov_steps) for solve in solves], **LINES["sre"])
    assert all(max(solve.krylov_steps) == 0 for solve in solves if solve.stages >= FIRST_ZERO_KRYLOV)
    ax.annotate("All QPs take 0\n" + rf"$(s\geq {FIRST_ZERO_KRYLOV:,})$".replace(",", "{,}"),
                xy=(FIRST_ZERO_KRYLOV, 0), xytext=(1.0e5, 9), color=SRE, fontsize=6.7, fontweight="bold",
                arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=-.12", color=SRE, shrinkA=3, shrinkB=4,
                                lw=.75))


def main():
    solves = {"sre": sre_solves(), "birkhoff": birkhoff_solves(), "stock": cgpops_solves("stock"),
              "global": [solve for solve in cgpops_solves("global") if solve.stages >= COARSEST_GLOBAL]}
    with plt.rc_context(FIGURE_RC):
        figure, (times, errors, steps) = panels()
        draw_times(times, solves)
        draw_errors(errors, solves)
        draw_krylov_steps(steps, solves["sre"])
        save(figure, "fig3_orbit_scaling")


if __name__ == "__main__":
    main()
