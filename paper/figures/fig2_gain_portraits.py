#!/usr/bin/env python3
"""Figure 2 plots complex-time phase portraits of the scalar regulator gain and prints the Section V accuracy summary."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import newton

from collocation import Gauss
from output import save
from phase_portrait import paint
from scalar_regulator import conjugate_points, exact_gain, polynomial_gain, rational_chart, shooting_gain
from style import INK, PAGE_WIDTH, RC, STROKE

STAGES = 12
REAL, IMAGINARY = (-.25, 1.25), (-.62, .62)
PIXELS = 600
HEIGHT = 116.377 / 72
MARGINS = dict(left=.058, right=.995, bottom=21.4907 / 116.377, top=104.1755 / 116.377, wspace=.08)
TIGHT = RC | {"axes.labelpad": 2, "xtick.major.pad": 2.4, "ytick.major.pad": 2.4}


def draw(ax, gain, nodes):
    real = np.linspace(*REAL, PIXELS)
    imaginary = np.linspace(*IMAGINARY, int(PIXELS * np.ptp(IMAGINARY) / np.ptp(REAL)))
    ax.imshow(paint(gain(real[None, :] + 1j * imaginary[:, None])), extent=(*REAL, *IMAGINARY), origin="lower",
              interpolation="bilinear", aspect="equal", zorder=1)
    ax.plot((0, 1), (0, 0), color=INK, linewidth=STROKE.reference, zorder=3)
    ax.plot(nodes, 0 * nodes, "o", color=INK, markerfacecolor="white", markersize=2.4, markeredgewidth=.6, zorder=4)
    points = conjugate_points()
    ax.plot(points.real, points.imag, "o", color=INK, markerfacecolor="none", markersize=4.2, markeredgewidth=.7,
            zorder=4)
    ax.set(xlim=REAL, ylim=IMAGINARY, xticks=(0, .5, 1), yticks=(-.5, 0, .5), xlabel=r"$\operatorname{Re} c$")
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(.6)


def print_errors():
    c = np.linspace(0, 1, 20001)
    print("largest gain error on [0, 1] and error of the pole nearest to the horizon")
    for stages in (12, 24):
        gauss = Gauss.of(stages)
        chart, denominator = rational_chart(gauss)
        errors = [np.abs(gain(c) - exact_gain(c)).max() for gain in (chart, polynomial_gain(gauss),
                                                                    shooting_gain(stages))]
        pole = conjugate_points()[0]
        print(f"s = {stages}: SRE {errors[0]:.1e}, polynomial {errors[1]:.1e}, Euler shooting {errors[2]:.1e}, "
              f"SRE's pole {abs(newton(denominator, pole, tol=1e-15) - pole):.1e}")


def main():
    gauss = Gauss.of(STAGES)
    panels = (("Exact HJB gain", exact_gain, np.array([])),
              ("SRE rational chart", rational_chart(gauss)[0], gauss.nodes),
              ("Polynomial interpolant", polynomial_gain(gauss), gauss.nodes),
              ("Multiple shooting", shooting_gain(STAGES), np.arange(STAGES) / STAGES))
    with plt.rc_context(TIGHT):
        figure, axes = plt.subplots(1, 4, figsize=(PAGE_WIDTH, HEIGHT), sharey=True)
        figure.subplots_adjust(**MARGINS)
        for letter, ax, (title, gain, nodes) in zip("abcd", axes, panels):
            draw(ax, gain, nodes)
            ax.set_title(f"({letter})  {title}", loc="left")
        axes[0].set_ylabel(r"$\operatorname{Im} c$")
        save(figure, "fig2_gain_portraits")
    print_errors()


if __name__ == "__main__":
    main()
