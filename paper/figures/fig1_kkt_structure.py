#!/usr/bin/env python3
"""Figure 1 compares the dense temporal KKT matrix (4) with its degree-ordered modal transform (14)."""

from dataclasses import replace

import matplotlib
matplotlib.use("Agg")
from matplotlib.collections import PolyCollection
from matplotlib.patches import FancyArrowPatch
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox
import numpy as np

from collocation import Gauss, TimeInvariantSubproblem
from output import save
from style import COLUMN_WIDTH, GRID, INDIGO, INK, MUTED, RC, SIZE, SLATE, SRE, TEAL, wash

STAGES = 8
ZOOM = (2, 3)
POINT = 1 / 72.27
HEIGHT = 49 * POINT
MARGIN = 1.2 * POINT
GLYPH = 39 * POINT
ARROW_GAP, ARROW_CLEARANCE = 30 * POINT, 5 * POINT
RAY_GAP, KEY_GAP, SYMBOL_GAP = 26 * POINT, 10 * POINT, 2.2 * POINT
NUMBER_DROP = 7 * POINT
RAY, WINDOW, PARTITION, BRACKET, ARROW = .35, .45, .4, .6, .85
SERIF, PAD = .07, .035
# Below LEAST_GAP thin white gutters rasterize unevenly, so abutting tiles draw a thin same-color stroke to seal hairline seams.
TILE_GAP = .14
LEAST_GAP, SEAM = .5 * POINT, .2
DECADES, FAINTEST = 3, .22
ROUND_OFF = 1e-12
TERMS = ((r"$Q,\,R$", SRE), (r"$Q_f$", TEAL), (r"$A,\,B$", SLATE), (r"$I_n$", INDIGO))


def split_by_term(problem, assemble):
    unweighted = replace(problem, terminal=0 * problem.terminal)
    static = replace(unweighted, a=0 * problem.a, b=0 * problem.b)
    identity = assemble(replace(static, q=0 * problem.q, r=0 * problem.r))
    running, integration = assemble(static), assemble(unweighted)
    return np.stack((running - identity, assemble(problem) - integration, integration - running, identity))


def draw_tiles(ax, x, top, pitch, parts, largest):
    magnitudes = np.abs(parts)
    writes = magnitudes > ROUND_OFF * largest[:, None, None]
    abutting = TILE_GAP * pitch < LEAST_GAP
    inner = pitch if abutting else pitch * (1 - TILE_GAP)
    polygons, colors = [], []
    for row, column in zip(*np.nonzero(writes.any(0))):
        left = x + column * pitch + (pitch - inner) / 2
        bottom = top - (row + 1) * pitch + (pitch - inner) / 2
        corners = np.array(((left, bottom), (left + inner, bottom), (left + inner, bottom + inner),
                            (left, bottom + inner)))
        writers = np.flatnonzero(writes[:, row, column])
        shapes = (corners,) if len(writers) == 1 else (corners[[0, 2, 3]], corners[[0, 1, 2]])
        for shape, term in zip(shapes, writers):
            level = np.clip(1 + np.log10(magnitudes[term, row, column] / largest[term]) / DECADES, 0, 1)
            polygons.append(shape)
            colors.append(wash(wash(TERMS[term][1]), 1 - FAINTEST - (1 - FAINTEST) * level))
    ax.add_collection(PolyCollection(polygons, facecolors=colors, edgecolors=colors if abutting else "none",
                                     linewidths=SEAM if abutting else 0, zorder=2))


def draw_brackets(ax, x, y, width, height):
    serif, pad = SERIF * height, PAD * height
    for edge, sign in ((x - pad, 1), (x + width + pad, -1)):
        ax.plot((edge + sign * serif, edge, edge, edge + sign * serif), (y + height, y + height, y, y), color=INK,
                linewidth=BRACKET, solid_capstyle="butt", solid_joinstyle="miter", zorder=3)


def write(ax, x, y, string, size, ha="center", va="baseline"):
    return ax.text(x, y, string, fontsize=size, color=INK, ha=ha, va=va)


def draw_transform(ax, start, end, y):
    ax.add_patch(FancyArrowPatch((start, y), (end, y), arrowstyle="-|>", mutation_scale=6.5, linewidth=ARROW, color=INK,
                                 shrinkA=0, shrinkB=0, capstyle="round", joinstyle="round", zorder=4))
    write(ax, (start + end) / 2, y + ARROW_CLEARANCE / 2, r"$\mathcal{W}$", SIZE.label)


def draw_magnification(ax, x, x_source, pitch, parts, largest, problem):
    block, primal = 2 * problem.n + problem.m, problem.n + problem.m
    rows, columns = (block * blocks for blocks in ZOOM)
    height, top = HEIGHT - 2 * MARGIN, HEIGHT - MARGIN
    zoomed = height / rows
    draw_tiles(ax, x, top, zoomed, parts[:, :rows, :columns], largest)
    draw_brackets(ax, x, MARGIN, columns * zoomed, height)
    ax.add_patch(plt.Rectangle((x_source, top - rows * pitch), columns * pitch, rows * pitch, fill=False, edgecolor=INK,
                               linewidth=WINDOW, zorder=4))
    for source, target in ((top, top), (top - rows * pitch, MARGIN)):
        ax.plot((x_source + columns * pitch, x - PAD * height), (source, target), color=MUTED, linewidth=RAY, zorder=1)
    for column in range(block, columns, block):
        ax.plot((x + column * zoomed,) * 2, (MARGIN, top), color=GRID, linewidth=PARTITION, zorder=1)
    for row in range(block, rows, block):
        ax.plot((x, x + columns * zoomed), (top - row * zoomed,) * 2, color=GRID, linewidth=PARTITION, zorder=1)
    for row, column in ((0, 0), (0, 1), (1, 0), (1, 1), (1, 2)):
        k = max(row, column)
        symbol = rf"$\Gamma_{k}$" if row == column else rf"$M_{k}^{{\top}}$" if column > row else rf"$M_{k}$"
        cell = primal + problem.n / 2 if row == column else primal / 2
        write(ax, x + (block * column + cell) * zoomed, top - (block * row + cell) * zoomed, symbol, SIZE.small,
              va="center_baseline")
    return zoomed


def draw_key(ax, x, swatch):
    labels = []
    for index, (symbol, color) in enumerate(TERMS):
        y = HEIGHT - MARGIN - (index + .5) * (HEIGHT - 2 * MARGIN) / len(TERMS)
        ax.add_patch(plt.Rectangle((x, y - swatch / 2), swatch, swatch, facecolor=wash(color), edgecolor="none"))
        labels.append(write(ax, x + swatch + SYMBOL_GAP, y, symbol, SIZE.legend, ha="left", va="center_baseline"))
    return labels


def crop(figure, ax, labels, top):
    renderer = figure.canvas.get_renderer()
    stroke = renderer.points_to_pixels(BRACKET / 2) / figure.dpi
    extent = Bbox.union([label.get_window_extent(renderer) for label in labels]).transformed(ax.transData.inverted())
    left, right = -PAD * GLYPH - stroke, extent.x1
    lower, upper = min(extent.y0, MARGIN - stroke), top + stroke
    figure.set_size_inches(right - left, upper - lower)
    ax.set(xlim=(left, right), ylim=(lower, upper))


def main():
    problem = TimeInvariantSubproblem(Gauss.of(STAGES), horizon=1.0, a=np.array([[-.6]]), b=np.array([[1.0]]),
                                      q=np.array([[1.0]]), r=np.array([[.49]]), terminal=np.array([[2.0]]))
    nodal = split_by_term(problem, TimeInvariantSubproblem.nodal_kkt)
    modal = split_by_term(problem, TimeInvariantSubproblem.modal_kkt)
    largest = np.abs(modal).max(axis=(1, 2))
    with plt.rc_context(RC):
        figure = plt.figure(figsize=(COLUMN_WIDTH, HEIGHT))
        ax = figure.add_axes((0, 0, 1, 1), xlim=(0, COLUMN_WIDTH), ylim=(0, HEIGHT))
        ax.axis("off")
        top, bottom = HEIGHT - MARGIN, HEIGHT - MARGIN - GLYPH
        pitch, x_modal = GLYPH / nodal.shape[1], GLYPH + ARROW_GAP
        labels = []
        for x, parts, number in ((0, nodal, "(4)"), (x_modal, modal, "(14)")):
            draw_tiles(ax, x, top, pitch, parts, np.abs(parts).max(axis=(1, 2)))
            draw_brackets(ax, x, bottom, GLYPH, GLYPH)
            labels.append(write(ax, x + GLYPH / 2, bottom - NUMBER_DROP, number, SIZE.legend))
        draw_transform(ax, GLYPH + ARROW_CLEARANCE, x_modal - ARROW_CLEARANCE, bottom + GLYPH / 2)
        x_zoom = x_modal + GLYPH + RAY_GAP
        zoomed = draw_magnification(ax, x_zoom, x_modal, pitch, modal, largest, problem)
        width = ZOOM[1] * (2 * problem.n + problem.m) * zoomed
        labels += draw_key(ax, x_zoom + width + KEY_GAP, zoomed * (1 - TILE_GAP))
        crop(figure, ax, labels, top)
        save(figure, "fig1_kkt_structure")


if __name__ == "__main__":
    main()
