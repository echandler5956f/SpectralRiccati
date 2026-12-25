from types import SimpleNamespace

from matplotlib.colors import LinearSegmentedColormap, to_rgb

INK, MUTED, GRID = "#211B20", "#50494D", "#B3ADB0"
SRE, ACADOS, CROCODDYL = "#A32F46", "#B37B19", "#226FA0"
BIRKHOFF, CGPOPS = "#226FA0", "#B8741A"
INDIGO, SLATE, TEAL, GOLD = "#3E3C76", "#326F98", "#3A988F", "#C18A26"

SIZE = SimpleNamespace(label=8, tick=7.2, title=8.5, legend=7, column_legend=6.7, annotation=6.6, small=6)
STROKE = SimpleNamespace(data=1.5, reference=.8, marker=3.7, marker_edge=.85)
COLUMN_WIDTH, PAGE_WIDTH = 3.45, 7.16

RC = {
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": SIZE.label,
    "axes.labelsize": SIZE.label, "axes.titlesize": SIZE.title, "axes.titleweight": "bold",
    "axes.titlepad": 3.5, "axes.labelpad": 3, "xtick.labelsize": SIZE.tick, "ytick.labelsize": SIZE.tick,
    "legend.fontsize": SIZE.legend, "legend.frameon": False, "legend.handlelength": 2, "legend.handletextpad": .45,
    "legend.columnspacing": 1.15, "legend.labelspacing": .35,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.linewidth": .8, "xtick.major.width": .75, "ytick.major.width": .75,
    "xtick.major.size": 3.5, "ytick.major.size": 3.5, "xtick.major.pad": 2.5, "ytick.major.pad": 2.5,
    "xtick.direction": "in", "ytick.direction": "in", "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": .45, "grid.alpha": .45, "grid.linestyle": ":",
    "lines.linewidth": STROKE.data, "lines.markersize": STROKE.marker,
    "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round", "pdf.fonttype": 42, "savefig.dpi": 300,
}

WASH = .18


def wash(color, amount=WASH):
    return tuple(1 - (1 - amount) * (1 - channel) for channel in to_rgb(color))


def phase_map():
    cycle = (SRE, GOLD, TEAL, SLATE, INDIGO, SRE)
    return LinearSegmentedColormap.from_list("gain_phase", [wash(color) for color in cycle])
