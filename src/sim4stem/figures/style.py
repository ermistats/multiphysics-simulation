# © 2026 Ermis Tatsis. All rights reserved.
"""One look for every chart: dark surface, thin marks, text in text colours only."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

SURFACE, INK, QUIET, GRID = "#191919", "#efefef", "#9c9c9c", "#333333"
BLUE, ORANGE, AQUA, YELLOW = "#338ced", "#e76624", "#00a888", "#d28e05"      # fixed order, checked for colour blindness

BLUES = LinearSegmentedColormap.from_list("speed", ["#0e3d7e", "#1b64be", "#338ced", "#84b9f3", "#e8f3ff"])
CACHE = Path("out")            # runs that a picture was drawn from; git ignores it

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "figure.dpi": 160,
    "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 9.5, "text.color": INK,
    "axes.edgecolor": GRID, "axes.labelcolor": QUIET, "axes.titlecolor": INK, "axes.titlesize": 10.5,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 9, "axes.grid": True, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.color": QUIET, "ytick.color": QUIET, "xtick.major.size": 0, "ytick.major.size": 0,
    "lines.linewidth": 1.9, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
    "legend.frameon": False, "legend.labelcolor": INK, "legend.fontsize": 9.5,
})


def head(figure, title, text):
    """A title and one line under it, at the left edge."""
    inch = 1 / figure.get_figheight()
    figure.text(0.03, 1 - 0.22 * inch, title, fontsize=15, fontweight="bold", va="top")
    figure.text(0.03, 1 - 0.55 * inch, text, fontsize=9.5, color=QUIET, va="top")


def save(figure, path):
    figure.savefig(path)
    plt.close(figure)
    print(path, flush=True)
