"""Shared matplotlib style for report figures."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PALETTE = dict(model="#1f5fa8", logreg="#e08a1e", rule="#7a7a7a", accent="#c0392b", ok="#2e8b57")


def style():
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
        "figure.dpi": 100, "savefig.bbox": "tight",
    })


def save(fig, name, dpi=200):
    from . import config as C
    C.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(C.FIGURE_DIR / name, dpi=dpi)
    plt.close(fig)
