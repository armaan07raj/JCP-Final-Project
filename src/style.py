"""One visual identity for every chart in the notebooks and the dashboard."""
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

INK = "#1c2433"
MUTED = "#8a93a6"
GRID = "#e6e9ef"
BG = "#fbfbfd"
UP = "#11a579"     # outperformed SPY
DOWN = "#e5484d"   # underperformed SPY
ACCENT = "#3d5afe"
GOLD = "#f2a900"

PALETTE = [ACCENT, UP, DOWN, GOLD, "#7c4dff", "#00acc1", "#8d6e63", "#5c6bc0", "#ef6c00", "#43a047", "#6d4c41"]

# Diverging map anchored on the up/down colors (used for heatmaps and return surfaces).
DIVERGING = LinearSegmentedColormap.from_list("updown", [DOWN, "#f6f7fb", UP])


def use():
    """Apply the project matplotlib style."""
    mpl.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": BG,
            "savefig.facecolor": BG,
            "figure.dpi": 110,
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 10.5,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "axes.titlesize": 13,
            "axes.titleweight": "semibold",
            "axes.titlelocation": "left",
            "axes.titlepad": 24,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.axisbelow": True,
            "axes.prop_cycle": mpl.cycler(color=PALETTE),
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelcolor": INK,
            "ytick.labelcolor": INK,
            "legend.frameon": False,
            "text.color": INK,
        }
    )


def subtitle(ax, text: str):
    """Muted one-line takeaway under an axes title."""
    ax.text(0, 1.018, text, transform=ax.transAxes, color=MUTED, fontsize=9.5, va="bottom")


def pct(ax, axis: str = "y", decimals: int = 0):
    fmt = mpl.ticker.PercentFormatter(1.0, decimals=decimals)
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


PLOTLY_LAYOUT = dict(
    font=dict(family="Inter, Helvetica Neue, Arial, sans-serif", color=INK, size=13),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    colorway=PALETTE,
    margin=dict(l=10, r=10, t=50, b=10),
    xaxis=dict(gridcolor=GRID, zeroline=False),
    yaxis=dict(gridcolor=GRID, zeroline=False),
    hoverlabel=dict(font_family="Inter, Helvetica Neue, Arial, sans-serif"),
)


__all__ = ["use", "subtitle", "pct", "INK", "MUTED", "GRID", "BG", "UP", "DOWN", "ACCENT", "GOLD",
           "PALETTE", "DIVERGING", "PLOTLY_LAYOUT", "plt"]
