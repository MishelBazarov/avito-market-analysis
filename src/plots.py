"""Plotting theme and chart helpers: set_theme, savefig, annotated bars, money
axes, correlation heatmap."""
from __future__ import annotations

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import CFG, FIGURES_DIR

_P = CFG.plotting


def set_theme() -> None:
    """Apply the project-wide visual style. Call once at the top of a notebook."""
    sns.set_theme(style=_P.style, context=_P.context, palette=_P.palette)
    plt.rcParams.update({
        "figure.figsize": _P.figsize,
        "figure.dpi": 110,
        "savefig.dpi": _P.dpi,
        "savefig.bbox": "tight",
        "axes.titleweight": "bold",
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
    })


def savefig(name: str, fig: plt.Figure | None = None) -> str:
    """Save a figure to ``reports/figures/<name>.png`` and return its path."""
    fig = fig or plt.gcf()
    path = FIGURES_DIR / f"{name}.png"
    fig.savefig(path)
    return str(path)


def money_axis(ax: plt.Axes, axis: str = "x") -> None:
    """Format an axis with thousands separators (RUB amounts)."""
    fmt = mticker.FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", " "))
    (ax.xaxis if axis == "x" else ax.yaxis).set_major_formatter(fmt)


def annotate_barh(ax: plt.Axes, fmt: str = "{:,.0f}", pad: float = 0.01) -> None:
    """Write the value at the end of each horizontal bar."""
    span = ax.get_xlim()[1] - ax.get_xlim()[0]
    for p in ax.patches:
        w = p.get_width()
        ax.text(
            w + pad * span, p.get_y() + p.get_height() / 2,
            fmt.format(w).replace(",", " "),
            va="center", ha="left", fontsize=9,
        )


def ranked_barh(
    series: pd.Series,
    title: str,
    xlabel: str,
    *,
    top: int | None = None,
    money: bool = True,
    color: str | None = None,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Horizontal ranked bar chart (highest at top) with value annotations."""
    s = series.sort_values(ascending=False)
    if top:
        s = s.head(top)
    s = s.sort_values()  # so largest ends up on top after barh
    ax = ax or plt.subplots(figsize=_P.figsize)[1]
    colors = color or sns.color_palette(_P.palette, len(s))
    ax.barh(s.index.astype(str), s.to_numpy(), color=colors)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    if money:
        money_axis(ax, "x")
    annotate_barh(ax)
    return ax


def correlation_heatmap(
    corr: pd.DataFrame,
    title: str = "Correlation",
    *,
    annot: bool = True,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Lower-triangular correlation heatmap with a diverging palette."""
    ax = ax or plt.subplots(figsize=(min(1.1 * len(corr) + 2, 14), min(1.0 * len(corr) + 1, 12)))[1]
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr, mask=mask, annot=annot, fmt=".2f", cmap="RdBu_r",
        center=0, vmin=-1, vmax=1, square=True, linewidths=0.5,
        cbar_kws={"shrink": 0.7}, ax=ax,
    )
    ax.set_title(title)
    return ax
