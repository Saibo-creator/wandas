"""
viz.py — publication-ready plots for W&B run analysis.

All functions return (fig, ax) so the caller can further customize or save.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd


def set_style(font_size: int = 11, dpi: int = 150) -> None:
    """Apply a clean, paper-friendly style globally."""
    plt.rcParams.update({
        "figure.dpi": dpi,
        "font.size": font_size,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "lines.linewidth": 1.5,
    })


def plot_line(
    df: pd.DataFrame,
    metric: str,
    step_col: str = "_step",
    smooth_col: str | None = None,
    figsize: tuple = (6, 4),
) -> tuple[plt.Figure, plt.Axes]:
    """
    Line plot of a metric over steps, one line per run.

    df       : long-format DataFrame from RunsDF.histories()
    metric   : column to plot on y-axis
    smooth_col: if provided, plot raw metric faintly + smooth_col as the main line
    """
    fig, ax = plt.subplots(figsize=figsize)
    for name, grp in df.groupby("run_name"):
        grp = grp.sort_values(step_col)
        if smooth_col and smooth_col in grp.columns:
            ax.plot(grp[step_col], grp[metric], alpha=0.2, color=None)
            ax.plot(grp[step_col], grp[smooth_col], label=name)
        else:
            ax.plot(grp[step_col], grp[metric], label=name)
    ax.set_xlabel("step")
    ax.set_ylabel(metric)
    ax.legend(fontsize=9, framealpha=0.5)
    fig.tight_layout()
    return fig, ax


def plot_summary(
    df: pd.DataFrame,
    metric: str,
    ascending: bool = True,
    figsize: tuple = (6, 4),
) -> tuple[plt.Figure, plt.Axes]:
    """
    Horizontal bar chart comparing a final metric across runs.

    df : RunsDF.df (MultiIndex columns)
    """
    names = df["meta", "name"]
    values = df["summary", metric].astype(float)
    order = values.argsort() if ascending else values.argsort()[::-1]

    fig, ax = plt.subplots(figsize=figsize)
    ax.barh(names.iloc[order], values.iloc[order])
    ax.set_xlabel(metric)
    fig.tight_layout()
    return fig, ax


def plot_config_vs_metric(
    df: pd.DataFrame,
    config_key: str,
    metric: str,
    figsize: tuple = (5, 4),
) -> tuple[plt.Figure, plt.Axes]:
    """
    Scatter plot: one config hyperparameter vs a summary metric.

    df : RunsDF.df (MultiIndex columns)
    """
    x = pd.to_numeric(df["config", config_key], errors="coerce")
    y = pd.to_numeric(df["summary", metric], errors="coerce")

    fig, ax = plt.subplots(figsize=figsize)
    ax.scatter(x, y, edgecolors="k", linewidths=0.5)
    ax.set_xlabel(config_key)
    ax.set_ylabel(metric)
    fig.tight_layout()
    return fig, ax


def plot_correlation(
    df: pd.DataFrame,
    figsize: tuple = (6, 5),
) -> tuple[plt.Figure, plt.Axes]:
    """
    Heatmap of Pearson correlations among summary metrics.

    df : RunsDF.df (MultiIndex columns)
    """
    corr = df["summary"].apply(pd.to_numeric, errors="coerce").corr()

    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r")
    fig.colorbar(im, ax=ax, shrink=0.8)
    ticks = range(len(corr.columns))
    ax.set_xticks(ticks)
    ax.set_xticklabels(corr.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(ticks)
    ax.set_yticklabels(corr.columns, fontsize=8)
    fig.tight_layout()
    return fig, ax
