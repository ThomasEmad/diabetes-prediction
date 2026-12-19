"""Chart builders. Every function returns a matplotlib Figure so the same code
serves the Streamlit app, the CLI pipeline and the PDF report.
"""
from __future__ import annotations

from typing import Optional, Sequence

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import CHART_COLORS, PALETTE


def _style(ax, title: str = "", xlabel: str = "", ylabel: str = "") -> None:
    ax.set_title(title, fontsize=12, color=PALETTE["ink"], pad=10, loc="left", fontweight="semibold")
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9, color=PALETTE["ink2"])
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9, color=PALETTE["ink2"])
    ax.tick_params(colors=PALETTE["ink2"], labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(PALETTE["hairline"])
    ax.grid(axis="y", color=PALETTE["hairline"], linewidth=0.7, alpha=0.9)
    ax.set_axisbelow(True)


def _fig(w: float = 7.5, h: float = 4.2):
    fig, ax = plt.subplots(figsize=(w, h), dpi=140)
    fig.patch.set_facecolor("white")
    return fig, ax


def histogram(df: pd.DataFrame, col: str, bins: int = 30, hue: Optional[str] = None):
    fig, ax = _fig()
    if hue and hue in df.columns:
        for i, (k, g) in enumerate(df.groupby(hue, dropna=True)):
            ax.hist(g[col].dropna(), bins=bins, alpha=0.75, label=str(k), color=CHART_COLORS[i % len(CHART_COLORS)])
        ax.legend(frameon=False, fontsize=8)
    else:
        ax.hist(df[col].dropna(), bins=bins, color=PALETTE["teal"], edgecolor="white", linewidth=0.6)
    _style(ax, f"Distribution of {col}", col, "Frequency")
    fig.tight_layout()
    return fig


def boxplot(df: pd.DataFrame, col: str, by: Optional[str] = None):
    fig, ax = _fig(7.0, 3.8)
    if by and by in df.columns:
        grouped = list(df.groupby(by, dropna=True))
        groups = [g[col].dropna().to_numpy() for _, g in grouped]
        labels = [str(k) for k, _ in grouped]
        bp = ax.boxplot(groups, patch_artist=True, widths=0.55)
        ax.set_xticks(range(1, len(labels) + 1))
        ax.set_xticklabels(labels)
        for patch, color in zip(bp["boxes"], CHART_COLORS):
            patch.set_facecolor(color)
            patch.set_alpha(0.75)
        _style(ax, f"{col} by {by}", by, col)
    else:
        bp = ax.boxplot([df[col].dropna().to_numpy()], patch_artist=True, widths=0.35)
        ax.set_xticks([1])
        ax.set_xticklabels([col])
        for patch in bp["boxes"]:
            patch.set_facecolor(PALETTE["teal"])
            patch.set_alpha(0.75)
        _style(ax, f"Spread of {col}", "", col)
    for part in ("medians",):
        for line in bp[part]:
            line.set_color(PALETTE["ink"])
    fig.tight_layout()
    return fig


def bar_chart(df: pd.DataFrame, col: str, top: int = 15, horizontal: bool = False):
    counts = df[col].value_counts(dropna=False).head(top)
    fig, ax = _fig()
    labels = [str(i) for i in counts.index]
    if horizontal:
        ax.barh(labels[::-1], counts.to_numpy()[::-1], color=PALETTE["teal"])
        _style(ax, f"Most frequent values of {col}", "Count", "")
    else:
        ax.bar(labels, counts.to_numpy(), color=PALETTE["teal"])
        _style(ax, f"Most frequent values of {col}", col, "Count")
        if len(labels) > 6:
            ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    return fig


def pie_chart(df: pd.DataFrame, col: str, top: int = 6):
    counts = df[col].value_counts(dropna=False).head(top)
    fig, ax = plt.subplots(figsize=(6.2, 4.6), dpi=140)
    fig.patch.set_facecolor("white")
    ax.pie(counts.to_numpy(), labels=[str(i) for i in counts.index], autopct="%1.1f%%",
           colors=CHART_COLORS[: len(counts)], startangle=90,
           wedgeprops={"edgecolor": "white", "linewidth": 1.5}, textprops={"fontsize": 9, "color": PALETTE["ink"]})
    ax.set_title(f"Share of {col}", fontsize=12, color=PALETTE["ink"], loc="left", fontweight="semibold")
    fig.tight_layout()
    return fig


def scatter(df: pd.DataFrame, x: str, y: str, hue: Optional[str] = None):
    fig, ax = _fig()
    if hue and hue in df.columns:
        for i, (k, g) in enumerate(df.groupby(hue, dropna=True)):
            ax.scatter(g[x], g[y], s=18, alpha=0.75, label=str(k), color=CHART_COLORS[i % len(CHART_COLORS)], edgecolors="none")
        ax.legend(frameon=False, fontsize=8)
    else:
        ax.scatter(df[x], df[y], s=18, alpha=0.7, color=PALETTE["teal"], edgecolors="none")
    _style(ax, f"{y} vs {x}", x, y)
    fig.tight_layout()
    return fig


def line_chart(df: pd.DataFrame, x: str, y: str):
    d = df[[x, y]].dropna().sort_values(x)
    fig, ax = _fig()
    ax.plot(d[x], d[y], color=PALETTE["teal"], linewidth=1.8)
    ax.scatter(d[x], d[y], s=10, color=PALETTE["teal_dark"], alpha=0.6)
    _style(ax, f"{y} across {x}", x, y)
    fig.tight_layout()
    return fig


def heatmap(corr: pd.DataFrame, title: str = "Correlation heatmap"):
    fig, ax = plt.subplots(figsize=(max(6.5, 0.42 * len(corr.columns) + 3), max(4.6, 0.38 * len(corr.columns) + 2)), dpi=140)
    fig.patch.set_facecolor("white")
    data = corr.to_numpy()
    im = ax.imshow(data, cmap="RdYlGn", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right", fontsize=8, color=PALETTE["ink2"])
    ax.set_yticklabels(corr.columns, fontsize=8, color=PALETTE["ink2"])
    for i in range(len(corr.columns)):
        for j in range(len(corr.columns)):
            if not np.isnan(data[i, j]):
                ax.text(j, i, f"{data[i, j]:.2f}", ha="center", va="center", fontsize=6.5, color=PALETTE["ink"])
    ax.set_title(title, fontsize=12, color=PALETTE["ink"], loc="left", fontweight="semibold", pad=10)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    return fig


def count_plot(df: pd.DataFrame, col: str, hue: Optional[str] = None, top: int = 12):
    d = df.copy()
    top_vals = d[col].value_counts().head(top).index
    d[col] = np.where(d[col].isin(top_vals), d[col].astype(str), "other")
    fig, ax = _fig()
    if hue and hue in d.columns:
        table = pd.crosstab(d[col], d[hue])
        bottom = np.zeros(len(table))
        for i, c in enumerate(table.columns):
            ax.bar(table.index.astype(str), table[c].to_numpy(), bottom=bottom, label=str(c),
                   color=CHART_COLORS[i % len(CHART_COLORS)])
            bottom += table[c].to_numpy()
        ax.legend(frameon=False, fontsize=8, title=str(hue))
    else:
        counts = d[col].value_counts()
        ax.bar(counts.index.astype(str), counts.to_numpy(), color=PALETTE["teal"])
    _style(ax, f"Count of {col}" + (f" by {hue}" if hue else ""), col, "Count")
    if len(top_vals) > 6:
        ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    return fig


def target_balance(df: pd.DataFrame, target: str):
    fig, ax = _fig(5.6, 3.4)
    counts = df[target].value_counts(dropna=False)
    ax.bar([str(i) for i in counts.index], counts.to_numpy(), color=[PALETTE["teal"], PALETTE["amber"], PALETTE["blue"]][: len(counts)])
    for i, v in enumerate(counts.to_numpy()):
        ax.text(i, v, f"{v}\n({100 * v / counts.sum():.1f}%)", ha="center", va="bottom", fontsize=8, color=PALETTE["ink"])
    _style(ax, f"Class balance: {target}", target, "Rows")
    fig.tight_layout()
    return fig


def confusion_matrix_plot(cm: np.ndarray, labels: Sequence[str], title: str = "Confusion matrix"):
    fig, ax = plt.subplots(figsize=(4.6, 4.0), dpi=140)
    fig.patch.set_facecolor("white")
    ax.imshow(cm, cmap="BuGn")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=9, color=PALETTE["ink2"])
    ax.set_yticklabels(labels, fontsize=9, color=PALETTE["ink2"])
    thresh = cm.max() / 2 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=11,
                    color="white" if cm[i, j] > thresh else PALETTE["ink"])
    ax.set_xlabel("Predicted", fontsize=9, color=PALETTE["ink2"])
    ax.set_ylabel("Actual", fontsize=9, color=PALETTE["ink2"])
    ax.set_title(title, fontsize=11, color=PALETTE["ink"], loc="left", fontweight="semibold", pad=10)
    fig.tight_layout()
    return fig


def roc_plot(fpr: np.ndarray, tpr: np.ndarray, auc: float, title: str = "ROC curve"):
    fig, ax = _fig(4.8, 4.0)
    ax.plot(fpr, tpr, color=PALETTE["teal"], linewidth=2, label=f"AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], color=PALETTE["ink4"], linestyle="--", linewidth=1)
    ax.fill_between(fpr, tpr, alpha=0.12, color=PALETTE["teal"])
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    _style(ax, title, "False positive rate", "True positive rate")
    fig.tight_layout()
    return fig


def model_comparison_bar(results: pd.DataFrame, metric: str = "f1"):
    fig, ax = _fig(7.6, 4.0)
    d = results.sort_values(metric)
    colors = [PALETTE["teal"] if i == len(d) - 1 else PALETTE["ink4"] for i in range(len(d))]
    ax.barh(d["model"], d[metric].to_numpy(), color=colors)
    for i, v in enumerate(d[metric].to_numpy()):
        ax.text(v, i, f" {v:.3f}", va="center", fontsize=8, color=PALETTE["ink"])
    _style(ax, f"Model comparison ({metric})", metric, "")
    fig.tight_layout()
    return fig


def feature_importance_plot(names: Sequence[str], scores: Sequence[float], title: str = "Feature importance", top: int = 15):
    order = np.argsort(scores)[::-1][:top]
    fig, ax = _fig(7.4, max(3.2, 0.3 * len(order) + 1.2))
    ax.barh([names[i] for i in order][::-1], [scores[i] for i in order][::-1], color=PALETTE["teal"])
    _style(ax, title, "Score", "")
    fig.tight_layout()
    return fig


def missing_bar(df: pd.DataFrame, top: int = 20):
    miss = (df.isna().mean() * 100).sort_values(ascending=False)
    miss = miss[miss > 0].head(top)
    fig, ax = _fig(7.4, max(3.0, 0.28 * len(miss) + 1.0))
    if miss.empty:
        _style(ax, "Missing values by column", "", "")
        ax.text(0.5, 0.5, "No missing values", ha="center", va="center", transform=ax.transAxes, color=PALETTE["ink2"])
    else:
        ax.barh(miss.index[::-1], miss.to_numpy()[::-1], color=PALETTE["amber"])
        for i, v in enumerate(miss.to_numpy()[::-1]):
            ax.text(v, i, f" {v:.1f}%", va="center", fontsize=7.5, color=PALETTE["ink2"])
        _style(ax, "Missing values by column (%)", "% missing", "")
    fig.tight_layout()
    return fig


def quality_bars(scores: dict, title: str = "Data quality components"):
    """Four quality components as a small bar chart."""
    labels = [k for k in ("completeness", "uniqueness", "structure", "consistency") if k in scores]
    vals = [scores[k] for k in labels]
    fig, ax = _fig(6.8, 3.0)
    bars = ax.bar([l.capitalize() for l in labels], vals, color=[PALETTE["teal"], PALETTE["blue"], PALETTE["amber"], PALETTE["teal_dark"]])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.0f}%", ha="center", va="bottom", fontsize=9, color=PALETTE["ink"])
    ax.set_ylim(0, 105)
    _style(ax, title, "", "%")
    fig.tight_layout()
    return fig
