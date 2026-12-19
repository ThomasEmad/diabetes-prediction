"""Exploratory data analysis helpers: statistics, frequencies, group-bys,
correlation and target association. All functions are schema-agnostic.
"""
from __future__ import annotations

from itertools import combinations
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from .io_utils import is_text_series


def frequency_table(df: pd.DataFrame, column: str, top: Optional[int] = None,
                    normalise: bool = True) -> pd.DataFrame:
    """Counts and shares for one column, highest first."""
    vc = df[column].value_counts(dropna=False)
    out = pd.DataFrame({"value": vc.index.astype(str), "count": vc.to_numpy()})
    if normalise:
        out["percent"] = (100 * out["count"] / max(out["count"].sum(), 1)).round(2)
    if top:
        out = out.head(top)
    return out.reset_index(drop=True)


def group_summary(df: pd.DataFrame, by: Sequence[str], target: str,
                  aggs: Sequence[str] = ("mean", "median", "count")) -> pd.DataFrame:
    """Group-by with the requested aggregations, sorted by the mean."""
    if not by or target not in df.columns:
        return pd.DataFrame()
    valid_aggs = [a for a in aggs if a in {"mean", "median", "sum", "min", "max", "std", "count"}]
    grouped = df.groupby(list(by), dropna=False)[target].agg(valid_aggs)
    if "mean" in grouped.columns:
        grouped = grouped.sort_values("mean", ascending=False)
    return grouped.round(3).reset_index()


def correlation_matrix(df: pd.DataFrame, method: str = "pearson",
                       cols: Optional[Sequence[str]] = None) -> pd.DataFrame:
    numeric = df[list(cols)] if cols else df.select_dtypes(include=[np.number])
    if numeric.shape[1] < 2:
        return pd.DataFrame()
    return numeric.corr(method=method, numeric_only=True)


def top_correlations(corr: pd.DataFrame, k: int = 10) -> pd.DataFrame:
    """The strongest absolute pairwise correlations, duplicates removed."""
    if corr.empty:
        return pd.DataFrame()
    rows = []
    for a, b in combinations(corr.columns, 2):
        v = corr.loc[a, b]
        if pd.notna(v):
            rows.append({"feature_1": a, "feature_2": b, "correlation": round(float(v), 3)})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["abs"] = out["correlation"].abs()
    return out.sort_values("abs", ascending=False).drop(columns="abs").head(k).reset_index(drop=True)


def cramers_v(x: pd.Series, y: pd.Series) -> float:
    """Association strength between two categorical columns (0 = none, 1 = perfect)."""
    table = pd.crosstab(x, y)
    if table.size == 0 or table.shape[0] < 2 or table.shape[1] < 2:
        return float("nan")
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    n = table.to_numpy().sum()
    r, k = table.shape
    return float(np.sqrt((chi2 / n) / max(min(k - 1, r - 1), 1)))


def categorical_associations(df: pd.DataFrame, max_cols: int = 12) -> pd.DataFrame:
    """Cramer's V for every categorical pair, strongest first."""
    cats = [c for c in df.columns
            if is_text_series(df[c]) or df[c].nunique(dropna=True) <= 6][:max_cols]
    rows = []
    for a, b in combinations(cats, 2):
        v = cramers_v(df[a], df[b])
        if pd.notna(v):
            rows.append({"feature_1": a, "feature_2": b, "cramers_v": round(v, 3)})
    out = pd.DataFrame(rows)
    return out.sort_values("cramers_v", ascending=False).reset_index(drop=True) if not out.empty else out


def target_association(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """How strongly each feature relates to the target.

    Numeric features: point-biserial (binary target) or one-way ANOVA.
    Categorical features: chi-square with Cramer's V.
    """
    if target not in df.columns:
        return pd.DataFrame()
    y = df[target]
    rows = []
    for c in df.columns:
        if c == target:
            continue
        s = df[c]
        try:
            if pd.api.types.is_numeric_dtype(s) and pd.api.types.is_numeric_dtype(y):
                pair = df[[c, target]].dropna()
                if pair[c].nunique() < 2 or pair[target].nunique() < 2:
                    continue
                if pair[target].nunique() == 2:
                    r, p = stats.pointbiserialr(pair[target], pair[c])
                    rows.append({"feature": c, "type": "numeric", "test": "point-biserial r",
                                 "statistic": round(float(r), 3), "p_value": float(p)})
                else:
                    groups = [g[c].to_numpy() for _, g in pair.groupby(target)]
                    f, p = stats.f_oneway(*groups)
                    rows.append({"feature": c, "type": "numeric", "test": "ANOVA F",
                                 "statistic": round(float(f), 3), "p_value": float(p)})
            elif not pd.api.types.is_numeric_dtype(s):
                # Identifier-like columns (nearly one value per row) produce a
                # meaningless perfect association, so they are skipped.
                if s.nunique(dropna=True) > max(20, 0.3 * len(df)):
                    continue
                pair = df[[c, target]].dropna()
                if pair[c].nunique() < 2 or pair[target].nunique() < 2:
                    continue
                chi2, p, _, _ = stats.chi2_contingency(pd.crosstab(pair[c], pair[target]))
                rows.append({"feature": c, "type": "categorical", "test": "chi-square",
                             "statistic": round(float(cramers_v(pair[c], pair[target])), 3), "p_value": float(p)})
        except Exception:
            continue
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["abs_stat"] = out["statistic"].abs()
    return out.sort_values("abs_stat", ascending=False).drop(columns="abs_stat").reset_index(drop=True)


def class_profile(df: pd.DataFrame, target: str, top: int = 8) -> pd.DataFrame:
    """Mean of each numeric feature per target class, plus the difference in SD units."""
    if target not in df.columns:
        return pd.DataFrame()
    numeric = [c for c in df.select_dtypes(include=[np.number]).columns if c != target]
    rows = []
    for c in numeric:
        g = df.groupby(target)[c].agg(["mean", "median", "std"])
        if g.shape[0] < 2:
            continue
        pooled = df[c].std()
        if not pooled or np.isnan(pooled):
            continue
        diff = (g["mean"].iloc[0] - g["mean"].iloc[1]) / pooled
        row = {"feature": c}
        for cls in g.index:
            row[f"mean_{cls}"] = round(float(g.loc[cls, "mean"]), 3)
        row["std_diff"] = round(float(diff), 3)
        rows.append(row)
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["abs_diff"] = out["std_diff"].abs()
    return out.sort_values("abs_diff", ascending=False).drop(columns="abs_diff").head(top).reset_index(drop=True)


def numeric_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Compact describe() with the extra statistics the brief asks for."""
    from .io_utils import describe_numeric
    return describe_numeric(df)
