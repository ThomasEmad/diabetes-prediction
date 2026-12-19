"""Cleaning operations. Every function returns (new_frame, log_lines).

Nothing mutates the caller's frame, so the app can undo a step by restoring the
previous copy in session state.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .io_utils import is_text_series
import pandas as pd


def missing_table(df: pd.DataFrame) -> pd.DataFrame:
    """Column-level view used to choose an imputation strategy."""
    rows = []
    for c in df.columns:
        s = df[c]
        rows.append(
            {
                "column": c,
                "dtype": str(s.dtype),
                "missing": int(s.isna().sum()),
                "missing_%": round(100 * s.isna().mean(), 2),
                "unique": int(s.nunique(dropna=True)),
                "suggested": suggest_strategy(s),
            }
        )
    return pd.DataFrame(rows).sort_values("missing", ascending=False).reset_index(drop=True)


def suggest_strategy(s: pd.Series) -> str:
    """A defensible default per column, based on the data rather than a name."""
    if s.isna().sum() == 0:
        return "none"
    if pd.api.types.is_numeric_dtype(s):
        skew = s.dropna().skew() if s.notna().sum() > 2 else 0
        return "median" if abs(skew) > 1 else "mean"
    return "mode"


def drop_duplicates(df: pd.DataFrame, subset: Optional[Sequence[str]] = None) -> Tuple[pd.DataFrame, List[str]]:
    before = len(df)
    out = df.drop_duplicates(subset=list(subset) if subset else None).reset_index(drop=True)
    return out, [f"Removed {before - len(out)} duplicate row(s) ({before} -> {len(out)})."]


def drop_missing(df: pd.DataFrame, columns: Sequence[str], how: str = "any") -> Tuple[pd.DataFrame, List[str]]:
    before = len(df)
    out = df.dropna(subset=list(columns), how=how).reset_index(drop=True)
    return out, [f"Dropped {before - len(out)} row(s) with missing values in {', '.join(columns)}."]


def impute(df: pd.DataFrame, plan: Dict[str, str], knn_neighbors: int = 5) -> Tuple[pd.DataFrame, List[str]]:
    """Fill missing values per column using the chosen strategy.

    Strategies: mean, median, mode, constant, ffill, knn, drop_rows, drop_column.
    Imputation values are always learned from the data passed in; the ML
    pipeline refits them on the training split only, which is what keeps the
    evaluation leakage-free.
    """
    out = df.copy()
    log: List[str] = []
    drop_cols: List[str] = []
    drop_rows_subset: List[str] = []

    for col, strategy in plan.items():
        if col not in out.columns:
            continue
        s = out[col]
        n_missing = int(s.isna().sum())
        if strategy in (None, "none") or n_missing == 0:
            continue

        if strategy == "drop_column":
            drop_cols.append(col)
            log.append(f"Dropped column '{col}' ({n_missing} missing values).")
            continue
        if strategy == "drop_rows":
            drop_rows_subset.append(col)
            log.append(f"Marked {n_missing} row(s) for removal because '{col}' is missing.")
            continue
        if strategy == "mean" and pd.api.types.is_numeric_dtype(s):
            value = float(s.mean())
        elif strategy == "median" and pd.api.types.is_numeric_dtype(s):
            value = float(s.median())
        elif strategy == "mode":
            modes = s.mode()
            value = modes.iloc[0] if not modes.empty else np.nan
        elif strategy == "constant":
            value = 0 if pd.api.types.is_numeric_dtype(s) else "unknown"
        elif strategy == "ffill":
            out[col] = s.ffill().bfill()
            log.append(f"Filled '{col}' by forward/backward fill ({n_missing} values).")
            continue
        elif strategy == "knn":
            continue  # handled in a single pass below
        else:
            continue

        out[col] = s.fillna(value)
        shown = f"{value:.4g}" if isinstance(value, (int, float, np.floating)) else str(value)
        log.append(f"Filled {n_missing} missing value(s) in '{col}' with {strategy} = {shown}.")

    knn_cols = [c for c, st in plan.items() if st == "knn" and c in out.columns and out[c].isna().any()]
    if knn_cols:
        out, knn_log = _knn_impute(out, knn_cols, knn_neighbors)
        log.extend(knn_log)

    if drop_rows_subset:
        before = len(out)
        out = out.dropna(subset=drop_rows_subset).reset_index(drop=True)
        log.append(f"Dropped {before - len(out)} row(s) with missing values in {', '.join(drop_rows_subset)}.")

    if drop_cols:
        out = out.drop(columns=drop_cols)

    return out.reset_index(drop=True), log


def _knn_impute(df: pd.DataFrame, cols: Sequence[str], neighbors: int) -> Tuple[pd.DataFrame, List[str]]:
    """KNN imputation on the numeric part of the frame (scikit-learn)."""
    from sklearn.impute import KNNImputer
    from sklearn.preprocessing import StandardScaler

    out = df.copy()
    numeric = list(out.select_dtypes(include=[np.number]).columns)
    if not numeric:
        return out, ["KNN imputation skipped: no numeric columns to learn from."]
    scaled = StandardScaler().fit_transform(out[numeric])
    filled = KNNImputer(n_neighbors=min(neighbors, max(len(out) - 1, 1))).fit_transform(scaled)
    filled_df = pd.DataFrame(StandardScaler().fit(scaled).inverse_transform(filled), columns=numeric, index=out.index)
    for c in numeric:
        if c in cols:
            mask = out[c].isna()
            out.loc[mask, c] = filled_df.loc[mask, c]
    return out, [f"KNN-imputed {len(cols)} column(s) from {len(numeric)} numeric features (k={neighbors})."]


def coerce_numeric(df: pd.DataFrame, columns: Sequence[str]) -> Tuple[pd.DataFrame, List[str]]:
    out = df.copy()
    log = []
    for c in columns:
        if c not in out.columns:
            continue
        before = out[c].notna().sum()
        out[c] = pd.to_numeric(out[c], errors="coerce")
        lost = int(before - out[c].notna().sum())
        log.append(f"Converted '{c}' to numeric" + (f" ({lost} unparseable value(s) set to missing)." if lost else "."))
    return out, log


def normalise_categories(df: pd.DataFrame, columns: Sequence[str]) -> Tuple[pd.DataFrame, List[str]]:
    """Trim, case-fold and unify common synonyms in text columns."""
    out = df.copy()
    log: List[str] = []
    synonyms = {
        "y": "yes", "n": "no", "t": "yes", "f": "no", "true": "yes", "false": "no",
        "not present": "notpresent", "not_present": "notpresent", "absent": "notpresent",
        "present ": "present", "pos": "positive", "neg": "negative",
    }
    for c in columns:
        if c not in out.columns or not is_text_series(out[c]):
            continue
        before = out[c].astype("string")
        after = before.str.strip().str.lower().replace(synonyms)
        changed = int((before.fillna("~") != after.fillna("~")).sum())
        out[c] = after.astype(object).where(after.notna(), np.nan)
        if changed:
            log.append(f"Normalised '{c}': {changed} value(s) changed, {after.nunique(dropna=True)} distinct label(s) now.")
    return out, log


def cap_outliers(df: pd.DataFrame, columns: Sequence[str], factor: float = 1.5,
                 method: str = "iqr") -> Tuple[pd.DataFrame, List[str]]:
    """Winsorise numeric columns at the IQR (or z-score) fences."""
    out = df.copy()
    log = []
    for c in columns:
        if c not in out.columns or not pd.api.types.is_numeric_dtype(out[c]):
            continue
        s = out[c]
        if s.dropna().size < 4:
            continue
        if method == "zscore":
            mu, sd = s.mean(), s.std()
            lo, hi = mu - 3 * sd, mu + 3 * sd
        else:
            q1, q3 = s.quantile(0.25), s.quantile(0.75)
            iqr = q3 - q1
            lo, hi = q1 - factor * iqr, q3 + factor * iqr
        n = int(((s < lo) | (s > hi)).sum())
        if n == 0:
            continue
        out[c] = s.clip(lower=lo, upper=hi)
        log.append(f"Capped {n} outlier(s) in '{c}' to [{lo:.3g}, {hi:.3g}] ({method}).")
    return out, log


def remove_outliers(df: pd.DataFrame, columns: Sequence[str], factor: float = 1.5,
                    method: str = "iqr") -> Tuple[pd.DataFrame, List[str]]:
    """Drop rows that are outliers in any of the selected columns."""
    out = df.copy()
    keep = pd.Series(True, index=out.index)
    for c in columns:
        if c not in out.columns or not pd.api.types.is_numeric_dtype(out[c]):
            continue
        s = out[c]
        if s.dropna().size < 4:
            continue
        if method == "zscore":
            mu, sd = s.mean(), s.std()
            lo, hi = mu - 3 * sd, mu + 3 * sd
        else:
            q1, q3 = s.quantile(0.25), s.quantile(0.75)
            iqr = q3 - q1
            lo, hi = q1 - factor * iqr, q3 + factor * iqr
        keep &= s.isna() | ((s >= lo) & (s <= hi))
    before = len(out)
    out = out[keep].reset_index(drop=True)
    return out, [f"Removed {before - len(out)} row(s) flagged as outliers ({before} -> {len(out)})."]


def drop_constant(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    const = [c for c in df.columns if df[c].nunique(dropna=True) <= 1]
    if not const:
        return df, ["No constant columns found."]
    return df.drop(columns=const).reset_index(drop=True), [f"Dropped {len(const)} constant column(s): {', '.join(const)}."]
