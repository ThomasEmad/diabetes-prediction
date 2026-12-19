"""Automatic data-quality assessment (a bonus feature in the brief).

The report is generic: it looks at the data, not at a fixed schema.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from .io_utils import column_roles, is_text_series


def missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Per-column missing counts, sorted worst first."""
    out = pd.DataFrame(
        {
            "column": df.columns,
            "dtype": [str(t) for t in df.dtypes],
            "missing": [int(df[c].isna().sum()) for c in df.columns],
            "missing_%": [round(100 * df[c].isna().mean(), 2) for c in df.columns],
            "unique": [int(df[c].nunique(dropna=True)) for c in df.columns],
        }
    )
    return out.sort_values(["missing", "column"], ascending=[False, True]).reset_index(drop=True)


def outlier_counts(df: pd.DataFrame, factor: float = 1.5) -> pd.DataFrame:
    """Count IQR outliers per numeric column, with the fences that define them."""
    rows = []
    for c in df.select_dtypes(include=[np.number]).columns:
        s = df[c].dropna()
        if s.size < 4:
            continue
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            rows.append({"column": c, "q1": q1, "q3": q3, "lower": q1, "upper": q3, "outliers": 0, "outliers_%": 0.0})
            continue
        lo, hi = q1 - factor * iqr, q3 + factor * iqr
        n = int(((s < lo) | (s > hi)).sum())
        rows.append(
            {"column": c, "q1": round(q1, 3), "q3": round(q3, 3), "lower": round(lo, 3),
             "upper": round(hi, 3), "outliers": n, "outliers_%": round(100 * n / s.size, 2)}
        )
    return pd.DataFrame(rows)


def _looks_numeric(series: pd.Series) -> bool:
    probe = series.dropna().astype("string")
    if probe.empty:
        return False
    return pd.to_numeric(probe.str.replace(",", "", regex=False), errors="coerce").notna().mean() >= 0.95


def issue_list(df: pd.DataFrame) -> List[Dict[str, str]]:
    """Collect concrete, actionable findings with a severity label."""
    issues: List[Dict[str, str]] = []
    roles = column_roles(df)
    n = max(len(df), 1)

    if len(df) == 0:
        return [{"severity": "high", "issue": "Dataset is empty", "detail": "No rows to analyse."}]

    dup = int(df.duplicated().sum())
    if dup:
        issues.append({"severity": "high", "issue": "Duplicate rows",
                       "detail": f"{dup} fully duplicated row(s) ({100 * dup / n:.1f}% of the data)."})

    miss_cols = [c for c in df.columns if df[c].isna().any()]
    if miss_cols:
        worst = max(miss_cols, key=lambda c: df[c].isna().mean())
        issues.append({"severity": "high", "issue": "Missing values",
                       "detail": f"{len(miss_cols)} column(s) contain missing values; worst is "
                                 f"'{worst}' at {100 * df[worst].isna().mean():.1f}%."})

    const = [c for c in df.columns if df[c].nunique(dropna=True) <= 1]
    if const:
        issues.append({"severity": "medium", "issue": "Constant columns",
                       "detail": f"{len(const)} column(s) hold a single value and carry no signal: {', '.join(const[:5])}."})

    mixed = [c for c in roles["text"] + roles["categorical"]
             if is_text_series(df[c]) and df[c].dropna().astype(str).str.contains(r"^\s|\s$").any()]
    if mixed:
        issues.append({"severity": "low", "issue": "Inconsistent text formatting",
                       "detail": f"{len(mixed)} text column(s) still carry leading/trailing spaces."})

    numeric_text = [c for c in roles["text"] if _looks_numeric(df[c])]
    if numeric_text:
        issues.append({"severity": "medium", "issue": "Numbers stored as text",
                       "detail": f"{len(numeric_text)} column(s) parse as numbers but are text: {', '.join(numeric_text[:5])}."})

    outl = outlier_counts(df)
    if not outl.empty:
        flagged = outl[outl["outliers"] > 0]
        if not flagged.empty:
            worst = flagged.sort_values("outliers_%", ascending=False).iloc[0]
            issues.append({"severity": "low", "issue": "Outliers",
                           "detail": f"{len(flagged)} numeric column(s) show IQR outliers; worst is "
                                     f"'{worst['column']}' with {int(worst['outliers'])} ({worst['outliers_%']}%)."})

    for c in roles["text"]:
        ratio = df[c].nunique(dropna=True) / n
        if ratio > 0.9:
            issues.append({"severity": "low", "issue": "High-cardinality column",
                           "detail": f"'{c}' is unique in {ratio:.0%} of rows; it is probably an identifier."})

    return issues


def quality_score(df: pd.DataFrame) -> Dict[str, float]:
    """A 0-100 score built from four measurable components."""
    n = max(len(df), 1)
    completeness = 100 * (1 - df.isna().sum().sum() / max(df.size, 1))
    uniqueness = 100 * (1 - df.duplicated().sum() / n)
    roles = column_roles(df)
    usable = len(set(roles["numeric"]) | set(roles["categorical"]))
    structure = 100 * usable / max(len(df.columns), 1)
    outl = outlier_counts(df)
    outlier_penalty = 0.0 if outl.empty else float(outl["outliers_%"].mean())
    consistency = max(0.0, 100 - outlier_penalty * 2)
    overall = 0.40 * completeness + 0.20 * uniqueness + 0.25 * structure + 0.15 * consistency
    return {
        "completeness": round(float(completeness), 1),
        "uniqueness": round(float(uniqueness), 1),
        "structure": round(float(min(structure, 100)), 1),
        "consistency": round(float(consistency), 1),
        "overall": round(float(min(overall, 100)), 1),
    }


def quality_report(df: pd.DataFrame) -> Dict[str, object]:
    """Everything the Data Cleaning page and the PDF report need."""
    return {
        "missing": missing_summary(df),
        "outliers": outlier_counts(df),
        "issues": issue_list(df),
        "scores": quality_score(df),
        "duplicates": int(df.duplicated().sum()),
    }
