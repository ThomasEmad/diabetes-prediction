"""Dataset loading and generic column typing.

Everything here is dataset-independent: no column names are hard-coded, so the
same code path works for the CKD data, a Titanic export, or a file a user
uploads during the defence.
"""
from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Tokens that real-world exports use for "no value". Compared case-insensitively
# after stripping whitespace, so "\tNaN" and " ? " are caught too.
SENTINELS = {
    "", "nan", "na", "n/a", "n.a.", "null", "none", "nil", "?", "??", "-", "--",
    "missing", "#n/a", "#value!", "not available", "unknown", "unknown/invalid", "invalid",
}

def is_text_series(s: pd.Series) -> bool:
    """True for a column of text, whether pandas stores it as object or as category.

    Text columns are kept as category in the loaded frame: on a small hosted instance the difference is
    231 MB against 15 MB for the 101,766-row file, and the object version ran the instance out of memory.
    """
    return pd.api.types.is_object_dtype(s) or isinstance(s.dtype, pd.CategoricalDtype)


_ENCODINGS = ("utf-8-sig", "utf-8", "cp1256", "latin-1")
_THOUSANDS = re.compile(r"^[+-]?\d{1,3}(,\d{3})+(\.\d+)?$")


def _read_csv_any(data, sep: Optional[str] = None) -> pd.DataFrame:
    """Read a CSV trying several encodings and, if needed, delimiter sniffing."""
    last_err: Optional[Exception] = None
    if isinstance(data, (str, Path)):
        path = Path(data)
        if path.suffix == ".gz":
            import gzip
            data = gzip.decompress(path.read_bytes())
        else:
            data = path.read_bytes()
    for enc in _ENCODINGS:
        try:
            raw = data
            if hasattr(data, "read"):
                data.seek(0)
                raw = data.read()
            if isinstance(raw, bytes) and raw[:2] == b"\x1f\x8b":
                import gzip
                raw = gzip.decompress(raw)
            if isinstance(raw, bytes):
                text = raw.decode(enc, errors="strict")
            else:
                text = raw
            buf = io.StringIO(text)
            if sep:
                df = pd.read_csv(buf, sep=sep)
            else:
                df = pd.read_csv(buf)
                if df.shape[1] == 1:  # probably ';' or tab separated
                    buf.seek(0)
                    df = pd.read_csv(buf, sep=None, engine="python")
            return df
        except (UnicodeDecodeError, pd.errors.ParserError) as exc:
            last_err = exc
            continue
    raise ValueError(f"Could not parse the file as CSV: {last_err}")


def load_dataset(file, filename: str = "") -> Tuple[pd.DataFrame, List[str]]:
    """Load a CSV or Excel file into a DataFrame and normalise its surface issues.

    ``file`` may be a path, a bytes object or a file-like object (Streamlit's
    UploadedFile is the last one). Returns the frame plus a human-readable log
    of what the loader changed, so nothing happens silently.
    """
    log: List[str] = []
    name = (filename or getattr(file, "name", "") or (file if isinstance(file, str) else "")).lower()

    if name.endswith((".xlsx", ".xls", ".xlsm")):
        data = file
        if isinstance(file, (str, Path)):
            data = Path(file).read_bytes()
        if hasattr(file, "read"):
            file.seek(0)
            data = file.read()
        df = pd.read_excel(data, engine="openpyxl")
    else:
        df = _read_csv_any(file)

    df, surface_log = standardise_frame(df)
    log.extend(surface_log)
    return df, log


def standardise_frame(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Normalise headers, whitespace, sentinel tokens and obvious numeric text."""
    log: List[str] = []
    df = df.copy()

    # 1. Column names: strip stray whitespace/tabs, name unnamed columns, make duplicates unique.
    before_cols = list(df.columns)
    new_cols, seen = [], {}
    for i, c in enumerate(df.columns):
        c = str(c).replace("\t", " ").strip()
        if c.lower().startswith("unnamed:") or c == "":
            c = f"column_{i + 1}"
        if c in seen:
            seen[c] += 1
            c = f"{c}_{seen[c]}"
        else:
            seen[c] = 0
        new_cols.append(c)
    df.columns = new_cols
    renamed = sum(1 for a, b in zip(before_cols, new_cols) if str(a) != b)
    if renamed:
        log.append(f"Normalised {renamed} column name(s) (whitespace/duplicates).")

    # 2. Drop fully empty rows and columns, and say how many.
    empty_cols = [c for c in df.columns if df[c].isna().all()]
    if empty_cols:
        df = df.drop(columns=empty_cols)
        log.append(f"Dropped {len(empty_cols)} empty column(s): {', '.join(map(str, empty_cols[:5]))}.")
    empty_rows = int(df.isna().all(axis=1).sum())
    if empty_rows:
        df = df.dropna(how="all").reset_index(drop=True)
        log.append(f"Dropped {empty_rows} empty row(s).")

    # 3. Strip whitespace inside text cells. Placeholder markers such as "?" are counted here but LEFT IN PLACE,
    #    so the Data Cleaning page can show them, count them, and convert them in front of the reader.
    text_cols = [c for c in df.columns if is_text_series(df[c])]
    marker_cells = 0
    marker_cols: List[Tuple[str, int]] = []
    trimmed = 0
    for c in text_cols:
        original = df[c].astype("string")
        s = original.str.replace(r"^\s+|\s+$", "", regex=True)
        trimmed += int((s.fillna("~") != original.fillna("~")).sum())
        hits = int((s.str.lower().isin(SENTINELS) & s.notna()).sum())
        if hits:
            marker_cells += hits
            marker_cols.append((c, hits))
        df[c] = s.astype(object).where(s.notna(), np.nan)
    if trimmed:
        log.append(f"Trimmed stray whitespace/tabs inside {trimmed} text cell(s).")
    if marker_cells:
        worst = ", ".join(f"{c} ({n:,})" for c, n in sorted(marker_cols, key=lambda x: -x[1])[:5])
        log.append(f"Found {marker_cells:,} placeholder cells in {len(marker_cols)} column(s): {worst}. "
                   f"They are kept as they are, not converted yet - convert them on the Data Cleaning page.")

    # 4. Text columns that are really numbers become numeric ('1.02', ' 85 ', '1,200').
    #    A column that still holds a marker is skipped: converting it now would swallow the marker.
    marked = {c for c, _ in marker_cols}
    converted = []
    for c in df.columns:
        if not is_text_series(df[c]) or c in marked:
            continue
        s = df[c].astype("string")
        probe = s.dropna()
        if probe.empty:
            continue
        cleaned = probe.str.replace(",", "", regex=False) if probe.str.match(_THOUSANDS).any() else probe
        numeric = pd.to_numeric(cleaned, errors="coerce")
        if numeric.notna().mean() >= 0.95:
            full = s.str.replace(",", "", regex=False)
            df[c] = pd.to_numeric(full, errors="coerce")
            converted.append(c)
    if converted:
        log.append(f"Converted {len(converted)} text column(s) to numeric: {', '.join(converted[:6])}.")

    # Keep text as category, not object: same values, a fraction of the memory.
    for c in df.columns:
        if pd.api.types.is_object_dtype(df[c]):
            df[c] = df[c].astype("category")
    return df.reset_index(drop=True), log


def marker_table(df: pd.DataFrame) -> pd.DataFrame:
    """Count the placeholder markers still sitting in each text column, worst first."""
    rows = []
    for c in df.columns:
        if not is_text_series(df[c]):
            continue
        values = df[c].astype(str).str.strip().str.lower()
        hits = values[values.isin(SENTINELS) & df[c].notna()]
        if len(hits):
            counts = hits.value_counts()
            rows.append({"column": c, "cells": int(len(hits)),
                         "markers": ", ".join(f"{k} ({v:,})" for k, v in counts.items()),
                         "share_%": round(len(hits) / len(df) * 100, 1)})
    if not rows:
        return pd.DataFrame(columns=["column", "cells", "markers", "share_%"])
    return pd.DataFrame(rows).sort_values("cells", ascending=False).reset_index(drop=True)


def map_sentinels(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Turn the placeholder markers (?, Unknown, N/A, empty) into real missing values.

    The loader leaves them in place on purpose; this is the step that converts them, and it reports how many.
    """
    out = df          # in place on purpose: a second copy of a 100,000-row frame runs a small instance out of memory
    before = int(out.isna().sum().sum())
    total = 0
    for c in out.columns:
        if not is_text_series(out[c]):
            continue
        s = out[c].astype("string").str.strip()
        mask = s.str.lower().isin(SENTINELS) & s.notna()
        hits = int(mask.sum())
        if hits:
            total += hits
            out[c] = s.mask(mask).astype(object).where(~mask, np.nan)
    after = int(out.isna().sum().sum())
    log = [f"Converted {total:,} placeholder cells into missing values "
           f"(missing cells {before:,} -> {after:,})."] if total else []
    return out, log


def column_roles(df: pd.DataFrame, max_categories: int = 20) -> Dict[str, List[str]]:
    """Split columns into numeric / categorical / text / datetime roles."""
    numeric, categorical, text, dates = [], [], [], []
    n = max(len(df), 1)
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_datetime64_any_dtype(s):
            dates.append(c)
        elif pd.api.types.is_bool_dtype(s):
            categorical.append(c)
        elif pd.api.types.is_numeric_dtype(s):
            numeric.append(c)
            # A numeric column with very few distinct values behaves like a category.
            if s.nunique(dropna=True) <= 6 and n > 30:
                categorical.append(c)
        else:
            nunique = s.nunique(dropna=True)
            if nunique <= max_categories:
                categorical.append(c)
            else:
                text.append(c)
    return {"numeric": numeric, "categorical": categorical, "text": text, "datetime": dates}


def overview(df: pd.DataFrame) -> Dict[str, object]:
    """One dictionary with everything the Data Explorer section shows."""
    roles = column_roles(df)
    dtypes = pd.DataFrame(
        {
            "column": df.columns,
            "dtype": [str(t) for t in df.dtypes],
            "non_null": [int(df[c].notna().sum()) for c in df.columns],
            "missing": [int(df[c].isna().sum()) for c in df.columns],
            "missing_%": [round(100 * df[c].isna().mean(), 2) for c in df.columns],
            "unique": [int(df[c].nunique(dropna=True)) for c in df.columns],
            "example": [
                ", ".join(map(str, df[c].dropna().unique()[:3])) if df[c].notna().any() else ""
                for c in df.columns
            ],
        }
    )
    return {
        "rows": int(df.shape[0]),
        "cols": int(df.shape[1]),
        "memory_kb": round(df.memory_usage(deep=True).sum() / 1024, 1),
        "roles": roles,
        "dtypes": dtypes,
        "missing_cells": int(df.isna().sum().sum()),
        "missing_pct": round(100 * df.isna().sum().sum() / max(df.size, 1), 2),
        "duplicate_rows": int(df.duplicated().sum()),
    }


def describe_numeric(df: pd.DataFrame, cols: Optional[List[str]] = None) -> pd.DataFrame:
    """Extended descriptive statistics: mean, median, mode, std, min, max, skew, kurtosis."""
    cols = cols if cols is not None else list(df.select_dtypes(include=[np.number]).columns)
    rows = []
    for c in cols:
        s = df[c].dropna()
        if s.empty:
            continue
        mode = s.mode()
        rows.append(
            {
                "column": c,
                "count": int(s.size),
                "mean": round(float(s.mean()), 4),
                "median": round(float(s.median()), 4),
                "mode": round(float(mode.iloc[0]), 4) if not mode.empty else np.nan,
                "std": round(float(s.std()), 4) if s.size > 1 else 0.0,
                "min": round(float(s.min()), 4),
                "q1": round(float(s.quantile(0.25)), 4),
                "q3": round(float(s.quantile(0.75)), 4),
                "max": round(float(s.max()), 4),
                "skew": round(float(s.skew()), 3) if s.size > 2 else np.nan,
                "kurtosis": round(float(s.kurt()), 3) if s.size > 3 else np.nan,
            }
        )
    return pd.DataFrame(rows)


def to_excel_bytes(sheets: Dict[str, pd.DataFrame]) -> bytes:
    """Bundle several tables into one .xlsx workbook in memory."""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="xlsxwriter") as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=str(name)[:31] or "sheet", index=False)
    return buf.getvalue()
