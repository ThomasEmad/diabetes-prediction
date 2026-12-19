"""Preprocessing that is always fitted inside a pipeline, so the test split
never leaks into imputation, encoding or scaling.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif, f_regression, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder, RobustScaler, StandardScaler, LabelEncoder

from .io_utils import map_sentinels


def detect_task(y: pd.Series) -> str:
    """Classification or regression, decided from the target itself."""
    if pd.api.types.is_numeric_dtype(y) and y.nunique(dropna=True) > 15:
        return "regression"
    return "classification"


def build_preprocessor(numeric_cols: Sequence[str], categorical_cols: Sequence[str],
                       scale: str = "standard", encode: str = "onehot",
                       numeric_impute: str = "median", categorical_impute: str = "most_frequent") -> ColumnTransformer:
    """One transformer per column type: impute, then scale or encode.

    scale: standard | minmax | robust | none
    encode: onehot | ordinal

    Columns listed in both groups are treated as numeric only (sg, al and su in
    the CKD data are ordinal clinical codes), which keeps the transformer's
    column selection unique.
    """
    numeric_cols = list(dict.fromkeys(numeric_cols))
    categorical_cols = [c for c in dict.fromkeys(categorical_cols) if c not in set(numeric_cols)]
    scalers = {"standard": StandardScaler(), "minmax": MinMaxScaler(), "robust": RobustScaler(), "none": "passthrough"}
    num_steps = [("imputer", SimpleImputer(strategy=numeric_impute))]
    if scale in scalers and scalers[scale] != "passthrough":
        num_steps.append(("scaler", scalers[scale]))

    if encode == "ordinal":
        cat_steps = [("imputer", SimpleImputer(strategy=categorical_impute)),
                     ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))]
    else:
        cat_steps = [("imputer", SimpleImputer(strategy=categorical_impute)),
                     ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), list(numeric_cols)),
            ("cat", Pipeline(cat_steps), list(categorical_cols)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def split_data(df: pd.DataFrame, target: str, features: Sequence[str], test_size: float = 0.2,
               stratify: bool = True, random_state: int = 42, groups: Optional[Sequence] = None):
    """Train/test split. With ``groups`` (e.g. a patient id) the same group never
    appears on both sides, which matters when one patient has many rows."""
    features = [c for c in dict.fromkeys(features) if c != target]  # unique, target excluded
    df, _ = map_sentinels(df)  # a visitor may never press the convert button; "?" must not become a category
    X = df[features]
    y = df[target]
    if groups is not None:
        from sklearn.model_selection import GroupShuffleSplit
        g = pd.Series(list(groups), index=df.index) if len(groups) == len(df) else df[groups]
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        train_idx, test_idx = next(splitter.split(X, y, groups=g))
        return X.iloc[train_idx], X.iloc[test_idx], y.iloc[train_idx], y.iloc[test_idx]
    strat = y if (stratify and detect_task(y) == "classification" and y.nunique() > 1) else None
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=strat)


def encode_target(y: pd.Series) -> Tuple[np.ndarray, Optional[LabelEncoder]]:
    """Text labels become integers for the algorithms; the encoder is returned
    so predictions can be mapped back to the original wording."""
    if pd.api.types.is_numeric_dtype(y):
        return y.to_numpy(), None
    le = LabelEncoder()
    return le.fit_transform(y.astype(str)), le


def class_balance(y: Sequence) -> pd.DataFrame:
    s = pd.Series(y)
    vc = s.value_counts()
    return pd.DataFrame({"class": vc.index.astype(str), "count": vc.to_numpy(),
                         "percent": (100 * vc / vc.sum()).round(2).to_numpy()})


def oversample(X: pd.DataFrame, y: np.ndarray, random_state: int = 42) -> Tuple[pd.DataFrame, np.ndarray]:
    """Random oversampling of the minority classes (no extra dependency needed)."""
    rng = np.random.default_rng(random_state)
    frame = X.copy()
    frame["__y__"] = y
    target_n = frame["__y__"].value_counts().max()
    parts = []
    for cls, g in frame.groupby("__y__"):
        if len(g) < target_n:
            idx = rng.choice(g.index.to_numpy(), size=target_n - len(g), replace=True)
            g = pd.concat([g, g.loc[idx]])
        parts.append(g)
    out = pd.concat(parts).sample(frac=1.0, random_state=random_state)
    return out.drop(columns="__y__").reset_index(drop=True), out["__y__"].to_numpy()


def feature_selection(X_train: pd.DataFrame, y_train: np.ndarray, k: int = 10,
                      method: str = "mutual_info", task: str = "classification") -> pd.DataFrame:
    """Rank features with a model-free score. Fitted on the training split only."""
    X_num = X_train.select_dtypes(include=[np.number])
    if X_num.empty:
        return pd.DataFrame()
    if method == "f_score":
        score_fn = f_classif if task == "classification" else f_regression
    elif method == "mutual_info":
        score_fn = mutual_info_classif if task == "classification" else f_regression
    else:
        score_fn = f_classif if task == "classification" else f_regression

    y_filled = pd.Series(y_train).fillna(pd.Series(y_train).mode().iloc[0] if pd.Series(y_train).isna().any() else 0)
    filled = X_num.fillna(X_num.median(numeric_only=True))
    scores, _ = score_fn(filled, y_filled)
    out = pd.DataFrame({"feature": filled.columns, "score": np.nan_to_num(scores)})
    out["rank"] = out["score"].rank(ascending=False, method="first").astype(int)
    return out.sort_values("score", ascending=False).head(max(k, 1)).reset_index(drop=True)


def low_variance_columns(X_train: pd.DataFrame, threshold: float = 0.0) -> List[str]:
    """Numeric columns whose variance is at or below the threshold."""
    num = X_train.select_dtypes(include=[np.number])
    if num.empty:
        return []
    sel = VarianceThreshold(threshold=threshold).fit(num.fillna(num.median()))
    return [c for c, keep in zip(num.columns, sel.get_support()) if not keep]


def correlation_prune(X_train: pd.DataFrame, threshold: float = 0.9) -> List[str]:
    """Return the columns to drop so no pair keeps a correlation above the threshold."""
    num = X_train.select_dtypes(include=[np.number]).fillna(X_train.select_dtypes(include=[np.number]).median())
    if num.shape[1] < 2:
        return []
    corr = num.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    return [c for c in upper.columns if (upper[c] > threshold).any()]


def engineered_features(df: pd.DataFrame, max_new: int = 6) -> Tuple[pd.DataFrame, List[str]]:
    """A few safe, generic derived features (bonus: automated feature engineering).

    Ratios between numeric columns that are strongly correlated with each other
    and the sum of the numeric block are cheap and explainable; nothing here
    uses the target, so it cannot leak.
    """
    out = df.copy()
    numeric = [c for c in out.select_dtypes(include=[np.number]).columns]
    created: List[str] = []
    if len(numeric) >= 2:
        corr = out[numeric].corr().abs()
        pairs = []
        for i, a in enumerate(numeric):
            for b in numeric[i + 1:]:
                v = corr.loc[a, b]
                if pd.notna(v):
                    pairs.append((v, a, b))
        pairs.sort(reverse=True)
        for v, a, b in pairs[:max_new]:
            if v < 0.5:
                break
            name = f"{a}_per_{b}"
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = out[a] / out[b].replace(0, np.nan)
            if ratio.notna().mean() > 0.5:
                out[name] = ratio
                created.append(name)
    return out, created
