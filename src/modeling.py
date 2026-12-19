"""Model zoo, tuning, evaluation, ensembles and persistence.

The evaluation protocol is the same everywhere: preprocessing lives inside the
pipeline, so every fit and every cross-validation fold sees imputation and
scaling learned from its own training part only.
"""
from __future__ import annotations

import warnings
from typing import Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier, ExtraTreesClassifier,
                              GradientBoostingClassifier, RandomForestClassifier,
                              StackingClassifier, VotingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error, precision_score, r2_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor

warnings.filterwarnings("ignore", category=FutureWarning)

RANDOM_STATE = 42


def classification_zoo(random_state: int = RANDOM_STATE) -> Dict[str, BaseEstimator]:
    """The algorithms the brief lists, each with settings that suit small data."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=random_state),
        "Decision Tree": DecisionTreeClassifier(random_state=random_state, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=8, random_state=random_state,
                                                 class_weight="balanced"),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "SVM": SVC(kernel="rbf", class_weight="balanced", random_state=random_state),
        "Naive Bayes": GaussianNB(),
        "Gradient Boosting": GradientBoostingClassifier(random_state=random_state),
    }


def regression_zoo(random_state: int = RANDOM_STATE) -> Dict[str, BaseEstimator]:
    return {
        "Linear Regression": LinearRegression(),
        "Ridge": Ridge(random_state=random_state),
        "KNN Regressor": KNeighborsRegressor(n_neighbors=5),
        "Random Forest Regressor": RandomForestRegressor(n_estimators=300, random_state=random_state),
        "Gradient Boosting Regressor": GradientBoostingRegressor(random_state=random_state),
    }


def ensemble_zoo(random_state: int = RANDOM_STATE) -> Dict[str, BaseEstimator]:
    """Bagging, boosting, voting and stacking: one of each family."""
    return {
        "Bagging (DT)": BaggingClassifier(estimator=DecisionTreeClassifier(random_state=random_state),
                                          n_estimators=30, random_state=random_state),
        "AdaBoost": AdaBoostClassifier(n_estimators=100, random_state=random_state),
        "Gradient Boosting": GradientBoostingClassifier(random_state=random_state),
        "Extra Trees": ExtraTreesClassifier(n_estimators=150, random_state=random_state, class_weight="balanced"),
        "Voting (LR+RF+SVM)": VotingClassifier(
            estimators=[
                ("lr", LogisticRegression(max_iter=2000, class_weight="balanced")),
                ("rf", RandomForestClassifier(n_estimators=150, random_state=random_state, class_weight="balanced")),
                ("svm", LinearSVC(class_weight="balanced", random_state=random_state, max_iter=5000)),
            ],
            voting="hard",
        ),
        "Stacking (LR+RF+SVM -> LR)": StackingClassifier(
            estimators=[
                ("lr", LogisticRegression(max_iter=2000, class_weight="balanced")),
                ("rf", RandomForestClassifier(n_estimators=150, random_state=random_state, class_weight="balanced")),
                ("svm", LinearSVC(class_weight="balanced", random_state=random_state, max_iter=5000)),
            ],
            final_estimator=LogisticRegression(max_iter=2000),
            cv=3,
            n_jobs=-1,
        ),
    }


PARAM_GRIDS: Dict[str, Dict[str, list]] = {
    "Logistic Regression": {"model__C": [0.1, 1, 10], "model__solver": ["lbfgs", "liblinear"]},
    "Decision Tree": {"model__max_depth": [3, 5, 7, None], "model__min_samples_leaf": [1, 3, 5]},
    "Random Forest": {"model__n_estimators": [200, 400], "model__max_depth": [None, 6, 10],
                      "model__min_samples_leaf": [1, 2, 4]},
    "KNN": {"model__n_neighbors": [3, 5, 7, 11], "model__weights": ["uniform", "distance"]},
    "SVM": {"model__C": [0.1, 1, 10], "model__gamma": ["scale", "auto"]},
    "Gradient Boosting": {"model__n_estimators": [100, 200], "model__learning_rate": [0.05, 0.1],
                          "model__max_depth": [2, 3]},
    "AdaBoost": {"model__n_estimators": [100, 200, 400], "model__learning_rate": [0.5, 1.0]},
    "Bagging (DT)": {"model__n_estimators": [50, 100, 200], "model__max_samples": [0.7, 0.9, 1.0]},
    "Extra Trees": {"model__n_estimators": [200, 400], "model__max_depth": [None, 8, 12]},
}


def make_pipeline(preprocessor, estimator) -> Pipeline:
    return Pipeline([("prep", preprocessor), ("model", estimator)])


def tune(pipeline: Pipeline, param_grid: Dict[str, list], X_train, y_train, cv: int = 5,
         scoring: str = "f1_weighted", n_jobs: int = -1) -> Tuple[Pipeline, Dict[str, object]]:
    """GridSearchCV on the full pipeline (preprocessing included, so no leakage)."""
    if not param_grid:
        pipeline.fit(X_train, y_train)
        return pipeline, {"best_params": {}, "best_score": float("nan")}
    splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=RANDOM_STATE) if scoring.startswith(("f1", "accuracy", "roc", "precision", "recall")) else cv
    search = GridSearchCV(pipeline, param_grid=param_grid, cv=splitter, scoring=scoring, n_jobs=n_jobs, refit=True)
    search.fit(X_train, y_train)
    return search.best_estimator_, {"best_params": search.best_params_, "best_score": round(float(search.best_score_), 4)}


def evaluate_classifier(estimator, X_test, y_test, labels: Optional[Sequence] = None) -> Dict[str, object]:
    """All the classification metrics the brief lists, plus the curves."""
    y_pred = estimator.predict(X_test)
    out: Dict[str, object] = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "report": classification_report(y_test, y_pred, output_dict=True, zero_division=0),
        "classes": list(estimator.classes_) if hasattr(estimator, "classes_") else list(labels or []),
    }
    try:
        if hasattr(estimator, "predict_proba"):
            proba = estimator.predict_proba(X_test)
            if proba.shape[1] == 2:
                out["roc_auc"] = round(float(roc_auc_score(y_test, proba[:, 1])), 4)
                out["roc_curve"] = roc_curve(y_test, proba[:, 1])
            else:
                out["roc_auc"] = round(float(roc_auc_score(y_test, proba, multi_class="ovr", average="weighted")), 4)
    except Exception:
        pass
    return out


def evaluate_regressor(estimator, X_test, y_test) -> Dict[str, object]:
    y_pred = estimator.predict(X_test)
    mse = float(mean_squared_error(y_test, y_pred))
    return {
        "mae": round(float(mean_absolute_error(y_test, y_pred)), 4),
        "mse": round(mse, 4),
        "rmse": round(float(np.sqrt(mse)), 4),
        "r2": round(float(r2_score(y_test, y_pred)), 4),
    }


def cross_validate(estimator, X, y, cv: int = 5, scoring: str = "f1_weighted") -> Dict[str, float]:
    splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=RANDOM_STATE) if scoring.startswith(("f1", "accuracy", "roc")) else cv
    scores = cross_val_score(estimator, X, y, cv=splitter, scoring=scoring, n_jobs=-1)
    return {"cv_mean": round(float(scores.mean()), 4), "cv_std": round(float(scores.std()), 4)}


def train_many(models: Dict[str, BaseEstimator], preprocessor_factory, X_train, y_train, X_test, y_test,
               task: str = "classification", cv: int = 5,
               cv_max_rows: int = 5000) -> Tuple[pd.DataFrame, Dict[str, Pipeline]]:
    """Fit every model on the same preprocessing and collect one metrics row each.

    Cross-validation refits the model ``cv`` times, so on a very large training
    set it runs on a random slice of ``cv_max_rows`` rows: the score is there to
    compare models against each other, and the held-out test set still scores
    every model on the full test rows.
    """
    rows, fitted = [], {}
    # Models with a class_weight switch get it from their own settings. The ones
    # without it (Gradient Boosting, AdaBoost) get the same idea as row weights,
    # so an 11% positive class is not drowned out by the majority.
    balanced_weights = None
    if task == "classification":
        from sklearn.utils.class_weight import compute_sample_weight
        balanced_weights = compute_sample_weight("balanced", y_train)
    if len(X_train) > cv_max_rows:
        rng = np.random.default_rng(7)
        keep = rng.choice(len(X_train), size=cv_max_rows, replace=False)
        X_cv, y_cv = X_train.iloc[keep], y_train[keep]
    else:
        X_cv, y_cv = X_train, y_train
    for name, est in models.items():
        pipe = make_pipeline(preprocessor_factory(), est)
        fitted_with_weights = False
        if balanced_weights is not None and "class_weight" not in est.get_params():
            try:
                pipe.fit(X_train, y_train, model__sample_weight=balanced_weights)
                fitted_with_weights = True
            except TypeError:
                fitted_with_weights = False  # KNN takes no row weights
        if not fitted_with_weights:
            pipe.fit(X_train, y_train)
        fitted[name] = pipe
        if task == "classification":
            m = evaluate_classifier(pipe, X_test, y_test)
            cvres = cross_validate(pipe, X_cv, y_cv, cv=cv)
            row = {"model": name, "accuracy": m["accuracy"], "precision": m["precision"],
                   "recall": m["recall"], "f1": m["f1"], "roc_auc": m.get("roc_auc", np.nan),
                   "cv_f1_mean": cvres["cv_mean"], "cv_f1_std": cvres["cv_std"]}
            # The small class is the one that matters when 11% of the rows are positive,
            # and the weighted scores above hide it, so it gets its own columns.
            per = m["report"]
            named = {k: v for k, v in per.items()
                     if isinstance(v, dict) and k not in ("accuracy", "macro avg", "weighted avg")}
            if len(named) > 1:
                small = min(named, key=lambda k: named[k].get("support", 0))
                row["class"] = small
                row["precision_small"] = round(float(named[small]["precision"]), 4)
                row["recall_small"] = round(float(named[small]["recall"]), 4)
                row["f1_small"] = round(float(named[small]["f1-score"]), 4)
            rows.append(row)
        else:
            m = evaluate_regressor(pipe, X_test, y_test)
            rows.append({"model": name, **m})
    return pd.DataFrame(rows).sort_values("f1" if task == "classification" else "r2", ascending=False).reset_index(drop=True), fitted


def feature_importance(pipeline: Pipeline, top: int = 15) -> pd.DataFrame:
    """Importances (or coefficients) mapped back to the encoded feature names."""
    model = pipeline.named_steps["model"]
    prep = pipeline.named_steps["prep"]
    try:
        names = list(prep.get_feature_names_out())
    except Exception:
        return pd.DataFrame()
    if hasattr(model, "feature_importances_"):
        values = model.feature_importances_
    elif hasattr(model, "coef_"):
        coef = model.coef_
        values = np.abs(coef).mean(axis=0) if coef.ndim > 1 else np.abs(coef)
    else:
        return pd.DataFrame()
    if len(values) != len(names):
        return pd.DataFrame()
    out = pd.DataFrame({"feature": names, "importance": np.asarray(values, dtype=float)})
    return out.sort_values("importance", ascending=False).head(top).reset_index(drop=True)


def save_model(pipeline: Pipeline, path) -> str:
    joblib.dump(pipeline, path)
    return str(path)


def load_model(path) -> Pipeline:
    return joblib.load(path)


def predict_frame(pipeline: Pipeline, df: pd.DataFrame) -> pd.DataFrame:
    """Predict on a raw frame and return the input plus the prediction column."""
    out = df.copy()
    out["prediction"] = pipeline.predict(df)
    if hasattr(pipeline, "predict_proba"):
        try:
            proba = pipeline.predict_proba(df)
            if proba.shape[1] == 2:
                out["probability"] = np.round(proba[:, 1], 4)
        except Exception:
            pass
    return out
