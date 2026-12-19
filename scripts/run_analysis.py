#!/usr/bin/env python3
"""End-to-end analysis pipeline for the CKD project.

Run:  python scripts/run_analysis.py [--tune] [--quick]

Writes every table to reports/, every figure to reports/figures/, the trained
model to models/, and a JSON summary (reports/metrics.json) that the report
builder and the presentation read. Nothing in the app is hard-coded to these
results: the app recomputes everything from whatever data is loaded.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

from src import cleaning, eda, io_utils, modeling, preprocessing, quality, viz
from src.config import DATA_DIR, FIG_DIR, MODEL_DIR, REPORT_DIR

ATTRIBUTES = {
    "age": ("Numeric", "Age in years", "years"),
    "bp": ("Numeric", "Blood pressure", "mm/Hg"),
    "sg": ("Nominal/ordinal", "Specific gravity of urine (1.005-1.025)", "ratio"),
    "al": ("Ordinal", "Albumin in urine (0-5)", "grade"),
    "su": ("Ordinal", "Sugar in urine (0-5)", "grade"),
    "rbc": ("Nominal", "Red blood cells in urine (normal/abnormal)", "text"),
    "pc": ("Nominal", "Pus cells (normal/abnormal)", "text"),
    "pcc": ("Nominal", "Pus cell clumps (present/notpresent)", "text"),
    "ba": ("Nominal", "Bacteria in urine (present/notpresent)", "text"),
    "bgr": ("Numeric", "Blood glucose, random", "mg/dl"),
    "bu": ("Numeric", "Blood urea", "mg/dl"),
    "sc": ("Numeric", "Serum creatinine", "mg/dl"),
    "sod": ("Numeric", "Sodium", "mEq/L"),
    "pot": ("Numeric", "Potassium", "mEq/L"),
    "hemo": ("Numeric", "Haemoglobin", "g/dl"),
    "pcv": ("Numeric", "Packed cell volume", "%"),
    "wbcc": ("Numeric", "White blood cell count", "cells/cmm"),
    "rbcc": ("Numeric", "Red blood cell count", "millions/cmm"),
    "htn": ("Nominal", "Hypertension (yes/no)", "text"),
    "dm": ("Nominal", "Diabetes mellitus (yes/no)", "text"),
    "cad": ("Nominal", "Coronary artery disease (yes/no)", "text"),
    "appet": ("Nominal", "Appetite (good/poor)", "text"),
    "pe": ("Nominal", "Pedal oedema (yes/no)", "text"),
    "ane": ("Nominal", "Anaemia (yes/no)", "text"),
    "class": ("Target", "Chronic kidney disease (ckd/notckd)", "text"),
}


def save_fig(fig, name: str) -> str:
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    return str(path)


def main(tune: bool = False, quick: bool = False) -> dict:
    metrics: dict = {}

    # ---------- 1. load ----------
    raw_path = DATA_DIR / "uci_ckd.csv"
    df, load_log = io_utils.load_dataset(raw_path)
    metrics["load_log"] = load_log
    print(f"Loaded {df.shape[0]} rows x {df.shape[1]} columns")

    # ---------- 2. quality before cleaning ----------
    q_before = quality.quality_report(df)
    q_before["missing"].to_csv(REPORT_DIR / "missing_before.csv", index=False)
    q_before["outliers"].to_csv(REPORT_DIR / "outliers.csv", index=False)
    pd.DataFrame(q_before["issues"]).to_csv(REPORT_DIR / "quality_issues.csv", index=False)
    metrics["quality_before"] = q_before["scores"]
    save_fig(viz.missing_bar(df), "missing")
    save_fig(viz.quality_bars(q_before["scores"]), "quality")

    # ---------- 3. cleaning ----------
    log = []
    df_clean, l = cleaning.drop_duplicates(df); log += l
    df_clean, l = cleaning.normalise_categories(df_clean,
                                                [c for c in df_clean.columns if df_clean[c].dtype == object and c != "class"])
    log += l
    miss_tbl = cleaning.missing_table(df_clean)
    plan = {row["column"]: row["suggested"] for _, row in miss_tbl.iterrows() if row["missing"] > 0}
    df_clean, l = cleaning.impute(df_clean, plan); log += l
    metrics["cleaning_log"] = log
    metrics["imputation_plan"] = plan
    metrics["rows_after_cleaning"] = int(len(df_clean))
    metrics["missing_after_cleaning"] = int(df_clean.isna().sum().sum())
    q_after = quality.quality_score(df_clean)
    metrics["quality_after"] = q_after
    df_clean.to_csv(REPORT_DIR / "cleaned_dataset.csv", index=False)

    # ---------- 4. EDA ----------
    roles = io_utils.column_roles(df_clean)
    numeric_cols = [c for c in roles["numeric"]]
    categorical_cols = [c for c in roles["categorical"] if c != "class"]
    describe = io_utils.describe_numeric(df_clean, numeric_cols)
    describe.to_csv(REPORT_DIR / "descriptive_stats.csv", index=False)
    class_profile = eda.class_profile(df_clean, "class")
    class_profile.to_csv(REPORT_DIR / "class_profile.csv", index=False)
    target_assoc = eda.target_association(df_clean, "class")
    target_assoc.to_csv(REPORT_DIR / "target_association.csv", index=False)
    corr = eda.correlation_matrix(df_clean)
    corr.to_csv(REPORT_DIR / "correlation.csv")
    top_corr = eda.top_correlations(corr, 10)
    top_corr.to_csv(REPORT_DIR / "top_correlations.csv", index=False)
    cat_assoc = eda.categorical_associations(df_clean)
    cat_assoc.to_csv(REPORT_DIR / "categorical_associations.csv", index=False)
    eda.frequency_table(df_clean, "class").to_csv(REPORT_DIR / "class_balance.csv", index=False)
    save_fig(viz.histogram(df_clean, "hemo", hue="class"), "dist_hemo")
    save_fig(viz.boxplot(df_clean, "hemo", by="class"), "box_hemo")
    save_fig(viz.heatmap(corr), "heatmap")
    save_fig(viz.target_balance(df_clean, "class"), "class_balance")
    save_fig(viz.scatter(df_clean, "hemo", "pcv", hue="class"), "scatter_hemo_pcv")
    save_fig(viz.count_plot(df_clean, "htn", hue="class"), "htn_by_class")

    # ---------- 5. split ----------
    features = [c for c in df_clean.columns if c != "class"]
    X_train, X_test, y_train, y_test = preprocessing.split_data(df_clean, "class", features, 0.2, True)
    y_train_enc, label_encoder = preprocessing.encode_target(y_train)
    y_test_enc, _ = preprocessing.encode_target(y_test)
    metrics["split"] = {"train": int(len(X_train)), "test": int(len(X_test)),
                        "class_order": list(label_encoder.classes_) if label_encoder else [0, 1]}
    print(f"Train {len(X_train)} / Test {len(X_test)}")

    # ---------- 6. preprocessing experiment ----------
    from sklearn.feature_selection import SelectKBest, f_classif
    from sklearn.pipeline import Pipeline as SkPipeline

    rows = []
    for impute in (["mean", "median"] if not quick else ["median"]):
        for scale in (["standard", "minmax", "none"] if not quick else ["standard"]):
            for enc in (["onehot", "ordinal"] if not quick else ["onehot"]):
                for k in ([None, 10] if not quick else [None]):
                    prep = preprocessing.build_preprocessor(numeric_cols, categorical_cols, scale, enc,
                                                            impute, "most_frequent")
                    steps = [("prep", prep)]
                    if k:
                        steps.append(("select", SelectKBest(f_classif, k=k)))
                    steps.append(("model", modeling.LogisticRegression(
                        max_iter=2000, class_weight="balanced", random_state=42)))
                    pipe = SkPipeline(steps)
                    cv = modeling.cross_validate(pipe, X_train, y_train_enc, cv=5)
                    rows.append({"imputation": impute, "scaling": scale, "encoding": enc,
                                 "feature_selection": "all" if k is None else f"top {k}",
                                 "cv_f1_mean": cv["cv_mean"], "cv_f1_std": cv["cv_std"]})
    experiment = pd.DataFrame(rows).sort_values("cv_f1_mean", ascending=False).reset_index(drop=True)
    experiment.to_csv(REPORT_DIR / "preprocessing_experiment.csv", index=False)
    metrics["experiment"] = experiment.to_dict(orient="records")

    # ---------- 7. leakage comparison ----------
    # Both runs cross-validate the SAME training rows, so the only difference is
    # whether the imputer, encoder and scaler were fitted on all rows or on the
    # training rows only. (An earlier version compared different samples, which
    # is not a fair test; the notebook shows the same corrected comparison.)
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression as LR
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.model_selection import cross_val_score, StratifiedKFold

    full_X = df_clean[features]
    leaked_prep = ColumnTransformer([
        ("num", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), numeric_cols),
        ("cat", Pipeline([("i", SimpleImputer(strategy="most_frequent")),
                          ("e", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), categorical_cols),
    ])
    leaked_all = pd.DataFrame(leaked_prep.fit_transform(full_X), index=full_X.index,
                              columns=leaked_prep.get_feature_names_out())
    leaked_X = leaked_all.loc[X_train.index]
    y_all_enc = label_encoder.transform(df_clean["class"].astype(str)) if label_encoder else df_clean["class"].to_numpy()
    y_train_for_leak = pd.Series(y_all_enc, index=df_clean.index).loc[X_train.index]
    leaked_scores = cross_val_score(LR(max_iter=2000, class_weight="balanced"), leaked_X, y_train_for_leak,
                                    cv=StratifiedKFold(5, shuffle=True, random_state=42), scoring="f1_weighted")
    clean_pipe = modeling.make_pipeline(
        preprocessing.build_preprocessor(numeric_cols, categorical_cols, "standard", "onehot", "median", "most_frequent"),
        LR(max_iter=2000, class_weight="balanced"))
    clean_scores = cross_val_score(clean_pipe, X_train, y_train_enc,
                                   cv=StratifiedKFold(5, shuffle=True, random_state=42), scoring="f1_weighted")
    metrics["leakage"] = {"leaked": round(float(leaked_scores.mean()), 4), "clean": round(float(clean_scores.mean()), 4),
                          "note": "same training rows, only the fitting data differs"}
    print("leakage", metrics["leakage"])

    # ---------- 8. feature scores ----------
    fs = preprocessing.feature_selection(X_train, y_train_enc, k=12, method="f_score")
    fs.to_csv(REPORT_DIR / "feature_scores.csv", index=False)
    save_fig(viz.feature_importance_plot(fs["feature"].tolist(), fs["score"].tolist(),
                                         "Univariate feature scores (training split)"), "feature_scores")

    # ---------- 9. models ----------
    fac = lambda: preprocessing.build_preprocessor(numeric_cols, categorical_cols, "standard", "onehot",
                                                   "median", "most_frequent")
    results, fitted = modeling.train_many(modeling.classification_zoo(), fac, X_train, y_train_enc,
                                          X_test, y_test_enc, "classification", cv=5)
    results.to_csv(REPORT_DIR / "model_comparison.csv", index=False)
    metrics["models"] = results.to_dict(orient="records")
    print(results.to_string())

    ensembles, fitted_ens = modeling.train_many(modeling.ensemble_zoo(), fac, X_train, y_train_enc,
                                                X_test, y_test_enc, "classification", cv=5)
    ensembles.to_csv(REPORT_DIR / "ensemble_comparison.csv", index=False)
    metrics["ensembles"] = ensembles.to_dict(orient="records")

    # ---------- 10. tuning the shortlist ----------
    tuned_rows = []
    if tune:
        shortlist = ["Logistic Regression", "Random Forest", "SVM"]
        for name in shortlist:
            est = modeling.classification_zoo()[name]
            pipe = modeling.make_pipeline(fac(), est)
            best, info = modeling.tune(pipe, modeling.PARAM_GRIDS.get(name, {}), X_train, y_train_enc, cv=5)
            m = modeling.evaluate_classifier(best, X_test, y_test_enc)
            tuned_rows.append({"model": name, "best_params": json.dumps(info["best_params"]),
                               "cv_best": info["best_score"], "accuracy": m["accuracy"],
                               "precision": m["precision"], "recall": m["recall"], "f1": m["f1"],
                               "roc_auc": m.get("roc_auc")})
            fitted[name] = best
        tuned = pd.DataFrame(tuned_rows)
        tuned.to_csv(REPORT_DIR / "tuned_models.csv", index=False)
        metrics["tuned"] = tuned_rows
        print(tuned.to_string())

    # ---------- 11. best model ----------
    all_results = pd.concat([results, ensembles], ignore_index=True)
    all_results.to_csv(REPORT_DIR / "all_models.csv", index=False)
    # Choose on cross-validated F1 (more stable than one test split), then test F1, then simplicity.
    rank = all_results.sort_values(["cv_f1_mean", "f1"], ascending=False).reset_index(drop=True)
    best_name = rank.iloc[0]["model"]
    best_pipe = fitted_ens.get(best_name) or fitted[best_name]
    best_metrics = modeling.evaluate_classifier(best_pipe, X_test, y_test_enc)
    metrics["best"] = {"model": best_name, "accuracy": best_metrics["accuracy"], "precision": best_metrics["precision"],
                       "recall": best_metrics["recall"], "f1": best_metrics["f1"],
                       "roc_auc": best_metrics.get("roc_auc")}
    print("best", metrics["best"])

    model_path = MODEL_DIR / "best_model.joblib"
    import joblib
    joblib.dump({"pipeline": best_pipe, "features": features, "classes": list(best_pipe.classes_),
                 "label_encoder": label_encoder}, model_path)

    cm = best_metrics["confusion_matrix"]
    save_fig(viz.confusion_matrix_plot(cm, [str(c) for c in best_pipe.classes_],
                                       f"Confusion matrix - {best_name}"), "confusion")
    if "roc_curve" in best_metrics:
        fpr, tpr, _ = best_metrics["roc_curve"]
        save_fig(viz.roc_plot(fpr, tpr, best_metrics["roc_auc"], f"ROC curve - {best_name}"), "roc")
    save_fig(viz.model_comparison_bar(results, "f1"), "model_bar")
    save_fig(viz.model_comparison_bar(ensembles, "f1"), "ensemble_bar")

    # Model-agnostic importance: permute each original clinical variable and
    # measure how much weighted F1 drops. Works for stacking, which has no
    # native importances.
    from sklearn.inspection import permutation_importance
    perm = permutation_importance(best_pipe, X_test, y_test_enc, scoring="f1_weighted",
                                  n_repeats=15, random_state=42, n_jobs=-1)
    imp = pd.DataFrame({"feature": X_test.columns, "importance": perm.importances_mean.round(4),
                        "std": perm.importances_std.round(4)}).sort_values("importance", ascending=False)
    imp.to_csv(REPORT_DIR / "feature_importance.csv", index=False)
    metrics["permutation_importance"] = imp.head(12).to_dict(orient="records")
    metrics["complete_rows_raw"] = int(df.dropna().shape[0])
    if not imp.empty:
        save_fig(viz.feature_importance_plot(imp["feature"].tolist(), imp["importance"].tolist(),
                                             f"Permutation importance - {best_name}"), "importance")

    # ---------- 12. attribute table ----------
    attr_rows = []
    for c in df.columns:
        kind, desc, unit = ATTRIBUTES.get(c, ("-", "-", "-"))
        s = df[c]
        attr_rows.append({"attribute": c, "type": kind, "description": desc, "unit": unit,
                          "missing": int(s.isna().sum()),
                          "example": str(s.dropna().iloc[0]) if s.notna().any() else ""})
    attr_df = pd.DataFrame(attr_rows)
    attr_df.to_csv(REPORT_DIR / "attribute_dictionary.csv", index=False)

    # ---------- 13. summary json ----------
    metrics["dataset"] = {"rows": int(df.shape[0]), "cols": int(df.shape[1]),
                          "numeric": len(numeric_cols), "categorical": len(categorical_cols)}
    metrics["top_correlations"] = top_corr.to_dict(orient="records")
    metrics["target_association"] = target_assoc.head(8).to_dict(orient="records")
    metrics["class_profile"] = class_profile.to_dict(orient="records")
    metrics["class_balance"] = eda.frequency_table(df_clean, "class").to_dict(orient="records")
    (REPORT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    print("wrote", REPORT_DIR / "metrics.json")
    return metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", action="store_true", help="also run GridSearchCV on a shortlist")
    ap.add_argument("--quick", action="store_true", help="smaller experiment grid")
    args = ap.parse_args()
    main(tune=args.tune, quick=args.quick)
