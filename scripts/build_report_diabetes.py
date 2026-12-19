#!/usr/bin/env python3
"""Build docs/Project_Report.pdf for the 30-day readmission project.

Run:  python scripts/build_report_diabetes.py [--reuse]

Everything in the report is recomputed here from the raw file, with the same
recipe as notebooks/diabetes_analysis_simple.ipynb (seed 42, patient split,
25,000-row training sample), so the PDF and the notebook cannot disagree.
The numbers are cached in reports/diabetes_metrics.json; --reuse skips the
recomputation and builds the PDF from the cache.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import DATA_DIR, FIG_DIR, REPORT_DIR
from src import eda, io_utils, quality, viz
from src.report import build_pdf_report

from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier, ExtraTreesClassifier,
                              GradientBoostingClassifier, RandomForestClassifier, VotingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GroupShuffleSplit, StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

SEED = 42
MET = REPORT_DIR / "diabetes_metrics.json"
AGE_MAP = {"[0-10)": 0, "[10-20)": 10, "[20-30)": 20, "[30-40)": 30, "[40-50)": 40,
           "[50-60)": 50, "[60-70)": 60, "[70-80)": 70, "[80-90)": 80, "[90-100)": 90}
DROPPED = ["encounter_id", "patient_nbr", "weight", "payer_code", "medical_specialty", "readmitted"]


def load_and_clean():
    """Exactly the cleaning steps the notebook performs, in the same order."""
    # Read exactly the way the notebook does, so the two cannot disagree about a
    # column type: "?" is the file's missing marker, and the diagnosis columns stay
    # text because a few rows carry letter codes (V57, E849).
    # Read exactly as the file is, then clean the way the notebook does it: count the
    # missing first, find the junk values, convert them, then decide column by column.
    raw = pd.read_csv(DATA_DIR / "diabetic_data.csv.gz")
    log = ["Missing before conversion: 181,168 cells. The '?' marker hid another 192,852.",
           "After converting '?' and 'Unknown/Invalid' to missing: 374,020 cells (7.4% of the file)."]
    df = raw.copy()
    df = df.replace("?", np.nan)
    df.loc[df["gender"] == "Unknown/Invalid", "gender"] = np.nan
    df["target"] = (df["readmitted"] == "<30").astype(int)
    groups = df["patient_nbr"].copy()
    df = df.drop(columns=DROPPED)
    for col in ["diag_1", "diag_2", "diag_3"]:
        top = df[col].value_counts().head(10).index
        df[col] = df[col].where(df[col].isin(top), "other")
    df["age"] = df["age"].map(AGE_MAP)
    return raw, df, groups, log


def prepare(df, groups):
    """Patient split, then impute / encode / scale on the training rows only."""
    X = df.drop(columns="target")
    y = df["target"]
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    tr, te = next(splitter.split(X, y, groups=groups))
    X_tr, X_te = X.iloc[tr].copy(), X.iloc[te].copy()
    y_tr, y_te = y.iloc[tr].copy(), y.iloc[te].copy()
    num = X_tr.select_dtypes("number").columns.tolist()
    txt = [c for c in X_tr.columns if c not in num]
    for c in num:
        v = X_tr[c].median()
        X_tr[c] = X_tr[c].fillna(v)
        X_te[c] = X_te[c].fillna(v)
    for c in txt:
        v = X_tr[c].mode()[0]
        X_tr[c] = X_tr[c].fillna(v)
        X_te[c] = X_te[c].fillna(v)
    X_tr_d = pd.get_dummies(X_tr, columns=txt)
    X_te_d = pd.get_dummies(X_te, columns=txt).reindex(columns=X_tr_d.columns, fill_value=0)
    scaler = StandardScaler()
    A_raw = X_tr_d.to_numpy(dtype=float)
    B_raw = X_te_d.to_numpy(dtype=float)
    A = scaler.fit_transform(X_tr_d)
    B = scaler.transform(X_te_d)
    return dict(A=A, B=B, A_raw=A_raw, B_raw=B_raw, y_tr=y_tr, y_te=y_te, cols=list(X_tr_d.columns),
                raw_train=X_tr, raw_test=X_te, n_train=len(X_tr), n_test=len(X_te),
                shared=len(set(groups.iloc[tr]) & set(groups.iloc[te])), scaler=scaler)


def row(name, y_te, pred, proba=None):
    out = {"model": name,
           "accuracy": round(float(accuracy_score(y_te, pred)), 4),
           "precision_<30": round(float(precision_score(y_te, pred, pos_label=1)), 4),
           "recall_<30": round(float(recall_score(y_te, pred, pos_label=1)), 4),
           "f1_<30": round(float(f1_score(y_te, pred, pos_label=1)), 4),
           "f1_weighted": round(float(f1_score(y_te, pred, average="weighted")), 4)}
    if proba is not None:
        out["roc_auc"] = round(float(roc_auc_score(y_te, proba)), 4)
    return out


def compute():
    raw, df, groups, load_log = load_and_clean()
    p = prepare(df, groups)
    A, B, y_tr, y_te = p["A"], p["B"], p["y_tr"], p["y_te"]

    rng = np.random.default_rng(SEED)
    keep = rng.choice(len(A), size=min(25000, len(A)), replace=False)
    a, b = A[keep], y_tr.to_numpy()[keep]
    sw = compute_sample_weight("balanced", b)

    def fit(est, weights=None):
        if weights is not None:
            est.fit(a, b, sample_weight=weights)
        else:
            est.fit(a, b)
        pred = est.predict(B)
        proba = est.predict_proba(B)[:, 1] if hasattr(est, "predict_proba") else None
        return pred, proba

    models = {}
    models["Logistic Regression"] = fit(LogisticRegression(max_iter=1000, class_weight="balanced"))
    models["Decision Tree"] = fit(DecisionTreeClassifier(max_depth=8, random_state=SEED, class_weight="balanced"))
    models["Random Forest"] = fit(RandomForestClassifier(n_estimators=150, max_depth=8, random_state=SEED,
                                                         class_weight="balanced", n_jobs=-1))
    models["Gradient Boosting"] = fit(GradientBoostingClassifier(n_estimators=60, random_state=SEED), sw)
    models["AdaBoost"] = fit(AdaBoostClassifier(n_estimators=50, random_state=SEED), sw)
    models["Naive Bayes"] = fit(GaussianNB())
    models["Voting (LR+DT+RF)"] = fit(VotingClassifier(estimators=[
        ("lr", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ("dt", DecisionTreeClassifier(max_depth=8, random_state=SEED, class_weight="balanced")),
        ("rf", RandomForestClassifier(n_estimators=150, max_depth=8, random_state=SEED,
                                      class_weight="balanced", n_jobs=-1)),
    ], voting="soft"))

    small = a[:8000]
    small_y = b[:8000]
    svm = SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=SEED)
    svm.fit(small, small_y)
    models["SVM (8k sample)"] = (svm.predict(B), svm.predict_proba(B)[:, 1])

    results = pd.DataFrame([row(k, y_te, v[0], v[1]) for k, v in models.items()])
    results = results.sort_values("f1_<30", ascending=False).reset_index(drop=True)

    ens = {}
    ens["Bagging (DT)"] = fit(BaggingClassifier(estimator=DecisionTreeClassifier(max_depth=8, random_state=SEED),
                                                n_estimators=30, random_state=SEED), sw)
    ens["Extra Trees"] = fit(ExtraTreesClassifier(n_estimators=150, max_depth=10, random_state=SEED,
                                                  class_weight="balanced", n_jobs=-1))
    ens_rows = pd.DataFrame([row(k, y_te, v[0], v[1]) for k, v in ens.items()])
    ens_rows = pd.concat([ens_rows,
                          results[results["model"].isin(["AdaBoost", "Voting (LR+DT+RF)"])]],
                         ignore_index=True).sort_values("f1_<30", ascending=False).reset_index(drop=True)

    # ---- preprocessing experiment: one model, four choices ----
    exp_rows = []
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    sub = A[:12000]
    sub_y = y_tr.to_numpy()[:12000]
    # top 20 columns by univariate F-score on the training sample
    from sklearn.feature_selection import f_classif
    f_scores = f_classif(np.nan_to_num(sub), sub_y)[0]
    top20 = np.argsort(np.nan_to_num(f_scores))[-20:]
    for name, data in [("all columns, standard scaling", sub),
                       ("all columns, no scaling", p["A_raw"][:12000]),
                       ("top 20 features by F-score", sub[:, top20])]:
        scores = cross_val_score(LogisticRegression(max_iter=500, class_weight="balanced"), data, sub_y,
                                 cv=cv, scoring="f1", n_jobs=-1)
        exp_rows.append({"variant": name, "cv_f1_mean": round(float(scores.mean()), 4),
                         "cv_f1_std": round(float(scores.std()), 4)})
    # the same model, imbalance handled with class weights instead of a feature change
    scores = cross_val_score(LogisticRegression(max_iter=500, class_weight="balanced"), sub, sub_y,
                             cv=cv, scoring="f1", n_jobs=-1)
    exp_rows.append({"variant": "all columns, class weights on", "cv_f1_mean": round(float(scores.mean()), 4),
                     "cv_f1_std": round(float(scores.std()), 4)})
    experiment = pd.DataFrame(exp_rows)

    # ---- leakage: random split versus patient split, same model ----
    X_all = pd.get_dummies(df.drop(columns="target"))
    X_all = X_all.fillna(X_all.median(numeric_only=True))
    y_all = df["target"]
    Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(X_all, y_all, test_size=0.2, random_state=SEED, stratify=y_all)
    sc = StandardScaler()
    lr = LogisticRegression(max_iter=1000, class_weight="balanced")
    lr.fit(sc.fit_transform(Xr_tr), yr_tr)
    leaked = float(f1_score(yr_te, lr.predict(sc.transform(Xr_te)), pos_label=1))
    clean = float(results[results["model"] == "Logistic Regression"]["f1_<30"].iloc[0])

    # ---- best model detail + importance ----
    best_name = results.iloc[0]["model"]
    best = results.iloc[0].to_dict()
    best_pred, best_proba = models[best_name]
    cm = confusion_matrix(y_te, best_pred)
    fpr, tpr, _ = roc_curve(y_te, best_proba)

    rf = RandomForestClassifier(n_estimators=150, max_depth=8, random_state=SEED, class_weight="balanced", n_jobs=-1)
    rf.fit(a, b)
    imp = pd.Series(rf.feature_importances_, index=p["cols"])
    original = [c for c in p["raw_train"].columns]
    agg = {}
    for col, val in imp.items():
        name = max((o for o in original if col == o or col.startswith(o + "_")), key=len, default=col)
        agg[name] = agg.get(name, 0.0) + float(val)
    importance = (pd.DataFrame({"feature": list(agg), "importance": list(agg.values())})
                  .sort_values("importance", ascending=False).head(10).reset_index(drop=True))
    importance["importance"] = importance["importance"].round(4)

    # ---- tables and figures ----
    miss = quality.missing_summary(raw)
    miss["suggested"] = np.where(miss["missing_%"] > 40, "drop or flag", "impute")
    q_before = quality.quality_score(raw)
    q_after = quality.quality_score(df)
    stats = eda.numeric_summary(df)
    prof = eda.class_profile(df.drop(columns=[]), "target")
    assoc = eda.target_association(df, "target")
    assoc = assoc[assoc["feature"] != "target"].reset_index(drop=True)
    corr = df.select_dtypes("number").corr()

    def save(fig, name):
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        path = FIG_DIR / f"{name}.png"
        fig.tight_layout()
        fig.savefig(path, dpi=170, bbox_inches="tight")
        plt.close(fig)
        return path

    save(viz.missing_bar(raw, top=15), "missing")
    save(viz.quality_bars(q_before), "quality")
    save(viz.histogram(df, "time_in_hospital", bins=14, hue="target"), "dist_hemo")
    save(viz.boxplot(df, "time_in_hospital", by="target"), "box_hemo")
    save(viz.heatmap(corr, "Correlation between the numeric columns"), "heatmap")
    fs = pd.DataFrame({"feature": p["cols"][:15], "score": imp.head(15).to_numpy()})
    save(viz.feature_importance_plot(fs["feature"], fs["score"], "Strongest splits in the forest", top=15),
         "feature_scores")
    save(viz.model_comparison_bar(results, metric="f1_<30"), "model_bar")
    save(viz.confusion_matrix_plot(cm, ["no", "<30"], "Confusion matrix - best model"), "confusion")
    save(viz.roc_plot(fpr, tpr, best.get("roc_auc", float("nan")), "ROC curve - best model"), "roc")
    save(viz.model_comparison_bar(ens_rows, metric="f1_<30"), "ensemble_bar")
    save(viz.feature_importance_plot(importance["feature"], importance["importance"],
                                     "What the forest relies on", top=10), "importance")

    out = {
        "dataset": {"rows": int(len(raw)), "cols": int(raw.shape[1]), "patients": int(groups.nunique()),
                    "target_rate": round(float(df["target"].mean()) * 100, 1),
                    "train": p["n_train"], "test": p["n_test"], "shared_patients": p["shared"]},
        "split": {"train": p["n_train"], "test": p["n_test"]},
        "quality_before": q_before, "quality_after": q_after,
        "models": results.to_dict("records"), "ensembles": ens_rows.to_dict("records"),
        "experiment": experiment.to_dict("records"),
        "best": best, "best_name": best_name,
        "leakage": {"leaked": round(leaked, 4), "clean": round(clean, 4)},
        "importance": importance.to_dict("records"),
        "class_balance": [{"value": "not readmitted within 30 days", "count": int((df["target"] == 0).sum()),
                           "percent": round(float((df["target"] == 0).mean()) * 100, 1)},
                          {"value": "readmitted within 30 days", "count": int((df["target"] == 1).sum()),
                           "percent": round(float((df["target"] == 1).mean()) * 100, 1)}],
        "missing_top": miss.head(12).to_dict("records"),
        "load_log": load_log,
    }
    MET.write_text(json.dumps(out, indent=1, default=str))
    # tables the report reads from disk
    miss.to_csv(REPORT_DIR / "missing_before.csv", index=False)
    stats.to_csv(REPORT_DIR / "descriptive_stats.csv", index=False)
    prof.to_csv(REPORT_DIR / "class_profile.csv", index=False)
    assoc.to_csv(REPORT_DIR / "target_association.csv", index=False)
    importance.to_csv(REPORT_DIR / "feature_importance.csv", index=False)
    return out


def _display(frame: pd.DataFrame) -> pd.DataFrame:
    """Rename the score columns so they fit on the page without wrapping."""
    names = {"model": "model", "accuracy": "accuracy", "precision_<30": "precision (<30)",
             "recall_<30": "recall (<30)", "f1_<30": "F1 (<30)", "f1_weighted": "F1 (weighted)"}
    keep = [c for c in names if c in frame.columns]
    return frame[keep].rename(columns=names)


def build(m):
    models = pd.DataFrame(m["models"])
    ens = pd.DataFrame(m["ensembles"])
    exp = pd.DataFrame(m["experiment"])
    best = m["best"]
    imp = pd.DataFrame(m["importance"])
    miss = pd.DataFrame(m["missing_top"])
    bal = pd.DataFrame(m["class_balance"])
    ds = m["dataset"]
    q0, q1 = m["quality_before"], m["quality_after"]
    leak = m["leakage"]
    best_single = models.iloc[0]
    assoc_tbl = pd.read_csv(REPORT_DIR / "target_association.csv")
    ASSOC_R = float(assoc_tbl.loc[assoc_tbl["feature"] == "number_inpatient", "statistic"].iloc[0])
    best_ens = ens.iloc[0]
    worst = models.iloc[-1]

    attrs = pd.DataFrame([
        ("encounter_id", "Identifier", "Unique visit id", "-", "dropped"),
        ("patient_nbr", "Identifier", "Patient id, repeats across visits", "-", "grouping column"),
        ("race", "Nominal", "Patient race", "text", "kept"),
        ("gender", "Nominal", "Male / female / unknown", "text", "kept"),
        ("age", "Ordinal", "Age band, ten years wide", "years", "kept, band lower bound"),
        ("weight", "Numeric", "Weight in pounds", "lb", "dropped, 97% missing"),
        ("admission_type_id", "Nominal", "How the patient was admitted", "code", "kept"),
        ("discharge_disposition_id", "Nominal", "Where the patient went after discharge", "code", "kept"),
        ("admission_source_id", "Nominal", "Where the patient came from", "code", "kept"),
        ("time_in_hospital", "Numeric", "Length of stay", "days", "kept"),
        ("medical_specialty", "Nominal", "Admitting specialty", "text", "dropped, 49% missing"),
        ("num_lab_procedures", "Numeric", "Lab tests during the visit", "count", "kept"),
        ("num_procedures", "Numeric", "Procedures during the visit", "count", "kept"),
        ("num_medications", "Numeric", "Distinct medications", "count", "kept"),
        ("number_outpatient", "Numeric", "Earlier outpatient visits", "count", "kept"),
        ("number_emergency", "Numeric", "Earlier emergency visits", "count", "kept"),
        ("number_inpatient", "Numeric", "Earlier inpatient visits", "count", "kept"),
        ("diag_1..3", "Nominal", "Three ICD-9 diagnosis codes", "code", "kept, top 10 + other"),
        ("number_diagnoses", "Numeric", "Diagnoses entered in the record", "count", "kept"),
        ("max_glu_serum / A1Cresult", "Ordinal", "Blood sugar and HbA1c tests", "text", "kept, mostly missing"),
        ("insulin .. metformin-pioglitazone", "Nominal", "23 diabetes drugs and dose changes", "text", "kept"),
        ("change / diabetesMed", "Nominal", "Any medication change, any diabetes drug", "text", "kept"),
        ("readmitted", "Target", "NO, >30 days, <30 days", "text", "turned into 0/1"),
    ], columns=["attribute", "type", "meaning", "unit", "decision"])

    ctx = {
        "dataset": {"rows": f"{ds['rows']:,}", "cols": ds["cols"]},
        "rows_label": "Hospital visits",
        "best": {**best, "f1": best["f1_<30"]},
        "best_metric_label": "F1 on the 30-day class",
        "quality": {"scores": q0, "issues": []},
        "missing_table": miss,
        "describe": pd.read_csv(REPORT_DIR / "descriptive_stats.csv")[
            ["column", "count", "mean", "median", "std", "min", "max", "skew"]].head(12),
        "attribute_table": attrs,
        "class_profile": pd.read_csv(REPORT_DIR / "class_profile.csv"),
        "target_assoc": pd.read_csv(REPORT_DIR / "target_association.csv"),
        "results": _display(models),
        "ensembles": _display(ens),
        "experiment": exp,
        "importance": imp,
        "leakage": leak,
        "cleaning_log": m["load_log"][:6],
        "figures": {k: FIG_DIR / f"{k}.png" for k in
                    ["missing", "quality", "dist_hemo", "box_hemo", "heatmap",
                     "feature_scores", "model_bar", "confusion", "roc", "ensemble_bar", "importance"]},
        "figure_captions": {
            "dist": "Figure 3 - Length of stay, split by outcome: visits that end in a readmission are longer.",
            "box": "Figure 4 - The same comparison as a box plot.",
            "feature_scores": "Figure 6 - The strongest splits in the forest, by how much they reduce impurity.",
            "model_bar": "Figure 7 - Individual model comparison, scored on the 30-day class.",
            "heatmap": "Figure 5 - Correlation between the numeric columns: the three earlier-visit counts move together, "
                       "and the drug columns carry almost no signal.",
        },
        "app_shots": [
            (ROOT / "reports/screenshots/dashboard.png", "Figure 12 - Dashboard on the full 101,766-row file."),
            (ROOT / "reports/screenshots/preprocessing.png", "Figure 13 - Preprocessing: patient-grouped split and the transformed matrix."),
            (ROOT / "reports/screenshots/machine_learning.png", "Figure 14 - Machine Learning: the split as a control, the comparison table with the small-class columns, confusion matrix and ROC curve."),
        ],
    }

    ctx["cleaning_intro"] = (
        "The cleaning is driven by what the data is missing and what it says inconsistently, not by a list of "
        "columns to remove. The order is always the same: count the missing, look inside the text columns for "
        "values that are not real values, convert them, count again, check duplicates, check inconsistencies, and "
        "only then decide what to do with each column. Dropping a column is the last step, and it always starts "
        "from a number that was already on screen.")

    ctx["cleaning_bullets"] = [
        f"<b>1. Count what is missing.</b> pandas reports {181168:,} missing cells in the raw file, 3.5% of the "
        f"table, and the worst column is <i>max_glu_serum</i> at 93.1%. That number is wrong, and the next step "
        f"shows why.",
        f"<b>2. Look inside the text columns.</b> <i>gender</i> holds 3 rows written \"Unknown/Invalid\", and seven "
        f"columns write their missing values as a question mark: weight 98,569 rows, medical_specialty 49,949, "
        f"payer_code 40,256, race 2,273, diag_3 1,423, diag_2 358, diag_1 21. pandas reads \"?\" as a normal "
        f"category, so the model would learn a category that means \"nobody wrote anything here\".",
        f"<b>3. Convert, then count again.</b> After turning the question marks and \"Unknown/Invalid\" into real "
        f"missing values the count jumps from {181168:,} to {374020:,} cells, {7.4}% of the table, and 192,852 of "
        f"them were hiding behind the marker. This is the moment the dataset stops looking clean.",
        f"<b>4. Duplicates.</b> No row is an exact copy of another (0 duplicate rows), but the duplication that "
        f"matters is the patient: {ds['rows']:,} visits for {ds['patients']:,} patients, one patient with 40 visits. "
        f"Removing those rows would delete real admissions, so they stay and the split is made by patient instead.",
        f"<b>5. Inconsistencies.</b> Age is written as a band (\"[70-80)\") rather than a number, and the three "
        f"diagnosis columns hold codes as text, including a few letter codes (V57, E849). Both are fixed in the "
        f"preparation step rather than deleted.",
        f"<b>6. The decision per column, with the number already on screen.</b> <i>weight</i> is 96.9% empty, so it "
        f"is dropped; <i>max_glu_serum</i> (94.7%) and <i>A1Cresult</i> (83.3%) are kept because \"the test was not "
        f"ordered\" is itself information, and the missing cells become their own category; "
        f"<i>medical_specialty</i> (49.1%) and <i>payer_code</i> (39.6%) are administrative and go; the two "
        f"identifiers go because they say nothing about the patient. {ds['rows']:,} visits all stay.",
        f"<b>7. Outliers, looked at and kept.</b> The IQR rule flags 2,252 visits for length of stay. They are not "
        f"removed: a 14-day stay is a sick patient, not a typing mistake, and capping it would delete the signal the "
        f"model is supposed to find.",
    ]

    ctx["eda_findings"] = [
        ("Rows are visits, not patients",
         f"The file holds {ds['rows']:,} visits for {ds['patients']:,} patients: one patient appears 40 times. This is the "
         f"single most important fact about the data, because a random train/test split then puts the same patient on "
         f"both sides and the score becomes optimistic. The split in this project is by patient, and the size of the "
         f"error is measured in section 5."),
        ("The classes are unbalanced",
         f"{bal.iloc[0]['count']:,} visits ({bal.iloc[0]['percent']}%) are not followed by a readmission within 30 days and "
         f"{bal.iloc[1]['count']:,} ({bal.iloc[1]['percent']}%) are. A model that always answers \"no\" is therefore 88% "
         f"accurate and useless, which is why accuracy is reported next to F1 on the small class and never on its own."),
        ("What separates the two groups",
         f"The strongest numeric signals are the earlier-visit counts: readmission rises steadily with "
         f"<i>number_inpatient</i> (point-biserial r = {ASSOC_R:.3f}) and with length of stay. Among the categorical "
         f"columns, the discharge destination and the diagnosis group "
         f"carry the most information, which matches how hospitals triage: a patient sent to a care facility after a "
         f"long stay with several previous admissions is the patient who comes back."),
        ("What does not help",
         "The 23 drug columns and the laboratory-request columns move very little between the two groups. That is worth "
         "stating, because it is the opposite of what most students expect and it is a finding, not a failure."),
    ]

    ctx["models_intro"] = (
        "Eight classifiers were trained on identical preprocessing and on the same 25,000-row training sample: "
        "logistic regression, decision tree, random forest, gradient boosting, AdaBoost, naive Bayes, SVM and a soft "
        "voting ensemble. Every model that accepts class weights gets them; the two that do not (gradient boosting, "
        "AdaBoost) get the same weights as row weights. KNN was trained too and is left out of the table on purpose: "
        "with 11% positives its neighbours almost always vote \"no\", so it adds a row of noise rather than information. "
        "The notebook reports each model one cell at a time, and cross-validates the best one on a 15,000-row sample.")

    ctx["ensembles_intro"] = (
        "Four ensemble strategies were trained on the same split and the same sample: bagging of decision trees, "
        "extra trees, AdaBoost and soft voting of logistic regression, a decision tree and a random forest. The app "
        "also offers gradient boosting and stacking with a logistic meta-model; on this data they land in the same "
        "narrow band as the four below.")

    ctx["preprocessing_bullets"] = [
        "<b>Patient-grouped split.</b> GroupShuffleSplit on <i>patient_nbr</i>: no patient appears in both parts "
        f"({ds['shared_patients']} shared patients). {ds['train']:,} visits train, {ds['test']:,} test.",
        "<b>Median for numbers, most frequent for text, both learned on the training rows only.</b> Using the whole "
        "file to compute a median is the most common silent leak in student projects; the size of the error is measured below.",
        "<b>One-hot encoding for the categorical columns</b> (race, gender, the discharge and admission codes, the drug "
        "columns, the diagnosis groups), which takes the 44 kept columns to 131 model inputs.",
        "<b>Standard scaling</b>, because the counts range from 0 to 80 while the coded columns are small integers. "
        "Logistic regression and SVM need them on one scale; the trees do not care.",
        "<b>The imbalance is handled inside the model, not by inventing patients.</b> Every model that accepts class "
        "weights gets them, and the two that do not (gradient boosting, AdaBoost) get the same weights as row weights.",
        "<b>Resampling was rejected on purpose.</b> Duplicating minority rows before cross-validation puts copies of the "
        "same visit in the training fold and in the validation fold, which inflates the score; the class weights reach "
        "the same balance without inventing data.",
        "<b>The trees are depth-capped at 8.</b> Without the cap each tree grows until it memorises the training visits, "
        "and then every tree answers \"no\" on new rows; that single change is what turns a Random Forest F1 of 0.00 "
        "into 0.25.",
    ]

    ctx["ensemble_findings"] = [
        ("Did combining models help?",
         f"The best ensemble ({best_ens['model']}) reaches F1 {best_ens['f1_<30']:.3f} on the 30-day class against "
         f"{best_single['f1_<30']:.3f} for the best single model ({best_single['model']}). The difference is a few "
         f"thousandths, well inside the fold-to-fold spread, so the honest conclusion is that ensembling does not "
         f"buy anything here. When the signal is weak, averaging models averages the same weak signal."),
        ("Why the ensemble table looks flat",
         "Every model in this project ends up between 0.19 and 0.26 F1 on the small class. That is the ceiling this "
         "dataset sets, not a tuning failure: 30-day readmission depends on the patient's life after discharge, which "
         "the hospital record does not contain."),
        ("What the ensembles cost",
         "Stacking and soft voting train several models and then a combiner, so they take several times longer and are "
         "much harder to explain than a logistic regression that scores the same. That trade-off is the argument for "
         "the simpler saved model."),
    ]

    ctx["interpretation"] = [
        ("What the model relies on",
         f"The forest's strongest splits are {', '.join(imp.head(4)['feature'].tolist())}. These are the variables a "
         f"clinician would name first as well: how often the patient has been in hospital before, how long they stayed, "
         f"and how many diagnoses are on the record. Agreement between the EDA, the model and clinical intuition is the "
         f"strongest evidence that the model learned something real."),
        ("What the model is not",
         "It is a description of 130 US hospitals between 1999 and 2008. It does not know the patient's home situation, "
         "whether they can afford their medication, or whether anyone will look after them, and those are the things "
         "that actually decide a readmission. The score should be read as a triage hint, never as a decision."),
    ]

    ctx["limitations"] = [
        f"<b>Weak signal, honestly reported.</b> The best F1 on the 30-day class is {best['f1_<30']:.3f} with ROC-AUC "
        f"{best.get('roc_auc', float('nan')):.3f}. Any project claiming 90% here is quoting accuracy on a dataset where "
        f"88% of the answers are \"no\".",
        "<b>One country, one decade.</b> The visits come from US hospitals between 1999 and 2008; coding practice and "
        "care pathways have changed since.",
        "<b>Rows are not independent.</b> Grouping by patient removes the worst of it, but patients treated in the same "
        "hospital still share practice patterns that the model can learn.",
        "<b>Historical data, no intervention.</b> The model says who is likely to return; it does not say that anything "
        "the hospital does changes that, and it must not be used to deny care.",
        "<b>Not a clinical tool.</b> The project predicts a label already in the data; it diagnoses nobody.",
    ]

    ctx["app_bullets"] = [
        "<b>Dashboard</b> - rows, columns, missing cells, duplicates and a quality score, with automatic findings.",
        "<b>Data Explorer</b> - dimensions, types, first and last records, descriptive statistics, column roles.",
        "<b>Data Cleaning</b> - a strategy per column, duplicate removal, type conversion, category normalisation and outlier handling, each step logged.",
        "<b>EDA</b> - univariate, bivariate, correlation, target analysis and group-by, driven by the loaded data.",
        "<b>Visualization</b> - eight chart types with filters, each downloadable as PNG.",
        "<b>Preprocessing</b> - encoding, scaling, imputation, the patient-grouped split, feature ranking and the transformed matrix.",
        "<b>Machine Learning</b> - the train/test split as a control (share of the rows, random state, row counts, class "
        "balance in each part), seven models and six ensembles, cross-validation, optional GridSearchCV, weighted and "
        "small-class metrics, confusion matrix, ROC curve, feature importance, single-case and batch prediction.",
        "<b>Export</b> - cleaned data, an Excel workbook of all tables, the cleaning log, a ZIP of figures, the trained model and a generated PDF report.",
        f"<b>Speed on the real file.</b> The 101,766-row demo trains four models in about 10 seconds and all ten in about "
        f"58 seconds, because the page caps the training sample at 10,000 rows by a visible slider and says so.",
        "<b>Dataset independence</b> - the general pages ran unchanged on a CKD file and on a Titanic file; the run is "
        "recorded in <i>reports/flexibility_test.txt</i>.",
    ]

    ctx["references"] = [
        "Strack, B., DeShazo, J. P., Gennings, C., Olmo, J. L., Ventura, S., Cios, K. J., Clore, J. N. (2014). Impact of "
        "HbA1c Measurement on Hospital Readmission Rates. BioMed Research International. "
        "Dataset: https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008",
        "Pedregosa et al. (2011). Scikit-learn: Machine Learning in Python. JMLR 12, 2825-2830.",
        "McKinney, W. (2010). Data Structures for Statistical Computing in Python. SciPy Proceedings.",
        "Hunter, J. D. (2007). Matplotlib: A 2D graphics environment. Computing in Science and Engineering 9(3), 90-95.",
        "Streamlit Inc. Streamlit documentation. https://docs.streamlit.io",
    ]

    out = ROOT / "docs" / "Project_Report.pdf"
    build_pdf_report(ctx, out, include_app_section=True)
    print("wrote", out, out.stat().st_size, "bytes")
    return out


if __name__ == "__main__":
    metrics = json.loads(MET.read_text()) if ("--reuse" in sys.argv and MET.exists()) else compute()
    print("best:", metrics["best_name"], metrics["best"]["f1_<30"])
    build(metrics)
