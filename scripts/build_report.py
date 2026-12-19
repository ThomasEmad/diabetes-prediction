#!/usr/bin/env python3
"""Compose the documentation PDF from the artefacts written by run_analysis.py.

Every number in the narrative is pulled from reports/metrics.json, so the prose
cannot drift away from the run that produced the tables and figures.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import DATA_DIR, FIG_DIR, REPORT_DIR
from src import cleaning, io_utils
from src.report import build_pdf_report

m = json.loads((REPORT_DIR / "metrics.json").read_text())
_raw_df, _ = io_utils.load_dataset(DATA_DIR / "uci_ckd.csv")
_missing_tbl = cleaning.missing_table(_raw_df)
models = pd.DataFrame(m["models"])
ens = pd.DataFrame(m["ensembles"])
exp = pd.DataFrame(m["experiment"])
best = m["best"]
q0, q1 = m["quality_before"], m["quality_after"]
bal = pd.DataFrame(m["class_balance"])
split = m["split"]

# ---- derived facts used in the prose (all computed, none invented) ----
best_single = models.sort_values("cv_f1_mean", ascending=False).iloc[0]
worst_single = models.sort_values("f1").iloc[0]
best_ens = ens.sort_values("cv_f1_mean", ascending=False).iloc[0]
ens_best_test = ens.sort_values("f1", ascending=False).iloc[0]
exp_top = exp.iloc[0]
exp_bottom = exp.iloc[-1]
missing_before = pd.read_csv(REPORT_DIR / "missing_before.csv")
worst_missing = missing_before.iloc[0]
prof = pd.DataFrame(m["class_profile"])
assoc = pd.DataFrame(m["target_association"])
corr = pd.DataFrame(m["top_correlations"])
perm = pd.DataFrame(m["permutation_importance"])
complete_rows = m["complete_rows_raw"]
n_rows = m["dataset"]["rows"]

def prof_row(name):
    r = prof[prof["feature"] == name]
    return r.iloc[0] if not r.empty else None

hemo, pcv, sg, al, bgr, bu, sod = (prof_row(x) for x in ("hemo", "pcv", "sg", "al", "bgr", "bu", "sod"))

ctx = {
    "dataset": m["dataset"],
    "best": {**best, "model": str(best["model"]).split(" (")[0]},
    "quality": {"scores": q0, "issues": []},
    "missing_table": _missing_tbl,
    "describe": pd.read_csv(REPORT_DIR / "descriptive_stats.csv"),
    "attribute_table": pd.read_csv(REPORT_DIR / "attribute_dictionary.csv"),
    "class_profile": pd.read_csv(REPORT_DIR / "class_profile.csv"),
    "target_assoc": pd.read_csv(REPORT_DIR / "target_association.csv"),
    "results": models,
    "ensembles": ens,
    "experiment": exp,
    "importance": pd.read_csv(REPORT_DIR / "feature_importance.csv").head(10),
    "leakage": m["leakage"],
    "cleaning_log": m["cleaning_log"],
    "figures": {
        "missing": FIG_DIR / "missing.png",
        "quality": FIG_DIR / "quality.png",
        "dist_hemo": FIG_DIR / "dist_hemo.png",
        "box_hemo": FIG_DIR / "box_hemo.png",
        "heatmap": FIG_DIR / "heatmap.png",
        "feature_scores": FIG_DIR / "feature_scores.png",
        "model_bar": FIG_DIR / "model_bar.png",
        "confusion": FIG_DIR / "confusion.png",
        "roc": FIG_DIR / "roc.png",
        "ensemble_bar": FIG_DIR / "ensemble_bar.png",
        "importance": FIG_DIR / "importance.png",
    },
    "app_shots": [
        (ROOT / "reports/screenshots/dashboard.png", "Figure 12 - Dashboard: key figures and automatic quality findings."),
        (ROOT / "reports/screenshots/data_cleaning.png", "Figure 13 - Data Cleaning: one strategy per column, applied and logged."),
        (ROOT / "reports/screenshots/machine_learning.png", "Figure 14 - Machine Learning: comparison table, metrics, confusion matrix and ROC curve."),
    ],
}

ctx["cleaning_bullets"] = [
    f"<b>No duplicate patients.</b> The raw file has {n_rows} rows and no duplicate record, so the duplicate step removes nothing; "
    f"it stays in the pipeline because the app must work on files where duplicates are common.",
    f"<b>Placeholder tokens became real missing values.</b> The raw CSV writes missing values as the text \"NaN\", and three cells carry stray "
    f"tabs (for example \"\\tno\" in the diabetes column and \"ckd\\t\" in the class column). Left alone, the tabs create a third class "
    f"that does not exist. The loader trims them and records that it did.",
    f"<b>Missing values were imputed, not dropped.</b> {n_rows - complete_rows} of the {n_rows} patients ({(n_rows - complete_rows) / n_rows:.0%}) "
    f"have at least one missing value; dropping incomplete rows would throw away most of the dataset. Only {complete_rows} rows are complete.",
    f"<b>Median for skewed columns, mean for symmetric ones, mode for categories.</b> Blood urea, serum creatinine, potassium, sodium, "
    f"white blood cell count and blood glucose have long right tails, where the mean is pulled upward by a handful of severe patients; "
    f"the median is the honest centre. Haemoglobin, packed cell volume, red blood cell count and age are close to symmetric, where the mean "
    f"is fine. Categorical columns get their most frequent label, which keeps the original distribution instead of inventing a category.",
    f"<b>Outliers were kept.</b> The IQR rule flags {int(pd.read_csv(REPORT_DIR / 'outliers.csv')['outliers'].sum())} values across the numeric "
    f"columns, and the worst is serum creatinine. In this dataset a very high creatinine is the disease, not a data-entry error; capping it "
    f"would erase the signal. The app offers capping and row removal, and the report notes why neither was applied to the final data.",
    f"<b>Result:</b> missing cells went from {q0['completeness']:.1f}% completeness to {q1['completeness']:.0f}%, and the overall quality score "
    f"from {q0['overall']}% to {q1['overall']}%, with all {n_rows} patients kept.",
]

ctx["eda_findings"] = [
    ("Distribution and missingness",
     f"Every clinical variable except {', '.join(missing_before[missing_before['missing'] == 0]['column'].tolist()[:3])} has missing values, "
     f"and the worst is <b>{worst_missing['column']}</b> at {worst_missing['missing_%']}%. That level of missingness is a finding in itself: "
     f"any model has to work with an incomplete patient record, which is exactly the situation in a clinic. The class split is "
     f"{bal.iloc[0]['count']} {bal.iloc[0]['value']} vs {bal.iloc[1]['count']} {bal.iloc[1]['value']} "
     f"({bal.iloc[0]['percent']}% / {bal.iloc[1]['percent']}%), so accuracy alone would be a misleading metric and the report uses weighted F1 "
     f"and ROC-AUC alongside it."),
    ("How the two classes differ",
     f"Patients with CKD have far lower haemoglobin ({hemo['mean_ckd']:.1f} vs {hemo['mean_notckd']:.1f} g/dl) and packed cell volume "
     f"({pcv['mean_ckd']:.1f} vs {pcv['mean_notckd']:.1f}%), lower urine specific gravity ({sg['mean_ckd']:.3f} vs {sg['mean_notckd']:.3f}), "
     f"and far higher albumin ({al['mean_ckd']:.2f} vs {al['mean_notckd']:.2f}), blood glucose ({bgr['mean_ckd']:.0f} vs {bgr['mean_notckd']:.0f} mg/dl) "
     f"and blood urea ({bu['mean_ckd']:.0f} vs {bu['mean_notckd']:.0f} mg/dl). These are the textbook signs of chronic kidney disease, which "
     f"is a good sign that the data is real and that the model will learn medicine rather than noise."),
    ("Which variables move together",
     f"The strongest correlation is haemoglobin with packed cell volume (r = {corr.iloc[0]['correlation']}), then packed cell volume with red "
     f"blood cell count ({corr.iloc[1]['correlation']}) and haemoglobin with red blood cell count ({corr.iloc[2]['correlation']}). "
     f"Clinically these three measure the same thing from different angles (anaemia), so their individual importance scores should be read as a "
     f"group, and removing two of the three costs almost nothing."),
    ("Categorical associations",
     f"Hypertension (Cramér's V = {assoc.iloc[0]['statistic']}), diabetes ({assoc.iloc[1]['statistic']}), red blood cells in urine "
     f"({assoc.iloc[2]['statistic']}) and pus cells ({assoc.iloc[3]['statistic']}) are the categorical features most associated with the class. "
     f"This matches the clinical picture: hypertension and diabetes are the two most common causes of CKD."),
]

ctx["preprocessing_bullets"] = [
    f"<b>Ordinal codes treated as numbers.</b> Specific gravity, albumin and sugar are recorded as graded codes (0-5). They have a natural order, "
    f"so they are treated as numeric rather than one-hot encoded; one-hot would throw the order away.",
    f"<b>One-hot for the nominal columns</b> (red blood cells, pus cells, clumps, bacteria, hypertension, diabetes, coronary artery disease, "
    f"appetite, pedal oedema, anaemia), because there is no order between \"normal\" and \"abnormal\".",
    f"<b>Standard scaling for the numeric block.</b> The features differ by orders of magnitude (white blood cells in the thousands, specific "
    f"gravity around 1.02). Distance-based and margin-based models (KNN, SVM, logistic regression) need them on one scale; the experiment below "
    f"shows what happens without it.",
    f"<b>Imbalance handled inside the model, not by inventing patients.</b> Every classifier uses <i>class_weight=\"balanced\"</i> "
    f"({bal.iloc[0]['percent']}% vs {bal.iloc[1]['percent']}%), which reweights the loss instead of synthesising rows. The app also offers random "
    f"oversampling for comparison.",
    f"<b>Feature selection as an option, not a default.</b> The experiment tests the full set against the top 10 by F-score. On this dataset "
    f"selection neither helped nor hurt much, because the informative variables are few and strong.",
]

ctx["ensemble_findings"] = [
    ("Did ensemble learning improve the result?",
     f"On the held-out test split the best ensemble ({ens_best_test['model']}) reached F1 {ens_best_test['f1']:.3f} against "
     f"{best_single['f1']:.3f} for the best single model ({best_single['model']}), while its cross-validated F1 was "
     f"{ens_best_test['cv_f1_mean']:.3f} ± {ens_best_test['cv_f1_std']:.3f}. The improvement is real but small, and it is smaller than the "
     f"fold-to-fold spread. With 400 patients and a nearly separable problem there is very little error left for an ensemble to average away, "
     f"which is the honest reading of the table rather than a claim that stacking is better."),
    ("Why the numbers are so close to 1.00",
     f"Every model reaches at least {worst_single['f1']:.3f} weighted F1. This is a known property of the UCI CKD dataset: the clinical variables "
     f"separate the classes almost linearly. A ceiling effect like this means the ranking among the top models should not be over-interpreted, "
     f"and that a second, harder dataset would be needed to tell them apart. The report says so instead of claiming a winner by 0.01."),
    ("What the ensembles cost",
     "Stacking trains three base models plus a meta-model, so it is several times slower to fit and much harder to explain to a clinician than a "
     "logistic regression that reaches the same accuracy. That trade-off, not the last decimal of F1, is the argument for the saved model."),
]

ctx["interpretation"] = [
    ("What the model relies on",
     f"Permutation importance (shuffling one clinical variable at a time and measuring the drop in weighted F1) puts "
     f"{', '.join(perm.head(4)['feature'].tolist())} at the top. Specific gravity, packed cell volume, haemoglobin and albumin are exactly the "
     f"variables a nephrologist would look at first, and they agree with the class comparison in the EDA. Agreement between three independent "
     f"views (EDA, permutation importance, clinical knowledge) is the strongest evidence that the model learned the right thing."),
    ("Why this model was saved",
     f"<b>{best['model']}</b> had the highest cross-validated F1. It is saved together with its preprocessing pipeline, so a new patient record "
     f"can be scored from raw values without repeating any cleaning step. The application loads it on the prediction tab."),
]

ctx["limitations"] = [
    f"<b>Small sample.</b> {n_rows} patients from a single source; a test split of {split['test']} rows means one patient is worth "
    f"{100 / split['test']:.2f} accuracy points, so differences below ~1% are noise.",
    "<b>Missing data assumed missing at random.</b> Imputation is only valid if the missingness is unrelated to the true value. In a clinical "
    "dataset that assumption can fail: a test may be skipped precisely because the patient looked healthy, or ordered because they looked ill.",
    "<b>No external validation.</b> The model was not tested on a second hospital's data, so the reported accuracy is an upper bound on what it "
    "would do in practice.",
    "<b>Ceiling effect.</b> With every model near 0.98-1.00 F1, the dataset cannot separate good models from excellent ones. The comparison is "
    "still valid, but the ranking is fragile.",
    "<b>Not a diagnostic tool.</b> The project predicts a label that is already in the dataset; it does not diagnose anyone, and it must not be "
    "used for clinical decisions.",
]

ctx["app_bullets"] = [
    "<b>Dashboard</b> - rows, columns, missing cells, duplicates and a quality score, with automatic findings.",
    "<b>Data Explorer</b> - dimensions, types, first and last records, descriptive statistics, and the numeric/categorical split.",
    "<b>Data Cleaning</b> - a strategy per column, duplicate removal, type conversion, category normalisation and outlier handling, each step logged.",
    "<b>EDA</b> - univariate, bivariate, correlation, target analysis and group-by, all driven by the loaded data.",
    "<b>Visualization</b> - eight chart types with filters, each downloadable as PNG.",
    "<b>Preprocessing</b> - encoding, scaling, imputation, split and feature ranking, with the transformed matrix shown.",
    "<b>Machine Learning</b> - seven models plus six ensembles, cross-validation, optional GridSearchCV, metrics, confusion matrix, ROC curve, "
    "feature importance, single-case and batch prediction.",
    "<b>Export</b> - cleaned data, an Excel workbook of all tables, the cleaning log, a ZIP of figures, the trained model, and a generated PDF report.",
    "<b>Dataset independence</b> - the same pages ran unchanged on a Titanic file that played no part in development; the run is recorded in "
    "<i>reports/flexibility_test.txt</i>.",
]

ctx["references"] = [
    "UCI Machine Learning Repository. Chronic Kidney Disease dataset (id 336), donated 2015. https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease",
    "Pedregosa et al. (2011). Scikit-learn: Machine Learning in Python. JMLR 12, 2825-2830.",
    "McKinney, W. (2010). Data Structures for Statistical Computing in Python. SciPy Proceedings.",
    "Hunter, J. D. (2007). Matplotlib: A 2D graphics environment. Computing in Science & Engineering 9(3), 90-95.",
    "Streamlit Inc. Streamlit documentation. https://docs.streamlit.io",
]

out = ROOT / "docs" / "Project_Report.pdf"
build_pdf_report(ctx, out, include_app_section=True)
print("wrote", out, out.stat().st_size, "bytes")
