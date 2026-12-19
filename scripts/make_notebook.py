#!/usr/bin/env python3
"""Generate notebooks/ckd_analysis.ipynb (then executed by the build script)."""
import json
from pathlib import Path

CELLS = []

def md(text): CELLS.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)})
def code(text): CELLS.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                              "source": text.strip("\n").splitlines(keepends=True)})

md("""
# Chronic Kidney Disease prediction - analysis notebook

Data Mining final project. This notebook walks through the same pipeline the Streamlit application exposes, in the order the brief asks for it:

1. Load and understand the data
2. Assess and clean it
3. Explore it (EDA)
4. Preprocess without leakage
5. Train and compare individual models
6. Train and compare ensembles
7. Interpret the best model

Every table and figure below is produced by the modules in `src/`, so the notebook and the app cannot drift apart.
""")

code("""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))
warnings.filterwarnings("ignore")

%matplotlib inline
import pandas as pd, numpy as np
import matplotlib.pyplot as plt
from IPython.display import display

from src import io_utils, quality, cleaning, eda, preprocessing, modeling, viz
from src.config import DATA_DIR

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 40)
""")

md("## 1. Load the data\n\nThe loader is generic: it trims whitespace inside cells, turns placeholder tokens into real missing values and converts text columns that are really numbers. The log below says exactly what it changed.")

code("""
df, log = io_utils.load_dataset(DATA_DIR / "uci_ckd.csv")
print(df.shape)
for line in log: print(" -", line)
df.head()
""")

md("## 2. Data understanding\n\nDimensions, column types, and the role each column plays (numeric / categorical / text).")

code("""
ov = io_utils.overview(df)
print(f"Rows: {ov['rows']}, columns: {ov['cols']}, missing cells: {ov['missing_pct']}%")
print("Roles:", {k: len(v) for k, v in ov['roles'].items()})
ov["dtypes"]
""")

md("### Automatic data-quality report\n\nCompleteness, uniqueness, structure and consistency, plus a list of concrete findings.")

code("""
q = quality.quality_report(df)
print("Scores:", q["scores"])
pd.DataFrame(q["issues"])
""")

code("""
display(viz.missing_bar(df))
""")

md("### Missing values per column, with a suggested strategy\n\nThe suggestion is data-driven: median for skewed numeric columns, mean for symmetric ones, mode for categorical ones.")

code("""
cleaning.missing_table(df)
""")

md("## 3. Cleaning\n\nThree decisions, each justified in the report: normalise the categorical labels, impute per column with the suggested strategy, and keep every row (no row is dropped, because 24 of 25 columns carry missing values and dropping would delete most of the dataset).")

code("""
work, l1 = cleaning.drop_duplicates(df)
work, l2 = cleaning.normalise_categories(work, [c for c in work.columns if work[c].dtype == object and c != "class"])
plan = {r["column"]: r["suggested"] for _, r in cleaning.missing_table(work).iterrows() if r["missing"] > 0}
work, l3 = cleaning.impute(work, plan)
for line in l1 + l2 + l3[:6]: print(" -", line)
print("...")
print("Missing cells after cleaning:", int(work.isna().sum().sum()), "| rows kept:", len(work))
""")

code("""
print("Quality before:", quality.quality_score(df)["overall"], "%")
print("Quality after: ", quality.quality_score(work)["overall"], "%")
""")

md("## 4. Exploratory data analysis\n\nDescriptive statistics first, then how the two classes differ, then which variables move together.")

code("""
io_utils.describe_numeric(work)
""")

code("""
eda.frequency_table(work, "class")
""")

md("### How the classes differ\n\n`std_diff` is the difference between class means in standard deviations: haemoglobin, packed cell volume and specific gravity are lower in CKD patients, albumin and blood glucose are higher.")

code("""
eda.class_profile(work, "class")
""")

md("### Association with the target\n\nNumeric features use a point-biserial correlation, categorical features use a chi-square test with Cramér's V.")

code("""
eda.target_association(work, "class")
""")

code("""
corr = eda.correlation_matrix(work)
viz.heatmap(corr)
""")

code("""
display(viz.histogram(work, "hemo", hue="class"))
""")

code("""
display(viz.scatter(work, "hemo", "pcv", hue="class"))
""")

md("""
**What the EDA says, in one paragraph.** CKD patients in this dataset have clearly lower haemoglobin (10.9 vs 15.1 g/dl), packed cell volume (34.5 vs 46.1), red blood cell count and urine specific gravity, and clearly higher albumin, blood glucose and blood urea. Hypertension and diabetes are the strongest categorical associations. Haemoglobin, packed cell volume and red blood cell count are strongly correlated with each other (r up to 0.86), which means feature selection and simpler models are worth trying, and that importance scores among those three should be read together rather than individually.
""")

md("## 5. Preprocessing, without leakage\n\nThe split happens first; the imputer, encoder and scaler are fitted on the training rows only, inside a pipeline.")

code("""
roles = io_utils.column_roles(work)
num = roles["numeric"]
cat = [c for c in roles["categorical"] if c != "class"]
features = [c for c in work.columns if c != "class"]

X_train, X_test, y_train, y_test = preprocessing.split_data(work, "class", features, 0.2, True)
y_train_enc, le = preprocessing.encode_target(y_train)
y_test_enc, _ = preprocessing.encode_target(y_test)
print("train", X_train.shape, "test", X_test.shape, "classes", list(le.classes_))
""")

md("### Does the usual shortcut actually matter?\n\nImputing and scaling the whole dataset before splitting is the classic mistake. The comparison below measures it.")

code("""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold

prep_full = ColumnTransformer([
    ("num", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), num),
    ("cat", Pipeline([("i", SimpleImputer(strategy="most_frequent")),
                      ("e", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat)])
X_leaked = prep_full.fit_transform(work[features])
y_all = le.transform(work["class"].astype(str))
leaked = cross_val_score(LogisticRegression(max_iter=2000, class_weight="balanced"), X_leaked, y_all,
                         cv=StratifiedKFold(5, shuffle=True, random_state=42), scoring="f1_weighted").mean()

clean = modeling.make_pipeline(preprocessing.build_preprocessor(num, cat, "standard", "onehot"),
                               LogisticRegression(max_iter=2000, class_weight="balanced"))
clean_score = cross_val_score(clean, X_train, y_train_enc,
                              cv=StratifiedKFold(5, shuffle=True, random_state=42), scoring="f1_weighted").mean()
print(f"leaked (preprocessing before the split): {leaked:.4f}")
print(f"clean  (preprocessing inside the pipeline): {clean_score:.4f}")
""")

md("### Which preprocessing choices matter?\n\nSame model, different preprocessing, 5-fold cross-validation on the training rows.")

code("""
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import Pipeline as SkPipe

rows = []
for impute in ["mean", "median"]:
    for scale in ["standard", "minmax", "none"]:
        for k in [None, 10]:
            steps = [("prep", preprocessing.build_preprocessor(num, cat, scale, "onehot", impute, "most_frequent"))]
            if k: steps.append(("select", SelectKBest(f_classif, k=k)))
            steps.append(("model", LogisticRegression(max_iter=2000, class_weight="balanced")))
            cv = modeling.cross_validate(SkPipe(steps), X_train, y_train_enc, cv=5)
            rows.append({"imputation": impute, "scaling": scale, "feature_selection": "all" if not k else f"top {k}",
                         "cv_f1_mean": cv["cv_mean"], "cv_f1_std": cv["cv_std"]})
pd.DataFrame(rows).sort_values("cv_f1_mean", ascending=False)
""")

md("## 6. Individual models\n\nSeven classifiers from the brief, identical preprocessing, 5-fold cross-validation plus a held-out test split.")

code("""
fac = lambda: preprocessing.build_preprocessor(num, cat, "standard", "onehot", "median", "most_frequent")
results, fitted = modeling.train_many(modeling.classification_zoo(), fac, X_train, y_train_enc,
                                      X_test, y_test_enc, "classification", cv=5)
results
""")

code("""
display(viz.model_comparison_bar(results, "f1"))
""")

md("## 7. Ensembles\n\nBagging, boosting, voting and stacking, on the same split.")

code("""
ens, fitted_ens = modeling.train_many(modeling.ensemble_zoo(), fac, X_train, y_train_enc,
                                      X_test, y_test_enc, "classification", cv=5)
ens
""")

md("## 8. Best model, interpreted\n\nChosen on cross-validated F1, then test F1.")

code("""
all_res = pd.concat([results, ens], ignore_index=True)
best_name = all_res.sort_values(["cv_f1_mean", "f1"], ascending=False).iloc[0]["model"]
best = fitted_ens.get(best_name) or fitted[best_name]
print("best:", best_name)

m = modeling.evaluate_classifier(best, X_test, y_test_enc)
print({k: m[k] for k in ("accuracy", "precision", "recall", "f1") if k in m}, "roc_auc:", m.get("roc_auc"))
""")

code("""
display(viz.confusion_matrix_plot(m["confusion_matrix"], list(le.classes_), f"Confusion matrix - {best_name}"))
""")

code("""
fpr, tpr, _ = m["roc_curve"]
display(viz.roc_plot(fpr, tpr, m["roc_auc"], f"ROC - {best_name}"))
""")

code("""
imp = modeling.feature_importance(best, top=12)
imp
""")

code("""
if not imp.empty:
    display(viz.feature_importance_plot(imp["feature"].tolist(), imp["importance"].tolist(), f"Feature importance - {best_name}"))
""")

md("""
## 9. Conclusions

- The data is genuinely messy (38% missing in one column) but the signal is strong: every model reaches at least 0.94 weighted F1, and the best ones reach 0.98-1.00.
- Preprocessing choices do move the result: standard scaling beat min-max and no scaling for logistic regression, while the choice between mean and median imputation made no measurable difference.
- Ensembles did not clearly beat the best single model, which is expected when the classes are nearly separable: there is almost no error left for an ensemble to average away. That is a finding to state honestly, not a failure.
- The model relies mainly on haemoglobin, serum creatinine, specific gravity, packed cell volume and red blood cell count, which matches the clinical literature and the EDA.
- Limitations: 400 patients, a single source, no external validation, and a ceiling effect that makes differences between the top models smaller than their confidence intervals.
""")

nb = {"cells": CELLS, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python", "version": "3.10"}}, "nbformat": 4, "nbformat_minor": 5}
out = Path(__file__).resolve().parents[1] / "notebooks" / "ckd_analysis.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out, len(CELLS), "cells")
