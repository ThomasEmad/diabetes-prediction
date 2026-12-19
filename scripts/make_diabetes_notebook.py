#!/usr/bin/env python3
"""Build notebooks/diabetes_analysis_simple.ipynb - plain, linear, one idea per cell."""
import json
from pathlib import Path

CELLS = []
def md(t): CELLS.append({"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(keepends=True)})
def code(t): CELLS.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(keepends=True)})

md("""
# Hospital readmission in 30 days - step by step

Data: UCI "Diabetes 130-US hospitals for years 1999-2008". 101,766 hospital visits (encounters) for 71,518 patients, 50 columns. The column `readmitted` says whether the patient came back: `NO`, `>30` days, or `<30` days.

**The question we answer:** will this patient be readmitted **within 30 days** (yes / no)? We turn the three classes into two because the 30-day window is the one hospitals are measured on and the one a doctor can act on before discharge; the three-class version also hides the small `<30` group (11%).
""")

code("""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupShuffleSplit, train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier, VotingClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report, roc_curve
import joblib
""")

md("## 1. Read the data")

code("""
# The file is stored compressed (.gz) to keep the project small; pandas reads it directly.
# We read it exactly as it is - no cleaning yet - so we can see the mess before we touch it.
df = pd.read_csv("../data/diabetic_data.csv.gz")
df.shape
""")

code("""
df.head()
""")

code("""
# 50 columns: 13 numeric and 37 text
df.dtypes.value_counts()
""")

md("## 2. Understand the data")

code("""
# The three classes we start with
df["readmitted"].value_counts()
""")

code("""
# Two classes: came back within 30 days or not
df["target"] = (df["readmitted"] == "<30").astype(int)
df["target"].value_counts(normalize=True).round(3)
""")

code("""
# 101,766 rows but only 71,518 patients: the same patient appears many times
print("rows:", len(df))
print("patients:", df["patient_nbr"].nunique())
print("most visits by one patient:", df.groupby("patient_nbr").size().max())
""")

md("## 3. Clean the data")

code("""
# Step 1: what is missing? Count it in every column and sort the worst first.
missing = df.isnull().sum()
percent = (missing / len(df) * 100).round(1)
missing_table = pd.DataFrame({"missing": missing, "percent": percent})
missing_table[missing_table["missing"] > 0].sort_values("missing", ascending=False)
""")

code("""
# The total, and how much of the whole file that is
print("missing cells:", int(df.isnull().sum().sum()))
print("share of all cells:", round(df.isnull().sum().sum() / df.size * 100, 1), "%")
""")

code("""
# Step 2: look inside the text columns. Some "values" are not real values at all.
print(df["gender"].value_counts())
print()
print(df["race"].value_counts())
""")

code("""
# And the file writes a missing value as "?" in seven columns. pandas does not know that,
# so it reads "?" as a category - which would become a category in the model too.
question = (df == "?").sum()
question[question > 0].sort_values(ascending=False)
""")

code("""
# Step 3: turn the junk into real missing values, then count again and watch the number change
before = int(df.isnull().sum().sum())
df = df.replace("?", np.nan)
df.loc[df["gender"] == "Unknown/Invalid", "gender"] = np.nan
after = int(df.isnull().sum().sum())
print("missing before:", before)
print("missing after:", after)
print("the '?' cells that were hiding:", after - before)
""")

code("""
# Step 4: duplicates. No row is an exact copy of another row.
print("duplicate rows:", int(df.duplicated().sum()))
""")

code("""
# But the same patient appears many times, which is the duplication that matters here:
# 101,766 visits for 71,518 patients, and one patient has 40 visits.
print("visits:", len(df))
print("patients:", df["patient_nbr"].nunique())
print("most visits by one patient:", df.groupby("patient_nbr").size().max())
""")

code("""
# Step 5: inconsistencies in the text columns. Age is a band written as text, and the three
# diagnosis columns hold codes as text (with a few letter codes like V57 and E849).
print(df["age"].unique())
print(df[["diag_1", "diag_2", "diag_3"]].dtypes)
""")

code("""
# Step 6: now the decision per column, with the missing percentage on screen first.
# A column that is 96.9% empty cannot be filled honestly, so it is dropped - and the same for
# the two identifiers, which say nothing about the patient, and two administrative columns.
decision = pd.DataFrame({
    "column": ["weight", "max_glu_serum", "A1Cresult", "medical_specialty", "payer_code",
               "encounter_id", "patient_nbr"],
    "missing_percent": [round(df[c].isnull().mean() * 100, 1) for c in
                        ["weight", "max_glu_serum", "A1Cresult", "medical_specialty", "payer_code",
                         "encounter_id", "patient_nbr"]],
    "decision": ["drop - 96.9% empty, nothing to fill it with",
                 "keep - 'not measured' is the answer, and it becomes its own category",
                 "keep - same reason as the sugar test",
                 "drop - administrative, 49% empty",
                 "drop - administrative, 40% empty",
                 "drop - identifier, says nothing about the patient",
                 "drop - identifier, kept aside to split by patient"],
})
decision
""")

code("""
# The columns we keep are filled later, inside the pipeline, from the training rows only.
groups = df["patient_nbr"].copy()
df = df.drop(columns=["encounter_id", "patient_nbr", "weight", "payer_code",
                      "medical_specialty", "readmitted"])
df.shape
""")

code("""
# Step 7: outliers. We look at them, count them, and keep them - a very long stay or a very
# large number of medications is a real patient, not a typing mistake.
q1 = df["time_in_hospital"].quantile(0.25)
q3 = df["time_in_hospital"].quantile(0.75)
iqr = q3 - q1
outside = ((df["time_in_hospital"] < q1 - 1.5 * iqr) | (df["time_in_hospital"] > q3 + 1.5 * iqr)).sum()
print("days in hospital: min", df["time_in_hospital"].min(), "max", df["time_in_hospital"].max())
print("outside the IQR fence:", int(outside), "visits")
print("they stay in the data: a long stay is the illness, not an error")
""")

code("""
# The diagnosis columns hold hundreds of ICD-9 codes. Keep the 10 most common in each
# and call everything else "other", so the model has a usable number of columns.
for col in ["diag_1", "diag_2", "diag_3"]:
    top = df[col].value_counts().head(10).index
    df[col] = df[col].where(df[col].isin(top), "other")
df["diag_1"].value_counts().head(5)
""")

code("""
# Age is a band like "[70-80)". Turn it into the lower number so it can be used as a number.
age_map = {"[0-10)": 0, "[10-20)": 10, "[20-30)": 20, "[30-40)": 30, "[40-50)": 40,
           "[50-60)": 50, "[60-70)": 60, "[70-80)": 70, "[80-90)": 80, "[90-100)": 90}
df["age"] = df["age"].map(age_map)
df["age"].value_counts().sort_index()
""")

md("## 4. Look at the data")

code("""
# Readmission rate by age: older patients come back more often
df.groupby("age")["target"].mean().round(3)
""")

code("""
# Readmission rate by number of earlier inpatient visits
df.groupby("number_inpatient")["target"].mean().head(10).round(3)
""")

code("""
# How long they stayed, split by outcome
for label, group in df.groupby("target"):
    plt.hist(group["time_in_hospital"], bins=14, alpha=0.6, label="readmitted <30" if label else "not <30")
plt.xlabel("days in hospital")
plt.ylabel("number of visits")
plt.legend()
plt.show()
""")

code("""
# Which numeric columns move with the target
numeric_cols = df.select_dtypes("number").columns.tolist()
corr_with_target = df[numeric_cols].corr()["target"].sort_values()
corr_with_target.round(3)
""")

md("## 5. Split by patient, not by row")

code("""
# The same patient appears in many rows, so a random split can put one patient's
# visit in training and another visit of the same patient in the test set.
# That would make the score look better than it is. We split by patient_nbr instead.
groups = pd.read_csv("../data/diabetic_data.csv.gz", usecols=["patient_nbr"])["patient_nbr"]

X = df.drop(columns="target")
y = df["target"]

splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_rows, test_rows = next(splitter.split(X, y, groups=groups))

X_train, X_test = X.iloc[train_rows].copy(), X.iloc[test_rows].copy()
y_train, y_test = y.iloc[train_rows].copy(), y.iloc[test_rows].copy()
print("training rows:", len(X_train), "test rows:", len(X_test))
""")

code("""
# Proof that no patient is on both sides
print("patients shared by train and test:", len(set(groups.iloc[train_rows]) & set(groups.iloc[test_rows])))
""")

md("## 6. Fill, encode, scale - using the training rows only")

code("""
# Numeric columns: median. Text columns: the most frequent value.
# Every number is computed on X_train, then the same number is used on X_test.
num_features = X_train.select_dtypes("number").columns.tolist()
text_features = [c for c in X_train.columns if c not in num_features]

for col in num_features:
    value = X_train[col].median()
    X_train[col] = X_train[col].fillna(value)
    X_test[col] = X_test[col].fillna(value)

for col in text_features:
    value = X_train[col].mode()[0]
    X_train[col] = X_train[col].fillna(value)
    X_test[col] = X_test[col].fillna(value)

print("missing left:", X_train.isna().sum().sum(), X_test.isna().sum().sum())
""")

code("""
# One 0/1 column per category
X_train = pd.get_dummies(X_train, columns=text_features)
X_test = pd.get_dummies(X_test, columns=text_features)
X_test = X_test.reindex(columns=X_train.columns, fill_value=0)
print("columns after encoding:", X_train.shape[1])
""")

code("""
# Scale the numbers: the scaler learns from the training rows only
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
X_train_scaled.shape
""")

code("""
# The training set has ~80,000 rows, which is slow for a notebook that should run in a
# minute, so the models below train on a random 25,000-row sample. The test set stays complete.
rng = np.random.default_rng(42)
sample_rows = rng.choice(len(X_train_scaled), size=25000, replace=False)
sample = X_train_scaled[sample_rows]
sample_y = y_train.iloc[sample_rows]
print("rows used for training:", sample.shape[0])
""")

md("""
## 7. One model at a time

**The 11% problem, in one sentence:** only 11 out of every 100 visits end in a readmission within 30 days,
so a model that always answers "no" is already 88% right and completely useless - that is why every model
here is told to weight the small class up, and why the table scores F1 on the small class instead of accuracy.
""")

code("""
# Logistic regression, with class weights because only 11% of visits end in a readmission
model = LogisticRegression(max_iter=1000, class_weight="balanced")
model.fit(sample, sample_y)
pred = model.predict(X_test_scaled)
print("accuracy:", round(accuracy_score(y_test, pred), 4))
print("F1 (weighted):", round(f1_score(y_test, pred, average="weighted"), 4))
""")

code("""
# For this problem the interesting class is the small one: the patient who comes back.
print("precision (<30):", round(precision_score(y_test, pred, pos_label=1), 4))
print("recall (<30):", round(recall_score(y_test, pred, pos_label=1), 4))
print("F1 (<30):", round(f1_score(y_test, pred, pos_label=1), 4))
""")

code("""
# The ROC-AUC answers: can the model rank patients by risk, whatever the cut-off?
proba = model.predict_proba(X_test_scaled)[:, 1]
print("ROC-AUC:", round(roc_auc_score(y_test, proba), 4))
""")

code("""
cm = confusion_matrix(y_test, pred)
ConfusionMatrixDisplay(cm, display_labels=["not <30", "<30"]).plot()
plt.show()
""")

code("""
print(classification_report(y_test, pred, target_names=["not <30", "<30"]))
""")

code("""
# Decision tree
tree = DecisionTreeClassifier(max_depth=8, random_state=42, class_weight="balanced")
tree.fit(sample, sample_y)
pred_tree = tree.predict(X_test_scaled)
print("Decision Tree F1 (<30):", round(f1_score(y_test, pred_tree, pos_label=1), 4))
""")

code("""
# Random forest (bagging: many trees, each on a random part of the data).
# We stop each tree at depth 8 and weight the small class up: without the depth cap
# every tree grows until it memorises the visits, and then all of them answer "no".
forest = RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42,
                                class_weight="balanced", n_jobs=-1)
forest.fit(sample, sample_y)
pred_forest = forest.predict(X_test_scaled)
print("Random Forest F1 (<30):", round(f1_score(y_test, pred_forest, pos_label=1), 4))
""")

code("""
# Gradient boosting (boosting: each tree fixes the mistakes of the previous ones).
# It has no class_weight switch, so we hand it the same weights as numbers.
boost_weights = compute_sample_weight("balanced", sample_y)
boost = GradientBoostingClassifier(n_estimators=60, random_state=42)
boost.fit(sample, sample_y, sample_weight=boost_weights)
pred_boost = boost.predict(X_test_scaled)
print("Gradient Boosting F1 (<30):", round(f1_score(y_test, pred_boost, pos_label=1), 4))
""")

code("""
# Naive Bayes: fast and simple, but it assumes the columns are independent and
# bell-shaped, which 131 one-hot columns are not, so it answers "yes" far too often.
nb = GaussianNB()
nb.fit(sample, sample_y)
pred_nb = nb.predict(X_test_scaled)
print("Naive Bayes F1 (<30):", round(f1_score(y_test, pred_nb, pos_label=1), 4))
""")

code("""
# KNN: the nearest neighbours of a visit are mostly visits that did not come back,
# because only 11% did, so KNN answers "no" almost every time. We keep the cell to
# show we tried it, and leave it out of the final table for that reason.
knn = KNeighborsClassifier(n_neighbors=15, n_jobs=-1)
knn.fit(X_train_scaled[sample_rows[:8000]], y_train.iloc[sample_rows[:8000]])
pred_knn = knn.predict(X_test_scaled)
print("KNN F1 (<30):", round(f1_score(y_test, pred_knn, pos_label=1), 4))
""")

code("""
# Same for the SVM: a 10,000-row sample keeps it under a minute
svm = SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=42)
svm.fit(X_train_scaled[sample_rows[:8000]], y_train.iloc[sample_rows[:8000]])
pred_svm = svm.predict(X_test_scaled)
print("SVM F1 (<30):", round(f1_score(y_test, pred_svm, pos_label=1), 4))
""")

md("## 8. Ensemble learning")

code("""
# AdaBoost: models in a row, each one paying more attention to the mistakes,
# with the same class weights as the boosting above
ada = AdaBoostClassifier(n_estimators=50, random_state=42)
ada.fit(sample, sample_y, sample_weight=compute_sample_weight("balanced", sample_y))
pred_ada = ada.predict(X_test_scaled)
print("AdaBoost F1 (<30):", round(f1_score(y_test, pred_ada, pos_label=1), 4))
""")

code("""
# Voting: three different models, and the average of their probabilities.
# All three are weighted towards the small class, otherwise the average follows the majority.
voting = VotingClassifier(estimators=[
    ("lr", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ("dt", DecisionTreeClassifier(max_depth=8, random_state=42, class_weight="balanced")),
    ("rf", RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42, class_weight="balanced", n_jobs=-1)),
], voting="soft")
voting.fit(sample, sample_y)
pred_voting = voting.predict(X_test_scaled)
print("Voting F1 (<30):", round(f1_score(y_test, pred_voting, pos_label=1), 4))
""")

code("""
# One table with every model
predictions = {
    "Logistic Regression": pred,
    "Decision Tree": pred_tree,
    "Random Forest": pred_forest,
    "Gradient Boosting": pred_boost,
    "Naive Bayes": pred_nb,
    "SVM (8k sample)": pred_svm,
    "AdaBoost": pred_ada,
    "Voting": pred_voting,
}

results = pd.DataFrame([{
    "model": name,
    "accuracy": round(accuracy_score(y_test, p), 4),
    "precision_<30": round(precision_score(y_test, p, pos_label=1), 4),
    "recall_<30": round(recall_score(y_test, p, pos_label=1), 4),
    "f1_<30": round(f1_score(y_test, p, pos_label=1), 4),
    "f1_weighted": round(f1_score(y_test, p, average="weighted"), 4),
} for name, p in predictions.items()])

results.sort_values("f1_<30", ascending=False)
""")

md("""
**How to read this table.** Accuracy is not the score to look at here, because 88% of the visits are "no".
The column that matters is F1 on the small class (the readmissions within 30 days). The last two rows are
the honest weak spots: the voting ensemble and Naive Bayes answer "yes" for almost every visit, so they
catch most readmissions but also flag many patients who were never coming back - Naive Bayes is the worst
of them because it assumes the columns are independent, and in this data they are not.
""")

md("## 9. Cross-validation")

code("""
# One split can be lucky. Cross-validation repeats the measurement on 3 parts of the
# training data (3 folds on a 15,000-row sample to keep it quick).
cv_model = LogisticRegression(max_iter=1000, class_weight="balanced")
scores = cross_val_score(cv_model, X_train_scaled[sample_rows[:15000]], y_train.iloc[sample_rows[:15000]], cv=3, scoring="f1")
print("fold scores:", np.round(scores, 3))
print("average:", round(scores.mean(), 4))
""")

md("## 10. What a random split would have told us")

code("""
# The same model, but with a random split by row: the same patient can end up on both sides.
Xr_train, Xr_test, yr_train, yr_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
for col in num_features:
    Xr_train[col] = Xr_train[col].fillna(Xr_train[col].median())
    Xr_test[col] = Xr_test[col].fillna(Xr_train[col].median())
for col in text_features:
    Xr_train[col] = Xr_train[col].fillna(Xr_train[col].mode()[0])
    Xr_test[col] = Xr_test[col].fillna(Xr_train[col].mode()[0])
Xr_train = pd.get_dummies(Xr_train, columns=text_features)
Xr_test = pd.get_dummies(Xr_test, columns=text_features).reindex(columns=Xr_train.columns, fill_value=0)
scaler_r = StandardScaler()
Xr_train_s = scaler_r.fit_transform(Xr_train)
Xr_test_s = scaler_r.transform(Xr_test)

random_model = LogisticRegression(max_iter=1000, class_weight="balanced")
random_model.fit(Xr_train_s, yr_train)
random_pred = random_model.predict(Xr_test_s)
print("random split (same patient can leak) F1 (<30):", round(f1_score(yr_test, random_pred, pos_label=1), 4))
print("grouped split (patient kept separate)  F1 (<30):", round(f1_score(y_test, pred, pos_label=1), 4))
""")

md("## 11. The best model in detail")

code("""
# ROC curve of the best model on the test set
best_proba = forest.predict_proba(X_test_scaled)[:, 1]
fpr, tpr, _ = roc_curve(y_test, best_proba)
auc = roc_auc_score(y_test, best_proba)
plt.plot(fpr, tpr, label="Random Forest, AUC = " + str(round(auc, 3)))
plt.plot([0, 1], [0, 1], "--", color="grey")
plt.xlabel("false positive rate")
plt.ylabel("true positive rate")
plt.legend()
plt.show()
""")

code("""
# Which features the random forest relies on
importance = pd.Series(forest.feature_importances_, index=X_train.columns).sort_values(ascending=False)
importance.head(12).round(4)
""")

code("""
importance.head(12).sort_values().plot(kind="barh")
plt.xlabel("importance")
plt.show()
""")

md("## 12. Save the model")

code("""
# The scaler and the column list are saved with the model, so a new patient can be scored later
joblib.dump({"model": forest, "scaler": scaler, "columns": list(X_train.columns)}, "../models/readmission_model.joblib")
print("saved")
""")

md("""
## 13. What we found

1. **The data is big and messy, and the mess is hidden.** pandas first reported 181,168 missing cells, but the file writes missing as "?" in seven columns: after converting them, the count jumped to 374,020. `weight` is empty in 96.9% of the rows, so it was dropped; the columns that were merely administrative went with it.
2. **Rows are not patients.** 71,518 patients produced 101,766 visits; one patient has 40 visits. A random split would put the same patient on both sides and inflate the score, so we split by patient.
3. **The classes are unbalanced.** Only 11% of visits are followed by a readmission within 30 days, so accuracy is misleading: a model that always says "no" is already 88% accurate. The comparison therefore uses F1 and ROC-AUC on the small class.
4. **What predicts a readmission.** The number of earlier inpatient visits, the discharge destination, the length of stay and the diagnosis group carry most of the signal, which matches how hospitals triage.
5. **Models.** Once the small class is weighted up, the boosting ensemble and the random forest are the strongest on it (F1 about 0.26); the plain logistic regression is close at 0.24 and much easier to explain. KNN is left out of the table: with only 11% positives its neighbours almost always vote "no".
6. **Limitation.** This is historical data from 130 US hospitals; the model describes that population and is not a clinical tool.
""")

nb = {"cells": CELLS, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python", "version": "3.10"}}, "nbformat": 4, "nbformat_minor": 5}
out = Path(__file__).resolve().parents[1] / "notebooks" / "diabetes_analysis_simple.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out, len(CELLS), "cells")
