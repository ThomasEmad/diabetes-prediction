#!/usr/bin/env python3
"""Build notebooks/ckd_analysis_simple.ipynb: a plain, linear notebook.

One idea per cell, plain pandas and scikit-learn, no functions, no classes, no
pipeline object, comments only where a line is not obvious. It reproduces the
numbers the report claims.
"""
import json
from pathlib import Path

CELLS = []

def md(t): CELLS.append({"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(keepends=True)})
def code(t): CELLS.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                           "source": t.strip("\n").splitlines(keepends=True)})

md("""
# Chronic Kidney Disease prediction - step by step

This notebook does the whole project in order, one small step per cell. Every cell prints something you can see, so you can read it out loud from top to bottom.

The data: 400 patients, 24 clinical measurements, and one column `class` that says whether the patient has chronic kidney disease (`ckd`) or not (`notckd`).
""")

code("""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, VotingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report, roc_curve, roc_auc_score
import joblib
""")

md("## 1. Load the data")

code("""
df = pd.read_csv("../data/uci_ckd.csv")
df.shape
""")

code("""
df.head()
""")

code("""
df.info()
""")

md("## 2. Understand the data")

code("""
df.describe().T
""")

code("""
df["class"].value_counts()
""")

code("""
# How much is missing in each column, worst first
missing = df.isna().sum().sort_values(ascending=False)
missing[missing > 0]
""")

code("""
# Numeric columns hold numbers; the rest are text categories
numeric_cols = df.select_dtypes(include="number").columns.tolist()
text_cols = df.select_dtypes(include="object").columns.tolist()
print("numeric:", len(numeric_cols), numeric_cols)
print("text:", len(text_cols), text_cols)
""")

md("""
## 3. Look at the data before changing anything

Charts that show the difference between the two classes.
""")

code("""
# Haemoglobin is much lower in CKD patients
df.groupby("class")["hemo"].mean()
""")

code("""
for label, group in df.groupby("class"):
    plt.hist(group["hemo"].dropna(), bins=20, alpha=0.6, label=label)
plt.xlabel("haemoglobin (g/dl)")
plt.ylabel("number of patients")
plt.legend()
plt.show()
""")

code("""
df.boxplot(column="hemo", by="class")
plt.suptitle("")
plt.ylabel("haemoglobin (g/dl)")
plt.show()
""")

code("""
# Which variables move together
corr = df[numeric_cols].corr()
plt.figure(figsize=(9, 7))
plt.imshow(corr, cmap="RdYlGn", vmin=-1, vmax=1)
plt.colorbar()
plt.xticks(range(len(corr)), corr.columns, rotation=90)
plt.yticks(range(len(corr)), corr.columns)
plt.show()
""")

code("""
# The mean of every numeric column for each class, to see what separates them
df.groupby("class")[numeric_cols].mean().T
""")

md("""
## 4. Clean the data

Small, one step per cell, so each change is visible.
""")

code("""
# The raw file hides stray tabs inside some cells ("\\tno", "ckd\\t").
# Without this, pandas sees a third class that does not exist.
df["class"] = df["class"].str.strip()
df["dm"] = df["dm"].str.strip()
df["class"].value_counts()
""")

code("""
# Are there duplicate patients?
df.duplicated().sum()
""")

code("""
# How many rows are complete? (no missing value at all)
df.dropna().shape[0]
""")

md("""
Only 158 of 400 rows are complete, so dropping rows with a missing value would delete 60% of the patients. We keep every row and fill the gaps later, after the split.
""")

code("""
# Count outliers with the IQR rule (we only look, we do not remove them)
q1 = df["sc"].quantile(0.25)
q3 = df["sc"].quantile(0.75)
iqr = q3 - q1
low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
print("serum creatinine outside", round(low, 2), "and", round(high, 2))
df[(df["sc"] < low) | (df["sc"] > high)].shape[0]
""")

md("""
Those are real patients with very high creatinine - that is the disease itself, not a typing mistake. So we keep them.
""")

md("""
## 5. Split before filling anything

This is the important step: the test data must stay unseen, so the numbers we fill in are computed from the training rows only.
""")

code("""
X = df.drop(columns="class")
y = df["class"]

# We split the row numbers first, then take those rows. Keeping the row numbers
# makes it easy to line the same rows up again later in the notebook.
idx_train, idx_test = train_test_split(X.index, test_size=0.2, random_state=42, stratify=y)

X_train, X_test = X.loc[idx_train], X.loc[idx_test]
y_train, y_test = y.loc[idx_train], y.loc[idx_test]

print("training rows:", X_train.shape[0])
print("test rows:", X_test.shape[0])
""")

code("""
# Missing values in the training part
X_train.isna().sum().sort_values(ascending=False).head(8)
""")

md("""
### Fill the missing values

- Columns with a long tail (a few very sick patients) get the **median**, which the extremes do not pull.
- Columns that are roughly symmetric get the **mean**.
- Text columns get the **most frequent** value.

Every number comes from `X_train`, then the same number is used on `X_test`.
""")

code("""
skewed = ["bgr", "bu", "sc", "pot", "sod", "wbcc", "su", "bp", "sg", "al"]
symmetric = ["age", "hemo", "pcv", "rbcc"]
text_features = ["rbc", "pc", "pcc", "ba", "htn", "dm", "cad", "appet", "pe", "ane"]

for col in skewed:
    value = X_train[col].median()
    X_train[col] = X_train[col].fillna(value)
    X_test[col] = X_test[col].fillna(value)

for col in symmetric:
    value = X_train[col].mean()
    X_train[col] = X_train[col].fillna(value)
    X_test[col] = X_test[col].fillna(value)

for col in text_features:
    value = X_train[col].mode()[0]
    X_train[col] = X_train[col].fillna(value)
    X_test[col] = X_test[col].fillna(value)

print("missing left in train:", X_train.isna().sum().sum())
print("missing left in test:", X_test.isna().sum().sum())
""")

md("""
### Turn text into numbers (one column per category)

`get_dummies` makes a 0/1 column for every category, because there is no order between "normal" and "abnormal".
""")

code("""
X_train = pd.get_dummies(X_train, columns=text_features)
X_test = pd.get_dummies(X_test, columns=text_features)
print(X_train.shape, X_test.shape)
""")

code("""
# The test set may miss a category that only appears in training (or the reverse).
# Line up both to the same columns so the model can use them.
X_test = X_test.reindex(columns=X_train.columns, fill_value=0)
print(X_train.shape, X_test.shape)
""")

md("""
### Scale the numbers

White blood cells are in the thousands, specific gravity is about 1.02. Models that measure distances need both on one scale. The scaler learns from the training rows only.
""")

code("""
X_train.describe().T[["mean", "std", "min", "max"]].head(6)
""")

code("""
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("before scaling:")
print(X_train[["wbcc", "sg", "hemo"]].describe().loc[["mean", "std", "min", "max"]])
print()
print("after scaling:")
print(pd.DataFrame(X_train_scaled, columns=X_train.columns)[["wbcc", "sg", "hemo"]].describe().loc[["mean", "std", "min", "max"]])
""")

md("""
## 6. One model at a time

Logistic regression first, then the others, each on the same data.
""")

code("""
model = LogisticRegression(max_iter=2000, class_weight="balanced")
model.fit(X_train_scaled, y_train)
y_pred = model.predict(X_test_scaled)
print("accuracy:", round(accuracy_score(y_test, y_pred), 4))
""")

code("""
print("precision:", round(precision_score(y_test, y_pred, average="weighted"), 4))
print("recall:", round(recall_score(y_test, y_pred, average="weighted"), 4))
print("F1:", round(f1_score(y_test, y_pred, average="weighted"), 4))
""")

code("""
cm = confusion_matrix(y_test, y_pred, labels=model.classes_)
ConfusionMatrixDisplay(cm, display_labels=model.classes_).plot()
plt.show()
""")

code("""
print(classification_report(y_test, y_pred))
""")

md("""
### The rest of the models, same steps each time
""")

code("""
tree = DecisionTreeClassifier(random_state=42, class_weight="balanced")
tree.fit(X_train_scaled, y_train)
pred_tree = tree.predict(X_test_scaled)
print("Decision Tree F1:", round(f1_score(y_test, pred_tree, average="weighted"), 4))
""")

code("""
forest = RandomForestClassifier(n_estimators=300, random_state=42, class_weight="balanced")
forest.fit(X_train_scaled, y_train)
pred_forest = forest.predict(X_test_scaled)
print("Random Forest F1:", round(f1_score(y_test, pred_forest, average="weighted"), 4))
""")

code("""
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_scaled, y_train)
pred_knn = knn.predict(X_test_scaled)
print("KNN F1:", round(f1_score(y_test, pred_knn, average="weighted"), 4))
""")

code("""
svm = SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=42)
svm.fit(X_train_scaled, y_train)
pred_svm = svm.predict(X_test_scaled)
print("SVM F1:", round(f1_score(y_test, pred_svm, average="weighted"), 4))
""")

code("""
nb = GaussianNB()
nb.fit(X_train_scaled, y_train)
pred_nb = nb.predict(X_test_scaled)
print("Naive Bayes F1:", round(f1_score(y_test, pred_nb, average="weighted"), 4))
""")

code("""
boost = GradientBoostingClassifier(random_state=42)
boost.fit(X_train_scaled, y_train)
pred_boost = boost.predict(X_test_scaled)
print("Gradient Boosting F1:", round(f1_score(y_test, pred_boost, average="weighted"), 4))
""")

md("""
## 7. Ensemble learning

An ensemble combines several models. Bagging trains many trees on random parts of the data (Random Forest above); boosting trains models one after another, each fixing the previous one's mistakes; voting asks several different models and takes the majority.
""")

code("""
ada = AdaBoostClassifier(n_estimators=200, random_state=42)
ada.fit(X_train_scaled, y_train)
pred_ada = ada.predict(X_test_scaled)
print("AdaBoost F1:", round(f1_score(y_test, pred_ada, average="weighted"), 4))
""")

code("""
voting = VotingClassifier(estimators=[
    ("lr", LogisticRegression(max_iter=2000, class_weight="balanced")),
    ("rf", RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")),
    ("svm", SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=42)),
], voting="soft")
voting.fit(X_train_scaled, y_train)
pred_voting = voting.predict(X_test_scaled)
print("Voting F1:", round(f1_score(y_test, pred_voting, average="weighted"), 4))
""")

code("""
# One table with every model, so they can be compared at a glance
predictions = {
    "Logistic Regression": y_pred,
    "Decision Tree": pred_tree,
    "Random Forest": pred_forest,
    "KNN": pred_knn,
    "SVM": pred_svm,
    "Naive Bayes": pred_nb,
    "Gradient Boosting": pred_boost,
    "AdaBoost": pred_ada,
    "Voting": pred_voting,
}

results = pd.DataFrame([{
    "model": name,
    "accuracy": round(accuracy_score(y_test, p), 4),
    "precision": round(precision_score(y_test, p, average="weighted"), 4),
    "recall": round(recall_score(y_test, p, average="weighted"), 4),
    "f1": round(f1_score(y_test, p, average="weighted"), 4),
} for name, p in predictions.items()])

results.sort_values("f1", ascending=False)
""")

md("""
## 8. Cross-validation

One test split can be lucky or unlucky. Cross-validation splits the training data into 5 parts and trains 5 times, so the score is an average, not one draw.
""")

code("""
cv_model = LogisticRegression(max_iter=2000, class_weight="balanced")
scores = cross_val_score(cv_model, X_train_scaled, y_train, cv=5, scoring="f1_weighted")
print("fold scores:", np.round(scores, 4))
print("average:", round(scores.mean(), 4))
""")

md("""
## 9. Does the usual shortcut really matter?

Filling the missing values and scaling **before** the split is the common mistake. Here it is, measured, next to the correct order.
""")

code("""
# The right way, in one line: fill and scale using the training rows only (done above),
# then score on the 80 test rows that were never touched.
right_model = LogisticRegression(max_iter=2000, class_weight="balanced")
right_model.fit(X_train_scaled, y_train)
print("filled after the split:", round(right_model.score(X_test_scaled, y_test), 4))
""")

code("""
# The wrong way: fill and scale using every row, including the test rows, then split.
all_data = df.drop(columns="class").copy()
for col in skewed:
    all_data[col] = all_data[col].fillna(all_data[col].median())
for col in symmetric:
    all_data[col] = all_data[col].fillna(all_data[col].mean())
for col in text_features:
    all_data[col] = all_data[col].fillna(all_data[col].mode()[0])
all_data = pd.get_dummies(all_data, columns=text_features)
all_scaled = pd.DataFrame(StandardScaler().fit_transform(all_data),
                          index=all_data.index, columns=all_data.columns)

leaked_model = LogisticRegression(max_iter=2000, class_weight="balanced")
leaked_model.fit(all_scaled.loc[idx_train, X_train.columns], y_train)
print("filled before the split:", round(leaked_model.score(all_scaled.loc[idx_test, X_train.columns], y_test), 4))
""")

md("""
The two numbers are close here, and that is worth saying honestly: with a simple mean or median the filling number barely changes between 320 and 400 rows, so the shortcut costs almost nothing on this data. The danger grows with steps that learn a lot from the rows (KNN filling, feature selection, target encoding), and it grows on smaller datasets. That is why the project keeps every step fitted on the training part only - it costs nothing and removes the risk.
""")

md("""
## 10. The best model, in detail

SVM and logistic regression are the strongest here. We look at the ROC curve and the feature importance of the random forest.
""")

code("""
proba = svm.predict_proba(X_test_scaled)[:, 1]
fpr, tpr, _ = roc_curve(y_test, proba, pos_label="notckd")
auc = roc_auc_score(y_test, proba)
plt.plot(fpr, tpr, label="AUC = " + str(round(auc, 3)))
plt.plot([0, 1], [0, 1], "--", color="grey")
plt.xlabel("false positive rate")
plt.ylabel("true positive rate")
plt.legend()
plt.show()
""")

code("""
# Which features the random forest uses most
importance = pd.Series(forest.feature_importances_, index=X_train.columns)
importance.sort_values(ascending=False).head(10)
""")

code("""
importance.sort_values().tail(10).plot(kind="barh")
plt.xlabel("importance")
plt.show()
""")

md("""
## 11. Save the model and the cleaned data

The saved model can score a new patient without repeating any of the steps above.
""")

code("""
joblib.dump({"model": svm, "scaler": scaler, "columns": list(X_train.columns)}, "../models/notebook_model.joblib")
print("saved")
""")

code("""
# the cleaned dataset (after the cleaning steps, before the split)
df.to_csv("../reports/cleaned_dataset_notebook.csv", index=False)
print("rows:", df.shape[0], "columns:", df.shape[1])
""")

md("""
## 12. What we found

1. **Cleaning.** Missing values are everywhere (up to 38% in one column), but only 158 of 400 rows are complete, so we filled the gaps instead of deleting patients. The outliers are real patients, so we kept them.
2. **The data separates well.** CKD patients have much lower haemoglobin (11.0 vs 15.1 g/dl) and packed cell volume (34.5 vs 46.1), and much higher albumin, glucose and urea.
3. **Preprocessing.** Everything is learned from the training rows only. On this data the shortcut costs very little, which is exactly why it is easy to get away with - and why we do not take it.
4. **Models.** Every model reaches at least 0.96 F1 on this test split. Logistic regression and AdaBoost reach 0.988, voting reaches 1.000, and the rest sit just below - with this data there is almost no error left for an ensemble to remove.
5. **Why the numbers are so high.** The clinical variables in this dataset separate the classes almost linearly. That is a property of the data, not a leak: the split happens first and the test rows are never used to fit anything.
6. **Limitation.** 400 patients from one source, no external validation, and a model that predicts a label already in the file - it is not a diagnostic tool.
""")

nb = {"cells": CELLS, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python", "version": "3.10"}}, "nbformat": 4, "nbformat_minor": 5}
out = Path(__file__).resolve().parents[1] / "notebooks" / "ckd_analysis_simple.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out, len(CELLS), "cells")
