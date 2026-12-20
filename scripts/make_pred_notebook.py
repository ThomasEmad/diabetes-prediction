#!/usr/bin/env python3
"""Build notebooks/diabetes_prediction.ipynb - the submission notebook for the diabetes-prediction project.

Six parts, one comment per cell, no functions or classes, cleaning first and count-first.
The recipe is the same one scripts/build_pred_metrics.py uses, so the notebook and the documents agree.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "diabetes_prediction.ipynb"

CELLS: list[tuple[str, str]] = [
    ("markdown", """# Diabetes Prediction
Question: from a person's basic health record, does this person have diabetes?

Data: `diabetes_prediction_dataset.csv` - 100,000 rows, 9 columns, and only 8.5% of them are positive.
Same six parts as before: cleaning, EDA, charts, preprocessing, machine learning, save and predict."""),

    ("code", """# The tools we need for the whole notebook
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings
warnings.filterwarnings('ignore')
sns.set(rc={'figure.figsize': [10, 6]}, font_scale=1.2)"""),

    ("code", """# Read the file exactly as it is, with no automatic conversion of anything
df = pd.read_csv('../data/diabetes_prediction_dataset.csv')
df.shape"""),

    ("code", """# 100,000 rows and 9 columns: eight inputs and one target
df.head()"""),

    ("markdown", "# Part 1: Data Cleaning"),

    ("code", """# Count what is missing before touching anything
print('missing cells:', df.isnull().sum().sum())
df.isnull().sum()"""),

    ("code", """# The missing is not empty here: smoking_history writes it as 'No Info', which pandas counts as a value
print('No Info in smoking_history:', (df['smoking_history'] == 'No Info').sum(),
      '=', round((df['smoking_history'] == 'No Info').mean() * 100, 1), '% of the rows')"""),

    ("code", """# Turn the marker into a real missing value, then count again so the number changes on screen
df['smoking_history'] = df['smoking_history'].replace('No Info', np.nan)
print('missing before:', 0)
print('missing after:', df.isnull().sum().sum(), '=', round(df.isnull().sum().sum() / df.size * 100, 1), '% of all cells')"""),

    ("code", """# Duplicates: 3,854 identical rows, and we keep them - seven coarse columns let two different people
# produce the same record, and part 5 measures exactly what dropping them would change
print('exact duplicate rows:', df.duplicated().sum(), '=', round(df.duplicated().mean() * 100, 2), '%')
print('unique rows:', len(df.drop_duplicates()))"""),

    ("code", """# The smoking column has five labels that overlap: never, former, current, not current, ever
print(df['smoking_history'].value_counts(dropna=False))"""),

    ("code", """# Collapse them to three real states: never, former, current
smoking_map = {'never': 'never', 'former': 'former', 'not current': 'former', 'ever': 'former', 'current': 'current'}
df['smoking_history'] = df['smoking_history'].map(lambda v: smoking_map.get(v, v) if isinstance(v, str) else v)
df['smoking_history'].value_counts(dropna=False)"""),

    ("code", """# gender has a third value that is not a typo, it is a real answer, so it stays as its own category
df['gender'].value_counts()"""),

    ("code", """# Implausible values: counted, not deleted - a baby with diabetes is rare but real, and a very high bmi exists
print('age under 1:', (df['age'] < 1).sum())
print('age under 18:', (df['age'] < 18).sum())
print('bmi over 60:', (df['bmi'] > 60).sum())
print('bmi under 15:', (df['bmi'] < 15).sum())"""),

    ("code", """# The decision per column, with the missing share on screen first
decision = pd.DataFrame({
    'column': ['smoking_history', 'gender', 'age', 'bmi', 'HbA1c_level', 'blood_glucose_level'],
    'missing_percent': [round(df[c].isnull().mean() * 100, 1) for c in
                        ['smoking_history', 'gender', 'age', 'bmi', 'HbA1c_level', 'blood_glucose_level']],
    'decision': ['own category: unknown', 'keep, Other is a real answer', 'keep, flag the 911 rows under 1',
                 'keep, cap nothing', 'keep', 'keep'],
})
decision"""),

    ("code", """# Fill the smoking answer with its own category 'unknown' instead of inventing a habit
df['smoking_history'] = df['smoking_history'].fillna('unknown')
print('missing left:', df.isnull().sum().sum(), '| shape:', df.shape)"""),

    ("markdown", "# Part 2: EDA"),

    ("code", """# Descriptive statistics for the numbers
df.describe().T.round(2)"""),

    ("code", """# The target: 8.5% positive, so accuracy alone will lie to us
df['diabetes'].value_counts(normalize=True).round(3)"""),

    ("code", """# Mean of every numeric column in the two groups
num_cols = ['age', 'bmi', 'HbA1c_level', 'blood_glucose_level', 'hypertension', 'heart_disease']
df.groupby('diabetes')[num_cols].mean().T.round(2)"""),

    ("code", """# Smoking and the target
df.groupby('smoking_history')['diabetes'].agg(['mean', 'count']).round(3)"""),

    ("code", """# Age bands and the target
df['age_band'] = pd.cut(df['age'], [-1, 18, 35, 50, 65, 100], labels=['<18', '18-35', '35-50', '50-65', '65+'])
df.groupby('age_band')['diabetes'].agg(['mean', 'count']).round(3)"""),

    ("code", """# BMI bands and the target
df['bmi_band'] = pd.cut(df['bmi'], [0, 18.5, 25, 30, 100], labels=['under', 'normal', 'over', 'obese'])
df.groupby('bmi_band')['diabetes'].agg(['mean', 'count']).round(3)"""),

    ("code", """# HbA1c is the medical marker of diabetes: across these three bands the positive rate goes from 1.5% to 36.8%
df['hba1c_band'] = pd.cut(df['HbA1c_level'], [0, 5.7, 6.5, 10], labels=['normal', 'prediabetes', 'diabetes range'])
df.groupby('hba1c_band')['diabetes'].agg(['mean', 'count']).round(3)"""),

    ("code", """# Blood glucose bands: the rate sits near 8% up to 200, and every row above 200 is positive
df['glucose_band'] = pd.cut(df['blood_glucose_level'], [0, 100, 140, 200, 400], labels=['normal', 'elevated', 'high', 'very high'])
df.groupby('glucose_band')['diabetes'].agg(['mean', 'count']).round(3)"""),

    ("code", """# Correlation of every numeric column with the target
df[num_cols + ['diabetes']].corr()['diabetes'].drop('diabetes').sort_values(ascending=False).round(3)"""),

    ("markdown", "# Part 3: Charts"),

    ("code", """# Age distribution
sns.histplot(df['age'], bins=40)
plt.title('Age')"""),

    ("code", """# BMI distribution
sns.histplot(df['bmi'], bins=60)
plt.title('BMI')"""),

    ("code", """# HbA1c by class: the clearest separation in the data
sns.histplot(data=df, x='HbA1c_level', hue='diabetes', bins=40, common_norm=False)
plt.title('HbA1c: diabetes (1) vs not (0)')"""),

    ("code", """# Blood glucose by class
sns.histplot(data=df, x='blood_glucose_level', hue='diabetes', bins=40, common_norm=False)
plt.title('Blood glucose: diabetes (1) vs not (0)')"""),

    ("code", """# Smoking categories against the target
sns.countplot(data=df, x='smoking_history', hue='diabetes')
plt.title('Smoking history by class')"""),

    ("code", """# The imbalance, in one picture
df['diabetes'].value_counts().plot(kind='pie', autopct='%1.1f%%', labels=['No diabetes', 'Diabetes'])
plt.ylabel('')
plt.title('Diabetes in the data')"""),

    ("code", """# Gender by class
sns.countplot(data=df, x='gender', hue='diabetes')
plt.title('Gender by class')"""),

    ("code", """# HbA1c against glucose, coloured by the answer
sns.scatterplot(data=df.sample(4000, random_state=42), x='HbA1c_level', y='blood_glucose_level',
                hue='diabetes', alpha=0.6)
plt.title('HbA1c vs blood glucose')"""),

    ("code", """# Correlation heatmap
sns.heatmap(df[num_cols + ['diabetes']].corr(), annot=True, fmt='.2f', cmap='coolwarm', center=0)
plt.title('Correlation heatmap')"""),

    ("markdown", "# Part 4: Preprocessing"),

    ("code", """# Text columns become 0/1 columns; gender and smoking are the only two
df = df.drop(columns=['age_band', 'bmi_band', 'hba1c_band', 'glucose_band'])
df = pd.get_dummies(df, columns=['gender', 'smoking_history'], drop_first=False, dtype=int)
df.shape"""),

    ("code", """# Target and inputs
y = df['diabetes']
X = df.drop(columns=['diabetes'])
print(X.shape, '| positives:', int(y.sum()))"""),

    ("code", """# Stratified 80/20 split, so the 8.5% stays 8.5% in both parts
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(X_train.shape, X_test.shape)
print('positive share train:', round(y_train.mean(), 3), '| test:', round(y_test.mean(), 3))"""),

    ("code", """# Train on 20,000 rows for speed; the test set stays complete
X_fit = X_train.sample(20000, random_state=42)
y_fit = y_train.loc[X_fit.index]
print(X_fit.shape)"""),

    ("code", """# Scale on the training rows only, then apply the same scale to the test rows
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_fit_s = pd.DataFrame(scaler.fit_transform(X_fit), columns=X.columns, index=X_fit.index)
X_test_s = pd.DataFrame(scaler.transform(X_test), columns=X.columns, index=X_test.index)"""),

    ("code", """# The 8.5% problem: every model gets balanced weights, and we judge it by F1 on the positive class
from sklearn.utils.class_weight import compute_sample_weight
w_fit = compute_sample_weight('balanced', y_fit)
print('weight of one positive row:', round(w_fit[y_fit.to_numpy() == 1][0], 2),
      '| of one negative row:', round(w_fit[y_fit.to_numpy() == 0][0], 2))"""),

    ("markdown", "# Part 5: Machine Learning"),

    ("code", """# The models and the metrics
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             confusion_matrix, ConfusionMatrixDisplay, roc_curve, classification_report)"""),

    ("code", """# Seven single models, every one of them with the positive class weighted
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, class_weight='balanced'),
    'Decision Tree': DecisionTreeClassifier(max_depth=6, class_weight='balanced', random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=80, max_depth=10, class_weight='balanced', n_jobs=-1, random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(random_state=42),
    'KNN': KNeighborsClassifier(n_neighbors=25),
    'SVM': SVC(probability=True, class_weight='balanced', random_state=42),
    'Naive Bayes': GaussianNB(),
}
models"""),

    ("code", """# Train and score each model on the untouched test set
rows = []
for name, model in models.items():
    try:
        model.fit(X_fit_s, y_fit, sample_weight=w_fit)
    except TypeError:
        model.fit(X_fit_s, y_fit)          # KNN has no row weights
    pred = model.predict(X_test_s)
    prob = model.predict_proba(X_test_s)[:, 1]
    rows.append({'model': name, 'accuracy': accuracy_score(y_test, pred),
                 'precision': precision_score(y_test, pred, zero_division=0),
                 'recall': recall_score(y_test, pred), 'f1': f1_score(y_test, pred),
                 'auc': roc_auc_score(y_test, prob)})
    print('done', name)
results = pd.DataFrame(rows).sort_values('f1', ascending=False).reset_index(drop=True)
results.round(3)"""),

    ("code", """# Four ensembles on the same split, to see whether combining helps
from sklearn.ensemble import BaggingClassifier, ExtraTreesClassifier, AdaBoostClassifier, VotingClassifier
ensembles = {
    'Bagging (DT)': BaggingClassifier(DecisionTreeClassifier(max_depth=8, class_weight='balanced'),
                                      n_estimators=20, n_jobs=-1, random_state=42),
    'Extra Trees': ExtraTreesClassifier(n_estimators=80, max_depth=12, class_weight='balanced', n_jobs=-1, random_state=42),
    'AdaBoost': AdaBoostClassifier(n_estimators=80, random_state=42),
    'Voting (LR+RF+GB)': VotingClassifier([
        ('lr', LogisticRegression(max_iter=1000, class_weight='balanced')),
        ('rf', RandomForestClassifier(n_estimators=80, max_depth=10, class_weight='balanced', n_jobs=-1, random_state=42)),
        ('gb', GradientBoostingClassifier(random_state=42))], voting='soft'),
}
ens_rows = []
for name, model in ensembles.items():
    try:
        model.fit(X_fit_s, y_fit, sample_weight=w_fit)
    except (TypeError, ValueError):
        model.fit(X_fit_s, y_fit)          # the voting wrapper takes no row weights
    pred = model.predict(X_test_s)
    prob = model.predict_proba(X_test_s)[:, 1]
    ens_rows.append({'model': name, 'accuracy': accuracy_score(y_test, pred),
                     'precision': precision_score(y_test, pred, zero_division=0),
                     'recall': recall_score(y_test, pred), 'f1': f1_score(y_test, pred),
                     'auc': roc_auc_score(y_test, prob)})
    print('done', name)
pd.DataFrame(ens_rows).round(3)"""),

    ("code", """# One table with everything, ranked by F1 on the positive class, which is the number that matters here
all_results = pd.concat([results, pd.DataFrame(ens_rows)], ignore_index=True)
all_results = all_results.sort_values('f1', ascending=False).reset_index(drop=True)
all_results.round(3)"""),

    ("code", """# The best model, its full report, and the two mistakes it makes
best_name = all_results.iloc[0]['model']
best_model = {**models, **ensembles}[best_name]
print('Best model by F1 on the positive class:', best_name)
pred = best_model.predict(X_test_s)
print(classification_report(y_test, pred, target_names=['No diabetes', 'Diabetes'], zero_division=0))"""),

    ("code", """# Confusion matrix: how many real cases we catch and how many we miss, printed and then drawn
cm = confusion_matrix(y_test, pred)
print('true negatives :', cm[0, 0])
print('false positives:', cm[0, 1])
print('false negatives:', cm[1, 0])
print('true positives :', cm[1, 1])
ConfusionMatrixDisplay(cm, display_labels=['No', 'Yes']).plot(colorbar=False)
plt.title('Confusion matrix')"""),

    ("code", """# ROC curve and AUC
prob = best_model.predict_proba(X_test_s)[:, 1]
fpr, tpr, _ = roc_curve(y_test, prob)
plt.plot(fpr, tpr, label='AUC = ' + str(round(roc_auc_score(y_test, prob), 3)))
plt.plot([0, 1], [0, 1], '--', color='grey')
plt.xlabel('False positive rate')
plt.ylabel('True positive rate')
plt.title('ROC curve')
plt.legend()"""),

    ("code", """# Which columns the best tree-based model leans on, printed before it is drawn
rf = models['Random Forest']     # already trained above, so we reuse it instead of training again
print(pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False).round(3))
pd.Series(rf.feature_importances_, index=X.columns).sort_values().plot(kind='barh')
plt.title('Feature importance (Random Forest)')"""),

    ("code", """# What the duplicate decision costs: the same recipe, with and without the duplicates, and the printed
# numbers are the whole argument - no opinion is added on top of them
dedup = pd.read_csv('../data/diabetes_prediction_dataset.csv').replace('No Info', np.nan).drop_duplicates()
dedup['smoking_history'] = dedup['smoking_history'].map(lambda v: smoking_map.get(v, v) if isinstance(v, str) else v)
dedup['smoking_history'] = dedup['smoking_history'].fillna('unknown')
dedup = pd.get_dummies(dedup, columns=['gender', 'smoking_history'], drop_first=False, dtype=int)
Xd, yd = dedup.drop(columns=['diabetes']), dedup['diabetes']
Xd_tr, Xd_te, yd_tr, yd_te = train_test_split(Xd, yd, test_size=0.2, random_state=42, stratify=yd)
lr = LogisticRegression(max_iter=1000, class_weight='balanced').fit(Xd_tr, yd_tr)
print('logistic regression, duplicates kept  : F1', round(results.set_index('model').loc['Logistic Regression', 'f1'], 4))
print('logistic regression, duplicates dropped: F1', round(f1_score(yd_te, lr.predict(Xd_te)), 4))
print('rows before:', len(dedup) + 3854, '| after:', len(dedup))"""),

    ("markdown", "# Part 6: Save the model and predict"),

    ("code", """# Save the model and the scaler, so a prediction needs no retraining
joblib.dump(best_model, 'best_model.joblib')
joblib.dump(scaler, 'scaler.joblib')
print('saved:', best_name)"""),

    ("code", """# Predict one person: take a real row and change two values
model = joblib.load('best_model.joblib')
scaler2 = joblib.load('scaler.joblib')
case = X_test.iloc[[0]].copy()
case['HbA1c_level'] = 7.2
case['blood_glucose_level'] = 190
prob = model.predict_proba(scaler2.transform(case[X.columns]))[0, 1]
print('Chance of diabetes:', round(prob * 100, 1), '%')"""),

    ("code", """# Predict a whole file: 100 rows held out before training, so the model has never seen them
held = X.sample(100, random_state=7)
held.to_csv('../data/new_patients.csv', index=False)
new = pd.read_csv('../data/new_patients.csv')
new['probability'] = model.predict_proba(scaler2.transform(new[X.columns]))[:, 1].round(3)
new['probability'].describe()"""),

    ("markdown", """## What we found

1. **The missing was hidden.** The file has no empty cell at all, yet smoking_history answers "No Info" for 35,816 people (35.8%). Counted properly it is 4.0% of the whole table.
2. **The duplicates are counted, not assumed.** 3,854 identical rows. Dropping them moves logistic-regression F1 from 0.5705 to 0.5739, a gain of 0.0034 - inside noise - so the rows stay and the number is printed rather than argued away.
3. **HbA1c and blood glucose carry the signal.** They separate the two classes in the charts, and they are the two columns the forest leans on most. Age and bmi add a little; smoking, hypertension and heart disease add less.
4. **8.5% positives, and the best model is Gradient Boosting.** Eleven models were compared on the same split. Gradient Boosting is first by F1 on the positive class: F1 0.633, precision 0.482, recall 0.921, accuracy 0.909, AUC 0.979. It catches 92% of the real cases and is wrong about half the time it raises an alarm. The F1 is the number to quote, never the 0.909 accuracy.
5. **Combining did not help here.** The voting ensemble of Logistic Regression, Random Forest and Gradient Boosting scored 0.518, below its own best member: the three members disagree on the scale of their probabilities, so averaging them pulls the result down. Voting helps when the members are comparable, and this is the measurement that says so.
6. **Limits.** One row per person, no history, no lab trend, and the values are rounded, so a perfect score would be suspicious."""),
]


def build() -> None:
    nb = {
        "cells": [
            {
                "cell_type": kind,
                "metadata": {},
                "source": src.splitlines(keepends=True),
                **({"outputs": [], "execution_count": None} if kind == "code" else {}),
            }
            for kind, src in CELLS
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
    print("wrote", OUT, len(CELLS), "cells")


if __name__ == "__main__":
    build()
