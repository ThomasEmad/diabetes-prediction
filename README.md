# Diabetes Prediction with Machine Learning

Data Mining final project. A reproducible analysis pipeline, a step-by-step notebook, and an interactive Streamlit
application that predicts whether a person has diabetes from eight routine health measurements, on 100,000 records.

- **Dataset:** `data/diabetes_prediction_dataset.csv` - 100,000 rows, 9 columns, from the Kaggle
  "Diabetes Prediction Dataset" (originally drawn from the CDC BRFSS-style survey). Eight inputs
  (`gender`, `age`, `hypertension`, `heart_disease`, `smoking_history`, `bmi`, `HbA1c_level`, `blood_glucose_level`)
  and one target, `diabetes`.
- **Target:** `diabetes` = 1 in 8,500 rows (8.5%). The small positive class is the whole difficulty of the project:
  a model that answers "no" every time is 91.5% accurate and useless.
- **Result:** the best of eleven models is **Gradient Boosting**: **F1 0.633** on the positive class, precision
  0.482, recall 0.921, ROC-AUC 0.979, accuracy 0.909. It catches 1,566 of the 1,700 positives in the test set,
  misses 134 and raises 1,685 false alarms - the trade a screening tool should make.

## Which notebook is which

The repository holds two notebooks and they are not interchangeable:

| File | What it is |
| --- | --- |
| `notebooks/diabetes_prediction.ipynb` | **The submission.** 58 cells (50 code) in six parts, written for this project, executed top to bottom on the CSV in `data/`. Every number in the report, the slides and the app comes from it. |
| `notebooks/diabetes_notebook_thomas.ipynb` | Thomas's own earlier notebook, kept exactly as he wrote it, byte for byte, for the record and for comparison. It reads a different file (`diabetic_data_with_missing.csv`) and is **not** the submitted analysis. |
| `notebooks/diabetes_analysis_simple.ipynb` | An earlier short version, kept for history. Not the submission. |

## What the cleaning found

Counted before anything was changed, in this order:

1. **Missing cells:** `isnull()` returns 0 everywhere. The data looks complete and is not.
2. **The hidden missing:** `smoking_history` writes "No Info" for 35,816 rows (35.8%). Converted to a real missing
   value, that is 35,816 cells, **4.0% of the whole table**.
3. **Duplicates:** 3,854 identical rows (3.85%), 96,146 unique. **Kept**, and the notebook measures it instead of
   arguing: logistic regression scores 0.5705 with the duplicates and 0.5739 without, so dropping is 0.0034 better.
   That difference is inside noise, and it does not justify deleting 3,854 records that may belong to different
   people - the number is printed next to the decision.
4. **Overlapping categories:** `smoking_history` has five labels that describe three states (`not current` and `ever`
   are `former`). Collapsed to `never` / `former` / `current`, and the unknown group filled as its own category
   `unknown` rather than an invented habit.
5. **Implausible values:** 911 rows under age 1, 17,219 under 18, 115 with BMI over 60, 1,476 with BMI under 15.
   Counted and kept: rare, not impossible. HbA1c (3.5-9.0) and glucose (80-300) are capped by the source.

## Models compared

Trained on a 20,000-row sample of the training split for speed, scored on the full 20,000-row stratified test set.
Every model that accepts class weights gets them, and the table is ranked by F1 on the positive class, not accuracy.

| Model | F1 | Precision | Recall | ROC-AUC |
| --- | --- | --- | --- | --- |
| **Gradient Boosting** | **0.633** | 0.482 | 0.921 | 0.979 |
| KNN | 0.632 | 0.981 | 0.466 | 0.951 |
| AdaBoost | 0.593 | 0.440 | 0.911 | 0.975 |
| Logistic Regression | 0.571 | 0.419 | 0.894 | 0.963 |
| Voting (LR + RF + GB) | 0.518 | 0.354 | 0.965 | 0.976 |
| Bagging (DT) | 0.406 | 0.255 | 0.992 | 0.971 |
| Random Forest | 0.401 | 0.252 | 0.986 | 0.958 |
| Extra Trees | 0.357 | 0.218 | 0.991 | 0.949 |
| SVM | 0.348 | 0.211 | 0.991 | 0.902 |
| Decision Tree | 0.346 | 0.210 | 0.996 | 0.954 |
| Naive Bayes | 0.171 | 0.094 | 1.000 | 0.917 |

The voting ensemble lands below its own best member: the three members put their probabilities on different
scales, so averaging pulls the result towards the middle. That is reported rather than hidden.

HbA1c (0.451), blood glucose (0.311), age (0.140) and BMI (0.063) are the columns the forest leans on, in that
order, which matches what a clinician would say.

## Install

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Python 3.10 or newer.

## Run the application

```bash
streamlit run app.py
```

The app opens on the diabetes dataset. It is dataset-independent: upload any CSV or Excel file, pick the target
column, and the same cleaning, EDA, preprocessing, training and export pages adapt to its columns.

## Repository layout

```
app.py                     Streamlit application (8 pages)
src/                       reusable pipeline: io_utils, cleaning, eda, viz, preprocessing, modeling, quality, report
data/                      diabetes_prediction_dataset.csv (+ .csv.gz), plus the CKD and Titanic demos
notebooks/                 the submitted notebook, Thomas's own notebook, an earlier short version
models/                    saved model and scaler from the notebook
reports/                   metrics, figures and tables produced by the pipeline
docs/                      walkthrough, defence guide, report and slides (PDF)
scripts/                   builders for the notebook, metrics, documents and deployment
presentation/              slide sources
```

## Documents

- `docs/Walkthrough_Prediction_AR.pdf` - the notebook explained cell by cell, in Arabic.
- `docs/Defense_Prediction_AR.pdf` - the numbers to memorise and the answers to the oral questions, in Arabic.
- `docs/Project_Report.pdf` - the written report.
- `docs/Slides.pdf` - the presentation.

## Links

- Repository: https://github.com/ThomasEmad/hospital-readmission
- Live demo: https://hospital-readmission-2i3g.onrender.com - a free Render instance with 0.1 CPU, so the hosted app
  runs the demo on a 25,000-row sample and says so on screen. The notebook, the report and the slides use all
  100,000 rows.
