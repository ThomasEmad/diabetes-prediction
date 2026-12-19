# Chronic Kidney Disease Prediction with Machine Learning

Data Mining final project. An interactive Streamlit application plus a reproducible analysis pipeline that predicts whether a patient has chronic kidney disease (`ckd`) or not (`notckd`) from 24 routine clinical and laboratory measurements.

- **Dataset:** [UCI Machine Learning Repository, Chronic Kidney Disease](https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease) - 400 patients, 24 clinical attributes, 1 class label. The original file is kept untouched in `data/uci_ckd.csv`.
- **Result:** the saved model (stacking of logistic regression, random forest and SVM) reaches 0.988 test accuracy and 0.988 weighted F1, with a 5-fold cross-validated F1 of 0.994. The comparison and its caveats are in `docs/Project_Report.pdf`.
- **Second dataset:** `data/titanic.csv` is used only to prove the general pages work on an unseen schema (`reports/flexibility_test.txt`).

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

Then open http://localhost:8501. The CKD data loads by default; use the sidebar to switch to the Titanic demo or upload a CSV/Excel file.

| Page | What it does |
| --- | --- |
| Dashboard | Rows, columns, missing cells, duplicates, quality score, automatic findings |
| Data Explorer | Dimensions, data types, first/last records, descriptive statistics, column roles |
| Data Cleaning | Per-column imputation strategy, duplicates, type conversion, category normalisation, outliers, cleaning log |
| EDA | Univariate, bivariate, correlation, target analysis, group-by |
| Visualization | Eight chart types with filters, PNG download |
| Preprocessing | Encoding, scaling, imputation, split, feature ranking, transformed matrix preview |
| Machine Learning | Seven models + six ensembles, cross-validation, GridSearchCV, metrics, confusion matrix, ROC, feature importance, single and batch prediction |
| Export | Cleaned CSV, Excel workbook, cleaning log, figures ZIP, trained model, generated PDF report |

## Reproduce the analysis

```bash
python scripts/run_analysis.py          # tables, figures, metrics.json, trained model
python scripts/build_report.py          # docs/Project_Report.pdf
python scripts/flexibility_test.py      # runs the pipeline on the unseen Titanic file
```

`notebooks/ckd_analysis.ipynb` walks through the same steps with the outputs already stored, so it can be read without running anything.

## Project layout

```
app.py                     Streamlit application
src/
  io_utils.py              loading, whitespace/sentinel handling, type inference, statistics
  quality.py               automatic data-quality report and score
  cleaning.py              imputation, duplicates, type conversion, outliers, category normalisation
  eda.py                   frequencies, group-bys, correlations, Cramer's V, target association
  viz.py                   every chart (shared by the app, the pipeline and the report)
  preprocessing.py         pipeline builder, split, encoding, scaling, feature selection, feature engineering, oversampling
  modeling.py              model zoo, tuning, metrics, ensembles, persistence
  report.py                PDF report builder (ReportLab)
  config.py                paths and palette
scripts/
  run_analysis.py          end-to-end pipeline -> reports/, models/
  build_report.py          documentation PDF
  flexibility_test.py      test on a new dataset
  make_notebook.py         regenerates the notebook
data/                      uci_ckd.csv (original), titanic.csv (flexibility test)
docs/                      Project_Report.pdf, Defense_Guide_AR.pdf
reports/                   every table, figure, metrics.json, screenshots
models/                    best_model.joblib (pipeline + label encoder)
notebooks/                 ckd_analysis.ipynb (executed)
presentation/              slides
```

## Method summary

1. **Cleaning.** Placeholder tokens become missing values, stray tabs are trimmed, no row is dropped (242 of 400 patients have at least one missing value), median/mean/mode imputation per column, outliers kept because in this dataset they are the disease.
2. **EDA.** CKD patients show lower haemoglobin, packed cell volume and specific gravity, higher albumin, blood glucose and blood urea; hypertension and diabetes are the strongest categorical associations.
3. **Preprocessing.** Everything inside a scikit-learn `Pipeline`, fitted on the training split only. The report quantifies the optimism of the usual "preprocess first" shortcut.
4. **Models.** Logistic regression, decision tree, random forest, KNN, SVM, naive Bayes, gradient boosting - each cross-validated with 5 stratified folds, with GridSearchCV available.
5. **Ensembles.** Bagging, extra trees, AdaBoost, gradient boosting, soft voting and stacking, compared against the individual models.
6. **Interpretation.** Permutation importance on the original clinical variables, not on encoded columns, so the result is explainable to a clinician.

## Notes

- Every number in the report is produced by `scripts/run_analysis.py` (seed 42) and stored in `reports/metrics.json`; the prose reads those values, so text and tables cannot drift apart.
- The application never hard-codes column names for its general pages; only the demo loader knows that the CKD file has a `class` column.
