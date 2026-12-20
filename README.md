# 30-Day Hospital Readmission Prediction with Machine Learning

Data Mining final project. An interactive Streamlit application plus a reproducible analysis pipeline that predicts whether a patient will be readmitted to hospital **within 30 days** of being discharged, using 101,766 real hospital visits.

- **Dataset:** [UCI Machine Learning Repository, Diabetes 130-US hospitals (1999-2008)](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) - 101,766 visits, 50 columns, 71,518 distinct patients. The file is kept in `data/diabetic_data.csv.gz`.
- **Target:** `readmitted_30d` = 1 when the visit was followed by a readmission in less than 30 days (11.2% of the visits), 0 otherwise. The original three-way label (`NO`, `>30`, `<30`) is collapsed to two classes on purpose: the question a hospital acts on is "does this patient come back soon?", and the `>30` group would otherwise sit between two outcomes that lead to different decisions.
- **Result:** best F1 on the 30-day class is 0.2585 (gradient boosting, class weights on), with ROC-AUC around 0.65. Random forest 0.2530, voting ensemble 0.2503, logistic regression 0.2404. This dataset is genuinely hard; the report says so instead of quoting the 88% accuracy a "never readmitted" model would score.
- **Leakage check:** the split is by patient, not by row, so the same patient never appears in training and test. Measured cost of getting this wrong: F1 0.259 with a random split versus 0.2404 with the patient split.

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

Then open http://localhost:8501. The diabetes data loads by default; use the sidebar to switch to the small CKD demo, the Titanic demo, or to upload a CSV/Excel file.

| Page | What it does |
| --- | --- |
| Dashboard | Rows, columns, missing cells, duplicates, quality score, automatic findings |
| Data Explorer | Dimensions, data types, first/last records, descriptive statistics, column roles |
| Data Cleaning | Per-column imputation strategy, duplicates, type conversion, category normalisation, outliers, cleaning log |
| EDA | Univariate, bivariate, correlation, target analysis, group-by |
| Visualization | Eight chart types with filters, PNG download |
| Preprocessing | Encoding, scaling, imputation, patient-grouped split, feature ranking, transformed matrix preview |
| Machine Learning | The train/test split as a control you can change (ratio, random state, row counts, class balance in each part), seven models + six ensembles, cross-validation, metrics on the small class as well as weighted, confusion matrix, ROC, feature importance, single and batch prediction |
| Export | Cleaned CSV, Excel workbook, cleaning log, figures ZIP, trained model, generated PDF report |

Two speed decisions are visible in the app rather than hidden: training uses a random sample capped at 10,000 rows by a slider (the test rows are never sampled), and the ensembles are behind a checkbox. Measured on the full 101,766-row demo: about 10 seconds for the four default models, about 58 seconds with all ten.

## Reproduce the analysis

```bash
python scripts/make_diabetes_notebook.py    # regenerates the notebook
jupyter nbconvert --to notebook --execute --inplace notebooks/diabetes_analysis_simple.ipynb
```

Two notebooks are in `notebooks/`:

- **`diabetes_notebook_thomas.ipynb` is the submission.** It is Thomas's own notebook, exactly as he wrote it: 94 cells, 65 of them code, grouped in six parts (cleaning, EDA, charts, preprocessing, machine learning, save and predict). Open this one.
- `diabetes_analysis_simple.ipynb` is the companion: the same project written cell by cell in the simplest form (65 cells, one idea per cell, no functions or classes), with its outputs stored. It is there for reading alongside, not as the submission.

## Project layout

```
app.py                     Streamlit application
src/
  io_utils.py              loading (CSV/Excel/gzip), whitespace/sentinel handling, type inference
  quality.py               automatic data-quality report and score
  cleaning.py              imputation, duplicates, type conversion, outliers, category normalisation
  eda.py                   frequencies, group-bys, correlations, Cramer's V, target association
  viz.py                   every chart (shared by the app, the pipeline and the report)
  preprocessing.py         pipeline builder, patient-grouped split, encoding, scaling, feature selection, oversampling
  modeling.py              model zoo, class weighting, tuning, metrics, ensembles, persistence
  report.py                PDF report builder (ReportLab)
  config.py                paths and palette
scripts/
  make_diabetes_notebook.py  builds the simple notebook
  build_report.py            documentation PDF
  build_slides.py            presentation
  build_walkthrough_ar.py    Arabic step-by-step walkthrough
  flexibility_test.py        runs the pipeline on an unseen dataset
data/                      diabetic_data.csv.gz (main), uci_ckd.csv, titanic.csv
docs/                      Project_Report.pdf, Defense_Guide_AR.pdf, Walkthrough_AR.pdf
reports/                   tables, figures, metrics, screenshots
models/                    readmission_model.joblib (pipeline + label encoder)
notebooks/                 diabetes_notebook_thomas.ipynb (submission) + diabetes_analysis_simple.ipynb (companion)
presentation/              slides
```

## Method summary

1. **Cleaning.** Count first: 181,168 missing cells (3.5%). Then the hidden ones - the file writes missing as `?` in seven columns, and gender holds `Unknown/Invalid` - which is 192,852 cells, so after converting them the count is 374,020 (7.4%). Only then the decision per column: `weight` is 96.9% empty so it is dropped rather than invented, with the two identifiers and two billing columns; outliers are counted (2,252 cells) and kept. Nothing is dropped silently: the notebook prints what went and why.
2. **EDA.** Readmissions rise with the number of earlier inpatient visits, with discharge to a care facility, and with a longer stay; the drug columns move far less than students usually expect.
3. **Preprocessing.** Fitted on the training rows only, then applied to the test rows: median for numbers, most frequent for categories, standard scaling, one-hot encoding (131 columns out of the 44 kept).
4. **Models.** Six single models (logistic regression, decision tree, random forest, gradient boosting, SVM, naive Bayes) and four ensembles (bagging, extra trees, AdaBoost, soft voting), all on the same split and the same pipeline. KNN was tested and left out: with 11% positives its neighbours almost always vote no.
5. **The 11% problem.** Only 11 of every 100 visits end in a readmission within 30 days, so a model that always says "no" is 88% right and useless. Every model that accepts class weights gets them (the ones that do not get the same weights as row weights), the trees are depth-capped so they do not memorise, and the table scores F1 on the small class instead of accuracy.
6. **Interpretation.** Permutation importance on the original columns, not on the encoded ones, so the result can be explained in clinical terms.

## Notes

- The numbers in the report come from the executed notebook and from `reports/`, with seed 42, so text and tables cannot drift apart.
- The application never hard-codes column names for its general pages; only the demo loader knows the diabetes file and its target column.
- Repository: https://github.com/ThomasEmad/hospital-readmission
- Live demo: https://hospital-readmission-2i3g.onrender.com (free Render instance). It runs on a 25,000-row sample of the diabetes file so the pages answer in seconds on 0.1 CPU, and it says so on screen; the notebook, the report and the slides use all 101,766 rows.
