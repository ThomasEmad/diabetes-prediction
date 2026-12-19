#!/usr/bin/env python3
"""Build presentation/Data_Mining_Project_Slides.pptx from reports/metrics.json."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
m = json.loads((ROOT / "reports/metrics.json").read_text())
models = pd.DataFrame(m["models"])
ens = pd.DataFrame(m["ensembles"])
best = m["best"]
prof = pd.DataFrame(m["class_profile"]).set_index("feature")
perm = pd.DataFrame(m["permutation_importance"])

INK = RGBColor(0x25, 0x1F, 0x21)
INK2 = RGBColor(0x58, 0x52, 0x54)
TEAL = RGBColor(0x4F, 0x8A, 0x7C)
SAND = RGBColor(0xF4, 0xEF, 0xEC)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
HAIR = RGBColor(0xEA, 0xE9, 0xEA)

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]
W, H = prs.slide_width, prs.slide_height


def add_slide(bg=WHITE):
    s = prs.slides.add_slide(BLANK)
    shape = s.shapes.add_shape(1, 0, 0, W, H)
    shape.fill.solid(); shape.fill.fore_color.rgb = bg
    shape.line.fill.background()
    shape.shadow.inherit = False
    return s


def text(s, txt, l, t, w, h, size=20, color=INK, bold=False, align=PP_ALIGN.LEFT, spacing=1.0):
    tb = s.shapes.add_textbox(l, t, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = 0; tf.margin_right = 0; tf.margin_top = 0; tf.margin_bottom = 0
    lines = txt.split("\n")
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = spacing
        r = p.add_run(); r.text = line
        r.font.size = Pt(size); r.font.bold = bold; r.font.color.rgb = color
        r.font.name = "Arial"
    return tb


def title_block(s, kicker, title):
    text(s, kicker.upper(), Inches(0.9), Inches(0.55), Inches(11.5), Inches(0.3), 12, TEAL, True)
    text(s, title, Inches(0.9), Inches(0.95), Inches(11.6), Inches(1.0), 34, INK, True)
    bar = s.shapes.add_shape(1, Inches(0.9), Inches(1.95), Inches(1.1), Pt(3))
    bar.fill.solid(); bar.fill.fore_color.rgb = TEAL; bar.line.fill.background(); bar.shadow.inherit = False


def bullets(s, items, l, t, w, h, size=18, gap=10):
    tb = s.shapes.add_textbox(l, t, w, h)
    tf = tb.text_frame; tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)
        r = p.add_run(); r.text = "•  " + item
        r.font.size = Pt(size); r.font.color.rgb = INK; r.font.name = "Arial"


def table(s, df, l, t, w, col_widths=None, size=12, header_size=12, highlight_row=None):
    rows, cols = df.shape[0] + 1, df.shape[1]
    height = Inches(0.34 * rows)
    shape = s.shapes.add_table(rows, cols, l, t, w, height)
    tbl = shape.table
    if col_widths:
        total = sum(col_widths)
        for i, cw in enumerate(col_widths):
            tbl.columns[i].width = Emu(int(w * cw / total))
    for j, c in enumerate(df.columns):
        cell = tbl.cell(0, j)
        cell.text = str(c)
        cell.fill.solid(); cell.fill.fore_color.rgb = SAND
        for p in cell.text_frame.paragraphs:
            for r in p.runs:
                r.font.size = Pt(header_size); r.font.bold = True; r.font.color.rgb = INK; r.font.name = "Arial"
    for i, (_, row) in enumerate(df.iterrows(), start=1):
        for j, v in enumerate(row):
            cell = tbl.cell(i, j)
            cell.text = "" if pd.isna(v) else (f"{v:.3f}" if isinstance(v, float) else str(v))
            cell.fill.solid()
            cell.fill.fore_color.rgb = RGBColor(0xDC, 0xEC, 0xE7) if (highlight_row is not None and i - 1 == highlight_row) else WHITE
            for p in cell.text_frame.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(size); r.font.color.rgb = INK; r.font.name = "Arial"
    return tbl


def kpi(s, items, t=Inches(5.6)):
    n = len(items)
    w = Inches(11.5 / n)
    for i, (value, label) in enumerate(items):
        x = Inches(0.9 + i * 11.5 / n)
        text(s, value, x, t, w - Inches(0.2), Inches(0.6), 30, TEAL, True)
        text(s, label, x, t + Inches(0.62), w - Inches(0.2), Inches(0.4), 12, INK2)


# 1 ---------------------------------------------------------------------------
s = add_slide(SAND)
text(s, "DATA MINING FINAL PROJECT", Inches(0.9), Inches(1.5), Inches(11), Inches(0.4), 14, TEAL, True)
text(s, "Predicting Chronic Kidney Disease\nwith Machine Learning", Inches(0.9), Inches(2.0), Inches(11.5), Inches(1.8), 44, INK, True, spacing=1.05)
text(s, "400 patients · 24 clinical measurements · 7 models · 6 ensembles · one interactive app",
     Inches(0.9), Inches(4.2), Inches(11.5), Inches(0.5), 18, INK2)
text(s, "Thomas Emad  ·  Assiut University  ·  December 2026", Inches(0.9), Inches(6.3), Inches(11), Inches(0.4), 14, INK2)

# 2 ---------------------------------------------------------------------------
s = add_slide()
title_block(s, "The problem", "A routine blood and urine panel already carries the answer")
bullets(s, [
    "Chronic kidney disease is slow and often silent: most patients are diagnosed late.",
    "A standard panel - blood pressure, specific gravity, albumin, sugar, red and pus cells, glucose, urea, creatinine, sodium, potassium, haemoglobin, packed cell volume, white and red cell counts - is cheap and already collected.",
    "Question: from these 24 measurements, is this patient ckd or notckd?",
    "Why it suits this course: real missing values, mixed numeric and categorical columns, a binary target, and a decision a clinician can check.",
], Inches(0.9), Inches(2.3), Inches(11.5), Inches(4.2), 19, 14)
text(s, "Supervised binary classification", Inches(0.9), Inches(6.5), Inches(11), Inches(0.4), 14, TEAL, True)

# 3 ---------------------------------------------------------------------------
s = add_slide()
title_block(s, "The dataset", "UCI Chronic Kidney Disease: small, real and genuinely dirty")
kpi(s, [("400", "patients"), ("24", "clinical attributes"), ("11", "nominal columns"),
        ("38%", "missing in the worst column"), ("62.5 / 37.5", "class split (%)")], Inches(2.35))
bullets(s, [
    "Source: UCI Machine Learning Repository, dataset 336 (donated 2015). The original CSV is kept untouched in data/.",
    "Missing values are written as the text \"NaN\"; three cells carry stray tabs (\"\\tno\", \"ckd\\t\") that would create a phantom third class.",
    "Only 158 of 400 rows are complete - so dropping incomplete rows would delete 60% of the patients.",
], Inches(0.9), Inches(4.0), Inches(11.5), Inches(2.6), 17, 10)

# 4 ---------------------------------------------------------------------------
s = add_slide()
title_block(s, "Data cleaning", "Impute, do not delete - and say why for every choice")
bullets(s, [
    "Placeholder tokens become real missing values; whitespace and tabs are trimmed; column types are inferred.",
    "Median for skewed columns (urea, creatinine, glucose, potassium, sodium, white cells); mean for symmetric ones (haemoglobin, packed cell volume, red cells, age); mode for categorical columns.",
    "No duplicate patients in this file - the step stays because the app must work on files that have them.",
    "Outliers are kept: a serum creatinine of 15 is the disease, not a typo. The app can cap or remove them, and the report explains why that was not applied.",
    "Result: completeness 89.9% -> 100%, quality score 94.8% -> 98.2%, all 400 patients kept.",
], Inches(0.9), Inches(2.3), Inches(11.5), Inches(4.4), 18, 12)

# 5 ---------------------------------------------------------------------------
s = add_slide()
title_block(s, "EDA", "What separates the two classes")
df = pd.DataFrame({
    "variable": ["Haemoglobin (g/dl)", "Packed cell volume (%)", "Specific gravity", "Albumin (0-5)", "Blood glucose (mg/dl)", "Blood urea (mg/dl)"],
    "CKD": [round(prof.loc[v, "mean_ckd"], 2) for v in ["hemo", "pcv", "sg", "al", "bgr", "bu"]],
    "not CKD": [round(prof.loc[v, "mean_notckd"], 2) for v in ["hemo", "pcv", "sg", "al", "bgr", "bu"]],
})
table(s, df, Inches(0.9), Inches(2.35), Inches(6.6), [2.6, 1, 1], size=14, header_size=13)
bullets(s, [
    "Hypertension and diabetes are the strongest categorical associations (Cramer's V 0.59 and 0.56).",
    "Haemoglobin, packed cell volume and red cell count are strongly correlated (r up to 0.86): they measure anaemia from three angles.",
    "The pattern matches the clinical literature - the model is learning medicine, not noise.",
], Inches(7.8), Inches(2.5), Inches(4.7), Inches(4.0), 16, 12)

# 6 ---------------------------------------------------------------------------
s = add_slide()
title_block(s, "Preprocessing", "Everything inside one pipeline, fitted on the training rows only")
bullets(s, [
    "Split first (80/20, stratified), then impute, encode and scale - inside a scikit-learn Pipeline, so the test rows never influence the transformation.",
    "One-hot for nominal columns; ordinal codes (specific gravity, albumin, sugar) stay numeric because their order matters.",
    "Standard scaling for the numeric block: the columns differ by orders of magnitude (white cells in thousands, specific gravity 1.02).",
    "Class imbalance handled with class_weight=\"balanced\" instead of inventing patients.",
], Inches(0.9), Inches(2.3), Inches(11.5), Inches(3.4), 18, 12)
text(s, f"The usual shortcut - preprocess everything, then cross-validate - gives F1 {m['leakage']['leaked']:.4f}; "
        f"the pipeline gives {m['leakage']['clean']:.4f}. The gap is the optimism the shortcut buys.",
     Inches(0.9), Inches(5.9), Inches(11.5), Inches(0.8), 17, TEAL, True)

# 7 ---------------------------------------------------------------------------
s = add_slide()
title_block(s, "Preprocessing experiment", "Same model, different preprocessing, 5-fold cross-validation")
exp = pd.DataFrame(m["experiment"]).head(8)
exp = exp.rename(columns={"imputation": "impute", "feature_selection": "features", "cv_f1_mean": "CV F1", "cv_f1_std": "± std"})
table(s, exp, Inches(0.9), Inches(2.35), Inches(11.5), [1.4, 1.2, 1.2, 1.3, 1.2, 1.0], size=13, header_size=13, highlight_row=0)
text(s, "Standard scaling beats min-max and no scaling for logistic regression; mean and median imputation are "
        "indistinguishable here; top-10 feature selection neither helps nor hurts much.",
     Inches(0.9), Inches(6.2), Inches(11.5), Inches(0.8), 15, INK2)

# 8 ---------------------------------------------------------------------------
s = add_slide()
title_block(s, "Individual models", "Seven classifiers, identical preprocessing, 5-fold CV + held-out test")
md = models[["model", "accuracy", "precision", "recall", "f1", "roc_auc", "cv_f1_mean"]].rename(
    columns={"cv_f1_mean": "CV F1"})
table(s, md, Inches(0.9), Inches(2.35), Inches(11.5), [3.2, 1.2, 1.2, 1.1, 0.9, 1.1, 1.1], size=13, header_size=13)
text(s, "Best single model by cross-validated F1: " + models.sort_values("cv_f1_mean", ascending=False).iloc[0]["model"],
     Inches(0.9), Inches(6.3), Inches(11), Inches(0.5), 16, TEAL, True)

# 9 ---------------------------------------------------------------------------
s = add_slide()
title_block(s, "Ensembles", "Bagging, boosting, voting and stacking")
ed = ens[["model", "accuracy", "f1", "roc_auc", "cv_f1_mean", "cv_f1_std"]].rename(
    columns={"cv_f1_mean": "CV F1", "cv_f1_std": "CV std"})
table(s, ed, Inches(0.9), Inches(2.35), Inches(11.5), [3.4, 1.1, 0.9, 1.1, 1.1, 1.1], size=13, header_size=13)
text(s, "The best ensemble leads the best single model by about 0.03 test F1, but by less than the fold-to-fold spread: "
        "with 400 patients and near-separable classes there is little error left to average away. Honest verdict, not a headline.",
     Inches(0.9), Inches(6.05), Inches(11.5), Inches(1.0), 15, INK2)

# 10 --------------------------------------------------------------------------
s = add_slide()
title_block(s, "Best model", f"Saved model: {str(best['model']).split(' (')[0]} - and what it looks at")
kpi(s, [(f"{best['accuracy']:.3f}", "accuracy"), (f"{best['precision']:.3f}", "precision"),
        (f"{best['recall']:.3f}", "recall"), (f"{best['f1']:.3f}", "weighted F1"),
        (f"{best.get('roc_auc', 0):.3f}", "ROC-AUC")], Inches(2.3))
bullets(s, ["Permutation importance on the original clinical variables: " +
            ", ".join(f"{r['feature']} ({r['importance']:.3f})" for _, r in perm.head(5).iterrows()) + ".",
            "Specific gravity, packed cell volume, haemoglobin and albumin are exactly what a nephrologist checks first.",
            "Agreement between EDA, permutation importance and clinical knowledge is the strongest evidence the model learned the right signal."],
        Inches(0.9), Inches(3.7), Inches(11.5), Inches(3.0), 17, 10)

# 11 --------------------------------------------------------------------------
s = add_slide()
title_block(s, "The application", "Eight pages, one dataset-independent pipeline")
bullets(s, [
    "Dashboard · Data Explorer · Data Cleaning · EDA · Visualization · Preprocessing · Machine Learning · Export.",
    "Any CSV or Excel file loads; the general pages adapt to its columns. Tested on a Titanic file that played no part in development (accuracy 0.82, no code change).",
    "Prediction: enter one patient or upload a file; the app scores it and shows the probability.",
    "Export: cleaned data, Excel workbook of every table, figures ZIP, the trained model, and a generated PDF report.",
], Inches(0.9), Inches(2.3), Inches(6.3), Inches(4.4), 17, 12)
s.shapes.add_picture(str(ROOT / "reports/screenshots/machine_learning.png"), Inches(7.7), Inches(2.2), height=Inches(4.7))

# 12 --------------------------------------------------------------------------
s = add_slide()
title_block(s, "Limitations", "What this result does not prove")
bullets(s, [
    "400 patients from a single source: one patient is worth 1.25 accuracy points on the 80-row test split, so differences below ~1% are noise.",
    "Imputation assumes the data is missing at random - a test may be skipped precisely because a patient looks healthy.",
    "No external validation on another hospital's data, so the accuracy is an upper bound.",
    "Ceiling effect: every model reaches at least 0.94 F1, so the ranking among the top models is fragile.",
    "It predicts a label already in the dataset. It is not a diagnostic tool.",
], Inches(0.9), Inches(2.3), Inches(11.5), Inches(4.4), 18, 12)

# 13 --------------------------------------------------------------------------
s = add_slide(SAND)
text(s, "Questions", Inches(0.9), Inches(2.6), Inches(11), Inches(0.9), 44, INK, True)
text(s, "Everything on these slides is reproducible: python scripts/run_analysis.py rebuilds every table and figure, "
        "streamlit run app.py reopens the application.", Inches(0.9), Inches(3.7), Inches(10.5), Inches(1.0), 18, INK2)

out = ROOT / "presentation" / "Data_Mining_Project_Slides.pptx"
prs.save(out)
print("wrote", out, out.stat().st_size, "bytes,", len(prs.slides.__iter__.__self__._sldIdLst), "slides")
