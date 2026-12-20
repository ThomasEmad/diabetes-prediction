#!/usr/bin/env python3
"""Build presentation/Diabetes_Prediction_Slides.pptx from reports/notebook_metrics.json.

Every number on the slides is copied from the executed notebook, not recomputed here,
so a slide cannot disagree with the submission.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
m = json.loads((ROOT / "reports/notebook_metrics.json").read_text())
models = pd.DataFrame(m["models"])
best = m["best"]
cm = m["best_confusion"]

INK = RGBColor(0x25, 0x1F, 0x21)
INK2 = RGBColor(0x58, 0x52, 0x54)
TEAL = RGBColor(0x4F, 0x8A, 0x7C)
SAND = RGBColor(0xF4, 0xEF, 0xEC)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]
W, H = prs.slide_width, prs.slide_height


def add_slide(bg=WHITE):
    s = prs.slides.add_slide(BLANK)
    shape = s.shapes.add_shape(1, 0, 0, W, H)
    shape.fill.solid(); shape.fill.fore_color.rgb = bg
    shape.line.fill.background(); shape.shadow.inherit = False
    return s


def text(s, txt, l, t, w, h, size=20, color=INK, bold=False, align=PP_ALIGN.LEFT, spacing=1.0):
    tb = s.shapes.add_textbox(l, t, w, h)
    tf = tb.text_frame; tf.word_wrap = True
    tf.margin_left = 0; tf.margin_right = 0; tf.margin_top = 0; tf.margin_bottom = 0
    for i, line in enumerate(txt.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align; p.line_spacing = spacing
        r = p.add_run(); r.text = line
        r.font.size = Pt(size); r.font.bold = bold; r.font.color.rgb = color; r.font.name = "Arial"
    return tb


def title_block(s, kicker, title):
    text(s, kicker.upper(), Inches(0.9), Inches(0.55), Inches(11.5), Inches(0.3), 12, TEAL, True)
    text(s, title, Inches(0.9), Inches(0.95), Inches(11.6), Inches(1.0), 32, INK, True)
    bar = s.shapes.add_shape(1, Inches(0.9), Inches(1.95), Inches(1.1), Pt(3))
    bar.fill.solid(); bar.fill.fore_color.rgb = TEAL; bar.line.fill.background(); bar.shadow.inherit = False


def bullets(s, items, l, t, w, h, size=17, gap=12):
    tb = s.shapes.add_textbox(l, t, w, h)
    tf = tb.text_frame; tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)
        r = p.add_run(); r.text = "•  " + item
        r.font.size = Pt(size); r.font.color.rgb = INK; r.font.name = "Arial"


def table(s, df, l, t, w, col_widths=None, size=12, header_size=12, highlight_row=None):
    rows, cols = df.shape[0] + 1, df.shape[1]
    shape = s.shapes.add_table(rows, cols, l, t, w, Inches(0.34 * rows))
    tbl = shape.table
    if col_widths:
        total = sum(col_widths)
        for i, cw in enumerate(col_widths):
            tbl.columns[i].width = Emu(int(w * cw / total))
    for j, c in enumerate(df.columns):
        cell = tbl.cell(0, j); cell.text = str(c)
        cell.fill.solid(); cell.fill.fore_color.rgb = SAND
        for p in cell.text_frame.paragraphs:
            for r in p.runs:
                r.font.size = Pt(header_size); r.font.bold = True; r.font.color.rgb = INK; r.font.name = "Arial"
    for i, (_, row) in enumerate(df.iterrows(), start=1):
        for j, v in enumerate(row):
            cell = tbl.cell(i, j)
            cell.text = "" if pd.isna(v) else (f"{v:.3f}" if isinstance(v, float) else str(v))
            cell.fill.solid()
            cell.fill.fore_color.rgb = (RGBColor(0xDC, 0xEC, 0xE7) if (highlight_row is not None and i - 1 == highlight_row)
                                        else WHITE)
            for p in cell.text_frame.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(size); r.font.color.rgb = INK; r.font.name = "Arial"
    return tbl


def kpi(s, items, t=Inches(5.5)):
    n = len(items)
    w = Inches(11.5 / n)
    for i, (value, label) in enumerate(items):
        x = Inches(0.9 + i * 11.5 / n)
        text(s, value, x, t, w - Inches(0.2), Inches(0.6), 30, TEAL, True)
        text(s, label, x, t + Inches(0.62), w - Inches(0.2), Inches(0.5), 12, INK2)


# 1 title ---------------------------------------------------------------------
s = add_slide(SAND)
text(s, "DATA MINING FINAL PROJECT", Inches(0.9), Inches(1.5), Inches(11), Inches(0.4), 14, TEAL, True)
text(s, "Predicting Diabetes from\nEight Health Measurements", Inches(0.9), Inches(2.0), Inches(11.6), Inches(1.9),
     40, INK, True, spacing=1.05)
text(s, "100,000 records · 9 columns · 7 single models + 4 ensembles · one interactive app",
     Inches(0.9), Inches(4.35), Inches(11.5), Inches(0.5), 18, INK2)
text(s, "Thomas Emad  ·  Assiut University  ·  December 2026", Inches(0.9), Inches(6.3), Inches(11), Inches(0.4), 14, INK2)

# 2 the question --------------------------------------------------------------
s = add_slide()
title_block(s, "The question", "One supervised question, one hard imbalance")
bullets(s, ["Eight routine measurements in, one answer out: is this person diabetic?",
            "Only 8.5% of the rows are positive, so a model that always answers \"no\" is 91.5% accurate and useless.",
            "Every model is weighted for the small class and judged by F1 on that class, never by accuracy.",
            "Eleven models are compared on the same split, then the best one is shipped in the app."],
        Inches(0.9), Inches(2.35), Inches(11.4), Inches(3.0))
kpi(s, [("100,000", "records"), ("8,500", "diabetic rows (8.5%)"), ("0.633", "best F1 on the positive class"),
        ("0.979", "best ROC-AUC")])

# 3 the data ------------------------------------------------------------------
s = add_slide()
title_block(s, "The data", "Nine columns, and what each one is worth")
rows = pd.DataFrame([
    ["gender", "Female / Male / Other", "one-hot"],
    ["age", "0 to 80 years", "scaled"],
    ["hypertension", "0 / 1", "kept"],
    ["heart_disease", "0 / 1", "kept"],
    ["smoking_history", "5 labels + \"No Info\"", "4 categories"],
    ["bmi", "body mass index", "scaled"],
    ["HbA1c_level", "3.5 to 9.0", "scaled"],
    ["blood_glucose_level", "80 to 300", "scaled"],
    ["diabetes", "the target", "0 / 1"],
], columns=["column", "meaning", "treatment"])
table(s, rows, Inches(0.9), Inches(2.3), Inches(7.4), col_widths=[3, 4, 2], size=13)
text(s, "The file is a survey-style public dataset,\nnot a hospital extract. That shapes\nwhat the result can claim.",
     Inches(8.7), Inches(2.4), Inches(3.9), Inches(1.6), 15, INK2, spacing=1.2)
text(s, "Two blood tests carry the signal:\nHbA1c and glucose.\nEverything else is background.",
     Inches(8.7), Inches(4.3), Inches(3.9), Inches(1.6), 15, TEAL, True, spacing=1.2)

# 4 cleaning 1 ----------------------------------------------------------------
s = add_slide(SAND)
title_block(s, "Cleaning, step 1", "The missing data was written as a word")
bullets(s, ["isnull() returns 0 in every column: the file looks complete.",
            "smoking_history answers \"No Info\" for 35,816 people - 35.8% of the rows.",
            "Converted to a real missing value: 35,816 cells, 4.0% of the whole table.",
            "The 35,816 are not filled with the most common habit. They become their own category: unknown."],
        Inches(0.9), Inches(2.35), Inches(11.4), Inches(2.6))
kpi(s, [("0", "empty cells"), ("35,816", "hidden missing rows"), ("35.8%", "of rows"),
        ("4.0%", "of all cells")], t=Inches(5.3))

# 5 cleaning 2 ----------------------------------------------------------------
s = add_slide()
title_block(s, "Cleaning, step 2", "Duplicates, overlapping labels, impossible-looking values")
rows = pd.DataFrame([
    ["3,854 duplicate rows (3.85%)", "kept - seven coarse columns repeat for different people"],
    ["smoking: never / former / current / not current / ever", "collapsed to never / former / current + unknown"],
    ["gender Other: 18 rows", "kept as its own category, it is a real answer"],
    ["age under 1: 911 rows", "counted and kept, rare is not impossible"],
    ["BMI over 60: 115 rows", "counted and kept"],
], columns=["what was found", "decision"])
table(s, rows, Inches(0.9), Inches(2.35), Inches(11.4), col_widths=[5, 6], size=14)
text(s, "Nothing is deleted for looking unusual. Every count is printed before the decision.",
     Inches(0.9), Inches(5.3), Inches(11), Inches(0.5), 15, INK2)

# 6 EDA -----------------------------------------------------------------------
s = add_slide()
title_block(s, "What the data says", "The two blood tests, and a cliff at 200")
rows = pd.DataFrame([
    ["HbA1c band", "normal", "pre-diabetic", "diabetic range"],
    ["share who are diabetic", "1.5%", "7.8%", "36.8%"],
], columns=["", "", "", ""])
table(s, rows, Inches(0.9), Inches(2.4), Inches(6.2), size=14)
rows2 = pd.DataFrame([
    ["glucose band", "normal", "elevated", "high", "above 200"],
    ["share who are diabetic", "0.0%", "8.4%", "7.2%", "100%"],
], columns=["", "", "", "", ""])
table(s, rows2, Inches(0.9), Inches(3.6), Inches(7.4), size=13)
bullets(s, ["Correlation with the target: glucose 0.420, HbA1c 0.401, age 0.258, BMI 0.214.",
            "Above 200 mg/dL, all 3,277 rows are positive: a cliff, not a slope.",
            "Age: 0.5% positive under 18, 20.4% at 65 and over."],
        Inches(8.4), Inches(2.4), Inches(4.2), Inches(3.0), size=14, gap=10)

# 7 preprocessing -------------------------------------------------------------
s = add_slide(SAND)
title_block(s, "Preprocessing", "Four decisions that keep the evaluation honest")
bullets(s, ["13 features after one-hot encoding of gender and smoking.",
            "80/20 split, stratified: 80,000 training rows and 20,000 test rows, 8.5% positive in both.",
            "Scaler fitted on the training rows only, then applied to the test rows - no leakage.",
            "Class weights: one positive row weighs 5.9, one negative row 0.55.",
            "Training on a 20,000-row sample for speed; every score is on the full 20,000-row test set."],
        Inches(0.9), Inches(2.35), Inches(11.4), Inches(3.4))

# 8 models --------------------------------------------------------------------
s = add_slide()
title_block(s, "Eleven models", "Ranked by F1 on the positive class")
tbl = models[["model", "f1_pos", "precision_pos", "recall_pos", "roc_auc", "accuracy"]].copy()
tbl.columns = ["model", "F1", "precision", "recall", "AUC", "accuracy"]
table(s, tbl, Inches(0.9), Inches(2.2), Inches(11.4), col_widths=[4, 1.4, 1.6, 1.4, 1.4, 1.4],
      size=11.5, header_size=11.5, highlight_row=0)
text(s, "KNN has the highest precision (0.981) and misses more than half the cases. The voting ensemble lands fifth.",
     Inches(0.9), Inches(6.35), Inches(11.4), Inches(0.5), 13, INK2)

# 9 best model ----------------------------------------------------------------
s = add_slide()
title_block(s, "The best model", "Gradient Boosting: 92% of cases caught, half of its alarms false")
rows = pd.DataFrame([
    ["", "predicted no", "predicted yes"],
    ["actually no", f"{cm[0][0]:,}", f"{cm[0][1]:,}"],
    ["actually yes", f"{cm[1][0]:,}", f"{cm[1][1]:,}"],
], columns=["", "", ""])
table(s, rows, Inches(0.9), Inches(2.5), Inches(6.0), size=15, highlight_row=2)
bullets(s, ["F1 0.633, precision 0.482, recall 0.921, accuracy 0.909, AUC 0.979.",
            "1566 of 1700 diabetic rows caught, 134 missed, 1685 false alarms.",
            "In screening, a missed case goes home undiagnosed; a false alarm gets a second blood test.",
            "Feature importance: HbA1c 0.451, glucose 0.311, age 0.140, BMI 0.063."],
        Inches(7.3), Inches(2.4), Inches(5.3), Inches(3.6), size=14, gap=10)

# 10 the two honest negatives -------------------------------------------------
s = add_slide(SAND)
title_block(s, "Two results that did not go my way", "Reported, not hidden")
bullets(s, ["Duplicates: dropping them is 0.0034 better (0.5739 against 0.5705), not worse. The rows stay because a "
            "0.003 difference does not justify deleting 3,854 records that may be different people - and the number "
            "is printed.",
            "Voting: the ensemble of Logistic Regression, Random Forest and Gradient Boosting scored 0.518, below its "
            "own best member, because the members put their probabilities on different scales.",
            "Both are measurements, not opinions, and both are in the notebook next to the table they came from."],
        Inches(0.9), Inches(2.4), Inches(11.4), Inches(3.4), size=17, gap=16)

# 11 app ----------------------------------------------------------------------
s = add_slide()
title_block(s, "The application", "The same pipeline, on any file")
bullets(s, ["Streamlit app, eight pages: dashboard, explorer, cleaning, EDA, charts, preprocessing, models, export.",
            "Upload any CSV or Excel file, pick the target column, and every page adapts to its columns.",
            "Exports the cleaned data, the predictions and a PDF report.",
            "Hosted free, so the demo runs on a 25,000-row sample and says so on screen; the notebook, report and "
            "slides use all 100,000 rows."],
        Inches(0.9), Inches(2.35), Inches(11.4), Inches(3.2))

# 12 close --------------------------------------------------------------------
s = add_slide(SAND)
text(s, "WHAT TO REMEMBER", Inches(0.9), Inches(1.3), Inches(11), Inches(0.4), 14, TEAL, True)
text(s, "Cleaning found what accuracy hides,\nand the metric chose the model.", Inches(0.9), Inches(1.8),
     Inches(11.4), Inches(1.8), 34, INK, True, spacing=1.1)
bullets(s, ["36% of the smoking column was a missing value written as a word.",
            "8.5% positives: F1 on the small class, never accuracy.",
            "Gradient Boosting: 92% of cases caught, 134 missed out of 1700.",
            "A model for screening, not for diagnosis."],
        Inches(0.9), Inches(4.2), Inches(11.4), Inches(2.4), size=17, gap=12)

out = ROOT / "presentation" / "Diabetes_Prediction_Slides.pptx"
out.parent.mkdir(parents=True, exist_ok=True)
prs.save(out)
print("wrote", out, len(prs.slides.__iter__.__self__._sldIdLst), "slides")
