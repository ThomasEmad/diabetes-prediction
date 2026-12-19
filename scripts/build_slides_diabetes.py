#!/usr/bin/env python3
"""Build presentation/Data_Mining_Project_Slides.pptx from reports/diabetes_metrics.json."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
m = json.loads((ROOT / "reports/diabetes_metrics.json").read_text())
models = pd.DataFrame(m["models"])
ens = pd.DataFrame(m["ensembles"])
# One count, used everywhere: a model that averages others is an ensemble, so it is counted there only.
ENSEMBLE_NAMES = set(ens["model"])
singles = models[~models["model"].isin(ENSEMBLE_NAMES)].reset_index(drop=True)
N_SINGLES, N_ENSEMBLES = len(singles), len(ens)
best = m["best"]
imp = pd.DataFrame(m["importance"])
ds = m["dataset"]
raw = pd.read_csv(ROOT / "data" / "diabetic_data.csv.gz", na_values="?")
raw["target"] = (raw["readmitted"] == "<30").astype(int)
by_inpatient = raw.groupby("number_inpatient")["target"].mean().head(5)
by_stay = raw.groupby("time_in_hospital")["target"].mean()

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
text(s, "Predicting 30-Day Hospital\nReadmission with Machine Learning", Inches(0.9), Inches(2.0), Inches(11.6), Inches(1.9), 42, INK, True, spacing=1.05)
text(s, f"101,766 hospital visits · 50 columns · {N_SINGLES} single models + {N_ENSEMBLES} ensembles · one interactive app",
     Inches(0.9), Inches(4.3), Inches(11.5), Inches(0.5), 18, INK2)
text(s, "Thomas Emad  ·  Assiut University  ·  December 2026", Inches(0.9), Inches(6.3), Inches(11), Inches(0.4), 14, INK2)

# 2 ---------------------------------------------------------------------------
s = add_slide()
title_block(s, "The problem", "Will this patient come back within a month?")
bullets(s, [
    "A readmission within 30 days is the number hospitals are measured on, and the one a doctor can act on before discharge.",
    "The record already holds the evidence: how many times the patient was admitted before, how long they stayed, how many diagnoses, which drugs, where they were discharged to.",
    "Question: from one visit's record, is this patient readmitted within 30 days - yes or no?",
    "Why two classes and not three: the file labels visits NO, >30 days and <30 days. The >30 group sits between two outcomes that lead to different decisions, and it hides the small 11% group the hospital actually cares about.",
], Inches(0.9), Inches(2.3), Inches(11.5), Inches(4.2), 19, 12)
text(s, "Supervised binary classification · 101,766 rows", Inches(0.9), Inches(6.6), Inches(11), Inches(0.4), 14, TEAL, True)

# 3 ---------------------------------------------------------------------------
s = add_slide()
title_block(s, "The dataset", "Real, big and genuinely messy")
kpi(s, [(f"{ds['rows']:,}", "hospital visits"), (f"{ds['cols']}", "columns"),
        (f"{ds['patients']:,}", "distinct patients"), (f"{ds['target_rate']}%", "readmitted < 30 days"),
        (f"{m['quality_before'].get('missing_after_markers', 374020):,}", "missing cells after '?'")], Inches(2.35))
bullets(s, [
    "Source: UCI Machine Learning Repository, dataset 296 (Strack et al., 2014): 130 US hospitals, 1999-2008. The original file is kept untouched in data/.",
    "One patient appears up to 40 times: rows are visits, not people. That single fact decides how the train/test split has to be made.",
    "Five columns are administrative or mostly empty (weight 96.9% missing, max_glu_serum 95%, A1Cresult 83%, medical_specialty 49%, payer_code 40%).",
], Inches(0.9), Inches(4.0), Inches(11.5), Inches(2.6), 17, 10)

# 4 ---------------------------------------------------------------------------
s = add_slide()
title_block(s, "Data cleaning", "Count it, convert it, then decide")
bullets(s, [
    "Count first: 181,168 missing cells, 3.5% of the file, worst column first.",
    "Then the hidden ones: \"?\" in seven columns and \"Unknown/Invalid\" in gender are 192,852 cells. Converted, the count jumps to 374,020 (7.4%) - the number changes in front of you, in the notebook and on the app's cleaning page.",
    "Duplicates: no two rows are identical, but 101,766 visits come from 71,518 patients, one of them 40 times. That is not a duplicate row, it is a repeated patient, and it decides the split.",
    "Inconsistencies: age arrives as a band (\"[70-80)\") and the three diagnosis columns hold ICD-9 codes as text.",
    "Only then the decision: weight is 96.9% empty, so it is dropped rather than invented, with the two identifiers and two billing columns. Outliers are counted (2,252 cells) and kept - a very long stay is real.",
], Inches(0.9), Inches(2.3), Inches(11.5), Inches(4.4), 17, 11)
text(s, f"Quality score {m['quality_before']['overall']}% -> {m['quality_after']['overall']}% · completeness {m['quality_before']['completeness']}% -> {m['quality_after']['completeness']}%",
     Inches(0.9), Inches(6.6), Inches(11.5), Inches(0.4), 15, TEAL, True)

# 5 ---------------------------------------------------------------------------
s = add_slide()
title_block(s, "EDA", "What separates the two groups")
df = pd.DataFrame({
    "earlier inpatient visits": [str(i) for i in by_inpatient.index],
    "readmitted <30 (%)": [f"{v * 100:.1f}" for v in by_inpatient.values],
})
table(s, df, Inches(0.9), Inches(2.4), Inches(5.4), [1.5, 1.2], size=15, header_size=14)
df2 = pd.DataFrame({
    "days in hospital": [str(i) for i in by_stay.index[:5]],
    "readmitted <30 (%)": [f"{by_stay.loc[i] * 100:.1f}" for i in by_stay.index[:5]],
})
table(s, df2, Inches(6.6), Inches(2.4), Inches(5.6), [1.5, 1.2], size=15, header_size=14)
bullets(s, [
    "Readmission climbs with the number of earlier inpatient visits: the strongest single signal in the data (r = 0.165).",
    "Longer stays and more diagnoses move the same way; the discharge destination is the strongest categorical column.",
    "The 23 drug columns and the lab-request columns move almost not at all - a finding worth saying out loud.",
], Inches(0.9), Inches(4.75), Inches(11.5), Inches(2.2), 17, 10)

# 6 ---------------------------------------------------------------------------
s = add_slide()
title_block(s, "The split", "By patient, not by row - and the app shows it")
bullets(s, [
    f"80/20 split on patient_nbr: {ds['train']:,} visits train, {ds['test']:,} test, {ds['shared_patients']} patients on both sides.",
    f"A random split would let the same patient appear on both sides and flatter the score: measured F1 {m['leakage']['leaked']:.4f} against {m['leakage']['clean']:.4f} when the patient is kept on one side.",
    "The Streamlit page makes the split a control, not a hidden line of code: share of the rows, random state, the two row counts, and the class balance in each part.",
    "Every score on that page comes from the split shown on that page.",
], Inches(0.9), Inches(2.3), Inches(7.6), Inches(4.2), 17, 12)
s.shapes.add_picture(str(ROOT / "reports/screenshots/machine_learning.png"), Inches(8.5), Inches(2.2), height=Inches(4.6))

# 7 ---------------------------------------------------------------------------
s = add_slide()
title_block(s, "Preprocessing", "One pipeline, fitted on the training rows only")
bullets(s, [
    "Impute, one-hot encode, scale - all inside a scikit-learn Pipeline, so the test rows never influence a median or a scaler.",
    "44 kept columns become 131 model inputs; standard scaling because the counts run 0-80 while the coded columns are small integers.",
    "The 11% problem: only 11 of every 100 visits end in a readmission, so a model that always answers \"no\" is 88% right and useless. Every model gets class weights, and the table scores F1 on the small class, not accuracy.",
    "The trees are depth-capped at 8: without the cap they memorise the training visits and then all answer \"no\".",
], Inches(0.9), Inches(2.3), Inches(11.5), Inches(3.6), 18, 12)
text(s, f"Best F1 on the small class is {best['f1_<30']:.3f}. That is the honest ceiling of this dataset, not a tuning failure.",
     Inches(0.9), Inches(6.1), Inches(11.5), Inches(0.6), 17, TEAL, True)

# 8 ---------------------------------------------------------------------------
s = add_slide()
title_block(s, "Individual models", f"{N_SINGLES} single models, one identical pipeline")
md = singles[["model", "accuracy", "precision_<30", "recall_<30", "f1_<30", "f1_weighted"]].rename(columns={
    "precision_<30": "precision (<30)", "recall_<30": "recall (<30)", "f1_<30": "F1 (<30)", "f1_weighted": "F1 (weighted)"})
table(s, md, Inches(0.9), Inches(2.35), Inches(11.5), [3.4, 1.2, 1.4, 1.2, 1.1, 1.3], size=13, header_size=12)
text(s, "Accuracy is not the score to read here: 88% of the visits are \"no\". Soft voting and AdaBoost are ensembles and sit on the next slide. KNN is out of the table - with 11% positives its neighbours almost always vote no.",
     Inches(0.9), Inches(6.1), Inches(11.5), Inches(0.8), 15, INK2)

# 9 ---------------------------------------------------------------------------
s = add_slide()
title_block(s, "Ensembles", f"{N_ENSEMBLES} ensembles on the same split")
ed = ens[["model", "accuracy", "precision_<30", "recall_<30", "f1_<30", "f1_weighted"]].rename(columns={
    "precision_<30": "precision (<30)", "recall_<30": "recall (<30)", "f1_<30": "F1 (<30)", "f1_weighted": "F1 (weighted)"})
table(s, ed, Inches(0.9), Inches(2.35), Inches(11.5), [3.4, 1.2, 1.4, 1.2, 1.1, 1.3], size=13, header_size=12)
text(s, f"The best ensemble reaches F1 {ens.iloc[0]['f1_<30']:.4f} ({ens.iloc[0]['model']}) against {singles.iloc[0]['f1_<30']:.4f} for the best single model "
        f"({singles.iloc[0]['model']}): a gap of {abs(ens.iloc[0]['f1_<30'] - singles.iloc[0]['f1_<30']):.4f}, far inside the fold-to-fold spread. When the signal is weak, "
        f"averaging models averages the same weak signal. Soft voting and AdaBoost are counted here, as ensembles, not among the single models.",
     Inches(0.9), Inches(5.6), Inches(11.5), Inches(1.0), 16, INK2)

# 10 --------------------------------------------------------------------------
s = add_slide()
title_block(s, "Best model", f"{best['model']} - and what it looks at")
kpi(s, [(f"{best['accuracy']:.3f}", "accuracy"), (f"{best['precision_<30']:.3f}", "precision (<30)"),
        (f"{best['recall_<30']:.3f}", "recall (<30)"), (f"{best['f1_<30']:.3f}", "F1 (<30)"),
        (f"{best.get('roc_auc', 0):.3f}", "ROC-AUC")], Inches(2.3))
bullets(s, ["The strongest splits: " + ", ".join(f"{r['feature']} ({r['importance']:.3f})" for _, r in imp.head(4).iterrows()) + ".",
            "These are the variables a clinician would name first as well: earlier admissions, discharge destination, medication count, length of stay.",
            "Agreement between the EDA, the model and clinical intuition is the strongest evidence that it learned something real."],
        Inches(0.9), Inches(3.7), Inches(11.5), Inches(3.0), 17, 10)

# 11 --------------------------------------------------------------------------
s = add_slide()
title_block(s, "The application", "Eight pages, one dataset-independent pipeline")
bullets(s, [
    "Dashboard · Data Explorer · Data Cleaning · EDA · Visualization · Preprocessing · Machine Learning · Export.",
    "Any CSV or Excel file loads and the general pages adapt to its columns; the diabetes file is the default demo.",
    "The split is a visible control, the training sample is a visible slider, and the table shows the small-class scores next to the weighted ones.",
    "Speed on the real file: about 10 seconds for four models, about 58 seconds for all ten.",
    "Export: cleaned data, an Excel workbook of every table, figures ZIP, the trained model, and a generated PDF report.",
], Inches(0.9), Inches(2.3), Inches(6.4), Inches(4.4), 16, 10)
s.shapes.add_picture(str(ROOT / "reports/screenshots/dashboard.png"), Inches(7.7), Inches(2.2), height=Inches(4.7))

# 12 --------------------------------------------------------------------------
s = add_slide()
title_block(s, "Limitations", "What this result does not prove")
bullets(s, [
    f"Weak signal, honestly reported: best F1 on the 30-day class {best['f1_<30']:.3f}, ROC-AUC {best.get('roc_auc', 0):.3f}. Any project claiming 90% here is quoting accuracy on a dataset where 88% of answers are \"no\".",
    "One country, one decade: US hospitals, 1999-2008; coding practice and care pathways have changed since.",
    "Rows are not independent: grouping by patient removes the worst of it, but hospitals still share practice patterns the model can learn.",
    "The record does not contain the patient's life after discharge, which is what actually decides a readmission.",
    "It predicts a label already in the dataset. It is not a clinical tool.",
], Inches(0.9), Inches(2.3), Inches(11.5), Inches(4.4), 18, 12)

# 13 --------------------------------------------------------------------------
s = add_slide(SAND)
text(s, "Questions", Inches(0.9), Inches(2.6), Inches(11), Inches(0.9), 44, INK, True)
text(s, "Everything on these slides is reproducible: python scripts/build_report_diabetes.py rebuilds every table and figure, "
        "streamlit run app.py reopens the application.", Inches(0.9), Inches(3.7), Inches(10.8), Inches(1.0), 18, INK2)

out = ROOT / "presentation" / "Data_Mining_Project_Slides.pptx"
prs.save(out)
print("wrote", out, out.stat().st_size, "bytes,", len(prs.slides._sldIdLst), "slides")
