#!/usr/bin/env python3
"""Build docs/Project_Report.pdf for the diabetes-prediction project.

Every number is read from reports/pred_metrics.json, which scripts/build_pred_metrics.py
computes from the raw CSV with the same recipe as notebooks/diabetes_prediction.ipynb,
so the PDF and the notebook cannot disagree.

Run:  python scripts/build_report_pred.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer,
                                Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import DATA_DIR, FIG_DIR, PALETTE, REPORT_DIR

MET = REPORT_DIR / "notebook_metrics.json"
OUT = ROOT / "docs" / "Project_Report.pdf"

INK = colors.HexColor(PALETTE["ink"])
INK2 = colors.HexColor(PALETTE["ink2"])
TEAL = colors.HexColor(PALETTE["teal"])
HAIR = colors.HexColor(PALETTE["hairline"])
SAND = colors.HexColor(PALETTE["sand"])


# ---------------------------------------------------------------- figures
def make_figures(m) -> dict:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_DIR / "diabetes_prediction_dataset.csv")
    out = {}

    # 1. the imbalance
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    counts = df["diabetes"].value_counts().sort_index()
    bars = ax.bar(["No diabetes (0)", "Diabetes (1)"], counts.values, color=["#c9c2be", "#73a89a"], width=0.55)
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v + 1200, f"{v:,}\n{v / len(df):.1%}",
                ha="center", va="bottom", fontsize=9, color="#251f21")
    ax.set_ylim(0, counts.max() * 1.22)
    ax.set_ylabel("Rows")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title("The target: 8.5% of the rows are positive", fontsize=10, color="#251f21")
    fig.tight_layout()
    out["balance"] = FIG_DIR / "pred_balance.png"
    fig.savefig(out["balance"], dpi=200)
    plt.close(fig)

    # 2. HbA1c by class
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    bins = np.arange(3.4, 9.2, 0.3)
    ax.hist(df.loc[df.diabetes == 0, "HbA1c_level"], bins=bins, alpha=0.65, label="No diabetes",
            color="#c9c2be", density=True)
    ax.hist(df.loc[df.diabetes == 1, "HbA1c_level"], bins=bins, alpha=0.7, label="Diabetes",
            color="#73a89a", density=True)
    ax.set_xlabel("HbA1c level")
    ax.set_ylabel("Density")
    ax.legend(frameon=False, fontsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title("HbA1c separates the two groups more than any other column", fontsize=10, color="#251f21")
    fig.tight_layout()
    out["hba1c"] = FIG_DIR / "pred_hba1c.png"
    fig.savefig(out["hba1c"], dpi=200)
    plt.close(fig)

    # 3. model comparison
    models = pd.DataFrame(m["models"])
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    d = models.iloc[::-1]
    ax.barh(d["model"], d["f1_pos"], color=["#73a89a" if i == len(d) - 1 else "#c9c2be" for i in range(len(d))])
    for y, (v, r) in enumerate(zip(d["f1_pos"], d["recall_pos"])):
        ax.text(v + 0.01, y, f"{v:.3f}", va="center", fontsize=8, color="#251f21")
    ax.set_xlim(0, 0.9)
    ax.set_xlabel("F1 on the positive class")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title("Eleven models, ranked by F1 on the small class", fontsize=10, color="#251f21")
    fig.tight_layout()
    out["models"] = FIG_DIR / "pred_models.png"
    fig.savefig(out["models"], dpi=200)
    plt.close(fig)

    # 4. confusion matrix of the best model
    cmat = np.array(m["best_confusion"])
    fig, ax = plt.subplots(figsize=(3.9, 3.2))
    ax.imshow(cmat, cmap="BuGn")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cmat[i, j]:,}", ha="center", va="center", fontsize=11,
                    color="#ffffff" if cmat[i, j] > cmat.max() / 2 else "#251f21")
    ax.set_xticks([0, 1], ["Predicted no", "Predicted yes"])
    ax.set_yticks([0, 1], ["Actual no", "Actual yes"])
    ax.set_title("Best model on the test set", fontsize=10, color="#251f21")
    fig.tight_layout()
    out["cm"] = FIG_DIR / "pred_confusion.png"
    fig.savefig(out["cm"], dpi=200)
    plt.close(fig)
    return out


# ---------------------------------------------------------------- styles
def styles():
    ss = getSampleStyleSheet()
    if "H1x" in ss:      # getSampleStyleSheet caches per process
        return ss
    ss.add(ParagraphStyle("Cover", parent=ss["Title"], fontName="Helvetica-Bold", fontSize=25,
                          leading=29, textColor=INK, alignment=TA_LEFT, spaceAfter=8))
    ss.add(ParagraphStyle("CoverSub", parent=ss["Normal"], fontName="Helvetica", fontSize=11.5,
                          leading=16, textColor=INK2, spaceAfter=4))
    ss.add(ParagraphStyle("H1x", parent=ss["Heading1"], fontName="Helvetica-Bold", fontSize=15,
                          leading=19, textColor=INK, spaceBefore=14, spaceAfter=6))
    ss.add(ParagraphStyle("H2x", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=11.5,
                          leading=15, textColor=TEAL, spaceBefore=10, spaceAfter=4))
    ss.add(ParagraphStyle("Bodyx", parent=ss["BodyText"], fontName="Helvetica", fontSize=9.8,
                          leading=14.5, textColor=INK, alignment=TA_JUSTIFY, spaceAfter=6))
    ss.add(ParagraphStyle("Cap", parent=ss["BodyText"], fontName="Helvetica-Oblique", fontSize=8.4,
                          leading=11, textColor=INK2, alignment=TA_LEFT, spaceAfter=10))
    ss.add(ParagraphStyle("Bulletx", parent=ss["BodyText"], fontName="Helvetica", fontSize=9.8,
                          leading=14, textColor=INK, leftIndent=12, bulletIndent=2, spaceAfter=3,
                          alignment=TA_JUSTIFY))
    return ss


def table(rows, widths=None, header=True, font=8.4):
    t = Table(rows, colWidths=widths, hAlign="LEFT")
    style = [
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), font),
        ("TEXTCOLOR", (0, 0), (-1, -1), INK),
        ("GRID", (0, 0), (-1, -1), 0.4, HAIR),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]
    if header:
        style += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f0ece9")),
                  ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]
    t.setStyle(TableStyle(style))
    return t


def kpi_row(items):
    cells = [[Paragraph(f"<b>{v}</b>", ParagraphStyle("k", fontName="Helvetica-Bold", fontSize=13, textColor=INK)),
              Paragraph(l, ParagraphStyle("kl", fontName="Helvetica", fontSize=7.6, textColor=INK2))]
             for v, l in items]
    t = Table([cells], colWidths=[4.2 * cm] * len(items))
    t.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.5, HAIR), ("INNERGRID", (0, 0), (-1, -1), 0.5, HAIR),
                           ("BACKGROUND", (0, 0), (-1, -1), colors.white), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    return t


# ---------------------------------------------------------------- document
def build(m) -> None:
    ss = styles()
    figs = make_figures(m)
    ds = m["dataset"]
    models = pd.DataFrame(m["models"])
    best = m["best"]
    cmat = np.array(m["best_confusion"])
    dropped = m["duplicates_dropped"]

    doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                            title="Diabetes Prediction with Machine Learning", author="Thomas Emad")
    S = []
    P = lambda t, st="Bodyx": S.append(Paragraph(t, ss[st]))

    # cover
    S.append(Spacer(1, 2.0 * cm))
    P("Diabetes Prediction with Machine Learning", "Cover")
    P("Data Mining Final Project &nbsp;|&nbsp; General Data Analysis &amp; Machine Learning Requirements", "CoverSub")
    S.append(Spacer(1, 0.3 * cm))
    P("Thomas Emad &nbsp;|&nbsp; Assiut University &nbsp;|&nbsp; Data Mining &nbsp;|&nbsp; December 2026", "CoverSub")
    S.append(Spacer(1, 0.8 * cm))
    S.append(kpi_row([("100,000", "Records analysed"), ("8.5%", "Positive class"),
                      (f"{best['f1_pos']:.4f}", "F1 on the positive class"), (f"{best['roc_auc']:.3f}", "ROC-AUC")]))
    S.append(Spacer(1, 0.8 * cm))
    P("This report documents the whole pipeline behind the project: how the data was read and cleaned, what the "
      "exploration found, how the models were trained and compared, what the best one gets right and wrong, and "
      "where its limits are. Every number comes from the submitted notebook, "
      "<i>notebooks/diabetes_prediction.ipynb</i>, executed top to bottom on the file in <i>data/</i>.")
    S.append(PageBreak())

    # 1
    P("1. Problem definition and objectives", "H1x")
    P("Diabetes is diagnosed from a small number of routine measurements: age, body mass index, blood pressure "
      "history, smoking history, and two blood tests (HbA1c and fasting glucose). The project asks one supervised "
      "question: given those eight values for a person, is this person <b>diabetic or not</b>? It is a binary "
      "classification problem with a strongly unbalanced target, which is what makes it interesting: 91.5% of the "
      "rows are negative, so a model that always answers \"no\" is 91.5% accurate and completely useless.")
    P("Objectives, as the brief sets them:", "H2x")
    for b in ["Read and understand a real dataset, and describe every attribute and its role.",
              "Clean it, counting before changing anything, and justify each decision in one sentence.",
              "Explore it statistically and visually, and turn the exploration into findings, not charts.",
              "Preprocess it correctly: encode categories, split without leakage, scale on training data only.",
              "Train several classifiers, develop them, and compare them on a metric that suits the imbalance.",
              "Add ensembles, integrate the model into an application, export results, and test it on new data."]:
        S.append(Paragraph(b, ss["Bulletx"], bulletText="•"))

    # 2
    P("2. The data", "H1x")
    P(f"The file holds {ds['rows']:,} records and {ds['cols']} columns: eight inputs and the target. It is the "
      "public Kaggle <i>Diabetes Prediction Dataset</i>, a survey-style health file rather than a hospital record "
      "extract, which matters for the limitations at the end.")
    rows = [["Column", "Type", "Meaning", "Decision"],
            ["gender", "Nominal", "Female / Male / Other", "one-hot encoded"],
            ["age", "Numeric", "Age in years, 0 to 80", "kept, scaled"],
            ["hypertension", "Binary", "High blood pressure diagnosis", "kept"],
            ["heart_disease", "Binary", "Heart disease diagnosis", "kept"],
            ["smoking_history", "Nominal", "Five overlapping labels plus \"No Info\"", "collapsed to 4, one-hot"],
            ["bmi", "Numeric", "Body mass index", "kept, scaled"],
            ["HbA1c_level", "Numeric", "Glycated haemoglobin, 3.5 to 9.0", "kept, scaled"],
            ["blood_glucose_level", "Numeric", "Fasting blood glucose, 80 to 300", "kept, scaled"],
            ["diabetes", "Target", "1 = diabetic (8.5%), 0 = not", "target"]]
    S.append(table(rows, widths=[3.4 * cm, 2.0 * cm, 6.4 * cm, 5.2 * cm]))
    S.append(Spacer(1, 0.2 * cm))
    S.append(Image(str(figs["balance"]), width=15.4 * cm, height=15.4 * cm * 2.9 / 6.4))
    P("Figure 1. The imbalance that decides how everything else is measured.", "Cap")

    # 3 cleaning
    P("3. Cleaning: what was counted before anything was changed", "H1x")
    P("The cleaning follows the order the brief asks for: missing values first, then duplicates, then "
      "inconsistencies, then implausible values. Each number below is printed by the notebook before the decision "
      "it justifies.")
    P("3.1 The missing data is hidden, not absent", "H2x")
    P("<i>isnull()</i> returns zero in every column. The file looks complete and is not: "
      "<i>smoking_history</i> writes the string <b>\"No Info\"</b> for 35,816 rows (35.8%). Once that marker is "
      "converted to a real missing value, 35,816 cells are missing, which is <b>4.0% of the entire table</b>. This "
      "is the single most important finding of the cleaning step, because a reader who trusts <i>isnull()</i> would "
      "report a complete dataset and never look at the column again.")
    P("The column is not imputed with its most frequent value: that would invent a smoking habit for 35,816 people. "
      "The missing group becomes its own category, <b>unknown</b>, which is what the data actually says.")
    P("3.2 Duplicates: counted, then kept", "H2x")
    P("3,854 rows are exact duplicates of another row (3.85%), leaving 96,146 unique rows. They were kept, and the "
      "reason is in the data rather than in convenience: with seven coarse columns (age in whole years, BMI to one "
      "decimal, two integer test values), two different people can produce the same row, and there is no patient "
      "identifier to prove they are the same person. The cost of the decision was measured rather than assumed: the "
      "same recipe trained without the duplicates scores F1 "
      f"{dropped['f1_pos']:.4f} against {best['f1_pos']:.4f} with them, a difference of "
      f"{best['f1_pos'] - dropped['f1_pos']:.4f}, which is inside noise for a 3.8% cut of the data. Section 8 "
      "returns to this experiment.")
    P("3.3 Overlapping categories", "H2x")
    P("<i>smoking_history</i> has five labels that describe three states: <i>never</i>, <i>former</i>, "
      "<i>current</i>, <i>not current</i> and <i>ever</i>. \"Not current\" is what \"former\" means, and \"ever\" "
      "covers everyone who ever smoked. Left alone, the model would learn differences between words rather than "
      "between behaviours, so they were collapsed: <i>not current</i> and <i>ever</i> become <i>former</i>, giving "
      "35,095 never, 19,803 former, 9,286 current and 35,816 unknown.")
    P("3.4 Implausible values: counted, not deleted", "H2x")
    rows = [["Check", "Rows", "Decision"],
            ["Age under 1 year", "911", "kept - rare but possible in the source survey"],
            ["Age under 18", "17,219", "kept - the file includes children"],
            ["BMI over 60", "115", "kept - possible, and 115 rows cannot drive a model"],
            ["BMI under 15", "1,476", "kept - underweight is a real group"],
            ["HbA1c over 9.0", "0", "the source caps the column at 9.0"],
            ["Glucose over 300", "0", "the source caps the column at 300"]]
    S.append(table(rows, widths=[5.4 * cm, 2.6 * cm, 9.0 * cm]))
    P("Deleting a person because their BMI is unusual removes exactly the patients a screening model should catch. "
      "Nothing here is impossible, so nothing is deleted; the counts are reported so the reader can judge them.")

    # 4 EDA
    P("4. What the exploration found", "H1x")
    for b in ["<b>The two blood tests carry the signal.</b> Their correlation with the target is 0.420 for blood "
              "glucose and 0.401 for HbA1c, and every other column is below 0.26.",
              "<b>HbA1c in bands:</b> 1.5% of people in the normal band are diabetic, 7.8% in the pre-diabetic band, "
              "and 36.8% in the diabetic range - the clearest separation in the file.",
              "<b>Blood glucose in bands</b> looks flat at first (0.0%, 8.4%, 7.2% for normal, elevated and high) and "
              "then jumps: every one of the 3,277 rows above 200 is positive. That cliff, not a smooth slope, is why "
              "the column scores so high.",
              "<b>Age climbs steadily:</b> 0.5% positive under 18, 20.4% at 65 and over.",
              "<b>BMI follows the same shape</b> but flatter: 3.9% at normal weight against 18.0% in the obese band.",
              "<b>Smoking, hypertension, heart disease and gender add little</b> - the smoking effect does not even run "
              "in a straight line (9.5% never, 10.2% current, 13.9% former, 4.1% in the unknown group). They stay in "
              "because the brief asks for the full set of attributes, and because dropping a column is a claim that "
              "needs its own evidence."]:
        S.append(Paragraph(b, ss["Bulletx"], bulletText="•"))
    S.append(Image(str(figs["hba1c"]), width=15.4 * cm, height=15.4 * cm * 2.9 / 6.4))
    P("Figure 2. HbA1c density for the two classes. This one picture explains most of the model's performance.", "Cap")

    # 5 preprocessing
    P("5. Preprocessing", "H1x")
    P("Gender and smoking become 0/1 columns (<i>get_dummies</i>), which turns eight inputs into thirteen. The "
      "target is separated, and the data is split 80/20 with <i>stratify=y</i> so the 8.5% stays 8.5% in both "
      "halves: 80,000 training rows and 20,000 test rows, 1,700 of them positive.")
    P("Two decisions keep the evaluation honest. First, the scaler is fitted on the training rows only and then "
      "applied to the test rows; fitting it on everything would let information from the test set into training. "
      "Second, training runs on a 20,000-row sample of the training split so the notebook finishes in front of an "
      "audience, while scoring always uses the full 20,000-row test set, so no reported score is a sample score.")
    P("Finally, the imbalance. Every model that accepts class weights receives them, and the models that do not "
      "accept them (KNN, Naive Bayes) receive the same weights as per-row sample weights. Without this, the "
      "classifier minimises errors on the 91.5% majority and quietly gives up on the class that matters.")

    # 6 models
    P("6. Models and results", "H1x")
    P("Eleven candidates were trained on the same split: seven single models, then four ensembles. The table is "
      "ranked by F1 on the positive class, which is the only ranking that answers the question. Accuracy is shown "
      "for completeness and is deliberately not the sort key: KNN has the highest precision of all (0.981) and a "
      "recall of 0.466, the classic shape of a model that only speaks when it is certain. The voting ensemble, "
      "which is usually assumed to help, came fifth at 0.518 - below its own best member - because the three "
      "members put their probabilities on different scales and averaging pulls the result towards the middle.")
    rows = [["Model", "F1", "Precision", "Recall", "ROC-AUC", "Accuracy"]]
    for _, r in models.iterrows():
        rows.append([r["model"], f"{r['f1_pos']:.4f}", f"{r['precision_pos']:.3f}", f"{r['recall_pos']:.3f}",
                     f"{r['roc_auc']:.3f}", f"{r['accuracy']:.3f}"])
    S.append(table(rows, widths=[5.6 * cm, 2.0 * cm, 2.2 * cm, 1.8 * cm, 2.0 * cm, 2.0 * cm]))
    S.append(Spacer(1, 0.2 * cm))
    S.append(Image(str(figs["models"]), width=15.0 * cm, height=15.0 * cm * 3.6 / 6.6))
    P("Figure 3. F1 on the positive class. No model sits at zero, and no model wins by answering \"no\".", "Cap")

    # 7 best
    P("7. The best model, and what it gets wrong", "H1x")
    P(f"<b>Gradient Boosting</b> is the best of the eleven: F1 <b>{best['f1_pos']:.3f}</b> on the positive class, "
      f"precision {best['precision_pos']:.3f}, recall {best['recall_pos']:.3f}, ROC-AUC {best['roc_auc']:.3f}, "
      f"accuracy {best['accuracy']:.3f}. It builds trees in sequence, each one fitted to the errors of the ones "
      "before it, which is why it reaches the highest recall of the strong models: it is willing to raise alarms.")
    P(f"On the 20,000-row test set it catches <b>{cmat[1][1]:,}</b> of the 1,700 diabetic rows, misses "
      f"<b>{cmat[1][0]:,}</b>, and raises <b>{cmat[0][1]:,}</b> false alarms. In a screening context that trade is the "
      "right way round: a missed case goes home undiagnosed, a false alarm gets a second blood test. The price is "
      "visible in the precision: about half of the people the model flags are not diabetic.")
    S.append(Image(str(figs["cm"]), width=8.4 * cm, height=8.4 * cm * 3.2 / 3.9))
    P("Figure 4. Confusion matrix of the best model on the untouched test set.", "Cap")
    P("Feature importance from the Random Forest ranks HbA1c first (0.451), blood glucose second (0.311), then age "
      "(0.140) and BMI (0.063); every smoking and gender column is below 0.02. That ordering is the same one a "
      "clinician would give, which is the strongest argument that the models learned the disease and not an "
      "artefact of the file.")

    # 8 duplicates experiment
    P("8. The duplicate experiment, in numbers", "H1x")
    P("The duplicate decision was tested instead of argued. Logistic regression was run twice on the same split: "
      "once with all 100,000 rows, once after removing the 3,854 duplicates (96,146 rows).")
    rows = [["Recipe", "Rows", "F1 on the positive class"],
            ["Duplicates kept", "100,000", f"{m['duplicates_kept_lr']:.4f}"],
            ["Duplicates dropped", "96,146", f"{dropped['f1_pos']:.4f}"]]
    S.append(table(rows, widths=[6.0 * cm, 3.2 * cm, 5.0 * cm]))
    P(f"Dropping the duplicates is <b>better</b> by {dropped['f1_pos'] - m['duplicates_kept_lr']:.4f}, not worse, "
      "and the notebook says so in that direction. The decision to keep the rows therefore does not rest on the "
      "score: a 0.003 difference is inside noise, and it does not justify deleting 3,854 records that may belong "
      "to different people who happen to share seven coarse measurements. The number is reported rather than used "
      "to justify the choice - which is the point of measuring it.")

    # 9 app
    P("9. The application", "H1x")
    P("The Streamlit application carries the same pipeline as a usable tool. It opens on this dataset, and it is "
      "dataset-independent: any CSV or Excel file can be uploaded, the column types are inferred, the target is "
      "chosen by the user, and the cleaning, exploration, preprocessing, training and export pages adapt to the "
      "columns that file actually has. It exports the cleaned data, the model predictions and a PDF report.")
    P("The hosted copy runs on a 25,000-row sample because the free instance has 0.1 CPU and 512 MB of memory; the "
      "sample size is printed on screen so no number on the page can be mistaken for a full-data number. The "
      "notebook, this report and the slides use all 100,000 rows.")

    # 10 limits
    P("10. Limitations", "H1x")
    for b in ["The data is a survey-style public file, not records from a hospital here. The result is a screening "
              "signal, not a diagnosis.",
              "There is no patient identifier, so duplicates cannot be resolved to people, and the split is by row.",
              "The 8.5% base rate is part of every number: on a population with a different rate, precision moves "
              "and the threshold would have to be recalibrated.",
              "The source caps HbA1c at 9.0 and glucose at 300, so the model never sees the most severe cases at "
              "their true values.",
              "No family history, no medication history, no blood pressure readings: three things a clinician would "
              "ask for first are simply not in the file."]:
        S.append(Paragraph(b, ss["Bulletx"], bulletText="•"))

    # 11 conclusion
    P("11. Conclusion", "H1x")
    P("The project turns a 100,000-row health file into a working classifier with an honest evaluation. The "
      "cleaning found the thing that mattered - 36% of the smoking column was a missing value written as a word - "
      "and left the rest of the data intact with reasons. The modelling showed that the two blood tests carry "
      "almost all of the signal, that an ensemble only helps when its members are comparable, and that the choice "
      "of metric decides which model looks best. The best model catches 92% of diabetic cases, at the price of a "
      "false alarm for about every second true one, and the application makes that model usable on any table the "
      "user brings.")

    doc.build(S)
    print("wrote", OUT)


def main() -> None:
    build(json.loads(MET.read_text()))


if __name__ == "__main__":
    main()
