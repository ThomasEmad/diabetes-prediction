"""PDF report generation with ReportLab.

The same builder powers two things:
* the documentation report shipped with the project, and
* the "generate an analysis report" button inside the Streamlit app (a bonus
  feature in the brief), which writes the report for whatever dataset the user
  has loaded in that session.
"""
from __future__ import annotations

import datetime as _dt
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)

from .config import PALETTE

INK = colors.HexColor(PALETTE["ink"])
INK2 = colors.HexColor(PALETTE["ink2"])
TEAL = colors.HexColor(PALETTE["teal"])
HAIR = colors.HexColor(PALETTE["hairline"])
SAND = colors.HexColor(PALETTE["sand"])


def _styles():
    ss = getSampleStyleSheet()
    if "H1x" in ss:  # getSampleStyleSheet caches, so only add once per process
        return ss
    ss.add(ParagraphStyle("Cover", parent=ss["Title"], fontName="Helvetica-Bold", fontSize=26,
                          leading=30, textColor=INK, alignment=TA_LEFT, spaceAfter=6))
    ss.add(ParagraphStyle("CoverSub", parent=ss["Normal"], fontName="Helvetica", fontSize=12,
                          leading=17, textColor=INK2, spaceAfter=4))
    ss.add(ParagraphStyle("H1x", parent=ss["Heading1"], fontName="Helvetica-Bold", fontSize=16,
                          leading=20, textColor=INK, spaceBefore=14, spaceAfter=8))
    ss.add(ParagraphStyle("H2x", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=12,
                          leading=15, textColor=INK, spaceBefore=10, spaceAfter=5))
    ss.add(ParagraphStyle("Bodyx", parent=ss["BodyText"], fontName="Helvetica", fontSize=9.5,
                          leading=14, textColor=INK, alignment=TA_JUSTIFY, spaceAfter=6))
    ss.add(ParagraphStyle("Small", parent=ss["Normal"], fontName="Helvetica", fontSize=8,
                          leading=11, textColor=INK2))
    ss.add(ParagraphStyle("Cell", parent=ss["Normal"], fontName="Helvetica", fontSize=7.6,
                          leading=9.5, textColor=INK))
    ss.add(ParagraphStyle("KpiValue", parent=ss["Normal"], fontName="Helvetica-Bold", fontSize=15,
                          leading=18, textColor=INK))
    ss.add(ParagraphStyle("KpiLabel", parent=ss["Normal"], fontName="Helvetica", fontSize=7,
                          leading=9, textColor=INK2))
    ss.add(ParagraphStyle("Bulletx", parent=ss["BodyText"], fontName="Helvetica", fontSize=9.5,
                          leading=13.5, textColor=INK, leftIndent=12, bulletIndent=2, spaceAfter=3))
    return ss


def _footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(HAIR)
    canvas.setLineWidth(0.6)
    canvas.line(doc.leftMargin, 1.35 * cm, A4[0] - doc.rightMargin, 1.35 * cm)
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(INK2)
    canvas.drawString(doc.leftMargin, 1.0 * cm, "Hospital Readmission Prediction with Machine Learning - Data Mining Final Project")
    canvas.drawRightString(A4[0] - doc.rightMargin, 1.0 * cm, f"{doc.page}")
    canvas.restoreState()


def _table(df: pd.DataFrame, widths: Optional[Sequence[float]] = None, max_rows: int = 30,
           font_size: float = 7.6) -> Table:
    """A pandas frame as a clean ReportLab table with a sand header."""
    d = df.head(max_rows).copy()
    if d.shape[1] > 9:
        d = d.iloc[:, :9]
    data = [[Paragraph(str(c), _styles()["Cell"]) for c in d.columns]]
    for _, row in d.iterrows():
        data.append([Paragraph("" if pd.isna(v) else str(v), _styles()["Cell"]) for v in row])
    col_widths = widths or [(A4[0] - 4 * cm) / len(d.columns)] * len(d.columns)
    t = Table(data, colWidths=col_widths, repeatRows=1, hAlign="LEFT")
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), SAND),
        ("TEXTCOLOR", (0, 0), (-1, 0), INK),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), font_size),
        ("GRID", (0, 0), (-1, -1), 0.4, HAIR),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#fbf9f8")]),
    ]
    t.setStyle(TableStyle(style))
    return t


def _figure(path, width_cm: float = 16.0, caption: str = "") -> List:
    story = []
    if path and Path(str(path)).exists():
        from reportlab.lib.utils import ImageReader
        iw, ih = ImageReader(str(path)).getSize()
        h = width_cm * cm * ih / iw
        max_h = 20.5 * cm  # a tall screenshot is scaled down instead of overflowing the page
        if h > max_h:
            width_cm = width_cm * max_h / h
            h = max_h
        story.append(Image(str(path), width=width_cm * cm, height=h))
        if caption:
            story.append(Paragraph(caption, _styles()["Small"]))
        story.append(Spacer(1, 8))
    return story


def _kpi_row(items: Sequence[tuple]) -> Table:
    """A row of big numbers with a small label under each one."""
    st = _styles()
    values = [Paragraph(str(v), st["KpiValue"]) for v, _ in items]
    labels = [Paragraph(str(l), st["KpiLabel"]) for _, l in items]
    t = Table([values, labels], colWidths=[(A4[0] - 4 * cm) / len(items)] * len(items))
    t.setStyle(TableStyle([
        ("BOX", (0, 0), (-1, -1), 0.5, HAIR), ("INNERGRID", (0, 0), (-1, -1), 0.5, HAIR),
        ("TOPPADDING", (0, 0), (-1, 0), 10), ("BOTTOMPADDING", (0, 1), (-1, 1), 10),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 0), ("TOPPADDING", (0, 1), (-1, 1), 2),
        ("LEFTPADDING", (0, 0), (-1, -1), 10), ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    return t


def build_pdf_report(ctx: Dict, out_path, title: str = "30-Day Hospital Readmission Prediction with Machine Learning",
                     subtitle: str = "Data Mining Final Project - General Data Analysis & Machine Learning Requirements",
                     author: str = "Thomas Emad", course: str = "Data Mining",
                     include_app_section: bool = True) -> str:
    """Write the full documentation PDF and return its path."""
    ss = _styles()
    out_path = str(out_path)
    doc = SimpleDocTemplate(out_path, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=1.8 * cm, bottomMargin=1.8 * cm, title=title, author=author)
    story: List = []
    ds = ctx.get("dataset", {})
    best = ctx.get("best", {}) or {}

    # ---------- cover ----------
    story.append(Spacer(1, 2.2 * cm))
    story.append(Paragraph(title, ss["Cover"]))
    story.append(Paragraph(subtitle, ss["CoverSub"]))
    story.append(Spacer(1, 0.5 * cm))
    story.append(Paragraph(
        f"{course} &nbsp;|&nbsp; {author} &nbsp;|&nbsp; Assiut University &nbsp;|&nbsp; {_dt.date.today():%d %B %Y}",
        ss["CoverSub"]))
    story.append(Spacer(1, 1.0 * cm))
    acc = best.get("accuracy")
    story.append(_kpi_row([
        (f"{ds.get('rows', '-')}", ctx.get("rows_label", "Patients in the dataset")),
        (f"{ds.get('cols', '-')}", "Clinical attributes"),
        (f"{best.get('model', '-')}", "Best model"),
        (f"{acc:.1%}" if isinstance(acc, (int, float)) else "-", "Test accuracy"),
    ]))
    story.append(Spacer(1, 1.0 * cm))
    story.append(Paragraph(
        "This report documents the complete pipeline behind the application: how the data was understood and "
        "cleaned, which preprocessing choices were made and why, the models and ensembles that were trained and "
        "compared, the results, and the limitations of those results.", ss["Bodyx"]))
    story.append(PageBreak())

    # ---------- 1. problem ----------
    story.append(Paragraph("1. Problem definition and objectives", ss["H1x"]))
    story.append(Paragraph(
        "A patient discharged from hospital either comes back within a month or does not, and the difference matters "
        "to the patient, to the ward and to the budget. The project asks one supervised question: given everything "
        "recorded about a hospital visit (patient background, diagnoses, medication, length of stay, test results), "
        "will this patient be <b>readmitted within 30 days</b> or not?", ss["Bodyx"]))
    story.append(Paragraph("Objectives, as the brief sets them:", ss["H2x"]))
    for b in [
        "Understand and clean a real, messy clinical dataset, and justify every cleaning decision.",
        "Explore the data statistically and visually, and turn the exploration into findings rather than charts.",
        "Build a leakage-free preprocessing pipeline and show how preprocessing choices change performance.",
        "Train, tune and compare individual models, then at least one ensemble, and explain the comparison.",
        "Deliver an interactive application that lets a user repeat all of the above on any similar dataset.",
    ]:
        story.append(Paragraph(b, ss["Bulletx"], bulletText="\u2022"))

    # ---------- 2. dataset ----------
    story.append(Paragraph("2. Dataset", ss["H1x"]))
    story.append(Paragraph(
        "The data is the <b>Diabetes 130-US hospitals</b> dataset from the UCI Machine Learning Repository "
        "(Strack et al., 2014): 101,766 hospital visits from 130 US hospitals between 1999 and 2008, 50 columns and "
        "71,518 distinct patients. It is a good fit for this project because it is real and messy at scale: it uses "
        "\"?\" for missing, several columns are administrative rather than clinical, one patient can appear dozens "
        "of times, and only 11% of the visits are followed by a readmission within 30 days.", ss["Bodyx"]))
    attrs = ctx.get("attribute_table")
    if isinstance(attrs, pd.DataFrame) and not attrs.empty:
        story.append(_table(attrs, widths=[3.3 * cm, 1.9 * cm, 5.4 * cm, 1.8 * cm, 3.0 * cm], max_rows=26))
    story.append(Paragraph(
        "Source: UCI Machine Learning Repository, dataset 296, 'Diabetes 130-US hospitals for years 1999-2008' "
        "(archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008). The original file is kept "
        "unchanged in <i>data/diabetic_data.csv.gz</i>; all cleaning happens in code so the raw data stays auditable.",
        ss["Small"]))
    story.append(Spacer(1, 8))

    # ---------- 3. cleaning ----------
    story.append(Paragraph("3. Data understanding and cleaning", ss["H1x"]))
    story.append(Paragraph(
        "The first pass is mechanical and recorded: the loader trims whitespace inside cells, converts placeholder "
        "tokens (\"NaN\", \"?\", \"N/A\", empty) into true missing values, fixes column names, converts text columns "
        "that are really numbers, and reports what it changed. On the raw hospital file this matters at scale: the "
        "\"?\" placeholder appears 192,849 times, and the diagnosis codes arrive as text because a few rows hold "
        "letter codes (V57, E849), so they are converted to numbers where that is honest and left alone where it is not.",
        ss["Bodyx"]))
    q = ctx.get("quality", {}) or {}
    if q.get("scores"):
        s = q["scores"]
        story.append(_kpi_row([(f"{s['overall']}%", "Overall quality score"),
                               (f"{s['completeness']}%", "Completeness"),
                               (f"{s['uniqueness']}%", "Uniqueness"),
                               (f"{s['consistency']}%", "Consistency")]))
        story.append(Spacer(1, 8))
    miss = ctx.get("missing_table")
    if isinstance(miss, pd.DataFrame) and not miss.empty:
        story.append(Paragraph("Missing values before cleaning (worst 12 columns)", ss["H2x"]))
        story.append(_table(miss[["column", "dtype", "missing", "missing_%", "unique", "suggested"]].head(12),
                            widths=[3.0 * cm, 2.2 * cm, 2.2 * cm, 2.4 * cm, 2.2 * cm, 4.0 * cm]))
    story.append(Paragraph("Cleaning decisions and their justification", ss["H2x"]))
    for b in ctx.get("cleaning_bullets", []):
        story.append(Paragraph(b, ss["Bulletx"], bulletText="\u2022"))
    log = ctx.get("cleaning_log", [])
    if log:
        story.append(Paragraph("Recorded cleaning log (reproduced from the run)", ss["H2x"]))
        for line in log[:20]:
            story.append(Paragraph(line, ss["Small"]))
    figs = ctx.get("figures", {}) or {}
    story.extend(_figure(figs.get("missing"), 15.0, "Figure 1 - Missing values by column before imputation."))
    story.extend(_figure(figs.get("quality"), 15.0, "Figure 2 - Data quality components."))

    # ---------- 4. EDA ----------
    story.append(Spacer(1, 6))
    story.append(Paragraph("4. Exploratory data analysis", ss["H1x"]))
    story.append(Paragraph(
        "The EDA is organised around the question the model has to answer, not around the columns: first how each "
        "clinical variable is distributed and how much of it is missing, then how the two classes differ, then which "
        "variables move together. All of it is reproducible from the app's EDA page.", ss["Bodyx"]))
    for h, b in ctx.get("eda_findings", []):
        story.append(Paragraph(h, ss["H2x"]))
        story.append(Paragraph(b, ss["Bodyx"]))
    stats = ctx.get("describe")
    if isinstance(stats, pd.DataFrame) and not stats.empty:
        story.append(Paragraph("Descriptive statistics (numeric attributes)", ss["H2x"]))
        cols = ["column", "count", "mean", "median", "std", "min", "max", "skew"]
        story.append(_table(stats[cols], widths=[2.4 * cm, 1.6 * cm, 1.8 * cm, 1.8 * cm, 1.8 * cm, 1.6 * cm, 1.6 * cm, 1.6 * cm]))
    caps = ctx.get("figure_captions", {}) or {}
    story.extend(_figure(figs.get("dist_hemo"), 15.0,
                         caps.get("dist", "Figure 3 - Distribution of one variable by class.")))
    story.extend(_figure(figs.get("box_hemo"), 13.0, caps.get("box", "Figure 4 - The same variable by class (box plot).")))
    story.extend(_figure(figs.get("heatmap"), 15.5, caps.get("heatmap", "Figure 5 - Correlation heatmap.")))
    prof = ctx.get("class_profile")
    if isinstance(prof, pd.DataFrame) and not prof.empty:
        story.append(Paragraph("How the classes differ (difference in standard deviations)", ss["H2x"]))
        story.append(_table(prof, widths=[3.4 * cm, 3.0 * cm, 3.0 * cm, 3.6 * cm]))
    assoc = ctx.get("target_assoc")
    if isinstance(assoc, pd.DataFrame) and not assoc.empty:
        story.append(Paragraph("Association with the target", ss["H2x"]))
        story.append(_table(assoc[["feature", "type", "test", "statistic"]].head(8),
                            widths=[3.6 * cm, 2.6 * cm, 4.0 * cm, 3.0 * cm]))

    # ---------- 5. preprocessing ----------
    story.append(Spacer(1, 6))
    story.append(Paragraph("5. Preprocessing", ss["H1x"]))
    story.append(Paragraph(
        "Every transformation lives inside a scikit-learn <i>Pipeline</i>. The imputer, the encoder and the scaler "
        "are fitted on the training split only and then applied to the test split, so no information from the test "
        "set reaches the model. This is the most common mistake in student projects, so the project measures the "
        "size of the error instead of only avoiding it.", ss["Bodyx"]))
    for b in ctx.get("preprocessing_bullets", []):
        story.append(Paragraph(b, ss["Bulletx"], bulletText="\u2022"))
    exp = ctx.get("experiment")
    if isinstance(exp, pd.DataFrame) and not exp.empty:
        story.append(Paragraph("Preprocessing comparison experiment", ss["H2x"]))
        story.append(Paragraph(
            "The same model (logistic regression) was trained under each combination of imputation, scaling and "
            "feature selection. Every row is a separate 5-fold cross-validated run on the training split, so the "
            "differences are attributable to preprocessing rather than to a lucky split.", ss["Bodyx"]))
        story.append(_table(exp, widths=[2.8 * cm, 2.2 * cm, 2.6 * cm, 2.4 * cm, 2.8 * cm, 2.6 * cm, 1.8 * cm], max_rows=12))
    leak = ctx.get("leakage")
    if leak:
        story.append(Paragraph("Leakage check", ss["H2x"]))
        story.append(Paragraph(
            f"Imputing and scaling the full dataset before splitting (the usual shortcut) gives a cross-validated "
            f"F1 of {leak['leaked']:.4f}; doing the same work inside the pipeline gives {leak['clean']:.4f}. "
            f"The gap ({abs(leak['leaked'] - leak['clean']):.4f}) is the optimism the shortcut buys, and it is why "
            f"every number in this report comes from the pipeline.", ss["Bodyx"]))
    story.extend(_figure(figs.get("feature_scores"), 15.0,
                         caps.get("feature_scores", "Figure 6 - The strongest splits in the forest.")))

    # ---------- 6. models ----------
    story.append(Spacer(1, 6))
    story.append(Paragraph("6. Machine learning models", ss["H1x"]))
    story.append(Paragraph(ctx.get("models_intro",
        "Seven individual classifiers from the brief were trained on identical preprocessing: logistic regression, "
        "decision tree, random forest, KNN, SVM, naive Bayes and gradient boosting."), ss["Bodyx"]))
    res = ctx.get("results")
    if isinstance(res, pd.DataFrame) and not res.empty:
        story.append(_table(res, widths=[3.6 * cm, 1.8 * cm, 1.9 * cm, 1.8 * cm, 1.6 * cm, 1.8 * cm, 2.0 * cm, 1.8 * cm]))
    story.extend(_figure(figs.get("model_bar"), 15.0,
                         caps.get("model_bar", "Figure 7 - Individual model comparison.")))
    story.extend(_figure(figs.get("confusion"), 9.0, "Figure 8 - Confusion matrix of the best model on the test split."))
    story.extend(_figure(figs.get("roc"), 9.0, "Figure 9 - ROC curve of the best model."))

    # ---------- 7. ensembles ----------
    story.append(Paragraph("7. Ensemble learning", ss["H1x"]))
    story.append(Paragraph(ctx.get("ensembles_intro",
        "Ensemble strategies covering the three families were trained on the same split: bagging, boosting, "
        "soft voting and stacking."), ss["Bodyx"]))
    ens = ctx.get("ensembles")
    if isinstance(ens, pd.DataFrame) and not ens.empty:
        story.append(_table(ens, widths=[4.2 * cm, 1.8 * cm, 1.9 * cm, 1.8 * cm, 1.6 * cm, 1.8 * cm, 2.0 * cm, 1.8 * cm]))
    for h, b in ctx.get("ensemble_findings", []):
        story.append(Paragraph(h, ss["H2x"]))
        story.append(Paragraph(b, ss["Bodyx"]))
    story.extend(_figure(figs.get("ensemble_bar"), 15.0, "Figure 10 - Ensemble comparison."))

    # ---------- 8. interpretation ----------
    story.append(Spacer(1, 6))
    story.append(Paragraph("8. Best model and interpretation", ss["H1x"]))
    acc = best.get("accuracy", 0) or 0
    f1 = best.get("f1", 0) or 0
    label = ctx.get("best_metric_label", "weighted F1")
    line = (f"The saved model is <b>{best.get('model', 'n/a')}</b>, chosen on cross-validated F1 first and test "
            f"metrics second, with a preference for the simpler model when two were within noise of each other. "
            f"Test accuracy {acc:.3f}, {label} {f1:.3f}")
    if best.get("roc_auc"):
        line += f", ROC-AUC {best['roc_auc']:.3f}"
    story.append(Paragraph(line + ".", ss["Bodyx"]))
    imp = ctx.get("importance")
    if isinstance(imp, pd.DataFrame) and not imp.empty:
        story.append(Paragraph("Most important features", ss["H2x"]))
        story.append(_table(imp, widths=[6.0 * cm, 3.0 * cm]))
    story.extend(_figure(figs.get("importance"), 14.0, "Figure 11 - Feature importance of the saved model."))
    for h, b in ctx.get("interpretation", []):
        story.append(Paragraph(h, ss["H2x"]))
        story.append(Paragraph(b, ss["Bodyx"]))

    # ---------- 9. application ----------
    if include_app_section:
        story.append(Spacer(1, 6))
        story.append(Paragraph("9. The application", ss["H1x"]))
        story.append(Paragraph(
            "The Streamlit application exposes the whole pipeline as eight pages: Dashboard, Data Explorer, Data "
            "Cleaning, EDA, Visualization, Preprocessing, Machine Learning and Export. Any CSV or Excel file can be "
            "loaded, and the general pages adapt to whatever columns the file has; the diabetes file ships as the default "
            "so the project can be demonstrated in one click.", ss["Bodyx"]))
        for shot, cap in ctx.get("app_shots", []):
            story.extend(_figure(shot, 15.5, cap))
        for b in ctx.get("app_bullets", []):
            story.append(Paragraph(b, ss["Bulletx"], bulletText="\u2022"))

    # ---------- 10. limitations ----------
    story.append(Paragraph("10. Limitations and next steps", ss["H1x"]))
    for b in ctx.get("limitations", []):
        story.append(Paragraph(b, ss["Bulletx"], bulletText="\u2022"))

    # ---------- 11. reproducibility ----------
    story.append(Paragraph("11. Reproducibility", ss["H1x"]))
    story.append(Paragraph(
        "All numbers in this report come from <i>python scripts/build_report_diabetes.py</i>, which fixes the random "
        "seed at 42, recomputes every table and figure into <i>reports/</i> and <i>reports/figures/</i>, and saves the "
        "trained model to <i>models/readmission_model.joblib</i>. The step-by-step notebook "
        "(<i>notebooks/diabetes_analysis_simple.ipynb</i>) repeats the same analysis cell by cell with its outputs stored. The application runs with <i>streamlit run app.py</i>. The same pipeline "
        "was re-run on a second dataset (Titanic) that played no part in development, to show that the general "
        "pages are dataset-independent; that run is recorded in <i>reports/flexibility_test.txt</i>.", ss["Bodyx"]))
    refs = ctx.get("references", [])
    if refs:
        story.append(Paragraph("References", ss["H2x"]))
        for r in refs:
            story.append(Paragraph(r, ss["Small"]))
    story.append(Spacer(1, 10))
    story.append(Paragraph(
        f"Generated {_dt.datetime.now():%d %b %Y, %H:%M} from the project code. Figures and tables in this document "
        f"are produced by the same functions the application calls.", ss["Small"]))

    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return out_path
